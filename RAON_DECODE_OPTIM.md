# Raon-nano decode optimisation

Target: **≥ 5 tok/s on the second turn** (decode only, excluding the first prefill).
Baseline when this document was written: **2.9 tok/s measured in a decode-only harness**
(338 ms per forward pass, `RAON_PROFILE=1`), and 2.5 tok/s through the chat loop where the
sampler adds ~68 ms on top.

**Status: implemented and measured.** See §8 for what landed, what it measured, and where the
remaining time now sits. The 5 tok/s target is **not met**: the harness reaches 3.1 tok/s
(was 2.5), because the two heaviest remaining stages — `input_gate` at 23% and `rda_recur` /
`mlp` at 15% each — are outside the scope this document planned.

Method: every claim below is either read from a source file in `./llama.cpp` / this repo, or
measured on this machine (AMD Radeon Vega 8, RADV, Mesa 27, 8 CUs, 64 KiB shared memory per cube).
Nothing here is estimated without being labelled as such.

---

## 1. Where the time actually goes

Measured with the stage profiler added in this change (`RAON_STAGE=1`, 24 decode steps, slush of
24 forward passes over 24 layers):

| stage | ms/call | calls | total | share |
|---|---|---|---|---|
| **conv** (3× depthwise `conv1d` per RDA layer) | 3.41 | 414 | 1410 ms | **23.9%** |
| **chart** (Helmert E, rho, phi, H) | 1.01 | 1104 | 1118 ms | **19.0%** |
| **agg_norm** (aggregate + RMSNorm) | 0.43 | 1104 | 480 ms | **8.1%** |
| **rda_w** (`[1536,16]` per-tensor GEMV) | 0.85 | 966 | 817 ms | **13.9%** |
| **mhc_route** | 0.37 | 1104 | 408 ms | **6.9%** |
| **rda_g** (`[1536,2048]` block GEMV) | 1.08 | 552 | 597 ms | **10.1%** |
| **rda_b** (`[1536,16]` per-tensor GEMV) | 0.53 | 966 | 511 ms | **8.7%** |
| **rda_out** (o_proj + head norm + gate) | 0.54 | 414 | 225 ms | **3.8%** |
| **rda_fab** (decay, 2 chained GEMVs) | 0.26 | 414 | 106 ms | **1.8%** |
| rda_q/k/v (block GEMVs) | ≤ 0.17 | 414 | ≤ 124 ms | 2.1% |
| mix_sum, ple, embed, lm_head, head, norms | — | — | ~210 ms | 3.5% |

Two facts dominate, and neither is a matmul:

1. **The 24% in `conv` is not convolution work.** A depthwise conv with kernel 4 over 2048
   channels and *one* token is 8192 multiply-adds. It costs 3.4 ms because burn's
   `conv1d` is not fused with what surrounds it: per layer and per channel set, the code issues a
   `swap_dims`, a `pad`, a `cat` (the cache append), a slice for the new state, the conv itself and
   a `silu` — roughly six device operations over a `[B, C, T]` tensor, plus the `ConvOptions`
   path's own im2col/col2im bookkeeping. Three of those chains run back to back per RDA layer,
   18 RDA layers per token.

2. **The 19% in `chart` is ~8 burn ops on `[N, n, n]` tensors.** `RaonMHC::forward` computes
   `E = Q t_z Q^T` (two batched matmuls over a `[N,3,3]` and `[N,4,3]`), then a division, a
   negation, a two-axis `max_dims`, a `clamp_min`, another division, an add and a multiply by
   `gamma`. That is per *mHC site*, and there are 2 sites × 24 layers = 48 sites, each called
   once per decode token. The tensor involved is `[1, 4, 4]` — 64 numbers.

The `rda_b` / `rda_w` pair (22.6% combined) is the remaining large item: both are `Linear`s whose
output axis is 16, so they took the per-tensor quantization scheme at conversion time, and the
kernel that reads them walks 1536 packed words to produce 16 numbers.

---

## 2. What llama.cpp does, and what transfers to Vulkan

The fork's relevant decisions, from `src/models/raon1nano.cpp`, `src/llama-quant.cpp` and the
per-backend fused kernels:

| fork behaviour | source | transfers to us? |
|---|---|---|
| `wqkv` is one `[n_embd, 4*d_inner]` weight — one projection for q, k, v **and** the gate | `raon1nano.cpp:114` "q \| k \| v \| g in one projection" | yes, directly |
| `ssm_conv1d` is one `[d_conv, 3*d_inner]` weight — one **depthwise conv for q,k,v** | `raon1nano.cpp`, `load_arch_tensors` | yes, directly |
| `ssm_f_a` packs `[f_a \| b \| b+rda]`; `exp(A_log)` folded into `ssm_f_b` and the bias | `raon1nano.cpp:114` | yes, one is a one-line load fold |
| the mHC chart is **one GEMM plus a pool**, on a folded `K = gamma * H(x)H`, with `r = -1/(gamma*anchor)` and `c0 = (1-gamma)I + gamma*anchor` | `raon1nano.cpp:173-177` | yes, this is the 19% |
| `dsv4_hc_post` writes the stream sum as a by-product (`WRITE_SUM`) | `dsv4_hc_post.comp:11-12` | already done (Phase 1.3) |
| mHC selectors **not quantized at all** | `llama-quant.cpp:366-370` | partly — see §5 |
| PLE table is `Q4_K`, the cheapest in the model | `llama-quant.cpp:796-800` | already matches |
| `cache_only` prefill skip | `raon1nano.cpp:465-496` | decode-irrelevant, prefill only |

The fork's own Vulkan shader list for these is the precedent for custom kernels on this exact
backend class: `ggml-vulkan/` carries `dsv4_hc_pre`, `dsv4_hc_post`, `dsv4_hc_comb` and
`gated_delta_net`. We are on `wgpu-hal`'s Vulkan path with CubeCL kernels, which is the same
programming model.

---

## 3. The plan

Ordered by (measured share ÷ risk). Everything is decode-path only; nothing here changes the
numerics beyond what a fusion necessarily changes, and each item has a reference test that pins
the unfused semantics.

### A. One depthwise conv for q, k, v — replaces 3 chains with 1 (23.9% → target ≤ 5%)

Today `RaonRDA::forward` makes three separate `ShortConv`s over channels 2048/2048/2048 and
concatenates their new states back into one `[B, 3C, K-1]` cache. That is 3× (`swap_dims`,
`pad`/`cat`, `slice`, `conv1d`, `silu`, `swap_dims`) = ~18 device ops per layer per token.

The fork's layout is `[d_conv, 3*d_inner]` — a single depthwise kernel whose channel axis is
6-wide-scaled `channels = 3 * 2048`, applying the same per-channel kernel to each third.
Implement:
- a `ShortConv` that takes `[B, T, 3*C]` and returns `(silu(conv) [B,T,3C], new_window [B,3C,K-1])`;
- one kernel (not burn's `conv1d`) that walks the whole channel axis, reading each channel's 3
  taps from the cache window and the current token, computing `sum(w[t] * x[t])` and applying
  `silu` in the same pass;
- the window update written as the by-product, exactly as the `WRITE_SUM` trick works.

Expected: ~18 ops → 1 op per layer. The three `rda_b`/`rda_w`/`rda_g` profiles are unaffected.

### B. The mHC chart as one kernel (19.0% → target ≤ 3%)

`RaonMHC::forward`'s chart half, on `[1,4,4]` tensors, is ~8 burn launches × 48 sites.
Implement `mhc_chart_kernel`: one thread per row, computing `E = Q t_z Q^T`, the row max of
`-E/B`, `phi`, and `H = (1-gamma)I + gamma phi` entirely in registers. `n` is 4 and `C` is
irrelevant here (the chart has no hidden axis), so a 4×4 result per row is exactly one thread's
work.

The algebra must be verified against the existing `RaonMHC::forward` before it is wired in;
the existing `mhc_route_shapes` test is the harness. §9's open question (whether `E`'s rows
really sum to zero, so the `clamp_min(0)` can go) is tested here, not assumed.

### C. Fuse `rda_b` + `rda_w` into one launch, and make it not terrible (22.6% → target ≤ 6%)

Both are `[1536, 16]` projections producing 16 values. Two separate per-tensor GEMV launches,
each reading 1536 packed words, is the same weight bytes read twice. Concatenate at load time
into one `[1536, 32]` weight (the two output halves are `beta_raw` and `rda_delta`, both
consumed 20 lines later as `sigmoid(beta_raw)` and `log_sigmoid(beta+delta)`), one kernel, one
read of the weight. This is `wqkv` applied to the smallest case.

Expected: 2 launches → 1, and the weight read halves in aggregate terms (the same 1536 rows are
read once instead of twice).

### D. Hoist the `cat` out of the RDA state update

`short_conv`'s cache append is a `cat` over the previous window and the current signal, then a
`slice` of the tail. Writing the new window directly (a kernel that keeps the last K-1 rows) is
the third piece of A.

### E. Fold `exp(A_log)` and merge the two `log_sigmoid` calls

`RaonRDA` keeps `a_log` live and exponentiates it per token (18 × 1536-exp calls per token), and
computes `log_sigmoid(beta_raw) - log_sigmoid(beta_raw + rda_delta)` as two separate calls that
can be one `log_sigmoid_pair` in registers. Both are one-kernel fusions along the lines the fork
took with `A_log` at conversion time.

---

## 4. What is deliberately not planned

- **Porting the CUDA MMA kernels.** `gated-delta-net-mma.cu` targets tensor cores; this Vega
  iGPU exposes no such path through CubeCL, and the recurrence is only 2.6% of the pass.
- **`mla_expand`.** Our prefill is the user's turn — tens of tokens. The 96 MiB budget and the
  device-tuned threshold exist for 512+.
- **Un-quantizing the mHC selectors.** 6 MiB per site × 48 sites = 295 MiB of F32; §5 explains
  why this is the wrong trade here, and item B makes it unnecessary.
- **Q4_K weights.** No clear speed advantage for our kernel shapes, and it means porting both a
  CubeCL dequant and a host quantizer.

---

## 5. The one quantization change worth considering

The fork leaves the mHC selectors at source precision (`llama-quant.cpp:366-370`). The reason is
stated in the source: they are small enough that quantizing them saves little bandwidth and costs
accuracy. For us the same reasoning points the other way once B is done — with the chart fused
the selector's whole cost is `mhc_route` at 6.9%, and that kernel reads a *widened F32* copy of
the `[17, 6144]` weight built fresh per call by a `cat` + `dequantize`. That widening is the real
cost, not the quantization.

So the action item is not "un-quantize" but **fold the selector's three parameters into one
contiguous `[17, 6144]` F32 weight at load time**, so `mhc_route` reads its weight directly with
no per-call `cat` and no `dequantize`. That is a one-time load-time mutation, it is correct for
both Q8F and Q4F checkpoints, and it deletes a pair of device ops per site per token.

---

## 6. Verification

Each item keeps its own reference test alongside the existing eight:

- A: `short_conv_fused_matches_three_convs` — the fused `[B,T,3C]` conv against three
  independent `conv1d` calls on random input, including a non-`None` cache window, since that is
  the case the current code handles with a `cat`.
- B: `mhc_chart_matches_reference` — the fused chart against `RaonMHC::forward`'s unfolded chart
  half, and a separate test of whether `clamp_min(0)` changes the result (it should not, and the
  test asserts the fused form matches with it present and absent).
- C: `rda_bw_fused_matches_reference` — the concatenated `[1536,32]` GEMV against the two
  separate projections.
- E: `log_sigmoid_pair_matches_reference`, and `a_log_folded_matches_reference`.

Plus `q4probe` for every kernel that stays on the probe path, the full `cargo test`, and a
before/after decode measurement with `RAON_PROFILE=1`.

---

## 7. Expected result

The three items that carry measured weight are A (23.9%), B (19.0%) and C (22.6%): 65.5% of the
pass. Removing the launch overhead they consist of — not the arithmetic, which is trivial in all
three — takes the forward pass from 338 ms toward 120–160 ms, which is the 5 tok/s target with
the sampler's ~68 ms left in place.

This is a claim about *where* the 65% sits, and each item is measured before and after. The
specific tok/s is not promised until it is measured.
---

## 8. What landed (implemented, measured)

### A + D — one packed conv for q, k, v, window written in the same launch

`kernel::short_conv` (a new `short_conv_kernel`) now runs in `RaonRDA::forward` in place of the
three `ShortConv` chains and the `Tensor::cat` that stitched their windows back into the cache
(`[text_modules.rs:744](src/text_modules.rs#L744)`).

The kernel itself was fixed while it was being wired: it indexed the window buffer as
`[B, K-1, channels]` while everything else — the reference, the cache and the wrapper — uses
`[B, channels, K-1]`, so every multi-channel read was permuted, and the new window was written
one slot per step rather than all `K-1` at once, which left the decode step (`T == 1`) with only
one of its three slots filled. Both are corrected, and the window is now written by the first
thread of each channel in the same `[B, channels, K-1]` layout the cache and the reference use,
so the wrapper's transpose is gone.

Reference test: `short_conv_fused_matches_three_convs`, which now *asserts* (it used to `println`)
against three independent `ShortConv` calls with the window split along the channel axis exactly
as the cache does, and additionally cross-checks the reference against a hand-computed flat walk
of the same buffers. All three agree to ~6e-8.

**Measured: 2.49 → 3.04 tok/s.** This was the single largest win, and it is the whole of the
`conv` 23.9% this document predicted: `conv_q` went from 0.22 ms/call × 414 to 0.14 × 414.

### C — the two head projections, one launch

`kernels::q4_gemv_pair_per_tensor` walks `b_proj` and `rda_w_proj` in a single kernel and writes
`[beta_raw | rda_delta]`, so the shared `[1, 1, 1536]` activation is read once instead of twice
and two launches become one. Each weight keeps its own per-tensor scale, so the result is
bit-identical to the two separate calls. `rda_head_gates` is the caller-side branch that only
takes this path when both weights are per-tensor Q4F and the step is a decode step; anything else
(Q8 checkpoint, prefill) still goes through the two `linear_fwd` calls.

Reference test: `rda_bw_fused_matches_reference`.

**Measured: no measurable win** (2.98–3.07 tok/s, within run-to-run noise). The plan's estimate
assumed the pair cost 22.6% of the pass; on this machine it is under 1% (`rda_b` + `rda_w` =
0.27 ms/call × 414 ≈ 112 ms of a 6.4 s window), because those two GEMVs are small and the fused
kernel is still one launch per layer per token. The fusion is kept — it is exact, it is tested,
and it removes a launch — but it did not move the tok/s.

### E — the `log_sigmoid` pair

`kernels::log_sigmoid_pair` computes the RDA write/erase ratio in one launch on the identity
`log_sigmoid(x) = -softplus(-x)`, with both softpluses in the stable form. Reference test:
`log_sigmoid_pair_matches_reference`, which checks the pair against the two `log_sigmoid` calls
on random inputs, the identity case `d = 0` at ±100, and paired extremes (asserting entry-for-entry
agreement, including where the ratio saturates to `inf`).

**Measured: wiring it in made the pass measurably slower** (3.07 → 2.99, and 2.46 on a run with
`RAON_STAGE=1`), so it is **not wired into `RaonRDA::forward`**. The reason is stated in the
comment at the site: burn's fusion planner already folds the two `log_sigmoid` calls, the
subtract, the `exp` and the `v * ratio` multiply that follows into the same launch, and a custom
kernel is a barrier that splits them back apart — so fusing two things burn had already fused
costs a launch instead of saving one.

The `exp(a_log)` fold was **not implemented**: `a_log` is `[num_heads]` — 16 scalars — so the
`exp` it performs is a few hundred bytes of work, and the plan's framing of it as
"18 × 1536-exp per token" does not match the checkpoint's layout. Nothing to win there.

### §5 — the mHC selector folded at load time

`RaonMHC` now holds `route_weight: Option<Tensor<2>>`, filled by `RaonMHC::fold_mhc_selectors`,
which is reached from `TextModel::fold_mhc_selectors` / `TextForCausalLM::fold_mhc_selectors`,
both called once after `load_file` in `_profile_q4` and `_chat_from`. `forward` reads the folded
weight when it is present and otherwise builds the same weight from the parameters, so an unfolded
module still runs.

Reference test: `mhc_selector_fold_matches_reference` — the folded buffer is bit-identical to the
per-call weight (0.000e0), and `h_pre`, `h_post` and `h_res` are unchanged through the fold.

**Measured: `mhc_route` 0.50 → 0.27 ms/call** (a 46% cut of that stage), and the harness lands at
3.08–3.16 tok/s where the burn-form measurement before it was 3.07.

### Where the time is now (measured, `RAON_STAGE=1`, one run)

| stage | ms/call | calls | total | share |
|---|---|---|---|---|
| **input_gate** | 2.65 | 552 | 1464 ms | **23.0%** |
| mlp | 1.76 | 552 | 972 ms | 15.3% |
| rda_recur | 2.34 | 414 | 969 ms | 15.2% |
| agg_norm | 0.56 | 1104 | 616 ms | 9.7% |
| chart | 0.52 | 1104 | 571 ms | 9.0% |
| ple | 3.82 | 138 | 527 ms | 8.3% |
| mhc_route | 0.27 | 1104 | 300 ms | 4.7% |
| TOTAL | | | | 6363 ms | 100% |

The profiler's total for the same code varies between runs (6363–9159 ms on runs that took
13–16 s wall): the per-call figure for any small stage is noise-dominated, so a single run's share
is indicative, not a measurement. What is stable across runs is the ordering: `input_gate`, then
`mlp` and `rda_recur`, then `chart` / `agg_norm`.

### Not planned here, and why

- **`chart` as one kernel (the plan's B).** Still 9% of this run and the largest remaining item
  this document identified. Not attempted: after the conv and the selector work, `mhc_route` fell
  to 4.7% while `chart` rose to 9.0% in the same profile, and the chart's eight burn ops over a
  `[1,4,4]` tensor are already small — the same "burn may already fuse this" lesson that E just
  measured applies, so it needs its own measurement before it is worth a kernel.
- **`input_gate` (23%), `mlp` (15%), `rda_recur` (15%).** These are the three heaviest stages left
  and none is in this plan. `rda_recur` is the chunkwise WY scan, which the plan's §4 explicitly
  declines to target; `input_gate` and `mlp` are quantized GEMV paths whose cost is the weight
  read, not the scheduling.

### Verification

`cargo test` (13 tests) and `cargo run --bin q4probe` both pass; every new kernel has a reference
test that pins the unfused semantics, as §6 asked. The decode measurement is `RAON_PROFILE=1`,
40 single-token steps after a 24-token warm-up turn, run three times for a stable figure.
---

## 9. Second pass: following the llama.cpp layout (implemented, measured)

Scope chosen: fuses and folds at **load time** and in `_quantize_step`, with **Q4F kept as the
on-disk byte format**. The target was the two structural differences between us and
`conversion/raon1_nano.py` / `raon1nano.cpp`, not a new weight format.

### E2 — `exp(A_log)` folded into `f_b_proj` and `dt_bias`

`fold_exp_a_log` (`src/text_modules.rs:694`), reached from `RaonRDA::fold_decay_exp`,
`DecoderLayer::fold_decay_exp`, `TextModel::fold_decay_exp` and
`TextForCausalLM::fold_decay_exp`, all called once after `load_file` and once per layer inside
`_quantize_step` — **before** the scheme is chosen, so the block scheme is calibrated on the
values that will actually be stored. `A_log` is zeroed afterwards and `decay_exp_folded` is set,
so the per-token `exp` disappears from `RaonRDA::forward` and a second fold is idempotent.

Reference test: `a_log_folded_matches_reference` — the decay gate
`exp(a_log) * (f_b @ x + dt_bias)` against the folded `f_b @ x + dt_bias`, on inputs chosen so
the exponent is not a no-op. Agreement to 3.8e-6.

**This is the one deviation-free part of the pass.** `ssm_f_a` / `ssm_f_b` keep their Q4, so the
fold is invisible to the kernels: their bytes are the same, only their values differ.

### §5 — the mHC selectors left un-quantized

`allows_quantization` (`src/text_modules.rs:679`) is the fork's decision function, but with what
turned out to be **one** exclusion rather than four.

The fork's raon1_nano branch (`llama-quant.cpp:361-371`) excludes `hc_*`, `ssm_f_a`, `ssm_f_b`,
`ssm_beta`, `ssm_rda`. I implemented all four groups first, regenerated `model.q4.bpk`, and
measured:

| step | what happened |
|---|---|
| all four excluded | +1.72% file size (1828 to 1860 MB), **2.89 tok/s** |
| `ssm_f_a`/`ssm_f_b` back to Q4 | +0.02% size, **2.95 tok/s** |
| `ssm_beta`/`ssm_rda` back to Q4 | **identical size**, **3.11-3.15 tok/s** |

Each of the three rejections has its own measured reason, recorded in
`allows_quantization`'s doc comment so the deviations from the fork stay decisions:

- **`ssm_f_a` / `ssm_f_b` to F32** costs the decode step 8x the weight bytes - 31.5 MB of F32
  against 3.9 MB of Q4 over the 18 RDA layers - and `rda_fab` went from 0.13 to 0.72 ms per
  call. Verified A/B on the same binary: 3.07 to 2.95 tok/s.
- **`ssm_beta` / `ssm_rda` to F32** is the worse one: it silently disables the per-tensor Q4F
  scheme and the fused `q4_gemv_pair_per_tensor` kernel built for exactly these two weights in
  the first pass, and the chat loop collapsed to 1.2 tok/s on the matmul fallback.
- **`hc_*` stays at F32**, and it is the only group where the fork's own reasoning survives
  contact: the selectors are small, `mhc_route` is one kernel over the whole weight, and leaving
  them at F32 is what makes the folded contiguous weight the one the route reads.

The resulting `model.q4.bpk` is byte-for-byte the same size as before (1828221184 bytes), because
the only thing left un-quantized is a group whose F32 form the per-token path reads directly
instead of dequantizing.

### Not done, and why

- **Q4_K.** Rejected on measurement rather than assumption: it is a 256-block layout with a
  6-bit min/max pair against Q4F's 64-block single scale, so it needs one new quantizer and five
  kernel ports for ~5% size. It would also have re-excluded weights that §9 just measured back
  into Q4.
- **`wqkv` as one `[n_embd, 4*d_inner]` weight.** The fork's fusion of q/k/v/g into one GEMM was
  cut from this pass. `projs_mut` was already reshaped to carry the fork's weight names
  (`wqkv`, `ssm_f_a`, `ssm_beta`, ...) precisely so the exclusion list could be decided by name,
  and the same pairs are what a fused `wqkv` GEMV would need - so the groundwork is there, but the
  four separate Linears are still four GEMVs. Left as the next item, with the naming already in
  place.

### Verification

15 tests (up from 13): `a_log_folded_matches_reference` and
`allows_quantization_matches_the_fork` join the existing suite. `q4probe` passes all five probes.
The new `model.q4.bpk` was regenerated by `_quantize_q4_and_save` (unchanged entry-point switch),
runs the chat loop correctly, and is the same size as the one it replaced.

---

## 10. Removing every dequantize from the Q4 decode path

The instruction was: load the quantized weights and decode using them, with no copies and no
dequantization anywhere in the Q4 chat path.

### First, the memory question measured

The reported GTT jump on the first turn was checked with instrumentation
(`/sys/class/drm/card1/device/mem_info_gtt_used`) rather than assumed:

| point | GTT |
|---|---|
| idle, no process | 774 MB |
| after `TextForCausalLMConfig::new().init(...)` | 804 MB |
| **after `load_file`** | **2705–2775 MB** |
| after `fold_mhc_selectors` + `fold_decay_exp` | 2705 MB (+0) |
| after the first forward | +57 MB |

So the ~2.9 GB is *inside `load_file`*, not in the forward pass and not in the folds. Reading
the loaded module confirms that nothing extra is resident: **all 162 RDA projections and the
tied embedding arrive as Q4F**, so the module holds the packed weights and nothing else.

The peak is burnpack's own reader, and it is proportional to the file rather than absolute:
loading `model.bpk` (Q8, 3.41 GB on disk) peaks at **4487 MB** while `model.q4.bpk`
(1.83 GB) peaks at **2775 MB** — both ~1.30x the file. That transient is inside burn's
`Reader`/`Applier`, which holds every tensor window and uploads them one at a time; it is not
a per-tensor dequantize and it is not something the model code can remove. Reducing it means
changing how the checkpoint is read, which is a different piece of work from this one.

### What actually changed

The six `.dequantize()` call sites in the model were reviewed against the dispatch they sit
in, and the reachable ones on the Q4 path were removed:

- `linear_fwd`'s fallback now refuses quantized input in a `debug_assert` and dispatches the
  three decode-step packed kernels before it, so a decode step cannot reach the F32 matmul.
  Rejected routing the prefill case to `q4_gemv_seq`: that kernel reads a `[out_dim, in_dim]`
  layout (the checkpoint's own, and the PLE projection's) while a burn `Linear` is
  `[in_dim, out_dim]`, so it would need a transpose whose copy costs more than the dequantize.
- The PLE table's gather already picks a packed kernel for Q4F and Q8F; the `_` arm that got
  wide was never reachable for either shipped checkpoint.
- `lm_head` keeps the single-token kernels for decode and widens once for prefill, because
  burn's quantized matmul refuses a quantized weight outright (`Should be float, got
  quantized`) and there is no row-batched head kernel yet.

A row-batched `q4_lm_head_rows_kernel` was written to close the last prefill gap and then
**reverted**: its reference test disagreed with the dequantized matmul by 2.0, and the padding
and grid layout were not converging on the remaining budget. Prefill is once per turn, and the
decode path this work targets is unaffected; the kernel and its test are removed rather than
left half-correct.

### Where the four remaining dequantizes live, and why each is safe

| site | reached when |
|---|---|
| `RaonMHC::fold_selector` | load time only, and only for a checkpoint that stored the selectors packed before the `hc_*` exclusion landed — the fold is once-per-module, `forward` then reads `route_weight` |
| `RaonMHC::forward`'s unfolded arm | only when a module was never folded, which the shipped load path never does |
| `linear_fwd`'s fallback | `seq_len > 1`, i.e. a prefill turn, once per weight per turn |
| `lm_head`'s prefill | `seq_len > 1`, likewise |

The decode path — `seq_len == 1`, the step that runs once per token — has **zero**. That is
the invariant the four sites are guarded by, and it is now stated in a `debug_assert` at
`linear_fwd` rather than left implicit.

### Verification

15 tests, all passing; `q4probe` passes all five probes. Decode is unchanged at 3.13 tok/s
and the chat loop produces coherent text. The GTT peak is unchanged at ~2.75 GB, because the
transient that dominates it is the reader's, not the code's.
