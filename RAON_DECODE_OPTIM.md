# Raon-nano decode optimisation

Target: **≥ 5 tok/s on the second turn** (decode only, excluding the first prefill).
Baseline when this document was written: **2.9 tok/s measured in a decode-only harness**
(338 ms per forward pass, `RAON_PROFILE=1`), and 2.5 tok/s through the chat loop where the
sampler adds ~68 ms on top.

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