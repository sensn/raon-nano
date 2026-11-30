# Raon-1-nano in llama.cpp: what the fork does that we don't

Source: `llama.cpp/` (Krafton fork of 0.7.0-dev, commit `b66263588`), primarily
`src/models/raon1nano.cpp`, `src/models/raon1.cpp`, `ggml/src/ggml.c`, `src/llama-quant.cpp`,
`src/llama-context.cpp`, and the per-backend fused kernels in `ggml/src/ggml-{cuda,opencl,vulkan}/`.

Scope: this is a **structural comparison** of the two implementations, aimed at what limits
`raon-nano`'s throughput today. It is not a line-by-line audit, and where I could not verify
something from the source I say so rather than guessing.

---

## 1. Executive summary

| | our `raon-nano` (burn/CubeCL) | llama.cpp fork (ggml) |
|---|---|---|
| weights in memory | `Q4F` / `Q8F`, one 4- or 8-bit code per value, one F32 scale per 64-wide block | a **mixture** of `Q4_K`, `Q6_K`, `Q8_0`, plus per-tensor floors |
| PLE table | Q4F through `q4_ple_lookup` | **`Q4_K`**, read with `ggml_get_rows` |
| mHC selector | burn matmul on a widened `[17, 6144]` weight, plus my `mhc_route_kernel` | 6 **fused ops**: `DSV4_HC_PRE/POST/COMB` × 4 backends |
| RDA recurrence | `burn_recurrent_rda` / `burn_chunkwise_rda` in burn ops | **`GGML_OP_GATED_DELTA_NET`**, one op, 4 backends, MMA-tiled on CUDA |
| MLA prefill | absorbed form + plain matmul | **`GGML_OP_MLA_EXPAND_KV`** — expands the latent cache per head, grouped by `g` |
| decode GEMV | 4 custom kernels | `ggml_mul_mat` over a quantized weight (the framework's own) |
| measured throughput | **2.5 tok/s** | **not measured** — no GGUF on this machine; see §7 |

The single most important difference is not any one kernel. It is that llama.cpp treats
**five whole subgraphs as first-class graph ops** with hand-written kernels per backend, while we
recompute the same subgraphs out of elementwise and matmul primitives. Four of those five
(`DSV4_HC_*`, `MLA_EXPAND_KV`) are cheap subgraphs whose entire cost is launch overhead — which is
exactly the bottleneck my profiling found (the mHC selector was ~2/3 of the forward pass).

---

## 2. The Raon-1 nano architecture as llama.cpp sees it

`load_arch_hparams` ([raon1nano.cpp:8-64](../llama.cpp/src/models/raon1nano.cpp#L8)) maps the model
onto ggml's hybrid machinery rather than inventing new state:

- `hparams.is_recr_impl[i] = n_head_kv(i) == 0` — an **RDA layer is identified by having no KV
  heads**. That single test is what routes a layer to the recurrent-memory path.
- RDA recurrent state size comes from `n_embd_s()`, i.e. `n_head()` of layer 0 — so every RDA layer
  shares one state shape.
- MLA value length must equal `kv_lora_rank` (`n_embd_head_v_full == n_lora_kv`) — "the absorbed MLA
  attends over the latent: V is the kv_lora_rank-wide latent". Our `model.rs` does the same thing,
  but as an accident of `kv_b`'s shape rather than as an asserted rule.
- `n_embd_layer_inp_impl = dsv4_hc_mult * n_embd` — the per-layer input is explicitly the **full
  mHC residual**, 4 streams of 1536.

`load_arch_tensors` ([raon1nano.cpp:66-164](../llama.cpp/src/models/raon1nano.cpp#L66)) shows three
layout decisions worth copying:

1. **`wqkv` is one fused `[n_embd, 4*d_inner]` weight.** q, k, v **and the output gate** live in one
   projection. Our model has four separate `Linear`s, so we launch four GEMVs and allocate four
   outputs where one would do. The comment at `raon1nano.cpp:114` says why: "q | k | v | g in one
   projection".
2. **`ssm_f_a` packs three roles into its rows**: `[f_a | b | b + rda]`, i.e. decay rank, beta,
   beta+delta. And `exp(A_log)` is **folded into `ssm_f_b` and the bias**, so the decay gate becomes
   `lower_bound * sigmoid(f_b(f_a(x)) + dt_bias)` — `A_log` and its `exp` vanish from the graph
   entirely. We compute `a_log.exp() * (decay + dt_bias)` every token.
3. **One depthwise conv for q,k,v** (`ssm_conv1d` is `[d_conv, 3*d_inner]`), not three.

The **mHC selector is rewritten into a closed form**. `conversion/raon1_nano.py` already folds it,
so the graph never computes the reference's `E = H t_z H^T`, `rho = max(0, max(-E/B))`,
`phi = B + E/(1+rho)` chain. Instead the chart holds `K = gamma * (H(x)H)` acting on the whole mix
vector, `r = -1/(gamma*anchor)` and `c0 = (1-gamma)I + gamma*anchor`, and the runtime computes only:

```c
ggml_tensor * e   = ggml_mul_mat(ctx0, K, mixes);     // [hc*hc, nt]  = gamma * e
ggml_tensor * rho = ggml_pool_1d(ctx0, ggml_mul(ctx0, e, r), GGML_OP_POOL_MAX, hc2, hcs2, 0);
rho = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, rho, 1.0f, 1.0f), 1, 1, nt);   // rho = 1 + max(-e/anchor)
*comb = ggml_add(ctx0, ggml_div(ctx0, reshape_3d(e, hc, hc, nt), rho), c0);       // comb = c0 + e'/rho
```

The comment at `raon1nano.cpp:173-177` records the algebraic identity and, importantly, the
**elimination**: "max(-e / anchor) >= 0 holds without a clamp: every row of e = H z H^T sums to
zero." Our `RaonMHC::forward` keeps `clamp_min(0.0)`.

So the chart is **one GEMM plus a pool**, against our version's matmul, matmul, div, neg, max,
clamp, div, add. That is ~8 ops down to 2 before any fusion.

---

## 3. The five fused ops, and what each replaces

These are the heart of the fork. Every one is implemented for **CUDA, CPU, Vulkan** and — except
`DSV4_HC_COMB` — **OpenCL**:

| op | replaces | backends |
|---|---|---|
| `GGML_OP_DSV4_HC_PRE` | 4× (view+mul+add) → norm; ~12 launches | cuda, opencl, vulkan, cpu |
| `GGML_OP_DSV4_HC_POST` | 16× view/mul/add + concat; ~36 launches | cuda, opencl, vulkan, cpu |
| `GGML_OP_DSV4_HC_COMB` | the chart chain, ~8 launches | cuda, opencl, vulkan, cpu |
| `GGML_OP_MLA_EXPAND_KV` | per-head expansion of the latent cache | cuda, vulkan, cpu |
| `GGML_OP_GATED_DELTA_NET` | the whole RDA recurrence | cuda, opencl, vulkan, cpu |

`raon1nano.cpp` has unfused fallbacks for `hc_pre`/`hc_post` behind `cparams.fused_dsv4_hc_pre`
([lines 214-253](../llama.cpp/src/models/raon1nano.cpp#L214)) — the shape of the fallback is exactly
what our implementation does, and confirms the op count estimate above (the `hc_post` fallback is a
`dst × src` double loop of `view`/`mul`/`add` plus a `concat`, 16 inner iterations).

### 3.1 The explicit throughput win in `hc_post`

Look at the Vulkan shader's `WRITE_SUM` variant, `dsv4_hc_post_sum_f32`
([dsv4_hc_post.comp:11-12](../llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/dsv4_hc_post.comp#L11)):

> `WRITE_SUM (dsv4_hc_post_sum_f32): also writes the sum of the hc streams to its own tensor
> (binding 5), the stream sum the graph builds after the hc_post (VIEW x4, ADD x3, in stream order)`

Our `PerLayerInputGate::forward` calls `stream.clone().mean_dim(2)`, and
`RaonMHC::mix`/`aggregate` each re-walk the 4 streams. Every one of those is its own burn op. The
fused shader writes the sum **as a by-product of the mixing it already does**.

The CUDA `hc-fusion.cu` goes further, at
[ggml/src/ggml-cuda/hc-fusion.cu:13-21](../llama.cpp/ggml/src/ggml-cuda/hc-fusion.cu#L13):

> `RMS_NORM -> MUL_MAT (few rows) -> ADD [-> SIGMOID]: rms_norm(x) w = (x w) / rms(x), so the
> partial dot products and the partial sums of squares of each input chunk are computed in one pass,
> then reduced per token.`

That is the *identical* algebra I used to build `mhc_route_kernel` — `fg x` and `fg ffg x` sharing
one pass over `x`. It confirms the pattern is right; llama.cpp additionally fuses it with the RMS
norm and the sigmoid, and dispatches it on the number of rows and the number of tokens.

---

## 4. Weight quantization: a mixture, not a format

This is where I expected to find the biggest speed lever, and it is not what I assumed.

`llama-quant.cpp` for `LLM_ARCH_RAON1_NANO`
([lines 366-370](../llama.cpp/src/llama-quant.cpp#L366)) **excludes** three groups from
quantization entirely:

```c
if (arch == LLM_ARCH_RAON1_NANO) {
    quantize &= name.find("hc_")            == std::string::npos;   // mHC selectors
    quantize &= name.find("ssm_f_a.weight") == std::string::npos;   // folded [f_a | b | b+rda]
    quantize &= name.find("ssm_f_b.weight") == std::string::npos;   // decay projection
}
```

So the mHC selector weights stay **at source precision (Q8_0/F16)** and are never quantized — not
"quantized to a higher precision". Our offline step quantizes `phi_pre`/`phi_post`/`phi_z` to
`per_block([64])` Q4F, and we then pay a dequantize per call to read them. The fork's answer to the
same problem is: don't quantize the thing whose read is bandwidth-trivial anyway.

Then a **floor** is applied so certain tensors never drop below a quality threshold
([lines 766-795](../llama.cpp/src/llama-quant.cpp#L766)):

| tensor group | floor in Q4_K-era (`k_4_5`) or low-bit | floor otherwise |
|---|---|---|
| `ATTENTION_OUTPUT`, `ATTENTION_GATE` | `Q8_0` | `Q6_K` |
| `attn_q_a/q_b`, `attn_k_b`, `attn_kv_a_mqa`, `attn_v_b`, `_shexp` | `Q6_K` | — |
| `ATTENTION_Q/K/V`, `ssm_g`, RDA's fused `attn_qkv` | `Q6_K` | — |

with the comment "the dense attention projections and the shared expert carry most of the low-bit
loss, `attn_output` and `attn_gate` most of all". For the released model the RDA q/k/v/g are fused
into `attn_qkv`, so `category == ATTENTION_QKV` gets the `Q6_K` floor.

And the PLE table is special-cased
([lines 796-800](../llama.cpp/src/llama-quant.cpp#L796)):

> `raon1nano: the per-layer embedding table (1.6B parameters, one row read per token) is Q4_K in
> Q4_K_M, not the Q6_K the tied head gives token embeddings`

**One row per token.** The table is huge but touched 20 rows of it at prefill and 1 row per decode
step. So it gets the *cheapest* quantization in the model — the inverse of what we do: we host-pack
it into Q4F on the CPU because an F32 copy will not fit.

### What this implies for us

Our model is **one Q4F scheme for everything except 12 parameters**, with a `per_tensor` fallback.
The fork's per-tensor-group choice implies:

| our parameter | llama.cpp's choice | what we do |
|---|---|---|
| `phi_pre/post`, `phi_z` (mHC selector) | not quantized (source precision) | `per_block([64])` Q4F + dequantize per call |
| `b_proj`, `rda_w_proj` | not quantized (`ssm_f_a`-adjacent) | `per_tensor` Q4F + kernel (improved) |
| RDA q/k/v/g | `Q6_K` or `Q8_0` floor | Q4F through `q4_gemv_partial_sum` |
| PLE table | `Q4_K` (cheapest available) | Q4F |

Concretely, and this is the most actionable finding: **keeping the mHC selector weights unquantized
would eliminate the cat + dequantize that started this whole investigation**, because there would be
no QFloat dtype to widen. The cost is 6 MiB per site × 48 sites = 295 MiB of F32 into VRAM — this
device has 256 MiB dedicated plus 24 GiB shared GTT, so it fits, but it is not free. The cheaper
version of the same idea is to cache the widened weight, which I tried and found made things slower
(see `Q4_TR.md` §6 — the `.clone()` per call and the broken fusion chain). A genuinely free version
would be to fold `alpha`/`bias` into the selector rows at conversion time, the way `ssm_f_a` folds
`exp(A_log)`.

---

## 5. MLA prefill: expand the cache, don't absorb twice

`build_mla_layer` ([raon1nano.cpp:321-409](../llama.cpp/src/models/raon1nano.cpp#L321)) has two
paths, chosen by `n_tokens > cparams.mla_expand_min_tokens && ubatch.n_seqs == 1 &&
cparams.flash_attn && cparams.mla_expand`.

**Short path (decode, and short prefill):** absorbed MLA — `q_nope = q @ wk_b`, then `build_attn`
against the `[rank + nr]` latent cache. No expansion.

**Long prefill path:** a single fused `ggml_mla_expand_kv` turns the `[rank + nr, n_kv]` latent
cache into per-head `[nk, g, n_kv]` and `[nv, g, n_kv]` K/V, then `build_attn_mha` runs ordinary
multi-head attention **in groups of `g` heads**. `g` is derived as "the most heads, a power of two,
whose F16 K/V of a full cache stay within 96 MiB" — a memory-budget-derived tile, fixed per context
so the graph is reused.

Two details worth stealing:

1. `ggml_build_forward_expand(gf, q)` and `...cpy_k(...)` — the **current** q and the current chunk's
   k are computed *first*, outside the loop, so they are not recomputed per group.
2. The tail-merge of per-group outputs avoids recopying the whole prefix per group — a pairwise
   concat tree (`while (outputs.size() > 1)`), which commit `f558a5b75` added specifically.

And `mla_expand_min_tokens` is **per-device** ([llama-context.cpp:177-190](../llama.cpp/src/llama-context.cpp#L177)):
`128` on Metal, `LLAMA_MLA_EXPAND_MIN_TOKENS` otherwise. The threshold is tuned to the backend,
not hardcoded once.

Our `model.rs` MLA path does the absorbed form in all cases. For a 20-token prefill that is
probably fine — but at 512+ tokens the absorbed form re-does `q @ wk_b` work the expanded cache
would amortise.

---

## 6. Graph-level tricks we don't do

Three smaller things from `raon1nano.cpp` and the git log:

1. **`cache_only` prefill skip** ([lines 465-496](../llama.cpp/src/models/raon1nano.cpp#L465)). When
   the last layer is MLA, the caller wants no logits, there is one sequence, and several other
   conditions hold, the graph **returns after writing the K cache** — computing only `wkv_a_mqa`,
   the latent norm, the concat and the cache copy. The whole attention block and everything after
   it is skipped. Our `_chat_q4` prefill always computes logits for the whole turn, then discards
   all but the last row.

2. **The PLE lookup is hoisted to the graph's front** (line 432, `ggml_build_forward_order(gf, rows)`
   — "keep the table lookup at the start of the graph, like the token embeddings"), so the 6 GiB
   table read is issued before the layer graph and can overlap. Our `PerLayerInputs::forward` runs
   it in the middle of the model, after all the layer-independent work has been enqueued.

3. **`A_log` is folded away at conversion time** (§2, point 2). We compute `a_log.exp()` per token
   across 18 RDA layers × 1536 elements.

The git log shows an active OpenCL backend effort that maps directly onto what we'd need on an
iGPU: `opencl: reduce q6_K accumulator tiles for wide projections`, `opencl: coalesce xmem output
stores`, `opencl: reuse prefill softmax intermediates`, `opencl: vectorize hyperconnection post
rows`, `opencl: fuse prefill convolution and activation`, `opencl: fuse RMS normalization with small
projections`. Those are all launch-count and coalescing fixes for exactly the class of device we are
running on.

---

## 7. Plan for `raon-nano`

Ordered by (expected speedup ÷ effort). Everything here is measured against the profile in
`Q4_TR.md` §6, where the forward pass is ~420 ms and the mHC selector is ~2/3 of it.

### Phase 1 — kill the remaining fusion gaps (highest value, low risk)

These follow directly from the profiling, not from llama.cpp: our own profile says the selector and
the chart are the cost, and llama.cpp independently arrived at the same conclusion by fusing both.

1. **Fuse `RaonMHC::aggregate` + `input_layernorm` into `mhc_route_kernel`.**
   `aggregate` is `(h_pre ⟂ * stream).sum_dim(1)` — 4 muls + 3 adds + views — and the layer norm is
   ~5 more ops, × 24 layers. The kernel already has `h_pre` in registers; writing the weighted sum
   and its RMS in the same pass is the same algebra as the CUDA `rms_norm_mat_vec_part_f32` above.
   Expected: removes ~8 launches × 24 = 192 per token.

2. **Fold `alpha_pre` / `b_pre` / `alpha_post` / `b_post` into the routing weight.**
   `sigmoid(z * alpha + b)` becomes `sigmoid(z * alpha_w + b_w)` once `alpha_pre`/`alpha_post`
   are folded into the weight rows and `b_pre`/`b_post` into a column of ones appended by the
   offline step. The gate is then a plain sigmoid of the dot product and the `mul`/`add` before it
   vanish. Removes 4 ops × 48 sites.
   Expected: ~192 fewer launches per token.

3. **Write the stream sum inside the mHC mix.** Same trick as the shader's `WRITE_SUM`: our
   `PerLayerInputGate::forward` calls `.mean_dim(2)`, `RaonMHC::mix` re-walks 4 streams, and the
   final `stream_sum` re-walks them again. One write inside the mix covers all three.

### Phase 2 — subgraph ops that llama.cpp also treats as ops

4. **Port the Helmert chart to a kernel**, exactly as `DSV4_HC_COMB` does: one GEMM against a folded
   `K`, a max-pool, a div, an add. This is the algebra in §2 — first verify it against our existing
   `RaonMHC::forward` on random inputs (the existing `mhc_route_shapes` test is the harness), then
   convert `raon1.cpp`'s `build_hc_pre` chart tensors at load time. **Only after Phase 1**, since
   the algebra change is the risky part and Phase 1 is not.

5. **One GEMV for the RDA projections.** Four `Linear`s (`q/k/v/g`, `[1536, 2048]` each) → one
   `[1536, 8192]` weight, one `q4_gemv_partial_sum` launch, then slice. This is llama.cpp's
   `wqkv` fusion. Removes 3 launches × 18 layers per token, and lets the kernel read one contiguous
   weight block instead of four.

6. **The RDA recurrences as one fused op.** `burn_recurrent_rda` and `burn_chunkwise_rda` are
   composed from burn ops, which is why prefill's recurrence measured 300 ms on the first layer
   (see `Q4_TR.md` §6). A `GATED_DELTA_NET`-shaped kernel is a real project, not a port — but it is
   the single largest remaining item, and it is where the fork spends 860 lines of CUDA.

### Phase 3 — prefill-only wins

7. **Skip the prefill logits** the way `cache_only` does. At prefill we need exactly one logits row;
   computing all 20 and slicing is the same category of waste. In our structure this means
   slicing the stream *before* the head, not after.

8. **Hoist the PLE lookup** to the start of `TextModel::forward`, as line 432 does, so the table
   read overlaps the embedding work.

9. **Merge the MLA prefill heads in a tree**, and consider whether `n_tokens`-adaptive expansion is
   worth it. Lower priority than 7-8 — our prefill is 20 tokens, and the expanded form's benefit
   shows at hundreds.

### Phase 4 — quantization choices

10. **Re-consider `phi_pre`/`phi_post`/`phi_z`.** Per §4, the fork leaves them at source precision.
    The middle path is to fold the gates into the rows (Phase 1 item 2) and *then* quantize, so the
    selector becomes a plain GEMM with no separate sigmoid stage.

11. **Re-consider `f_b_proj`.** The fork folds `exp(A_log)` into `ssm_f_b` and never reads `A_log` at
    runtime. Our `RaonRDA` keeps `a_log` as a live `[heads, 1]` parameter and exponentiates it per
    token. Folding it at load time is a one-time `Param` mutation and removes 18 exp calls per token.

---

## 8. What I deliberately did not plan

- **`Q4_K` weights.** llama.cpp uses ggml's k-quant formats; we use burn's `Q4F`/`Q8F` with block
  scales. Cross-format weights would mean writing a Q4_K dequant in CubeCL *and* a Q4_K quantizer
  on the host — a large project whose only apparent upside is that ggml's `Q4_K` packs 4-bit codes
  in a slightly different sub-block layout. No clear speed advantage for our kernel shapes.
- **The MTP block.** `graph_mtp` is a full extra graph for a speculative-decoding draft model. We
  have no MTP weights loaded. It is a feature, not a speed fix.
- **Porting the CUDA MMA kernels.** `fattn-mma-f16.cuh` (2298 lines) and `gated-delta-net-mma.cu`
  (860 lines) target tensor cores and shared-memory MMA tiles. Our Vega iGPU has no tensor-core
  path that a CubeCL kernel exposes the same way, and the whole reason we are launch-bound is that
  the device is small. I would rather spend the effort on launch count (Phases 1-3) than imitate an
  MMA design that does not fit the hardware.
- **`mla_expand` for our context lengths.** Our prefill is the user's turn — single digit to maybe
  a few dozen tokens. The expand path's 96 MiB cache budget and its device-tuned threshold are tuned
  for 512+ token prompts.

---

## 9. Caveats

- **No throughput number for the llama.cpp side.** There is no Raon GGUF on this machine
  (`models/` holds only the test vocabs), so I could not run `llama-bench` or compare tok/s. The
  "not measured" in §1 is literal. Any claim in this document is a claim about **kernel launches
  and graph ops**, which is what the source shows; converting that into tok/s would be a guess.
- **The launch counts in §3 are derived from the unfused fallback loops** in
  `raon1nano.cpp:214-253`, which are the same shape as our code. They are estimates, not trace
  measurements.
- **§2's folded-chart algebra I have verified by reading, not by computing.** Before Phase 2 item 4
  it must be checked numerically against our `RaonMHC::forward` — the claim that `E`'s rows sum to
  zero (hence no clamp) is load-bearing and I have not tested it.
</content>
</invoke>