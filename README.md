# A Rust inference engine for Krafton/raon-nano with custom CubeCL kernels

Local inference for the **Krafton/raon-nano** text model, following the structure of the [inventwithdean/Qwen-3.5](https://github.com/inventwithdean/Qwen-3.5) example, in Rust on top of
[Burn](https://github.com) and [CubeCL](https://github.com),
running on the GPU through `wgpu`.

```bash
cargo run --release
```

Tested on **AMD Ryzen 5 2500U with Radeon Vega 8 RX Mobile GFX iGPU** (shared system RAM, wavefront 64) over `wgpu`.

![Raon-nano q8 writing a poem in the terminal.](images/image.png)

---

## 1. Layout the Working Directory

Quantization is a one-shot offline step. Download the tokenizer and model safetensors from [KRAFTON/Raon-1-nano on Hugging Face](https://huggingface.co) and place them next to `Cargo.toml`:

| File | Description |
| :--- | :--- |
| `model-00001-of-00002.safetensors` | 994 tensors: all 24 layers, `embed_tokens`, `norm`, `per_layer_inputs.embedding_projection` |
| `model-00002-of-00002.safetensors` | 1 tensor: `per_layer_inputs.table` `[259840, 6144]` BF16 |
| `model-tied-lm-head.safetensors` | Tied `lm_head.weight` — **not loaded**, `lm_head` shares `embed_tokens` |
| `tokenizer.json` | 259,200-entry vocabulary plus 640 special tokens |
| `tokenizer_config.json`, `chat_template.jinja` | Reference for ChatML markers used by `chat()` |

`config.json` is mirrored in Rust by `text_config::get_text_config()`, so no JSON config file is needed at runtime.

---

## 2. Step 1 — Quantize to Q8F and Write `model.bpk`

Set `_quantize_and_save()` as the active entry point in `src/main.rs`:

```rust
fn main() {
    _quantize_and_save();
    // chat();
}
```

Run:

```bash
cargo run --release
```

What happens during quantization:

1. `_load_shards` opens both safetensors shards with Burn's `SafetensorsStore`, remapping `self_attn.` on RDA layers to `linear_attn.` and `A_log` to `a_log`.
2. `HostCastAdapter` converts BF16 tensors to F32 on the host and quantizes the 6.2 GiB `per_layer_inputs.table` directly into `Q8F` (`per_block([64])`, ~0.8 GiB) in `_pack_q8f_table` so shared GPU memory is never exhausted.
3. `embed_tokens` and layer projections are quantized to `Q8F` `per_block([64])` (with 16-wide RDA projections `b_proj` and `rda_w_proj` kept on the `per_tensor` / matmul path).
4. Saves `./model.bpk` (**3.2 GiB**).

Expected output:

```text
Initializing raon-1-nano...
model-00001-of-00002.safetensors: 994 tensors applied, 1 expected in another shard
model-00002-of-00002.safetensors: 1 tensors applied, 994 expected in another shard
loaded in 40.6s
embedding quantized
layer 0/23 quantized ... layer 23/23 quantized
saved ./model.bpk in 45.7s total
```

This step is one-shot; skip it once `./model.bpk` exists.

---

## 3. Step 2 — Interactive Chat & Diagnostic Profiling

Restore `chat()` in `src/main.rs`:

```rust
fn main() {
    // _quantize_and_save();
    chat();
}
```

### Standard Run (Full Asynchronous GPU Throughput)

```bash
cargo run --release
```

### Diagnostic Profiling Run (`RAON_DIAG=1`)

Set `RAON_DIAG=1` to measure per-block GPU latency (`mhc`, `attn`, `mlp`, `ple_gate`) and kernel dispatch counters on decode token 2:

```bash
RAON_DIAG=1 cargo run --release
```

*(Note: `RAON_DIAG=1` inserts `device.sync()` barriers between sub-blocks on token 2; leave it unset for normal chat.)*

### Interactive Chat Commands

| Command | Effect |
| :--- | :--- |
| `/reset` | Reset KV/recurrent `Cache` and turn counter |
| `/exit`, `/quit`, `exit`, `quit` | Exit the CLI |
| `/params` | Display active sampler settings (`temp`, `top_k`, `top_p`, `presence_penalty`, `penalty_window`, `thinking`) |
| `/temp <f32>` | Set sampling temperature (`0.0` uses greedy `kernels::argmax`; default `0.1`) |
| `/pres <f32>` | Set additive `presence_penalty` (default `1.5`) |
| `/top_p <f32>` | Set nucleus `top_p` threshold (default `0.95`) |
| `/top_k <usize>` | Set `top_k` candidate count (`1..=64`; default `64`) |
| `/system` | Print the active system prompt |
| `/system <prompt>` | Update the system prompt and reset the conversation |
| `/system_inject <msg>` | Inject a mid-conversation `<|im_start|>system` turn without resetting history |
| `/think [on\|off]` | Toggle `<think>` reasoning mode |

---

## 4. Verification & Test Procedures

An integration test suite in `tests/kernel_parity.rs` verifies numerical equivalence across both decode and prefill paths without requiring the 3.2 GiB checkpoint on disk:

1. **`fused_decode_kernels_match_burn_reference`:** Compares `batch_size = 1, seq_len = 1` (executing every fused CubeCL decode kernel and Q8F lookup) against multi-token causal execution (pure Burn reference ops) across both RDA and MLA layers.
2. **`prefill_matches_sequential_decode`:** Verifies that multi-token prefill (`seq_len = 8`) matches step-by-step sequential token execution (`8 × seq_len = 1`) independently on RDA-only and MLA-only configurations.

Run the test suite:

```bash
cargo test --release --test kernel_parity -- --nocapture
```

Expected output:

```text
running 2 tests
max_diff between fused decode kernels and Burn reference = 0.000002
test fused_decode_kernels_match_burn_reference ... ok
RDA-only prefill vs sequential max_diff = 0.000003
MLA-only prefill vs sequential max_diff = 0.000002
test prefill_matches_sequential_decode ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

---

## Performance & Optimization Summary

Fusing single-token decode (`B = 1, T = 1`) operations into custom CubeCL kernels and moving Top-K / Top-P / presence-penalty sampling onto the GPU eliminates hundreds of intermediate `wgpu` dispatches, uncoalesced global memory reads, and per-token GPU-to-CPU logit readbacks—pushing single-stream decode from **~0.6–2.2 tok/s up to ~10.7–11.2 tok/s** on the AMD Radeon Vega 8 Mobile iGPU:

| Metric | Initial / Unfused | Mid (Fused Forward + CPU Sampling) | Current (Fused Forward + GPU Sampling) | Total Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Throughput** | `0.6–2.2 tok/s` | `6.0 tok/s` | **`10.7–11.2 tok/s`** | **~5×–18× faster** |
| **Max Output Context** | `1024 tokens` | `1024 tokens` | **`4096 tokens`** | **4× longer replies** |
| **Sampling Pipeline** | CPU 259k-vocab sort | CPU 259k-vocab sort | **Fused CubeCL Top-K + Top-P + GPU Scatter Penalty** | **Zero 259k-float readback** |
| **Numerical Parity** | — | — | **`max_diff = 0.000002` vs Burn ref** | **Verified by `kernel_parity`** |

### Key Architectural & Accuracy Improvements

- **Fused CubeCL Decode Kernels (`src/kernels.rs`):**
  - `q8_gemv_partial_sum`, `q8_gemv_4way` (fused Q/K/V/G), `q8_gemv_2way_swiglu` (fused gate+up+SiLU), and `q8_lm_head` (259,840-vocab tied output head).
  - `mhc_route_and_agg_f32` and `mhc_mix` for 4-stream manifold-constrained hyper-connections (`Raon_mHC`).
  - `rda_prep_step`, `rda_recurrent_step`, and `head_rmsnorm_gate` for the 18 Raon Delta Attention (`RDA`) linear layers.
  - `mla_dual_rmsnorm`, `mla_kv_append` (in-place pre-allocated KV cache), and `mla_decode_attn_gate` for the 6 Gated Multi-Head Latent Attention (`MLA`) layers.
  - `ple_gate_fused` and `q8_ple_lookup` for the 256-dim Per-Layer Embeddings (`PLE`).
- **Fused GPU Top-K / Nucleus Top-P / Multinomial Sampler (`src/kernels.rs`, `src/main.rs`):**
  - Two-stage CubeCL Top-K reduction (`topk_partial_kernel` with 4-register full 259,840-vocab coverage + `topk_topp_sample_kernel` using `u32` bitmasks) plus GPU `scatter` additive `presence_penalty` aligned with `llama.cpp` and KRAFTON's `generation_config.json`.
  - Reads back only **1 `i32` token ID** per decode step instead of transferring `1.04 MB` of F32 logits to the host.
- **Exact `llama.cpp` (`raon1nano.cpp`) Model Parity (`src/main.rs`, `src/text_modules.rs`):**
  - Fixed checkpoint key remapping `r"(\.)(A_log)$" -> "${1}a_log"` so all **995/995** safetensors parameters (including all 18 per-head `A_log` decay tensors) load into `model.bpk`.
  - Replaced chunkwise `exp(-g)` prefill scan in `RaonRDA::forward` with F32-overflow-free `burn_recurrent_rda`, eliminating `exp(320)` overflow on `gate_lower_bound = -5.0`.
  - Encoded special ChatML markers (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`) directly by token ID in `encode_chatml_turn`.

---

## Unused / Superseded & Conditional Kernels (`src/kernels.rs`)

The following functions remain in `src/kernels.rs` (and `src/text_modules.rs`) either as superseded building blocks or conditional fast-paths:

| Kernel / Function | Status & Reason |
| :--- | :--- |
| `mhc_route` (`mhc_prep_mix_kernel` without RMSNorm) | Superseded on decode by `mhc_route_and_agg_f32`, which fuses `RMSNorm` into the same dispatch. |
| `q8_gemv` (single-pass unsplit Q8F GEMV) | Superseded by `q8_gemv_partial_sum` (4-split workgroup reduction for higher occupancy on Vega 8). |
| `f32_gemv` (single-pass F32 GEMV) | Superseded by `f32_gemv_partial_sum` (4-split workgroup reduction). |
| `argmax` (`argmax_partial_kernel` + `argmax_final_kernel`) | **Active greedy fast-path** when `/temp 0.0` or `/top_k 1` is selected; bypassed under default stochastic sampling (`temp = 0.1`), which uses `sample_topk_topp` at the same ~11 tok/s speed. |
| `burn_chunkwise_rda` (`src/text_modules.rs`) | Unused on prefill; replaced by `burn_recurrent_rda` to avoid F32 `exp(-g)` overflow over 64-token chunks. |

---

## License

- **Inference engine code:** MIT License (following [inventwithdean/Qwen-3.5](https://github.com)).
- **Model weights (`KRAFTON/Raon-1-nano`):** Apache License 2.0.
