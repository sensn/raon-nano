# A Rust inference engine for Krafton/raon-nano with custom CubeCL kernels

Local inference for the **Krafton/raon-nano** text model, following the structure of the [inventwithdean/Qwen-3.5](https://github.com/inventwithdean/Qwen-3.5) example, in Rust on top of
[Burn](https://github.com/tracel-ai/burn) and [CubeCL](https://github.com/tracel-ai/cubecl),
running on the GPU through `wgpu`.

```bash
cargo run --release
```

Tested on **AMD Ryzen 5 2500U with Radeon Vega 8 RX Mobile GFX iGPU** (shared system RAM, wavefront 64) over `wgpu`.

![Raon-nano q8 writing a poem in the terminal.](images/image.png)

---

# HOW-TO

`raon-1-nano` text generation in Rust on `burn` + `cubecl`, following the structure of the
`Qwen-3.5` example. The two entry points live in `src/main.rs`:

```rust
fn main() {
    // _quantize_and_save();
    chat();
}
```

Everything below assumes `cargo` and a `wgpu` backend. Commands are run from
`raon-nano/`.

---

## 1. Layout the working directory

Quantization is a one-shot offline step. Download the tokenizer and model safetensors from [Hugging Face](https://huggingface.co/KRAFTON/Raon-1-nano).

Unpack the released checkpoint so these files sit next to `Cargo.toml`:

| file | what it holds |
|---|---|
| `model-00001-of-00002.safetensors` | 994 tensors: all 24 layers, `embed_tokens`, `norm`, `per_layer_inputs.embedding_projection` |
| `model-00002-of-00002.safetensors` | 1 tensor: `per_layer_inputs.table` `[259840, 6144]` BF16 |
| `model-tied-lm-head.safetensors` | the tied `lm_head.weight` — **not loaded**, `lm_head` is the input embedding |
| `tokenizer.json` | 259200-entry vocab plus 640 added special tokens |
| `tokenizer_config.json`, `chat_template.jinja` | reference for the ChatML markers `chat()` uses |

`config.json` is mirrored in Rust by `text_config::get_text_config()`, so the binary takes no
config from disk.

---

## 2. Step 1 — quantize to Q8 and write `model.bpk`

Set `_quantize_and_save()` as the active call in `main()`:

```rust
fn main() {
    _quantize_and_save();
    // chat();
}
```

```bash
cargo run --release
```

What happens, in order:

1. `TextForCausalLMConfig::new().init(&config, &device)` allocates the module, empty.
2. `_load_shards` opens **both** shards with burn's `SafetensorsStore`. Each is applied on its
   own with `.allow_partial(true)`, so a tensor living in the other shard is simply expected
   and not an error. This is the only place raon-nano differs from qwen3.5, whose weights are
   one file.
3. While a shard is read, `HostCastAdapter` converts each BF16 tensor to F32 **on the host**,
   so the half-precision source never sits next to its full-precision copy on the GPU.
   The one tensor too big to widen — the PLE table, 6.2 GiB as F32 — is quantized to Q8F right
   there, in `_pack_q8f_table`, and only its ~0.8 GiB payload is uploaded.
4. The embedding and every layer projection are quantized to Q8F `per_block([64])`, except the
   RDA head projections `b_proj` / `rda_w_proj` whose output axis is 16, which take
   `per_tensor` and stay on the matmul path in `linear_fwd`.
5. `model.save_file("./model.bpk")`.

```text
Initializing raon-1-nano...
model-00001-of-00002.safetensors: 976 tensors applied, 19 expected in another shard
model-00002-of-00002.safetensors: 1 tensors applied, 994 expected in another shard
loaded in 71.7s
embedding quantized
layer 0/23 quantized ... layer 23/23 quantized
saved ./model.bpk in 80.2s total
```

`model.bpk` comes out at **3.2 GiB** — 3.13B unique parameters at one byte each plus their scales. The two loaded shards were 5.83 GiB of BF16 (the tied head is not loaded, and would have added nothing but a copy).

This step is one-shot. Skip it while `model.bpk` exists.

---

## 3. Step 2 — chat (normal & diagnostic modes)

Restore `chat()` as the active call in `main()`:

```rust
fn main() {
    // _quantize_and_save();
    chat();
}
```

### Standard run (recommended — full asynchronous GPU throughput)

```bash
cargo run --release
```

```text
Initializing raon-1-nano Text Model (chat)
Loading tokenizer...
raon-1-nano chat - up to 1024 new tokens per reply.
Commands: /reset (new conversation), /exit (quit)
Sampler:  /params, /temp <f32>, /pres <f32>, /top_p <f32>, /top_k <usize>
Thinking:  /think

You > write haiku
raon: We need haiku.


bright lights flicker
soft shadows drift
quiet dawn sighs
[16 tok, 6.0 tok/s, ctx ~80 tok]
```

### Diagnostic profiling run (`RAON_DIAG=1`)

Set `RAON_DIAG=1` to enable per-block GPU timing (`mhc`, `attn`, `mlp`, `ple_gate`) and kernel dispatch counters on decode token 2:

```bash
RAON_DIAG=1 cargo run --release
```
```text
You > write haiku
raon: We need haiku
[diag tok 2] 286.3 ms | q8_gemv=234 f32_gemv=36 matmul_fallback=0 rda_kernel=18
breakdown: mhc=87.7ms attn=97.4ms mlp=51.9ms ple_gate=21.1ms
.
Sunlit sky hums soft,
Neon lights whisper near,
Stars hold silent light.
[22 tok, 5.7 tok/s, ctx ~96 tok]
```
(Note: RAON_DIAG=1 inserts device.sync() barriers between sub-blocks on token 2 to measure exact per-stage latency; leave it unset for normal chat.)
In chat mode the binary never opens a safetensors file:
rust let model = TextForCausalLMConfig::new().init(&config, &device); let model = model.load_file("./model.bpk"); 
load_file restores the Q8F weights straight into their parameters, and the inference
kernels in src/kernels.rs read them without dequantizing to a device buffer.

Commands inside the chat loop


input	effect
/reset	fresh Cache, turn counter back to zero
/exit, /quit, exit, quit	end the program
/params	display active sampler parameters (temp, pres, top_p, top_k)
/temp <f32>, /pres <f32>, /top_p <f32>, /top_k <usize>	update sampling settings on the fly
/think	toggle thinking mode
anything else	a ChatML turn, generated up to 1024 tokens

The prompt is built as the SFT protocol of chat_template.jinja:
system
{system}user
{text}assistant
The first turn also carries the system message, You are a helpful assistant.
A turn ends when the model emits <|im_end|> (259202) or either <|eos|> id
(259202, 259200). The closing marker is fed back through the model after generation, so the
next user turn stays one continuous sequence.

Observed speed

~5.5–6.0 tok/s single-stream decode on an integrated AMD Ryzen 5 2500U Radeon Vega 8 RX Mobile GFX sharing system RAM (up from ~0.6–0.7 tok/s initial / ~2.2 tok/s before custom decode kernel fusion). The first token of a turn runs a multi-token prefill over the prompt; subsequent tokens run on the fused seq_len == 1 CubeCL decode path.

4. What runs on the Q8 & Fused Paths

text_modules.rs::linear_fwd picks per call:
• seq_len == 1 and the weight is per_block-quantized → kernels::q8_gemv_partial_sum (or q8_gemv_4way / q8_gemv_2way_swiglu at fused sites)
• seq_len == 1 and the weight is unquantized F32 (in_dim >= 256) → kernels::f32_gemv_partial_sum
• otherwise → a plain matmul against the weight, which the backend dequantizes on the fly
model.rs::TextForCausalLM::forward does the same for the tied head:
• seq_len == 1 → kernels::q8_lm_head
• otherwise → matmul against the transposed embedding
TextModel::forward runs the token embedding through
kernels::q8_embedding_lookup, and PerLayerInputs::forward gathers the per-layer input
table through kernels::q8_ple_lookup. Both read Q8F weights with one scale per 64-wide
block along the row, so the table's row width (24 × 256 = 6144) divides by 64 cleanly.



## Performance & Optimization Summary

Fusing single-token decode (`B = 1, T = 1`) paths into custom CubeCL kernels eliminates hundreds of intermediate `wgpu` dispatches, uncoalesced memory reads, and KV-cache reallocation copies per token—pushing single-stream decode from **~0.6–2.2 tok/s up to 6.0 tok/s** on the AMD Radeon Vega 8 Mobile iGPU:

| Metric | Before (Unfused / Initial) | After (Fused CubeCL) | Improvement |
| :--- | :---: | :---: | :---: |
| **Decode Throughput** | `~2.2 tok/s` (`0.6–0.7 tok/s` initial) | **`6.0 tok/s`** | **2.7x faster** |
| **`[diag tok 2]` Step Time** | `1092.7 ms` | **`286.3 ms`** | **3.8x faster** |
| **First-Turn `attn` (`[diag tok 2]`)** | `478.1 ms` | **`96.3 ms`** | **5.0x faster** |
| **Steady-State `attn` (24 layers)** | `132.9 ms` | **`96.3–97.4 ms`** | **-36 ms/tok** |
| **`mhc` Routing & Mixing (48 sites)** | `~385.0 ms` | **`87.7 ms`** | **4.4x faster** |
| **`mlp` SwiGLU (24 layers)** | `~110.0 ms` | **`51.9 ms`** | **2.1x faster** |
| **`ple_gate` (24 layers)** | `~85.0 ms` | **`21.1 ms`** | **4.0x faster** |

---

## Code Structure

```text
raon-nano/
├── Cargo.toml
├── model.bpk               # Offline-quantized Q8F checkpoint (~3.2 GiB)
└── src/
    ├── main.rs             # CLI chat loop, sampler, _quantize_and_save(), and RAON_DIAG=1 profiler
    ├── model.rs            # TextForCausalLM & TextModel forward passes, tied Q8 LM head
    ├── text_config.rs      # Hardcoded Raon-1-nano architecture config (24 layers, 4-stream mHC, PLE)
    ├── text_modules.rs     # DecoderLayer, RaonMHC, RaonRDA, RaonMLA, RaonMLP, PerLayerInputGate, Cache
    └── kernels.rs          # Custom CubeCL kernels & Burn Fusion backend extension trait
```

---

## Custom CubeCL Kernels (`src/kernels.rs`)

All custom kernels are registered through `#[backend_extension(Cube, Fusion)] pub trait CustomKernels` and dispatched automatically on single-token decode (`seq_len == 1`), falling back to standard Burn ops for multi-token prefill:

### 1. Quantized Q8F & F32 GEMV / Embedding Kernels
* **`q8_gemv_partial_sum` / `q8_gemv_sum_reduction_kernel`**: Split-K Q8F (`per_block([64])`) matrix-vector multiplication for single-token projections.
* **`q8_gemv_4way_partial_sum_kernel`**: Packs the four `RaonRDA` Q8F input projections (`q_proj`, `k_proj`, `v_proj`, `g_proj`) into a single GEMV pass sharing `hidden_states` in L1 cache.
* **`q8_gemv_2way_partial_sum_kernel` + `q8_swiglu_reduction_kernel`**: Fuses `RaonMLP` `gate_proj`, `up_proj`, and `silu(gate) * up` reduction into one pass.
* **`f32_gemv_partial_sum` / `f32_gemv_t_partial_sum`**: Split-K F32 GEMVs for small per-tensor / unquantized projections (`b_proj`, `rda_w_proj`, `f_a_proj`).
* **`q8_embedding_lookup` / `q8_ple_lookup` / `q8_lm_head`**: Direct Q8F table lookups and tied vocabulary projection without full-buffer dequantization.

### 2. Manifold-Constrained Hyper-Connections (`RaonMHC`)
* **`mhc_dots_kernel` + `mhc_route_agg_norm_kernel`**: Parallelizes the 17 selector dot products (`phi_pre`, `phi_post`, `phi_z`) across 17 workgroups, then computes the Helmert-basis chart projection (`h_res`), stream aggregation (`h_pre @ stream`), and layer `RMSNorm` in shared memory.
* **`mhc_mix_kernel`**: Fuses residual stream mixing (`h_res @ stream + h_post * branch_out`) across all 4 streams and `1536` channels in a single pass.

### 3. Raon Delta Attention (`RaonRDA` — 18 Linear Attention Layers)
* **`rda_prep_step_kernel`**: Runs one workgroup per attention head to fuse causal depthwise `ShortConv1d` + `SiLU`, in-place `conv_state` shift, per-head L2 normalization (`q`, `k`), decay (`log_alpha`), `beta`, and RDA value scaling (`v_ratio`).
* **`rda_recurrent_step_kernel`**: Fuses the delta-rule recurrent state decay, rank-1 error update, and query readout per head.
* **`head_rmsnorm_gate_kernel`**: Fuses per-head `o_norm` `RMSNorm` and `sigmoid(gate)` multiplication before `o_proj`.

### 4. Gated Multi-Head Latent Attention (`RaonMLA` — 6 Full Attention Layers)
* **`mla_dual_rmsnorm_kernel`**: Fuses `q_a_layernorm` and `kv_a_layernorm` into a single shared-memory pass.
* **`mla_kv_append_kernel`**: Builds `[k_nope | k_pe]` and appends the new K/V step directly to the KV cache without intermediate slices, expands, or `Tensor::cat` copies.
* **`mla_decode_attn_gate_kernel`**: Computes single-token online-softmax attention across cached keys/values and applies the optional `sigmoid` output gate per head.

### 5. Per-Layer Input Gating (`PerLayerInputGate`) & Sampling
* **`ple_gate_up_kernel`**: Parallelizes 4-stream mean pooling, `gate` projection, approximate `GELU`, and `layer_input` gating across `width` (`256`) workgroups.
* **`ple_gate_down_proj_kernel` + `ple_gate_norm_add_kernel`**: Runs memory-coalesced down-projection across `dim` (`1536`) workgroups, followed by `RMSNorm` and residual addition across all 4 streams.
* **`argmax_partial_kernel` + `argmax_final`**: Two-stage GPU argmax for greedy decoding (`temp == 0.0`).

---


5. Tests

bash cargo test --release 
text test text_modules::tests::helmert_basis_and_chart ... ok test text_modules::tests::mhc_route_shapes ... ok test text_modules::tests::chunkwise_wy_matches_sequential_rda ... ok test text_modules::tests::chunkwise_wy_matches_sequential_rda_without_state ... ok 
The two RDA tests check the chunked WY prefill against the sequential reference. They do not
touch the quantized paths — cargo run --release is what exercises those.

6. Rebuilding model.bpk

Delete model.bpk before re-running step 2. If a checkpoint's weights change, switch
main() back to _quantize_and_save() and run again; chat() needs no change.

7. Known limits

• q8_embedding_lookup, q8_ple_lookup, q8_lm_head, and the fused decode kernels assume batch size 1, as in the qwen3.5 example. The decode loop always runs batch 1.
• PerLayerInputs assumes per_layer_embedding_dim = 256 and 24 layers, matching
config.json. The adapter's PLE_ROW_WIDTH constant encodes this.
• The RDA short convolutions (q/k/v_conv1d) and the RDA head projections f_b_proj
(out_dim 2048) are quantized per_block; b_proj / rda_w_proj are per_tensor
because their output axis is the head count.

License

The inference code is under MIT license and model weights are Apache 2.0 licensed.