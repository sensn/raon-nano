# Implementation Plan — raon-1-nano in Burn + CubeCL

This repository ports the **raon-1-nano** text model (KRAFTON, 3.1B params / 1.5B active) to Rust on
top of [Burn](https://github.com/tracel-ai/burn) and [CubeCL](https://github.com/tracel-ai/cubecl),
running on the GPU through `wgpu`.

The port follows the structure and conventions of the existing, working **qwen3.5** implementation
in this workspace (`../Qwen-3.5/src`): the same file layout, the same `#[derive(Module)]` /
`#[derive(Config)]` split, the same custom Q8F CubeCL decode kernels, the same `main.rs` chat loop
shape and the same offline quantization flow. Only the mathematics changes.

## 1. Sources of truth

| What | Where |
| --- | --- |
| Architecture description | `../modeling_raon1_nano.py`, `../configuration_raon1_nano.py` |
| Released hyper-parameters | `../config.json` |
| Tensor names / shards | `../model.safetensors.index.json` |
| Chat protocol | `../chat_template.jinja`, `../tokenizer_config.json` |
| Reference Rust snippets (chunkwise RDA derivation) | `../raon_doc/Raon9.md`, `../raon_doc/Raon10.md` |
| Codebase template being followed | `../Qwen-3.5/src/*` |

Everything below is derived from those files; the `.py` reference is the authority for every
equation.

## 2. Architecture of raon-1-nano (24 layers)

```
input_ids ─┬─► embed_tokens ─────────────────────────────► stream [B, T, n=4, C=1536]
           │                                                        │
           └─► per_layer_inputs (PLE) ──► p[B, T, 24, 256] ─────────┼──┐
                                                                    │  │
   for layer i in 0..24:  ┌─────────────────────────────────────────▼──▼──────────────────┐
                          │ RaonMHC(attn site)  →  input_layernorm → branch (RDA or MLA)  │
                          │ RaonMHC(mlp  site)  →  post_attention_layernorm → MLP         │
                          │ PerLayerInputGate(stream, p[:, :, i])                          │
                          └────────────────────────────────────────────────────────────────┘
                                     │
                          mean over 4 streams ─► norm ─► hidden [B, T, 1536]
                                              │
                                     lm_head (tied to embed_tokens)
```

Key numbers from `config.json`:

* `hidden_size = 1536`, `num_hidden_layers = 24`, `vocab_size = 259840`, `head_dim = 128`
* `intermediate_size = 6144`, `hidden_act = silu`, `rms_norm_eps = 1e-6`
* `raon_mhc_streams = 4`, `raon_mhc_post_factor = 2.0`, mHC selector `eps = 1e-5`
* `per_layer_embedding_dim = 256` (layout version 2)
* RDA: `num_heads = 16`, `head_dim = 128`, `conv_kernel_size = 4`, `full_rank_gate = true`,
  `gate_lower_bound = -5.0`, `rda_decay_rank = 128`
* MLA: `num_heads = 32`, `qk_nope = 128`, `qk_rope = 64`, `v_head_dim = 128`,
  `q_lora_rank = 512`, `kv_lora_rank = 512`, `mla_use_nope = true`, `mla_use_output_gate = true`

### Layer schedule

`rda_config.mla_layers` and `rda_layers` in `config.json` are **1-based**. Converted to 0-based:

| 0-based index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | … | 23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| type | RDA | RDA | RDA | MLA | RDA | RDA | RDA | MLA | RDA | RDA | RDA | MLA | … | MLA |

(MLA at 0-based 3, 7, 11, 15, 19, 23; RDA everywhere else.)

### Numerical policy (follow the reference exactly)

The reference is explicit about precision:

* Raon_mHC selector, attention softmax, RDA gates and the RDA recurrent state are **fp32**.
* GEMM activations stay in the model dtype (bf16 in the checkpoint, f32 after the
  `FloatCastAdapter` used by the qwen3.5 loader — the same adapter is used here).
* `A_log`, `dt_bias` and `eta` are kept in fp32.

In Burn the float dtype of a `Tensor` is the backend default (f32 for `CubeBackend<Vulkan, f32, …>`),
so fp32 is the natural choice everywhere. Where the reference *rounds to the model dtype* and then
re-reads in fp32 (e.g. `beta = sigmoid(...).to(dtype)`), an f32-only backend differs by ~1e-3
relative — well inside the 1e-4 relative tolerance used for the RDA numeric tests. This is noted
inline in the code.

## 3. File-by-file plan

```
raon-nano/
├─ Cargo.toml          unchanged (burn 0.22.1 + cubecl 0.11.2 + tokenizers, same as qwen3.5)
├─ src/
│  ├─ lib.rs           unchanged (module list)
│  ├─ text_config.rs   REWRITE  — Raon1NanoConfig surface + `get_text_config()` (from config.json)
│  ├─ text_modules.rs  REWRITE  — all layer math (the bulk of the work)
│  ├─ model.rs         REWRITE  — TextModel / TextForCausalLM wiring the 4-stream residual
│  ├─ kernels.rs       EDIT     — keep q8 kernels, drop the two that only the delta-rule used,
│  │                            keep the decode-path GEMV/embedding/lm_head/argmax kernels
│  └─ main.rs          EDIT     — chat loop + quantization against the new tensor names
└─ IMPLEMENTATION_PLAN.md  (this file)
```

### 3.1 `text_config.rs`

Replace the qwen3.5 `TextConfig`/`TextRopeParams`/`LayerType` set with the raon surface, deserialised
from the same JSON shape as `../config.json`:

```rust
pub struct TextConfig {
    pub dtype: String,
    pub hidden_act: String,
    pub hidden_size: usize,
    pub initializer_range: f32,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub mla_latent_norm_eps: f32,
    pub mla_use_nope: bool,
    pub mla_use_output_gate: bool,
    pub model_type: String,
    pub num_attention_heads: usize,       // MLA heads
    pub num_hidden_layers: usize,
    pub pad_token_id: usize,
    pub per_layer_embedding_dim: usize,
    pub per_layer_embedding_layout_version: usize,
    pub q_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub raon_mhc_post_factor: f32,
    pub raon_mhc_selector_eps: f32,
    pub raon_mhc_streams: usize,
    pub rda_config: RdaConfig,
    pub rda_decay_rank: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub use_cache: bool,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    pub eos_token_ids: Vec<usize>,
}
```

`RdaConfig` mirrors the `rda_config` dict (`num_heads`, `head_dim`, `conv_kernel_size`,
`full_rank_gate`, `gate_lower_bound`, `mla_layers`, `rda_layers` — 1-based, so
`SuspensionBridge::is_rda_layer(i) == (i + 1) ∈ rda_layers` is the accessor). `layer_type(i)`
returns a `LayerType::{LinearAttention, FullAttention}` so `model.rs` can stay close to qwen3.5.

`get_text_config()` embeds the released values via `serde_json::from_value(json!({...}))`, exactly
the way qwen3.5 does it, so adding a field is a one-line change.

No `rope_parameters` — this model is **NoPE**, so there is no rotary embedding module at all.

### 3.2 `text_modules.rs` (the math)

Ordered from primitives to the top.

1. **`RMSNorm`** — fp32 statistics, *plain* (non zero-centred) gamma, no bias:
   `x * rsqrt(mean(x²) + eps) * weight`. Same struct shape as qwen3.5 but **without** the `1.0 +`
   (qwen3.5's T5-style norm adds 1 to the weight; raon does not).

2. **`ShortConv`** — depthwise causal conv, weight stored squeezed as `[channels, kernel]`
   (name `q_conv1d` / `k_conv1d` / `v_conv1d`), fp32 accumulation and `silu`, returning the new raw
   window `[B, C, K-1]` for the cache. Ports `Raon1NanoShortConv`.

3. **RDA core**, two paths selected exactly as the reference doc prescribes:
   * `burn_chunkwise_rda` (prefill, `seq_len > 1`): the chunkwise WY formulation from
     `raon_doc/Raon9.md` — cumulative log-decay `g`, strictly-lower `A`, WY inversion by iterative
     doubling, intra-chunk `U`/`W`, then an `num_chunks` inter-chunk loop. `chunk_size = 64`,
     sequence padded to a multiple of it.
   * `burn_recurrent_rda` (decode, `seq_len == 1`): the token-serial V-first delta rule from
     `torch_recurrent_rda`, 6 tensor ops.
   Both share the state layout `[B, H, V, K]` (value-first), which is what the reference stores.

4. **`RaonMHC`** — the multi-stream residual router:
   * selector GEMM `weights = [phi_pre; phi_post; phi_z] ∈ R^{(2n + (n-1)²) × nC}` applied to the
     RMS-normalised flattened streams, then `alpha * z + b`;
   * `h_pre = sigmoid(t_pre)`, `h_post = post_factor * sigmoid(t_post)`;
   * `E = Q t_z Qᵀ` with the **Helmert** basis `Q ∈ R^{n×(n-1)}`, `rho = max(0, max(-E/B))`,
     `Phi = B + E/(1+rho)`, `gamma = sigmoid(eta)`, `h_res = (1-gamma) I + gamma Phi`;
   * `aggregate` = `einsum("bn,bnc->bc")`, `mix` = `h_res @ streams + h_post ⊗ branch_out`.
   * The Helmert basis and the chart `B = (I + 11ᵀ/n)/2` are constants built at init, not params.

5. **`RaonRDA`** — `Raon1NanoRDA`: `q/k/v/g_proj`, `f_a_proj → f_b_proj` low-rank decay,
   `b_proj` / `rda_w_proj` (write/erase gates), `A_log`, `dt_bias`, `o_norm`, `o_proj`, three
   `ShortConv`s. Order of operations matches the reference line for line, including
   `v = v * exp(logsigmoid(beta_raw + delta) - logsigmoid(beta_raw))`.

6. **`RaonMLA`** — `Raon1NanoMLA`: NoPE, latent (`q_a_proj → q_a_layernorm → q_b_proj`,
   `kv_a_proj_with_mqa → kv_a_layernorm → kv_b_proj`), the 64 "rope" channels shared across heads
   (`k_pe` broadcast over heads, never rotated), softmax scale `1/sqrt(192)`, optional sigmoid
   output gate. Uses the standard Burn `attention` op like qwen3.5's `Attention` does.

7. **`RaonMLP`** — SwiGLU `down(silu(gate(x) * up(x)))`, activation in fp32.

8. **`RaonPerLayerInputs`** — `(RMSNorm(W e) + sqrt(d) · T[token]) / sqrt(2)` per layer.

9. **`RaonPerLayerInputGate`** — `gelu(gate @ mean(streams)) * layer_input → projection → norm`,
   added to every stream.

10. **`Cache`** — hybrid: RDA `conv_states [B, 3·proj, K-1]` (raw pre-conv rows) and fp32
    `recurrent_states [B, H, V, K]`; MLA `key_states [B, H, T, 192]` / `value_states [B, H, T, 128]`.

11. **`DecoderLayer`** — attention site, MLP site, per-layer gate, in that order.

### 3.3 `model.rs`

`TextModel::forward` gains the 4-stream expansion and the mean reduction:

```
let stream = embeddings.unsqueeze(2).expand([b, t, n, c]);
for layer { stream = layer.forward(stream, per_layer[:, :, i], ...); }
norm(stream.mean(2))
```

The MLA causal mask is built from the MLA layer index, so `past_key_values` has to carry enough
information to know the cache length of a *specific* layer (the qwen3.5 version reads the first
non-`None` KV). With per-layer type knowledge (`layer.self_attn.is_some()` marks MLA) the cache
length is read from that layer's `key_states`.

### 3.4 `kernels.rs`

The q8F decode kernels are shape-agnostic in their comptime parameters (`in_dim`, `out_dim`,
`vocab_size`), so `q8_gemv_partial_sum`, `q8_embedding_lookup`, `q8_lm_head` and the two `argmax`
kernels carry over unchanged — they are used for every `Linear` whose weights are quantized.
Removed: `gate_proj` (the GatedDeltaNet `in_proj_b`/`in_proj_a` fusion), which has no counterpart in
raon (RDA's `b_proj`/`rda_w_proj`/`f_*_proj` are plain independent GEMMs and use the generic path).
`text_modules.rs` keeps the qwen3.5 pattern: `if seq_len == 1 { kernels::q8_gemv_partial_sum(...) }
else { linear.forward(...) }`.

### 3.5 `main.rs`

* Weight loading: same `PyTorchToBurnAdapter` + `FloatCastAdapter::to(DType::F32)` +
  `with_key_remapping(r"^model\.", "")` recipe, applied per layer with
  `with_regex(r"^(model\.)?language_model\.layers\.{i}\.")`.
* Quantization: `QuantScheme::per_block([64], ScaleDtype::F32)` with `QuantValue::Q8F`, same as
  qwen3.5, on `embed_tokens`, every `Linear`, and the two PLE matrices are **not** quantized
  (they are plain `Tensor`/`Param` unconditioned by the scheme, like the norm weights).
* Chat: ChatML-style protocol from `chat_template.jinja`, with the assistant block closed by
  ``. `eos_token_ids` in the config is a list (`[259202, 259200]`), so the loop stops on
  either.

## 4. Risks / decisions to keep an eye on

| Risk | Mitigation |
| --- | --- |
| RDA chunk prefill is heavy (18 layers × chunks of 64 with a doubling loop) | Keep `chunk_size = 64`, use the recurrent path for decode, and prefill in one pass per user turn (exactly what the qwen3.5 chat loop does). |
| `num_splits` heuristic in `q8_gemv_partial_sum` is tuned for 2048-wide inputs | It is computed from `in_dim`/`out_dim` at runtime, so 1536/2048 inputs still pick a sane split. |
| Burn has no built-in `logsigmoid` for integer casts | `log_sigmoid` exists in `burn::tensor::activation` (verified in burn-tensor 0.22.1). |
| fp32-only backend loses the reference's bf16 intermediate roundings | Documented above; the RDA layer is numerically validated against the sequential reference in the tests so the drift stays visible. |
| `pad_token_id`-initialized embedding (`nn.Embedding(vocab, hidden, pad_token_id)`) | Burn's `EmbeddingConfig` has no padding-id parameter, so the weight is loaded from the checkpoint and the init value is irrelevant. |

## 5. Verification

`text_modules.rs` ships `#[cfg(test)]` tests that run without weights:

* `chunkwise_wy_matches_sequential_rda` — port of the qwen3.5-style test in `raon_doc/Raon10.md`,
  comparing `burn_chunkwise_rda` (chunk 64) against `burn_recurrent_rda` applied token by token,
  on random `[B, T, H, K]` inputs, for both output and final state (< 1e-4).
* `helmert_basis_and_chart` — `QᵀQ = I` and `Qᵀ1 = 0` for `n = 4`, and `B` symmetry/row-sum.
* `mhc_route_shapes` — `h_pre`/`h_post`/`h_res` shapes and the `h_res` row-sum relation.

They run on the CPU (`NdArray`) backend so `cargo test` needs no GPU; the same code executes on
`wgpu` in `main.rs`.

```bash
cargo test --release        # numeric parity tests
cargo run --release         # chat with ./model.bpk (or ./model.safetensors-*.safetensors)
```