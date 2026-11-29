# A Rust inference engine for Krafton/raon-nano with custom CubeCL kernels

Local inference for the **Krafton/raon-nano** text model, following the structure of the
`Qwen-3.5` example, in Rust on top of
[Burn](https://github.com/tracel-ai/burn) and [CubeCL](https://github.com/tracel-ai/cubecl),
running on the GPU through `wgpu`.

```bash
cargo run --release
```

Tested on AMD Ryzden 2500u Vega 8 rx mobils gfx (wavefront 64)

![Qwen3.5 2B writing a poem in the terminal. 19 tok at 2.9 tok/s](images/image.png)

# HOW-TO

raon-1-nano text generation in Rust on `burn` + `cubecl`, following the structure of the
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

Unpack the released checkpoint so these five files sit next to `Cargo.toml`:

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

## 3. Step 2 — chat

Restore `chat()` as the active call in `main()`:

```rust
fn main() {
    // _quantize_and_save();
    chat();
}
```

```bash
cargo run --release
```

```text
Initializing raon-1-nano Text Model (chat)
Loading tokenizer...
raon-1-nano chat - up to 1024 new tokens per reply.
Commands: /reset (new conversation), /exit (quit).

You > hello
raon: Hello! How can I help you today?
[8 tok, 0.6 tok/s, ctx ~27 tok]
```

In this mode the binary never opens a safetensors file:

```rust
let model = TextForCausalLMConfig::new().init(&config, &device);
let model = model.load_file("./model.bpk");
```

`load_file` restores the Q8F weights straight into their parameters, and the inference
kernels in `src/kernels.rs` read them without dequantizing to a device buffer.

### Commands inside the chat loop

| input | effect |
|---|---|
| `/reset` | fresh `Cache`, turn counter back to zero |
| `/exit`, `/quit`, `exit`, `quit` | end the program |
| anything else | a ChatML turn, generated up to 1024 tokens |

The prompt is built as the SFT protocol of `chat_template.jinja`:

```
system
{system}user
{text}assistant
```

The first turn also carries the system message, `You are a helpful assistant.`

A turn ends when the model emits `` (259202) or either `<|eos|>` id
(259202, 259200). The closing marker is fed back through the model after generation, so the
next user turn stays one continuous sequence.

### Observed speed

~0.6–0.7 tok/s single-stream on an integrated AMD Radeon Vega 8 sharing system RAM. The
first token of a turn costs a prefill over the whole prompt; after that each token is one
Q8 GEMV.

---

## 4. What runs on the Q8 path

`text_modules.rs::linear_fwd` picks per call:

- `seq_len == 1` **and** the weight is `per_block`-quantized → `kernels::q8_gemv_partial_sum`
- otherwise → a plain `matmul` against the quantized weight, which the backend dequantizes
  on the fly

`model.rs::TextForCausalLM::forward` does the same for the tied head:

- `seq_len == 1` → `kernels::q8_lm_head`
- otherwise → `matmul` against the transposed embedding

`TextModel::forward` runs the token embedding through
`kernels::q8_embedding_lookup`, and `PerLayerInputs::forward` gathers the per-layer input
table through `kernels::q8_ple_lookup`. Both read Q8F weights with one scale per 64-wide
block along the row, so the table's row width (`24 × 256 = 6144`) divides by 64 cleanly.

---

## 5. Tests

```bash
cargo test --release
```

```text
test text_modules::tests::helmert_basis_and_chart ... ok
test text_modules::tests::mhc_route_shapes ... ok
test text_modules::tests::chunkwise_wy_matches_sequential_rda ... ok
test text_modules::tests::chunkwise_wy_matches_sequential_rda_without_state ... ok
```

The two RDA tests check the chunked WY prefill against the sequential reference. They do not
touch the quantized paths — `cargo run` is what exercises those.

---

## 6. Rebuilding `model.bpk`

Delete `model.bpk` before re-running step 2. If a checkpoint's weights change, switch
`main()` back to `_quantize_and_save()` and run again; `chat()` needs no change.

---

## 7. Known limits

- `q8_embedding_lookup`, `q8_ple_lookup` and `q8_lm_head` assume **batch size 1**, as in the
  qwen3.5 example. The decode loop always runs batch 1.
- `PerLayerInputs` assumes `per_layer_embedding_dim = 256` and 24 layers, matching
  `config.json`. The adapter's `PLE_ROW_WIDTH` constant encodes this.
- The RDA short convolutions (`q/k/v_conv1d`) and the RDA head projections `f_b_proj`
  (`out_dim 2048`) are quantized `per_block`; `b_proj` / `rda_w_proj` are `per_tensor`
  because their output axis is the head count.
  
## License

The inference code is under MIT license and model weights are Apache 2.0 licensed.