# Q4_PLAN.md

Goal: add a **Q4 quantisation** path to `raon-nano` alongside the existing Q8 one, following the
same two-step approach already used in this codebase:

1. `_quantize_q4_and_save()` — load the 3 safetensors shards, quantize to Q4, write
   `model.q4.bpk`
2. `_chat_q4()` — load `model.q4.bpk`, run Q4 inference

Nothing that exists today is renamed or removed. `chat()`, `_quantize_and_save()` and
`model.bpk` stay exactly as they are.

---

## 1. Findings from probing first

Everything below was verified by running code, not read off the crate.

### Q4F works on this GPU

`QuantScheme::default().per_block([64], ScaleDtype::F32).with_value(QuantValue::Q4F)`
quantizes, dequantizes and round-trips on the wgpu device:

```text
quantized dtype: QFloat(QuantScheme { value: Q4F, store: PackedU32(0), mode: Symmetric,
                                     block: Some(BlockScale { size: BlockSize([64]), dtype: F32 }) })
```

### It is packed `PackedU32` with **8 values per u32**, not 4

`QuantStore::PackedU32` plus `QuantValue::Q4F` (4 bits) gives `num_quants = 32 / 4 = 8`. The
format sign-extends each 4-bit field:

```rust
let raw = (packed >> (i * 4)) & 0xF;
let signed = ((raw << 4) as i8) >> 4;   // Q4 field, sign-extended into an i8
```

The Q8 kernels in `src/kernels.rs` assume **4 values per u32 with an 8-bit field**
(`words_per_row = dim / 4`, `shift = (pos % 4) * 8`, `raw >= 128` for sign). They cannot read
Q4 memory.

### The custom GEMV kernel path cannot be reused

`kernels::q8_gemv_partial_sum` takes a `QuantizedTensor` and reads its handles directly. Feeding
it Q4 memory would reinterpret 4-bit fields as 8-bit ones.

### burn's own matmul rejects a QFloat operand on this GPU

```text
Unable to launch matmul because a required feature is unavailable:
Shared memory budget exceeded: kernel requests 143360 bytes, hardware allows 65536 bytes per cube.
```

So `x.matmul(q_weight)` is **not** available for Q4 — and for the prefill path it never worked
for Q8 either. That path already relies on the backend dequantizing, which only happens for
shapes it can handle.

### `.dequantize()` before `matmul` / `select` works and is exact

```rust
x.matmul(qw.dequantize().unsqueeze_dim::<3>(0))   // dims [1, 1, 6144], finite
qt.dequantize().select(0, ids)                   // dims [3, 6144]
h.matmul(qe.dequantize().swap_dims(0,1)...)       // dims [1, 1, 512]
max |direct - dequant| = 0.000e0
```

**This decides the design**: dequantize on the fly, using burn's own kernel, and write **no new
`#[cube]` kernels**. The Q8 kernels stay for Q8; the Q4 path takes a separate `linear_fwd_q4`.

---

## 2. Design

```rust
fn main() {
    // _quantize_and_save();      // Q8 -> model.bpk       (unchanged)
    // _quantize_q4_and_save();   // Q4 -> model.q4.bpk    (new)
    _chat_q4();
}
```

Q4 is reachable but not the default, so the Q8 workflow is untouched.

`quantization_step` (the shared shard-loading) already exists as `_load_shards` and needs no
change. `_quantize_q4_and_save` reuses it and swaps the scheme.

### Per-parameter scheme

Same rule as Q8, different value:

| parameter | scheme |
|---|---|
| `embed_tokens.weight` | Q4F `per_block([64])` |
| `per_layer_inputs.table` | Q4F `per_block([64])`, packed **on the host** |
| every `Linear.weight` whose last axis divides by 64 | Q4F `per_block([64])` |
| `b_proj`, `rda_w_proj` (last axis = 16) | Q4F `per_tensor` |

### Host-side packing of the PLE table

The table is 6.2 GiB as F32 and 3.1 GiB as BF16; quantizing it on the device allocates a
table-sized F32 buffer that does not fit — the exact failure the Q8 path already works around.
`_pack_q8f_table` is therefore generalised:

- `_pack_quant_table(raw, shape, value)` — takes the `QuantValue` and the block width.
- The block scale becomes `max_abs / 7.0` for Q4 (the Q4F range is `-8..=7`, so the top of the
  range is 7).
- Values pack **8 per u32**, each field `(v / scale).round().clamp(-8.0, 7.0)`, little-endian
  first, exactly `QuantizedBytes::new` writes it.
- Scales follow as f32, one per 64-wide block.

Every existing Q8 caller keeps working: it passes `QuantValue::Q8F` and 64.

### `linear_fwd_q4`

```rust
fn linear_fwd_q4(x: Tensor<3>, weight: Tensor<2>, seq_len: usize) -> Tensor<3> {
    x.matmul(weight.dequantize().unsqueeze_dim::<3>(0))
}
```

The `weight` argument arrives as a `Tensor<2>` whose dtype is `QFloat`; `.dequantize()` turns
it into the same F32 weight `x.matmul` already takes. Since Q4 has no custom kernel, the
"fits the kernel" / "takes the matmul" distinction disappears.

### The embedding lookup and the tied head

`TextModel::forward` and `TextForCausalLM::forward` each branch on the dtype, so Q4 can
dequantize the embedding and the head instead of calling the Q8 kernels:

```rust
fn embed_lookup(embeddings: Tensor<2>, ids: Tensor<2, Int>) -> Tensor<2> {
    if matches!(embeddings.dtype(), DType::QFloat(scheme) if scheme.value == QuantValue::Q8F) {
        kernels::q8_embedding_lookup(embeddings, ids)      // fast Q8 path, unchanged
    } else {
        ... // dequantize, then gather
    }
}
```

The Q8 fast path is preserved bit-for-bit; only Q4 takes the new branch.

`q8_lm_head` for the single decode token is likewise gated on Q8F, with Q4 falling back to the
dequantized matmul that already exists for prefill.

---

## 3. Concrete edits

### `src/kernels.rs`
No new kernels. One small gating helper exported so `text_modules.rs` can ask "is this weight
Q8F and therefore kernel-eligible?":

```rust
pub fn is_q8f_block_quantized(weight: &Tensor<2>) -> bool
```

### `src/text_modules.rs`
- `linear_fwd_q4(x, weight, seq_len)` next to `linear_fwd`.
- `embed_lookup` / `ple_lookup` helpers that pick kernel vs. dequantize by dtype.
- `PerLayerInputs::forward` calls `ple_lookup`.
- `linear_fwd` gains no behaviour change; the RDA/MLA call sites keep using it for Q8.

### `src/model.rs`
- `embed_lookup(...)` for the embedding step.
- The tied head: `q8_lm_head` only when the embedding is Q8F, else the dequantized matmul.

### `src/main.rs`
- `_pack_quant_table` (generalisation of `_pack_q8f_table`), `quantize_bits` exported.
- `_quantize_q4_and_save()` — the Q4 analogue of `_quantize_and_save`.
- `_chat_q4()` — the Q4 analogue of `chat`, loading `model.q4.bpk`.

---

## 4. Verification

1. `cargo check --release` and `cargo test --release` — 4/4 must still pass. The tests do not
   touch the quantized paths.
2. `cargo run --release` with `chat()` active — the Q8 workflow must still produce the same
   output as before, and `model.bpk` must not be rewritten.
3. `cargo run --release` with `_quantize_q4_and_save()` — expect `model.q4.bpk` at roughly
   half of `model.bpk`'s size (4-bit values against 8-bit, same scale count), no allocation
   error.
4. `cargo run --release` with `_chat_q4()` — a prompt must produce coherent text.

`model.q4.bpk` is expected near **1.8 GiB** (3.13B params at 4 bits + scales), against
`model.bpk`'s 3.2 GiB.

---

## 5. Not doing

- No new `#[cube]` GEMV kernels. Dequantize-then-matmul is exact and avoids any risk to the
  working Q8 path.
- No changes to `A_log`/`dt_bias`, the mHC weights, the norms, or the chunkwise RDA path.
- No changes to the Q8 entry points or to `model.bpk`.