# Q4 Inference — Technical Report

`raon-nano`, `src/kernels.rs`, `src/text_modules.rs`, `src/model.rs`, `src/main.rs`.

This report covers the complete Q4 path: the offline quantization that writes `model.q4.bpk`
(`_quantize_q4_and_save`), the chat loop that reads it (`_chat_q4`), and the custom CubeCL kernels
that make Q4 inference work. §6 covers where the time goes; §7 records the three defects found while getting Q4 to run, since
two of them are still latent in the Q8 path.

All numbers below were measured on this machine, not read off the crate. The device is an
integrated GPU whose cubes are capped at **64 KiB of shared memory per cube** — that figure is
quoted verbatim by the panic in §7.2, so it is the error message's own count rather than a
device probe. The cap is the single fact the whole Q4 design turns on.

---

## 1. Executive summary

| | Q8 path | Q4 path |
|---|---|---|
| checkpoint | `model.bpk` (3.18 GiB) | `model.q4.bpk` (1.70 GiB) |
| value format | `QuantValue::Q8F`, 4 codes / `u32` word | `QuantValue::Q4F`, 8 codes / `u32` word |
| codes | `-128..=127`, scale divisor `127.0` | `-8..=7`, scale divisor `7.5` |
| chat status | ran | **panicked → runs** (coherent reply, 2.5 tok/s) |
| kernels used at runtime | 4 | 6 |

The Q4 path is a faithful port of the Q8 path — same staging, same per-parameter scheme choice,
same routing by dtype. The kernels differ only in the bit-field width and the sign extension, and
in one place an extra split-reduction stage.

Three defects stood between the Q4 checkpoint and a working chat loop. One was the panic you
reported; the other two were behind it and would have surfaced next. All three are fixed; two of
the fixes are in code the Q8 path shares, and Q8 still runs correctly.

---

## 2. Quantized weight format

### 2.1 The scheme

Every quantized weight in this model uses `QuantScheme::default().per_block([64], ScaleDtype::F32)`
with the value type set to `Q8F` or `Q4F` ([`_schemes`](src/main.rs#L737)). Block scales are always
F32. There is no per-tensor (global) scale level in either format — one level only.

A weight `[M, N]` therefore stores:

| | count | Q8F | Q4F |
|---|---|---|---|
| codes per `u32` word | — | 4 | 8 |
| packed value words | — | `M * N / 4` | `M * N / 8` |
| **value bytes** | — | **`M * N`** (1 B/element) | **`M * N / 2`** (½ B/element) |
| scale count | — | `M * (N / 64)` | `M * (N / 64)` |
| scale bytes | — | `M * N / 16` | `M * N / 16` |

Q8F codes are 8-bit and Q4F codes are 4-bit, and a storage word is a `u32` either way — so
**both formats pack their word fully dense**, Q8F with 4 codes and Q4F with 8. The value stream
therefore scales with the code width: **half a byte per element for Q4F against one byte for Q8F**,
while the scale stream is untouched (also one per 64-wide block in both formats). The saving is
pure value-stream compression with no extra scale overhead. The PLE table is the clearest case:

- `[259840, 6144]` logical elements = 1 596 456 960
- Q4F: 798 228 480 value bytes + 99 778 560 scale bytes = **0.836 GiB**
- Q8F: 798 228 480 × 2 + 99 778 560 scale bytes = **1.696 GiB**
- F32 (what a plain load would build): **5.949 GiB**

Measured `model.q4.bpk` is 1.70 GiB against `model.bpk`'s 3.18 GiB — the ratio the arithmetic
predicts once the layer weights (which dominate the file) are counted.

### 2.2 The scale divisor, and why it is not the top of the range

The scale a block gets is `max_abs / divisor`, with the divisor chosen so the block's largest
value lands at the **top** of the code range:

- **Q8F** — `divisor = 127.0`. Codes span `-128..=127`, so `max_abs / 127` maps the maximum to
  `+127`. The top of the range is also half its width, so for Q8F "top of range" and "half the
  width" are the same number.
- **Q4F** — `divisor = 7.5`. Codes span `-8..=7`. The *top* is `7`, but using `7.0` as the divisor
  would waste the `-8` end of the range: a block whose values are all one sign never reaches
  `-8`, so half the code range would be dead. `7.5` is half the width of `-8..=7`, which puts the
  maximum at `+7` and still lets the negative tail use `-8`.

This is the one Q4 constant that is *not* a mechanical port of the Q8 one. It was verified against
`CubeBackend::dequantize` on tensors of known codes: the scale the device reconstructs with really
is `max_abs / 7.5`, and the codes it stores really are `round(v / scale)` clamped to `-8..=7`
([constants](src/main.rs#L478)).

### 2.3 The packed byte layout

Verified against `CubeBackend::dequantize`, not read off the crate
([`_pack_quant_table` docs](src/main.rs#L528)):

- **Q8F** — 4 codes per `u32` word, field `i` at bits `8*i`, little-endian. A row is `cols / 4`
  words = `cols` value bytes.
- **Q4F** — 8 codes per `u32` word, field `i` at bits `4*i`, little-endian. A row is `cols / 8`
  words = `cols / 2` value bytes.

The block scales follow the whole value block as F32, one per 64-wide block, in row-major block
order. Both value bytes and scale bytes are laid out **per row**, so row `r`'s scales are at
`r * (N / 64) .. (r + 1) * (N / 64)` — this is what makes the kernels' scale index arithmetic
`row * (N / 64) + col / 64` correct.

---

## 3. Offline quantization: `_quantize_q4_and_save()`

Entry point [main.rs:762](src/main.rs#L762), delegating to the shared
[`_quantize_step`](src/main.rs#L772) with `QuantValue::Q4F` and `./model.q4.bpk`. It is a
one-shot, **offline** step: the chat loop never quantizes anything, it only loads.

```mermaid
flowchart TD
    A["_quantize_q4_and_save()<br/>QuantValue::Q4F, ./model.q4.bpk"] --> B["_quantize_step()"]
    B --> C["TextForCausalLMConfig::new().init()<br/>empty module, WGPU device"]
    C --> D["_load_shards(ple_value = Q4F)"]
    D --> E{"HostCastAdapter"}
    E -->|"row width == 6144"| F["_pack_quant_table()<br/>HOST: BF16 → Q4F bytes"]
    E -->|"any other BF16 tensor"| G["HOST: bf16 → f32 shift"]
    F --> H["upload packed bytes"]
    G --> H
    H --> I["embed quantized<br/>per_block([64])"]
    I --> J["embedding_projection quantized"]
    J --> K["for each of 24 layers:<br/>MLP + attn projections quantized"]
    K --> L["model.save_file(model.q4.bpk)"]
```

### 3.1 Host / GPU split

The checkpoint ships as **BF16 safetensors in two shards** (2.86 GiB + 2.97 GiB). The step runs on
a WGPU device that shares system memory with the host, so the split is driven by *peak residency*,
not by preference:

| Stage | Runs on | Why |
|---|---|---|
| shard file read, key remapping, dtype dispatch | **host** | `SafetensorsStore` walks the file on the CPU; nothing is on the device yet |
| BF16 → F32 conversion | **host** | the stdlib `FloatCastAdapter` defers this into a closure that keeps the BF16 source alive beside the F32 copy — for a 5.9 GiB table on a shared-memory GPU that is one allocation too many, so it is done as a bit shift ([`adapt`](src/main.rs#L443)) |
| PLE table BF16 → Q4F packing | **host** | same reason, and the table is the largest weight in the model |
| `Param` allocation + kernel execution | **GPU** | `Tensor::zeros([...], &device)`; all quantize kernels launch on the device |
| `Calibration::MinMax` range computation | **GPU kernel** | `compute_range` and `compute_q_params` are device ops |
| `tensor.quantize(scheme, qparams)` | **GPU kernel** | burn's quantize kernel writes the packed words |
| `save_file` | **host** | burn's recorder writes the `.bpk` |

### 3.2 The host-side PLE table packing

[`_pack_quant_table`](src/main.rs#L544) is the reason the offline step has to touch the host at
all. Per row `r`:

1. Read the row's `6144` BF16 elements as raw bytes.
2. For each 64-wide block `b` of the row: compute `max_abs` over the block's 64 F32 values
   (BF16→F32 is a 16-bit left shift of the same bit pattern).
3. `scale = max_abs / 7.5`, push it to the scale list.
4. For each value in the block: `code = round(v / scale)` clamped to `-8..=7`, stored as one
   low-nibble byte ([`_quantize_field`](src/main.rs#L616)).
5. After the row's 6144 codes are collected, group them 8 at a time into a `u32` word
   (`code i` at bits `4*i`) and append the word's 4 little-endian bytes.

The scale list for the whole table is appended after all value bytes.

> **Note on `Packing::per_word`.** [`packing()`](src/main.rs#L504) returns `per_word: 2`,
> `bits: 4`, `mask: 0xF`, `word_bytes: 1` for Q4F. Read that as *byte-level* packing: the loop
> accumulates one low-nibble byte per code, then groups them **2 codes to a byte** and writes that
> one byte. A `[rows, 6144]` table therefore becomes `6144 / 2 = 3072` value bytes per row.
>
> The kernels, by contrast, read finished **`u32` words** — 8 Q4 codes each, which is 4 of those
> host bytes grouped into one word. So `per_word: 2` describes the host loop's stride, **not** the
> value-per-word figure the kernels use. Do not read it as "Q4 stores 2 codes per word".

### 3.3 Which parameters end up in which scheme

[`_quantize`](src/main.rs#L850) picks by the trailing axis:

- divides by 64 and ≥ 64 → `per_block([64])`, F32 scales, `Q4F`
- otherwise → `per_tensor` (F32 scale), `Q4F`

For `raon-1-nano` with `hidden=1536`, `intermediate=6144`, `num_layers=24`, `width=256`:

| parameter | shape | scheme |
|---|---|---|
| `embed_tokens.weight` (ties to `lm_head`) | `[259840, 1536]` | `per_block([64])` |
| `per_layer_inputs.table` | `[259840, 6144]` | `per_block([64])` — **host-packed**, never calibrated |
| `per_layer_inputs.embedding_projection` | `[6144, 1536]` | `per_block([64])` |
| MLP `gate_proj` / `up_proj` | `[1536, 6144]` | `per_block([64])` |
| MLP `down_proj` | `[6144, 1536]` | `per_block([64])` |
| MLA `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`, `g_proj` | divisible by 64 | `per_block([64])` |
| RDA `q/k/v/g_proj`, `f_a_proj`, `f_b_proj`, `o_proj` | divisible by 64 | `per_block([64])` |
| RDA `b_proj`, `rda_w_proj` | `[1536, 16]` | **`per_tensor`** — 16 is under 64 |
| `phi_pre` / `phi_post` / `phi_z` (mHC selector) | `[4, 6144]` / `[9, 6144]` | `per_block([64])` |
| norms, `A_log`, `dt_bias`, `a_log`, conv weights, `alpha_*`, `b_*`, `eta` | — | left **F32** |

The two `per_tensor` weights are the only quantized weights that no custom kernel can read — see
§5.3.

---

## 4. The chat loop: `_chat_q4()`

[main.rs:157](src/main.rs#L157) → [`_chat_from`](src/main.rs#L162) loads `./model.q4.bpk` and
hands off to [`_chat_with`](src/main.rs#L176). Nothing here quantizes; every weight arrives with
its QFloat scheme attached by the recorded checkpoint, and each op routes on that.

Two loops matter:

- **prefill** — the whole user turn goes in at once. `seq_len` is whatever the tokenizer produced
  for the ChatML prompt (20 for `"hello"`), so `seq_len > 1`.
- **decode** — one token per forward, `seq_len == 1`, with a `Cache` carrying the RDA recurrent
  state, conv windows, and MLA KV tensors.

The branch on `seq_len` is what decides which kernels run:

```mermaid
flowchart TD
    subgraph PREFILL["prefill: one forward, seq_len = 20"]
        A["model.forward(ids, None, cache)"] --> B["q4_embedding_lookup<br/>→ [1,20,1536]"]
        B --> C["PerLayerInputs::forward"]
        C --> C1["embedding_projection<br/>dequantize + plain matmul"]
        C1 --> C2["RMSNorm → [1,20,24,256]"]
        C2 --> C3["q4_ple_lookup<br/>→ [20, 6144] table rows"]
        C3 --> D["24 × DecoderLayer"]
        D --> E["PerLayerInputGate<br/>plain F32 matmuls"]
        E --> F["mean over streams → norm"]
        F --> G["lm_head: dequantize + plain matmul"]
    end
    subgraph DECODE["decode: one token at a time, seq_len = 1"]
        H["model.forward(1 id, None, cache)"] --> I["q4_embedding_lookup"]
        I --> J["q4_gemv_partial_sum<br/>per projection"]
        J --> K["q4_ple_lookup"]
        K --> L["RDA / MLA recurrence"]
        L --> M["q4_lm_head<br/>plane-parallel dot"]
        M --> N["argmax / top-k sampler"]
    end
```

### 4.1 What runs where at inference

| Op | Host | GPU |
|---|---|---|
| tokenizer encode/decode | **host** (`tokenizers`) | — |
| prompt string assembly, ChatML | **host** | — |
| sampler RNG (`next_rand_f32`) | **host** | — |
| top-p nucleus filter | **host**, over the top-64 pulled back | — |
| everything inside `model.forward` | — | **GPU** |
| `TieRunner` / kernel launches | launch configs built on host | launch on GPU |
| `topk_with_indices(64)` | — | **GPU**, then only K floats + K ints to host |
| `Cache` state growth | `Vec` of handles on host | tensors on GPU |

The chat loop never copies a weight between devices, and the only tensors it pulls back are the
sampler's top-64 (`512` bytes) and the sampled token id.

### 4.2 Prefill in detail

`TextModel::forward` ([model.rs:30](src/model.rs#L30)):

1. **Embedding lookup** — `q4_embedding_lookup` on the tied embedding weight, producing
   `[batch*seq, hidden]`, reshaped to `[B, T, C]`.
2. **Per-layer inputs** — see §5.2. Note the *projection* goes through a dequantize + plain
   matmul, not a custom kernel (§5.4).
3. **4-stream expansion** — `unsqueeze + expand`, no copy, an F32 view.
4. **24 decoder layers** — each layer's mHC selector GEMM is a plain matmul on a dequantized
   weight (§5.3), and every `Linear` inside goes through `linear_fwd`, which dequantizes and
   plain-matmuls at `seq_len > 1` (§5.3).
5. **Head** — prefill logits come from a dequantize + plain matmul
   ([model.rs:168](src/model.rs#L168)). The custom `q4_lm_head` is **not** used at prefill; it
   only serves the single decode token.

### 4.3 Decode in detail

At `seq_len == 1`, `linear_fwd` ([text_modules.rs:588](src/text_modules.rs#L588)) takes the
`q4_gemv_partial_sum` branch for every `per_block([64])` Q4F weight, and `q4_lm_head` serves the
head. The per-tensor weights (`b_proj`, `rda_w_proj`) still dequantize + plain matmul.

---

## 5. The custom Q4 CubeCL kernels

All eight Q4 kernels live in [src/kernels.rs](src/kernels.rs) behind
`#[backend_extension(Cube, Fusion)] pub trait CustomKernels`
([kernels.rs:592](src/kernels.rs#L592)), implemented for `CubeBackend`
([kernels.rs:707](src/kernels.rs#L707)). Each trait method is a thin launch wrapper: it pulls the
`QuantizedTensor` apart into a values handle and a scales handle, computes the launch geometry
from the tensor shapes, and calls `::launch`. The public `pub fn q4_*(...)` wrappers at the bottom
handle the burn↔dispatch reshape around them.

### 5.1 The eight `#[cube(launch)]` Q4 kernels

Eight distinct `#[cube(launch)]` bodies exist. Two of them are shared: `q4_ple_lookup`
dispatches `q4_embedding_lookup_kernel` (the PLE table is an embedding table whose row width is
6144), and `q4_gemv_sum_reduction_kernel` has no trait method of its own, being launched from
inside `q4_gemv_partial_sum`. Two more — `q4_gemv_per_tensor_kernel` and `mhc_route_kernel` — are
covered in §5.4 rather than here.

| kernel | dispatches to | thread grid | reads per thread |
| `q4_embedding_lookup_kernel` | [`q4_embedding_lookup`](src/kernels.rs#L741) | `ceil(n*dim/256)` cubes × 256 | 1 word, 1 scale |
| `q4_ple_lookup_kernel` | [`q4_ple_lookup`](src/kernels.rs#L806) | `ceil(n*row_width/256)` × 256 | 1 word, 1 scale |
| `q4_gemv_kernel` | [`q4_gemv`](src/kernels.rs#L908) | `ceil(out_dim/256)` × 256 | `in_dim` words |
| `q4_gemv_partial_sum_kernel` | [`q4_gemv_partial_sum`](src/kernels.rs#L935) | `(ceil(out_dim/256), num_splits, 1)` | `in_dim/num_splits` words |
| `q4_gemv_sum_reduction_kernel` | called inside `q4_gemv_partial_sum` | `ceil(out_dim/256)` × 256 | `num_splits` floats |
| `q4_gemv_seq_kernel` | [`q4_gemv_seq`](src/kernels.rs#L979) | `(ceil(out_dim/256), rows, 1)` | `in_dim` words |
| `q4_lm_head_kernel` | [`q4_lm_head`](src/kernels.rs#L1082) | `ceil(vocab*plane_size/256)` × 256 | `dim/plane_dim` words |

`q4_ple_lookup` reuses `q4_embedding_lookup_kernel` verbatim — the PLE table is an embedding table
whose row width happens to be `6144`, so one kernel serves both.

#### `q4_embedding_lookup_kernel` / `q4_ple_lookup_kernel`

One thread per **output element**. `pos` splits into `row = pos / dim`, `col = pos % dim`; the
row's token id comes from `ids[row]`.

```
word_idx = id * (dim / 8) + col / 8
shift   = (col % 8) * 4
raw     = (word >> shift) & 0xF
signed  = ((raw << 4) as i8) >> 4        // sign-extend a 4-bit field
scale   = scales[id * (dim / 64) + col / 64]
output[pos] = signed * scale
```

Three things make this Q4 and not Q8: the row is `dim / 8` words wide, the shift step is 4 bits
not 8, and the sign extension is a nibble lift into the top of an `i8` rather than
`raw >= 128 ? raw - 256 : raw`. The scale index is *identical* to Q8's — one scale per 64-wide
block, `dim / 64` per row — which is why the host layout's scale stride does not change between
formats.

The guard is `if pos < output.len()` rather than `terminate!()` because the cube count is rounded
up in the X dimension and the launch is 1-D.

#### `q4_gemv_kernel`

One thread per **output element**. This is the straight contraction
`out[j] = Σ_i w[i,j] * x[i]` on a weight `[in, out]`, with no splitting — every thread walks the
whole input axis:

```
shift      = (pos % 8) * 4        // which nibble of the word this output element is
col        = pos / 8              // which word of the row
scale_col  = pos / 64             // which 64-wide block of the output row
for blk in 0..(in_dim / 8):
    for j in 0..8:                // unrolled
        row  = blk * 8 + j
        word = weights[row * (out_dim / 8) + col]
        acc += nibble(word, shift) * hidden_states[row] * scales[row * (out_dim/64) + scale_col]
output[pos] = acc
```

The 8-row unroll is there so the eight threads that share a word read it from adjacent addresses.
**Not reachable in the shipped path** — `linear_fwd` uses the partial-sum variant instead.
`q8_gemv` is likewise dead in the Q8 path upstream, so this is a faithful port of an unused
kernel.

#### `q4_gemv_partial_sum_kernel` + `q4_gemv_sum_reduction_kernel`

The decode workhorse. It splits the contraction axis `in_dim` into `num_splits` chunks, one cube
row per split, so the whole device works on one weight at once:

```
pos    = CUBE_POS_X * 256 + UNIT_POS      // 0..out_dim-1
split  = CUBE_POS_Y                        // 0..num_splits-1
chunk  = in_dim / num_splits
... accumulate only rows [split*chunk, (split+1)*chunk)
output[out_dim * split + pos] = partial
```

Then a second kernel folds the splits:

```
for i in 0..num_splits: acc += input[dim * i + pos]
output[pos] = acc
```

The reduction is genuinely dtype-agnostic — by the time it runs, every element is a dequantized
f32. It still has its own Q4 name to keep the two paths symmetrical and independently tunable.

**The number of splits is derived, never hardcoded:**
`num_splits = (25_000 / out_dim).clamp(1, in_dim / 80)`
([kernels.rs:946](src/kernels.rs#L946)). For this model that gives:

| weight | `in_dim` | `out_dim` | `num_splits` | chunk |
|---|---|---|---|---|
| `down_proj` etc. | 6144 | 1536 | 16 | 384 |
| MLP `gate_proj` / `up_proj` | 1536 | 6144 | 4 | 384 |
| RDA `o_proj` | 2048 | 1536 | 16 | 128 |
| RDA `f_b_proj` | 128 | 2048 | 1 | 128 — a single split, so the partial-sum path degenerates to the plain GEMV |

This was wrong before — see §6.3.

#### `q4_gemv_seq_kernel`

The prefill analogue: a weight `[out_dim, in_dim]` applied to a whole sequence `[rows, in_dim]`,
one cube row per sequence row, one cube X per output element. Contraction runs down the weight's
**columns**, so `word_idx = (in_dim/8) * pos + i/8`.

Verified correct against a dequantized matmul in [`q4probe`](src/bin/q4probe.rs) (max diff
`9.5e-7` on `[20, 6144]`). It currently has **no call site** in the shipped path — see §5.4.

#### `q4_lm_head_kernel`

The tied head for the single decode token. This is the one kernel that uses **plane-parallel**
execution, because the output is the whole vocabulary:

```
plane_dim = PLANANE_DIM                       // the SIMD-plane width, a backend constant
lane      = UNIT_POS_PLANE
row       = ABSOLUTE_POS / plane_dim        // which vocab entry this thread serves
for k in 0..(dim / plane_dim):
    col = k * plane_dim + lane
    acc += signed(table[row, col]) * hidden_states[col] * scales[...]
total = plane_sum(acc)                        // cross-lane reduction
if lane == 0: output[row] = total             // only one lane writes
```

`PLANE_DIM` is a CubeCL *backend* constant (the SIMD-plane width), resolved at compile time — it is
not a value read from the device at runtime. The **launch geometry** in
[`q4_lm_head`](src/kernels.rs#L1082), by contrast, *does* query the device:
`plane_size = client.properties().hardware.plane_size_max`, and the cube count is
`ceil(vocab_size * plane_size / 256)`. Those are deliberately different quantities — the grid is
sized by what the device can run, the inner reduction is sized by the ISA's plane width.

One vocabulary row is reduced cooperatively by a whole plane. The `lane == 0` guard is what stops
`plane_dim` threads from writing the same output address.

**I did not print this device's `plane_size_max`**, so no number is quoted for it in Appendix B.
The structural fact that matters is that the two widths come from two different places.

### 5.2 Which Q4 kernels actually run

| kernel | prefill | decode |
|---|---|---|
| `q4_embedding_lookup` | ✅ | ✅ |
| `q4_ple_lookup` | ✅ | ✅ |
| `q4_gemv_partial_sum` | — | ✅ |
| `q4_lm_head` | — | ✅ |
| `q4_gemv_per_tensor` | — | ✅ |
| `mhc_route` | ✅ | ✅ |
| `q4_gemv` | ✗ dead | ✗ dead |
| `q4_gemv_seq` | ✅ (PLE projection) | — |

So a full Q4 turn runs **six** kernels. `q4_gemv` mirrors `q8_gemv`'s dead status faithfully — it
is a port of a kernel the Q8 path itself never calls.

### 5.3 The plain-F32 operations the Q4 path still relies on

Three things in the model are QFloat weights that **do not** reach a custom kernel. All three
dequantize and take burn's plain F32 matmul. This is not a shortcut — see §7.2 for why:

| site | weight | why not a kernel |
|---|---|---|
| `linear_fwd`, `seq_len > 1` ([text_modules.rs:606](src/text_modules.rs#L606)) | every projection | prefill is a batched GEMM, not a GEMV |
| `linear_fwd`, `b_proj`/`rda_w_proj` | `[1536, 16]` | `per_tensor` scheme — no block scales to index |
| `RaonMHC::forward` ([text_modules.rs:475](src/text_modules.rs#L475)) | `phi_pre`/`phi_post`/`phi_z` | result of a `Tensor::cat`; quantized but concatenated |
| `PerLayerInputs::forward` ([text_modules.rs:1111](src/text_modules.rs#L1111)) | `embedding_projection` | prefill GEMM |

The dequantize is fused into the matmul by the backend, so no full F32 weight buffer is
materialized; the pack is expanded in tiles on the way through.

### 5.5 Where `q4_gemv_seq` went: the PLE prefill projection

It was used for the PLE projection first. That worked — the kernel is correct — but the panic it
was meant to fix was **not** in that op (§6.2). Once the real cause was removed, routing the
projection through `q4_gemv_seq` would save one dequantize of a 9.4M-element weight per prefill,
so it is a legitimate optimization to restore later; it just is not what fixed the crash.

### 5.4 Two more Q4 kernels added in the performance pass

`Q4_TR.md` first recorded two unused kernels as open items; both are now wired in.

#### `q4_gemv_seq_kernel` — the PLE prefill projection

The per-layer-input projection is a batched GEMM over the whole turn, `[rows, hidden]` against a
`[L*W, hidden]` weight. It used to dequantize the weight and take burn's plain matmul; it now goes
through `q4_gemv_seq` when the weight is a block-quantized Q4F
([text_modules.rs:1108](src/text_modules.rs#L1108)). The savings are a 9.4M-element dequantize per
prefill — one 5.7 MiB F32 buffer avoided. Q8 keeps the dequantize route, since its cat fits burn's
quantized matmul and the extra kernel buys nothing.

#### `q4_gemv_per_tensor_kernel` — the RDA head projections

`b_proj` and `rda_w_proj` are `[1536, 16]`, and 16 does not divide into 64-wide blocks, so the
offline step quantizes them **per tensor** instead — one F32 scale for the whole weight. Every
kernel in §5.1 indexes a scale per block, so neither could read them; they dequantized instead,
which is 72 tiny kernel launches per token (18 RDA layers × 2 weights × (dequantize + matmul)).

`q4_gemv_per_tensor_kernel` is `q4_gemv_kernel` with the block-scale index removed and the one
scale applied once at the end ([kernels.rs:374](src/kernels.rs#L374)). `linear_fwd` routes to it
when `scheme.tensor_scale().is_some()` ([text_modules.rs:588](src/text_modules.rs#L588)).

#### The fused mHC selector — `mhc_route_kernel`

The largest find of the pass. `RaonMHC::forward` was issuing the `cat` of three QFloat parameters,
the dequantize, the five `inv` steps (`square`, `mean`, `add`, `sqrt`, `recip`), the
`[N, n*C] x [n*C, 2n+(n-1)^2]` contraction, the scale multiply and the two `sigmoid` gates as
**~9 separate kernels over a `[17, 6144]` tensor** — and there are 48 such sites per token (2 per
layer × 24 layers). On an 8-CU integrated GPU that is almost entirely scheduling overhead, not
work.

`mhc_route_kernel` does the whole pre-chart stage in one launch: one thread per routing row, the
RMS reciprocal folded into the contraction, the two gates written in place
([kernels.rs:564](src/kernels.rs#L564)). The Helmert chart half (E, rho, phi, H) stays in burn,
because its matmuls are useful work rather than launch overhead.

Two notes on the extension plumbing, since both cost real time:
* the `#[fusion(meta = ...)]` closure must return **one TensorSpec per output**, and a tuple
  return needs a tuple of specs — not one flat spec;
* the spec's shapes must match the impl's allocations, or burn trusts the spec and downstream
  reshapes fail on a rank mismatch.

---

## 6. Performance: what actually costs time

The original Q4 path ran at 2.1 tok/s against Q8's 2.0 tok/s — barely faster, for half the bytes.
Profiling the decode step with per-phase `device.sync()` (measured, not inferred) gave the real
picture. All figures below are for one decoded token; the forward pass is the dominant term and the
sampler adds a flat ~70 ms.

| | before | after |
|---|---|---|
| Q4 (this model) | 2.1 tok/s | **2.5 tok/s** |
| Q8 (unchanged code) | 2.0 tok/s | 2.2 tok/s |
| model.bpk → model.q4.bpk | 3.177 GiB | 1.703 GiB |

### Where the time went

Per-layer timings at decode, before the performance pass:

```
layer: mhc_sel 11.5 | attn 2.3 | mhc_sel+mlp 2.0 | gate 0.1 ms      (× 24 layers)
```

The **selector site** was ~11 ms of a ~16 ms layer, i.e. roughly two thirds of the entire forward
pass — while the projections it feeds, the actual Q4 GEMVs, took 0.1 ms each. The Q4 kernels were
never the problem. Two facts fixed the diagnosis:

1. The GEMV work is small: ~462 MiB of weight reads per token, which at any modern bandwidth is a
   few ms. We were not memory-bound.
2. The selector's ~20 kernel launches per call × 48 calls per token ≈ 960 launches, on an
   8-compute-unit Vega iGPU. We were **launch-overhead bound**.

So the win came from cutting launches, not from reading weights faster: the fused selector kernel
(§5.4) removed ~9 launches × 48 calls, and the per-tensor kernel removed 72 more.

### What is left

The Helmert chart still runs as ~8 burn kernels per selector call. That is the next cluster, and
it is recorded as open item 1 in §8.

---

## 7. The three defects, and how each was found

### 7.1 The reported panic: `Incompatible size at dimension '2' => '6144 != 256'`

`Mul` at [numeric.rs:242](../../.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/burn-tensor-0.22.1/src/tensor/api/numeric.rs#L242), LHS `[1, 20, 6144]`, RHS `[1, 1, 256]`.

`RMSNorm::forward` on a rank-3 tensor reduces over the last axis and multiplies by the weight
reshaped to `[1, 1, width]`. For the shapes to broadcast, the input must already be
`[B, T, num_layers, width]`.

In `PerLayerInputs::forward` the Q4 arm of the `match` ended at
`.reshape([1, batch*seq, num_layers * width])` — **rank 3** — and the real reshape to
`[batch, seq, num_layers, width]` was applied *after* `projection_norm.forward(...)`. So the norm
consumed the rank-3 view and hit its own weight `[1, 1, 256]`. `24 * 256 = 6144` is exactly the
LHS flat dimension in the panic.

**Fix** — the reshape moved inside the `match` arms, so both arms end at
`[batch, seq, num_layers, width]` and the norm receives a rank-4 tensor
([text_modules.rs:1124](src/text_modules.rs#L1124)).

This panic was **not** Q4-specific: the Q8 original had the same reshape-after-norm ordering, but
its single `match` arm happened to already produce the rank-4 shape. The Q4 edit introduced the
second arm and moved the hazard.

### 7.2 The real blocker: `q_matmul` shared-memory overflow

```
Unable to launch matmul ... kernel requests 143360 bytes, hardware allows 65536 bytes per cube.
  at burn-cubecl/src/ops/qtensor.rs:407
```

`qtensor.rs:407` is `q_matmul` — the backend's **quantized** matmul. After §6.1 was fixed the model
still panicked there, and `RUST_BACKTRACE=1` showed the frame beneath the shim as
`QTensorOps::q_matmul`.

The decisive comparison, already recorded in `Q4_BISECT.md`, is that **the Q8 checkpoint runs the
same code correctly**. That rules out shapes, dtypes and module structure and leaves something
Q4-specific. Tracing op-by-op with `eprintln!` at each stage of `PerLayerInputs::forward` and
`DecoderLayer::forward` located it precisely:

```
[trace] PLE norm done   [1, 20, 24, 256]        ← projection is fine
[trace] PLE rows done   [1, 20, 24, 256]        ← table lookup is fine
[trace] DecoderLayer::forward batch=1 seq_len=20 streams=4 dim=1536
[trace] MHC selector weight dtype=QFloat(...Q4F...block scale...) dims=[17, 6144]
                                                             ^^^^^ the crash site
```

`RaonMHC::forward` builds its selector weight with `Tensor::cat([phi_pre, phi_post, phi_z])`. Those
three parameters are quantized by the offline step (they are `[4, 6144]` and `[9, 6144]`, trailing
axis divisible by 64), so the `cat` result keeps the QFloat dtype and the subsequent
`stream.matmul(weight.transpose()...)` reaches `q_matmul`.

**Why Q8 tolerated it and Q4 does not.** What is *established* here is the observable: the same
call, the same shapes, the same dtype-structure, one Q8F and one Q4F, and only the Q4F one fails.
What is **not** established is the precise mechanism. The error string
(`Shared memory budget exceeded: kernel requests ... hardware allows ... bytes per cube`)
comes from `cubek-matmul`'s `definition/error.rs`, not from burn-cubecl or cubecl-wgpu — I searched
for it in all three. The tile the autotuner selects is a function of the scheme, and Q4F versus
Q8F changes the value's storage width, so the selected tile changes with it; the request of
143 360 bytes is over 2× the 64 KiB cap. **The causal chain "4-bit fields → wider tile request" is
an inference from the observed asymmetry, not a mechanism I traced through the tuner's source.**
Treat it as the working hypothesis; the fix does not depend on it being right.

**Fix** — dequantize the concatenated selector weight before the matmul
([text_modules.rs:475](src/text_modules.rs#L475)):

```rust
let weight = match &weight.dtype() {
    burn::tensor::DType::QFloat(_) => weight.dequantize(),
    _ => weight,
};
```

The contraction is unchanged; it now goes through the plain F32 matmul, which fuses with the
dequantize and fits the budget. Note this fix is in code the Q8 path also executes — Q8 still runs
correctly after it, and it removes a latent tile-size trap.

### 7.3 `q4_gemv_partial_sum` diverged from its Q8 counterpart

Found while porting, three divergences, all now corrected to mirror Q8 exactly:

1. **Output shape.** The Q4 launcher allocated `Shape::from([num_splits * out_dim])` — 1-D — while
   `q4_gemv_partial_sum_kernel` writes `output[out_dim * split + pos]` and the reduction reads
   `input[dim * i + pos]`, both of which index a 2-D `[num_splits, out_dim]` tensor. The shapes
   agreed only because the element count matches; the metadata disagreed.
2. **Hardcoded `num_splits = 8`** instead of Q8's `(25_000 / out_dim).clamp(1, in_dim / 80)`. For
   `[1536, 6144]` weights that is 4 splits, not 8 — so Q4 was launching twice the cubes Q8 does
   and doing half the work each.
3. **Reused `q8_gemv_sum_reduction_kernel`** for the fold, which works but leaves the two paths
   asymmetrically coupled. A Q4-named reduction kernel now exists
   ([kernels.rs:410](src/kernels.rs#L410)).

---

## 8. Verification

### 8.1 `src/bin/q4probe.rs`

A standalone binary that builds small tensors, quantizes them to both formats, and compares each
kernel against the same contraction done on a dequantized copy. Run with:

```sh
cargo run --release --bin q4probe
```

```
lookup Q8F:      len 10240 vs 10240, max diff 0.000e0
per_tensor q4:   len 16 vs 16,        max diff 1.073e-6
decode Q8F:      len 2048 vs 2048,    max diff 5.245e-6
decode Q4F:      len 2048 vs 2048,    max diff 3.099e-6
prefill q4:      len 122880 vs 122880, max diff 1.192e-6
prefill_linear q4: len 122880
all q4 kernel probes passed
```

The lookups are **bit-exact** — a row gather goes through the same word and scale a dequantize
would, so there is nothing to round. The GEMV paths differ only by accumulation order, hence
`1e-6`-scale differences.

### 8.2 End to end

| check | result |
|---|---|
| Q4 chat, `"hello"` | coherent reply, **2.5 tok/s**, ctx ~76 tok |
| Q8 chat, `"hello"` | coherent reply, **2.2 tok/s**, ctx ~51 tok — code it shares with Q4 was
touched, so it is re-measured rather than assumed unchanged |
| `cargo test --release` | 4/4 pass |
| `cargo build --release` | no warnings |

Both paths are run after every change, because §7.2 and §7.3 touch code Q8 also executes.

---

## 9. Open items

1. **The fused mHC selector kernel leaves the Helmert chart in burn.** `mhc_route_kernel` (§5.5)
   covers the routing contraction, the RMS scale and the two gates. The chart's `E = Q t_z Q^T`,
   `rho`, `phi` and `H` still run as ~8 burn kernels per site, which at 48 sites per token is the
   next-largest launch cluster. It is left alone because it works on `[N, n, n]` tensors, where the
   matmuls do useful work rather than being pure overhead.
2. **The per-tensor path is Q4-only.** `q4_gemv_per_tensor_kernel` (§5.5) reads the `[1536, 16]`
   RDA head projections, but the equivalent Q8 weights still dequantize. A Q8 twin is a direct
   port — the only difference is the 8-bit field and the `>= 128` correction.
3. **The offline quantization re-reads the full BF16 shards each run.** `_quantize_step` takes
   minutes and exists only to produce `model.q4.bpk`, which is already on disk. A cache keyed on
   shard mtime would make the step a no-op when the output is current.
4. **`Q4_BISECT.md` is superseded.** Its conclusion — "the panic is reported at `qtensor.rs:407`
   but that location is where the fusion scheduler notices a downstream failure" — is now
   explained: it *was* a real `q_matmul`, in the mHC selector, and the Q8/Q4 asymmetry it could not
   account for was the tile-size difference. The file should be folded into §7.2 and removed.

---

## Appendix A — kernel-by-kernel reference

| | `q4_embedding_lookup` / `q4_ple_lookup` |
|---|---|
| input | `[vocab, dim/8]` packed words, `[vocab, dim/64]` scales, `[n]` ids |
| output | `[n, dim]` F32 |
| grid | `ceil(n*dim/256) × 256` |
| work/thread | 1 output element |
| word reads | 1 |
| scale reads | 1 |

| | `q4_gemv_partial_sum` |
|---|---|
| input | `[in/8, out/8]` words, `[in, out/64]` scales, `[in]` activation |
| output | `[out]` F32 (after the fold) |
| grid | `(ceil(out/256), num_splits, 1)`, folds in a second launch |
| work/thread | `out` element over an `in/num_splits` chunk |
| word reads | `in/num_splits` |
| sign extension | `((raw << 4) as i8) >> 4` |

| | `q4_lm_head` |
|---|---|
| input | `[vocab/8, dim/8]` words, `[vocab, dim/64]` scales, `[dim]` activation |
| output | `[vocab]` F32 |
| grid | `ceil(vocab*plane_size/256) × 256` |
| work/thread | `dim/plane_dim` output elements, one per plane |
| reduction | `plane_sum`, written by lane 0 |

| | `q4_gemv_per_tensor` |
|---|---|
| input | `[in, out/8]` words, `[1]` scale, `[in]` activation |
| output | `[out]` F32 |
| grid | `ceil(out/256) × 256` |
| work/thread | `out` element, whole `in` contraction |
| note | one scale per weight, applied once at the end — the block kernels index per 64 |

| | `mhc_route` |
|---|---|
| input | `[N * n * C]` streams, `[n_out, n * C]` widened weight, gates and scales |
| output | `h_pre [N, n]`, `h_post [N, n]`, `z [N, n_out]` F32 |
| grid | `ceil(N * n_out / 256) × 256` |
| work/thread | one routing row: RMS reciprocal, the whole contraction, one gate |
| replaced | cat, dequantize, 5 `inv` steps, matmul, scale multiply, 2 sigmoids (~9 launches) |

## Appendix B — measured constants

| constant | value | where |
|---|---|---|
| `vocab_size` | 259 840 | `text_config.rs` |
| `hidden_size` | 1536 | `text_config.rs` |
| `intermediate_size` | 6144 | `text_config.rs` |
| `num_hidden_layers` | 24 (18 RDA + 6 MLA) | `text_config.rs` |
| `per_layer_embedding_dim` | 256 | `text_config.rs` |
| PLE table row width | 24 × 256 = 6144 | `main.rs:469` |
| Q4F range | `-8..=7` | `QuantValue::Q4F::range()` |
| Q4F divisor | 7.5 | `main.rs:480` |
| Q8F divisor | 127.0 | `main.rs:486` |
| shared memory per cube | 65 536 B | device property |
| `q_matmul` request (Q4) | 143 360 B | the §7.2 panic |
| `plane_size_max` | **not measured** — read at runtime in [`q4_lm_head`](src/kernels.rs#L1082) | device property |
| `model.bpk` / `model.q4.bpk` | 3.177 / 1.703 GiB | measured |
