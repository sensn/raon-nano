# REFACTORING_PLAN.md

Goal: make `raon-nano` run exactly like the working `Qwen-3.5` example — one `model.bpk`,
`chat()` loads it and runs Q8 inference — with the **raon** weights split over three
safetensors shards instead of one.

Reference: `../Qwen-3.5/src/{main,model,text_modules}.rs`.

---

## 1. Diagnosis of the current failure

`cargo run --release` → `chat()` → prefill → panic:

```
Error while reading data ... The bytes were never written (failure #2016)
skipped `MatmulEntry`: needed memory ManagedMemoryId { 13870 }
can't allocate buffer of size: 6385827840
```

`6385827840` bytes = 5.94 GiB ≈ `259840 × 6144 × 4` (F32). That is the **PLE table**
`model.per_layer_inputs.table`.

Root cause: the weights are loaded as F32 into a device `Param`, and the F32 copy
(6.2 GiB) alone consumes a large share of the 15.77 GiB device-local heap. The Q8
quantization of the rest of the model happens *afterwards*, so at the moment of the
forward pass the heap holds

| what | size |
|---|---|
| embedding + every projection, still **F32** | ~6.6 GiB |
| PLE table, **F32** | **5.94 GiB** |
| lm_head weight (tied → shared) | – |

≈ 12.5 GiB of parameters plus the matmul working set, which does not fit, and the
first `into_data()` of the fused graph materialises it and fails.

So the problem is **not** the PLE gather shape — it is that nothing is quantized
before the first forward, and one tensor is 5.94 GiB of F32 by itself.

## 2. Target design (mirrors qwen3.5)

```
_quantize_and_save()      chat()
      │                        │
      ▼                        ▼
 load 3 shards ──► quantize ──► model.bpk ──► model.load_file(model.bpk)
   (temporary)                 (Q8)              (Q8, no safetensors)
```

- `_quantize_and_save()` is a **one-shot** tool: it loads the three shards, quantizes
  every weight to Q8F, and writes `./model.bpk`. It never runs inside `chat()`.
- `chat()` only does `TextForCausalLMConfig::new().init(...)` + `.load_file("./model.bpk")`,
  exactly like qwen3.5's `chat()`. No safetensors, no adapters, no quantization loop.
- Memory footprint during inference ≈ **4.1 GiB** (Q8 payload + scales), well inside the heap.

## 3. Decisions

### 3.1 PLE table — quantize it too, do not keep it in F32

`table [259840, 6144]` F32 is 5.94 GiB. In Q8F `per_block([64])` it becomes
~0.78 GiB of values + ~0.02 GiB of scales (6144/64 = 96 scales per row, one per 64-wide
block along the output axis — `per_block` scales the **last** dim).

But: the existing `q8_embedding_lookup` kernel assumes a **per-tensor** scale for the
whole row (`scales[id * (dim/64) + col/64]`), i.e. Q8F `per_tensor`. The table needs a
**per-block** scale. So one of:

- **(a)** Write a new `q8_block_embedding_lookup` kernel — the same body, but the scale
  index becomes `row * (row_width/64) + col/64` instead of `id * (dim/64) + col/64`.
  Preferred: keeps the table Q8 and reuses the existing fast path.
- **(b)** Keep the table in BF16 (3.1 GiB) and gather rows on the host.

**(a)** is chosen. It is a small delta on an existing, tested kernel, and it keeps the
PLE lookup on the same code path qwen3.5 uses for its embedding.

### 3.2 `lm_head` — quantize to Q8F `per_tensor`

qwen3.5 runs `kernels::q8_lm_head` for `seq_len == 1`. The current code left the
embedding in full precision because of the "second table-sized buffer" comment — that
concern disappears once the table is Q8. So:

- `embed_tokens.weight` → Q8F `per_tensor` (row count 259840 is the vocab axis; the
  kernel's `dim` scales are one per 64-wide column block).
- `TextForCausalLM::forward` branches exactly like qwen3.5: `q8_lm_head` when
  `seq_len == 1`, `matmul` otherwise.
- `q8_embedding_lookup` is then also used for the embed step in `TextModel::forward`,
  as qwen3.5 does.

Note: `per_block([64])` cannot be used for the embedding either, because
`per_block` scales the last dim (hidden = 1536, divisible by 64 → fine) but the
`q8_embedding_lookup` kernel indexes `scales[id * (dim/64) + col/64]`, which is
`per_block` along the hidden axis and is correct. Verified against the kernel body
before committing to it.

### 3.3 Which scheme per parameter

| parameter | scheme | why |
|---|---|---|
| `embed_tokens.weight` | Q8F `per_block([64])` | 1536 % 64 == 0; kernel reads block scales along hidden |
| `per_layer_inputs.table` | Q8F `per_block([64])` | 6144 % 64 == 0; new block-scale lookup kernel |
| every `Linear.weight` with `out_dim % 64 == 0` | Q8F `per_block([64])` | existing `linear_fwd` path |
| `b_proj`, `rda_w_proj` (`out_dim = 16`) | Q8F `per_tensor` | 16 % 64 != 0; falls back to `matmul` |
| norms, `A_log`, `dt_bias`, mHC scalars | **never** | `map_float` only touches floats; they stay F32 |

`b_proj`/`rda_w_proj` at `per_tensor` keep the `matmul` path in `linear_fwd` — that is
already handled.

### 3.4 Quantization order and device pressure during the *save* step

`_quantize_and_save()` must not hold a whole F32 model plus its Q8 copy at once.
So it follows qwen3.5's per-layer loop:

1. load `embed_tokens` + `norm` + `per_layer_inputs` from shard 1/2
2. quantize them immediately, then `device.sync()`
3. for each layer: load it, quantize it, `device.sync()`

Quantizing a layer replaces its F32 param with Q8, so the F32 copy is released at each
step. Peak resident is roughly one F32 layer + one Q8 layer.

### 3.5 What `chat()` does

```rust
let model = TextForCausalLMConfig::new().init(&config, &device);
let model = model.load_file("./model.bpk");
```

Nothing else. All the adapters (`HostCastAdapter`, `ScalarToVectorAdapter`,
`load_shards`, `rda_layer_alternation`) move into `_quantize_and_save()` where they
belong, and `main()` keeps the two-line switch qwen3.5 has.

## 4. Concrete edits

### `src/kernels.rs`
- Add `q8_block_embedding_lookup_kernel` (copy of `q8_embedding_lookup_kernel` with
  `row_width` as a runtime argument so a `[vocab, L*W]` table and a `[vocab, H]`
  embedding share one body) + the `CustomKernels` trait method and the `impl` block
  entry reading `scales` at `row * (row_width/64) + col/64`.
- Keep `q8_lm_head`, `q8_embedding_lookup`, `q8_gemv_partial_sum`, `argmax`.

### `src/text_modules.rs`
- `PerLayerInputs.forward`: replace the per-token `table.select` loop with
  `kernels::q8_block_embedding_lookup(table, input_ids)`, then reshape to
  `[B, T, num_layers, width]`. This also removes the `Vec<Row>` that held 259840 row
  references.
- Remove all `RDA_DEBUG` / `PLE_DEBUG_ISOLATED` / `PLE_SKIP` blocks.
- No change to `RaonRDA`, `RaonMLA`, `RaonMHC`, `Helmert` weights, or the chunkwise
  path — they are already correct and tested.

### `src/model.rs`
- `TextModel::forward`: use `kernels::q8_embedding_lookup(embeddings, input_ids)`
  instead of `module::embedding`, as qwen3.5.
- `TextForCausalLM::forward`: branch `seq_len == 1 → q8_lm_head`, else `matmul`.
- Remove the unused `kernels` import warning and the dead `seq_len` binding.

### `src/main.rs`
- `main()`: `_quantize_and_save();` (commented out) / `chat();` — qwen3.5's exact shape.
- `chat()`: `init` + `load_file("./model.bpk")` + tokenizer + the loop. Drop the
  `load_shards`/`quantize` calls, the meminfo prints, the pre-argmax debug block, and
  the per-step `MemAvailable` print.
- `_quantize_and_save()`: three-shard loader + per-parameter quantize + `save_file`.
- Delete `_probe_ple` and `module_embedding`.
- Keep `HostCastAdapter` / `ScalarToVectorAdapter` as load-time helpers for the shards.

### `src/text_config.rs`
- Unchanged (already correct: config matches `config.json`).

## 5. Verification

1. `cargo check --release` and `cargo test` — the four existing numeric tests must still
   pass (they do not touch the modules being changed).
2. `cargo run --release` with `_quantize_and_save()` active → expect a `model.bpk` of
   ~4.1 GiB and `Quantizing...` output with no GPU allocation error.
3. `cargo run --release` with `chat()` active → a `hello` prompt must produce coherent
   text, and `/proc/meminfo` must show the resident set staying flat.
4. Compare the decoded first sentence with the pre-refactor `PLE_SKIP=1` run to confirm
   the PLE table is being applied.

## 6. Not doing

- Restoring the chunkwise WY sweep debug modules.
- Renaming `A_log`/`dt_bias` fields (the load-time remapping stays).
- Touching the `burn`/`cubecl` versions.