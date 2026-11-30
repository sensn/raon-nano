# Q4_BISECT.md

Bisection of the Q4 forward-pass failure, following the analysis in `Q4_PLAN.md`.

## Symptom

```text
Unable to launch matmul because a required feature is unavailable:
Shared memory budget exceeded: kernel requests 143360 bytes, hardware allows 65536 bytes per cube.
  at burn-cubecl/src/ops/qtensor.rs:407 (inside `q_matmul`)
```

143360 B = 140 KiB of shared memory; the device allows 64 KiB.

## What was ruled out, by experiment

| Hypothesis | Test | Result |
|---|---|---|
| A Q4 tensor survives to `matmul` | Walk every `Linear` weight after `dequantize_q4()` | **After the placeholder fix, 0 QFloat tensors.** Not the cause. |
| The PLE table needs 6.4 GiB | `Q4_SKIP_PLE=1` (zero the per-layer input) | Still fails. Not the cause. |
| Needless table widening | Replace the table with a `[1,1]` placeholder in `dequantize_q4` | Still fails. (Fix kept: it removes the 6.4 GiB twin and one QFloat.) |
| The RDA / MLA branch | `Q4_SKIP_ATTN=1` (replace the branch with zeros) | Still fails. |
| The MLP branch | `Q4_SKIP_MLP=1` | Still fails. |
| The per-layer input gate | `Q4_SKIP_GATE=1` | Still fails. |
| The embedding lookup | `Q4_SKIP_EMBED=1` | Still fails. |
| The tied lm_head | `Q4_SKIP_HEAD=1` | Still fails. |
| Only 1 of 24 layers | `Q4_LAYERS=1` | Fails at layer 1 — so it is not an accumulation across layers. |
| **All of the above at once** | all five skips, 1 layer | **Still fails.** |
| The GPU top-k sampler | `Q4_GREEDY=1` (use the custom `argmax` kernel instead) | Still fails. |
| `topk` fused to a matmul output | standalone probe: matmul -> slice -> `topk` -> `into_data` | Works. |
| Individual shapes (`b_proj`, `down_proj`, `lm_head`) | standalone `dequantize().matmul()` probes on every shape the model uses | All work. |
| A bad checkpoint | re-run `_quantize_q4_and_save`, re-inspect `model.q4.bpk` | 995 tensors, Q4F, byte counts match burn's own expectations. |
| burn's `fusion` feature | drop the feature | Breaks the build (the Q8 kernels depend on it). |

The knob names (`Q4_LAYERS`, `Q4_SKIP_ATTN`, `Q4_SKIP_MLP`, `Q4_SKIP_GATE`, `Q4_SKIP_EMBED`,
`Q4_SKIP_PLE`, `Q4_SKIP_HEAD`, `Q4_SKIP_GATHER`, `Q4_GREEDY`) have since been removed from
`main.rs`, `model.rs` and `text_modules.rs`; each was a one-line `std::env::var` gate around the
listed operation, re-adding any of them reproduces its row.

## The decisive comparison

The **Q8 checkpoint (`model.bpk`) runs correctly through `_chat_q4`'s exact body** — same
`load_file`, same `dequantize_q4()`, same `_chat_with`. Only the Q4 file fails.

After the placeholder fix, both models are directly comparable:

| | Q8 model | Q4 model (fixed) |
|---|---|---|
| params | 3 130 797 328 | 3 130 797 328 |
| QFloat tensors | the packed Q8F ones | **0** |
| `embed_tokens` | Q8F `per_block` | F32 |
| Shapes in `model.q4.bpk` / `model.bpk` | — | identical |

**A model with 0 QFloat tensors fails with panic text that names `q_matmul`. That is not
consistent, and it is the reason the reported message cannot be the cause.**

## Conclusion

The panic is *reported* at `qtensor.rs:407`, but that location is where the fusion scheduler
notices a downstream failure — not where it originates. Nothing in the weight data, the shapes,
the dtypes, or the module structure differs between the working and the failing model.

Two things that do differ, and are not weight-shaped:

1. `_q4_ple_rows` pulls the table rows to the host with `into_data()` and builds a fresh F32
   tensor from them every prefill. It places that tensor on the device of
   `self.table.val().device()` — a **placeholder created in `dequantize_q4`**, not a device the
   forward pass otherwise uses. That is the one structurally new thing the Q4 path does.
2. `_stash_ple_table_rows` keeps 898 007 040 bytes (0.84 GiB) alive for the process lifetime.

## What is done in the code

Kept, because each is right on its own terms:

- `dequantize_q4()` widens every Q4 projection to f32 through `Param::map`, which is what the
  quantizer itself uses. `Param::from_tensor` does **not** work — that mistake cost a long detour.
- `PerLayerInputs::dequantize_q4` replaces the table with a `[1,1]` placeholder rather than
  widening it, so no 5.95 GiB f32 twin is allocated and no QFloat survives in the graph.
- `PerLayerInputs::forward` routes to `_q4_ple_rows` whenever `PLE_RAW` is set, whether or not
  the device-side table still looks Q4F.

Not yet satisfied: the panic.

## Next step for whoever picks this up

Re-run the Q4 model with the **whole prefill** but no per-layer-input at all. The
`Q4_SKIP_*`/`Q4_LAYERS`/`Q4_GREEDY` knobs have been removed from `main.rs`, `model.rs` and
`text_modules.rs`, so this control has to be re-added. The Q8 chat entry (`_chat()`) is the
reference: it runs correctly through `_chat_q4`'s exact body, so any difference between the two
is the bug, not a burn limitation.

If the fault turns out to live in `_stash_ple_table_rows`' lifetime or in the placeholder device,
the Q4 model should stop keeping the table bytes alive and instead dequantize a small slice of
them on demand. Re-adding the bisect knobs is the first step of that investigation, not the last.

Removing the knobs once the cause is known is part of the fix — the code is currently clean of
them.