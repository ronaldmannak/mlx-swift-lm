# Native ID readback experiment

A host read waits for the tensor. If the requested type differs, MLX Swift
also calls `asType` before `asArray` (mlx-swift 73d2b967, MLXArray+Bytes.swift).
Native MLX returns UInt32 from both argmax and argpartition. Swift Int has
MLX dtype int64. Read 32-bit IDs directly and widen on the host. This
retains the synchronization and can avoid a conversion in the GPU graph.
The extra Swift mapping can also cost time.

## December 30 source audit

The scan counted non-comment lines matching
`\.(?:item|asArray|asData)\(|\b(?:eval|synchronize)\(` in Swift sources.
It skips lines beginning with `//` after trimming whitespace. One line may
contain multiple calls. This is a text search for review candidates. It
includes unrelated APIs and misses indirect or multiline calls.

| Snapshot | Scope | Swift files | Files with matches | Matching lines |
|---|---|---:|---:|---:|
| mlx-swift-lm a1f6e70c | Libraries | 512 | 139 | 449 |
| PicoCore 51d7fde4 | Sources | 390 | 52 | 132 |
| mlx-swift 73d2b967 | Source/MLX* | 76 | 7 | 28 |

## Selected paths

| Location | Why compare | Semantics to preserve |
|---|---|---|
| HyV4FlashExpertPlan | The gate returns argpartition indices. The reader requests Swift Int. | Expert IDs, bounds checks, finish order and cache hits |
| NemotronHExpertPages | Partial banks ask for signed IDs after unsigned selection. | Sorted and unsorted order, duplicates, signed conversion |
| OrderedDFlash2Acceptance | Multi-row argmax winners are UInt32. | First correction, bonus and accepted prefix |
| NemoChonkMTP | Initial and batched bonus tokens can already be Int32. | Token IDs and pending-row order |
| PromptCopyTokenIterator | The sampler determines the dtype. | Keep fallback for other types and identical copy acceptance |
| BlockDiffusionTokenIterator | The final canvas often contains Int32. | Flatten order and all commit boundaries |

The regular batch iterator already converts samples to Int32 before submission.
The existing DeepSeek and Nano readers have native branches. The Qwen4
partial-cache path has an independent experiment in #400. Integer scalar
`item` has specialized handling in MLXArray.swift. Keep explicit waits before
bank reuse, pending-work completion and cache retirement. This change does
not remove a single required wait.

## Compare on Apple silicon

Build the same revision twice in separate DerivedData directories. The
baseline has no extra flag. Set the following across all Swift package targets
for the experimental build.

```sh
xcodebuild test -scheme mlx-swift-lm-Package -destination 'platform=macOS' \
  'OTHER_SWIFT_FLAGS=$(inherited) -DMLX_LM_NATIVE_ID_READBACK' \
  -only-testing:MLXLMTests/HostIDReadbackTests \
  -only-testing:MLXLMTests/HyV4FlashTests \
  -only-testing:MLXLMTests/NemotronHTests \
  -only-testing:MLXLMTests/DFlashReplayTests \
  -only-testing:MLXLMTests/NemoChonkTests \
  -only-testing:MLXLMTests/PromptCopyTokenIteratorTests
```

Check discovery and run the full suite before adoption. Time Release builds
without tracing, using the same prompts and model revision in both orders.
Start with HyV4 and Nemotron-H partial banks. Reject different greedy IDs,
route statistics, cache grants, evictions or acceptance counts. Check a
separate Metal trace to see which conversions disappeared. A saved cast
may not improve end-to-end throughput. No speedup has been measured.
