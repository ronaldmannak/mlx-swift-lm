# Qwen4 token parity after the serving changes

> See the [throughput follow-up](qwen4-throughput.md) for the zero-copy fix, batched indexer and new 512K and 1M benchmarks.

This follow-up supersedes the parity findings in the [initial benchmark](qwen4-serving.md). The [raw results](qwen4-parity-results.json) include two independent timing runs per long context, controls for the grouped path, and the SHA-256 digests of the token arrays. The [original arrays](qwen4-serving-results.json) remain the reference.

**The corrected paths matched the original greedy sequences at both lengths.** The tests cover this model, hardware, prompt generator and batch schedule. They do not establish identical sampling for other prompts or a downstream accuracy score. The [current defaults](qwen4-throughput.md#current-defaults) include the corrected GDN path. Grouping is a poor choice for latency-sensitive requests on the measured workload.

## What changed

### Gated delta network (GDN)

The [batched Metal path](../Libraries/MLXLMCommon/Models/Qwen4ExpKernels.swift) originally did one sequential recurrent update inside the fused kernel. In the pinned MLX code, `mlx/backend/metal/gated_delta_update.cpp` chooses a default chunk size using the first sequence length and available hardware. In the normal configuration, `mlx/config.cpp` caches the first value for `MLX_GATED_DELTA_CHUNK`. A fresh one-token test selected 1. A long prefill on this M5 Max selected 16. The subsequent batched one-token update used the chunked kernel, whose log-domain decay has a floor of 1e-6 and a different accumulation order.

A temporary comparison on the 512K run found the first difference at batch size two. The convolution state matched, while 1,045,629 of 1,048,576 recurrent elements changed. Replaying those layer inputs with the chunked recurrence reproduced the discrepancy. A [focused regression](../Tests/MLXLMTests/Qwen4BatchDecodeTests.swift) primes the prompt path and isolates a tiny decay. The old implementation gave approximately 1.8e-35 where native MLX gave 1.0e-6.

The batch kernel now fuses convolution, normalization and gate preparation, delegates the recurrent step to `MLXFast.gatedDeltaUpdate`, then fuses output normalization and gating. No process-wide MLX settings are changed. The single-row implementation is unchanged.

### Grouped suffix prefill

Two independent controls used the same 524,288-token checkpoint, four suffixes and 48 outputs per row. Changing only the prefill computation or only admission timing caused drift.

| Prefill arithmetic | Decode admission | Changed IDs out of 192 |
| --- | --- | ---: |
| Independent suffixes | One per step | 0 |
| Padded batch | One per step | 89 |
| Independent suffixes | All at once | 96 |
| Padded batch | All at once | 77 |
| Grouped MLX evaluation, original shapes | One per step | 0 |

Padding introduces a length mask, which changes GDN dispatch. Flattening the rows also changes the matrix dimensions MLX uses to choose quantized projection kernels and split-K reductions. Starting every row at once changes the shape of every early decode step. The controls isolate the arithmetic and schedule effects as a whole. They do not quantify each projection's contribution.

The [iterator](../Libraries/MLXLMCommon/BatchTokenIterator.swift) now builds one unpadded branch per suffix, evaluates the cache updates and final logits together, and queues the results without sampling. Each resumable row joins on the same step as ordinary prefill. Cancellation, prompt snapshots and progress callbacks follow that cadence. Non-resumable models retain bulk admission. The group still shares the frozen prefix and can contain 64 readers. It gives up the earlier single padded matrix operation. A 64-reader test confirmed the grouped path actually processed all 64 rows and all 512 output IDs matched. The previous path changed 10.

### NAX sparse attention

The old four-range approach compacted the picks, computed four different online softmax states and merged them. That changed the sequence of maxima, rescalings and rounded probability–value products. FP32 partial sums did not recover the original BF16 result.

The [revised kernel](../Libraries/MLXLMCommon/Models/Qwen4ExpSparseAttention.swift) partitions only independent query–key dot products. It scatters the FP32 scores back to the original pick positions, preserving duplicates. The softmax and value accumulation then use the ordinary 256-pick blocks in order. Dispatches are capped at 512 queries, with at most 72 MiB of temporary scores per dispatch. A [random BF16 fixture](../Tests/MLXLMTests/Qwen4RangePrefillTests.swift) went from 256,982 differing values to zero out of 2,097,152. Tests also cover strided caches, invalid picks, nonaligned sizes and a partial dispatch.

## Full-model comparisons

Apple M5 Max with 128 GB unified memory. Release build of the PicoMLX fork based on `f5e2f592` with resident n-gram tables and the [same Qwen4-35B-A3B-4bit weights and workload](qwen4-serving.md#method). The shared baseline uses a single immutable prompt checkpoint and private tails. Each reader has a different 20–24 token suffix. Measurements include admission, suffix prefill, greedy generation, removal and synchronization. They exclude the common prompt, weight loading and checkpoint restore. No HTTP or MTP is involved.

The token comparisons use the same row order and 48 greedy tokens per row. Each timing run has a warm-up and three measured repetitions per mode. The second process reverses the order of the optional modes after the baseline. The table reports both process medians in run order. The Mac showed substantial run-to-run variation, including on the baseline. Compare modes within a run.

| Prefix × readers | Shared tokens/s | GDN | Grouping | GDN + grouping | Matched per mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 524,288 × 4 | 68.67 / 73.71 | 63.54 / 73.87 | 58.20 / 72.13 | 64.24 / 72.03 | 192/192 |
| 1,000,000 × 8 | 34.88 / 49.76 | 32.99 / 47.93 | 31.48 / 46.64 | 31.06 / 47.43 | 384/384 |

The additional hyper-connection and MoE switches also preserved every token when combined with GDN and grouping. All recorded warm-ups and repeats matched the previous shared baseline. Grouping makes early rows wait for the suffix work of later readers. In the second 1M run, median first-token latency was 3.15 s for shared and 5.16 s for grouping alone. Their measured peaks were 56.18 and 57.42 GiB respectively. At 32K × 8, GDN plus grouping reached 183.56 tokens/s versus 179.00 for shared, with identical outputs.

With NAX range prefill enabled, the restored 512K and 1M runs matched all 192 and 384 original IDs respectively, including when GDN and grouping were both enabled. Before the fix, slicing only the final prompt work changed 75 and 215 positions. The full 65,536-token cold comparison matched all 384 IDs, up from 186. Its single ordinary / range timings were 21.62 / 22.12 s. Since the common prefill is outside the decode clock, the decode rates above do not measure NAX performance.

## NAX prefill and cache equality

A full cold replay started at position zero with range prefill enabled, checked every serialized cache tensor against the saved ordinary prefill and continued without replacing any live layers. It compared layer types, metadata, shapes, dtypes and bytes. The checkpoint positions leave one or two chunks for the final checks.

| Saved position | Layers | Tensors | Bytes compared | Different bytes |
| ---: | ---: | ---: | ---: | ---: |
| 523,776 | 40 | 92 | 12,132,335,624 | 0 |
| 999,424 | 40 | 92 | 23,091,265,544 | 0 |

The replay finished the remaining 576 prompt tokens and matched all 384 output IDs with the three options enabled. It took about 58 minutes to reach 1M, including both checkpoint checks and some concurrent test work. This is a correctness run.

For separate timings, each arm started from a private copy of the same raw checkpoint and rebuilt its pooled indexer. One warm-up pair preceded five timed pairs with alternating order. The clock stops after the final forward and GPU evaluation. Each run also compared the raw bytes of **all 248,320 vocabulary logits at the last position of every replayed chunk**.

| Endpoint | Replayed tokens | Ordinary median | Range median | Identical logits per run |
| --- | ---: | ---: | ---: | ---: |
| 524,288 | 512 | 2.153 s | 2.175 s | 248,320/248,320 |
| 1,000,000 | 512 + 64 | 6.572 s | 6.635 s | 496,640/496,640 |

The final 64-token chunk at 1M falls below the 512-query threshold. These times measure replay near the endpoint. They do not measure the entire prompt or just the Metal kernel. The 1M ordinary run had one 19.75 s outlier. The roughly 1% median differences are smaller than the timing variation. There is no reliable long-context speedup in these results.

## Reproduce

Use the [release build instructions](qwen4-shared-prefix.md#reproduce). Run from the release products directory with `MODEL` set to the same local checkpoint. Use a new writable directory for `QWEN4_BENCH_CACHE` when generating fresh controls. Existing ordinary snapshots can be reused with the same model and prompt recipe.

```sh
B=./Qwen4PrefixBench
export QWEN4_BENCH_CACHE="$(mktemp -d)"
export QWEN4_BENCH_TOKENS=1
QWEN4_BENCH_PREPARE=1 "$B" "$MODEL" 1000000 8 48 3 shared

for modes in shared,gdn,group,gdn+group,gdn+hc+moe+group shared,gdn+hc+moe+group,gdn+group,group,gdn
do
  QWEN4_BENCH_VARIANTS="$modes" "$B" "$MODEL" 524288 4 48 3 shared
  QWEN4_BENCH_VARIANTS="$modes" "$B" "$MODEL" 1000000 8 48 3 shared
done
QWEN4_BENCH_VARIANTS=shared,gdn+group QWEN4_BENCH_RANGE=1 "$B" "$MODEL" 524288 4 48 3 shared
QWEN4_BENCH_VARIANTS=shared,gdn+group QWEN4_BENCH_RANGE=1 "$B" "$MODEL" 1000000 8 48 3 shared
QWEN4_BENCH_VARIANTS=shared,gdn+group QWEN4_BENCH_RANGE=1 QWEN4_BENCH_VERIFY_PREFIX=1 \
  "$B" "$MODEL" 1000000 8 48 1 shared
QWEN4_BENCH_COMPARE_RANGE=1 "$B" "$MODEL" 524288 1 1 5 shared
QWEN4_BENCH_COMPARE_RANGE=1 "$B" "$MODEL" 1000000 1 1 5 shared
```

The comparison-only mode skips generation. Its row and generation counts are placeholders. A variant suite checks output IDs within one process. Compare the `tokens_sha256` fields against the ordinary controls across processes when using range prefill. The saved results use the ordered token arrays in the earlier results file as the independent reference.

The selected Xcode tests passed on Apple silicon (439 Swift Testing and 38 XCTest in the fork, plus 75 PicoCore tests with this checkout). The GDN regression also passed in a separate fresh process. AI assistance was used for source review, implementation, diagnostics and measurements.
