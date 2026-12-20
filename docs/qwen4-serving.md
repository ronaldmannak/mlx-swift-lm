# Qwen4 serving experiments

> This report describes the initial implementation. The [parity follow-up](qwen4-parity.md) documents the corrected GDN, grouped prefill and NAX algorithms, their new timings and the byte-level checks. The original numbers and token IDs below are retained as controls. The [throughput follow-up](qwen4-throughput.md) covers the subsequent indexer and storage changes.

Based on `PicoMLX/mlx-swift-lm` at `f5e2f592` and companion PicoCore at `954ba4c8`. These opt-in paths extend the [shared-prefix work](qwen4-shared-prefix.md) in the PicoMLX fork. They adapt [MLX-Serve PR 1692](https://github.com/ddalcu/mlx-serve/pull/1692) to the Swift model and iterator APIs. All six options started disabled in this experiment. See the [current defaults](qwen4-throughput.md#current-defaults).

## Scope

| Swift option | What changes | Implementation reference |
| --- | --- | --- |
| `groupedPrefill` | Jointly prefill 3–64 text suffixes on the same immutable prefix. Limit a group to 8,192 padded positions and at most twice the actual token count. Project just the final valid hidden state for each row. | [Batched prefill](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/engines/mlx/batched/prefill_rows.zig) |
| `gdn` | Apply the fused gated delta network decode kernel to independent rows. Each row writes its own convolution and recurrent states. | [Qwen4 forward](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/plugins/qwen4_exp/forward.zig) |
| `hyperConnection` | Run grouped RMS normalization and stream mixing kernels for decode batches of at least eight rows. Retain MLX quantized projection order. | [Hyper-connections](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/plugins/qwen4_exp/hc_fused.zig) |
| `moe` | Select eight of 256 experts and build sorted routes plus their inverse in a single dispatch. Uses the fork’s quantized expert projections and shared gate combine. Eligible for up to 32 decode rows. | [Qwen4 decode](https://github.com/ddalcu/mlx-serve/pull/1683) |
| `rangePrefill` | Slice selected key addresses into four ranges and merge their softmax results in FP32. Restricted to NAX, BF16, 16 query heads, two KV heads, width 256, at least 32,768 keys and 512 queries, and an unsplit cache. | [QSA gather](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/plugins/qwen4_exp/qsa/gather.zig) |
| `mtpScratch` | Let a draft chain write private K/V and indexer tails while the committed history remains read-only. Available in the standalone greedy text iterator. | [MTP head](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/plugins/qwen4_exp/mtp.zig) |

The implementation uses Swift's existing scheduler, cache objects and MLX matrix operations. It does not include MLX-Serve's Zig engine, its speculative block verifier, or its custom matrix tiling. An optional `BatchTokenIterator.qwen4PrefillAdmission` callback can defer a candidate based on its peers. The caller supplies the memory budget. A row that cannot run alone fails explicitly. Cold prompts on the resumable path keep their normal chunk boundaries.

Scope the options to the task driving the **whole** batch. Never let one request change the options for other users. Keep the model, iterator and caches on their model executor.

```swift
var options = Qwen4ServingOptions()
options.groupedPrefill = true
try Qwen4ServingOptions.$current.withValue(options) {
    while let events = try iterator.next() {
        try consume(events)
    }
    iterator.synchronizeGeneration()
}
```

In the companion PicoCore checkout, pass the options to `PicoCoreConfiguration.configure` before model registration. Shared cache access requires the matching scope described in the [cache guide](qwen4-shared-prefix.md). PicoCore's normal scheduler limits remain in place. Its MTP routes are unchanged.

## Method

Apple M5 Max, 128 GB unified memory, macOS 27.2.1, Xcode 27.2, release build. Model [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) with resident n-gram tables. The synthetic prompt and distinct 20–24 token suffixes use the [same recipe](qwen4-shared-prefix.md) as the earlier comparison. This follow-up uses **shared** as the baseline. Unless stated otherwise, each mode runs one warm-up and three measured rounds in sequence so that the MLX traces stay warm. The clock includes per-request reader creation, queueing, suffix prefill, greedy decode, removal and synchronization. Common prefix preparation and weight loading are separate.

Throughput is the median of the output token count divided by batch wall time. First-token latency is the median over all requests in the measured rounds. Peak memory is the maximum MLX allocation peak in GiB, including the model and checkpoint. A group's admission schedule can change both throughput and queueing. Timings are machine-specific.

The batched long runs evaluate the actual prefix in chunks of 512. The benchmark saves each layer's raw cache just before the endpoint at 523,776 and 999,424 positions, restores those layers, rebuilds pooled indexer keys and runs the remaining 512 or 576 prompt tokens. This keeps the checkpoint identical across variants. The optional cache directory is for this fixed synthetic benchmark only. Use a fresh directory after changing model files or prompt generation.

A greedy mismatch counts positions with different token IDs. One early difference can affect many later tokens. Exact output on this workload does not prove identical logits, sampling behavior, or task accuracy. Slicing attention changes floating-point reduction order. Tests include an independent FP32 comparison for selected queries.

## Results

**Initial results before the parity and throughput fixes.** The shared-prefix cache itself gave the largest repeatable gain while preserving tokens at equal batch shapes. Hyper-connections and route packing also preserved all the tested greedy outputs, with smaller and less consistent speed gains.

[Measurements and token IDs](qwen4-serving-results.json) include the warm-ups, measured rounds, ordered token arrays indexed by SHA-256, repeat runs, and flags. Times below use the runs after the million-token prefill process exited. Two preliminary runs, `batch32` and `long512`, took place while that process was paused and held memory. Their timing was slower and much more variable. Every common mode's output digest matched its later run.

### Ordinary versus shared cache

These paired comparisons used file-backed n-gram tables **on both sides** for memory headroom. The allocator figures exclude OS file caching. They alternate order each round. No optional serving kernels or MTP were enabled.

| Prefix × requests | Ordinary → shared tokens/s | Speedup | First token ms | Peak GiB | Matched token IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 524,288 × 4 | 18.09 → 74.55 | 4.12× | 3,724 → 932 | 82.52 → 32.65 | 192/192 |
| 1,000,000 × 2 | 10.96 → 39.51 | 3.60× | 3,983 → 1,209 | 92.02 → 45.03 | 96/96 |

Eight ordinary BF16 histories at one million tokens would require about 153 GiB just for their K/V arrays. This exceeds the Mac's 128 GB. The eight-request results below compare against the existing shared implementation.

Running each request separately with resident tables also gave exact ordinary versus shared parity at both lengths, across 192 and 384 IDs respectively. Batch size matters. Comparing the single-request outputs with the progressively admitted shared batch changed 140/192 positions at 512K and 124/384 at 1M. A serial control alone would have attributed those differences to the cache layout. Timings and token parity should always be compared at the same concurrency and admission policy.

### Additional serving paths

These runs used resident n-gram tables. Each change count compares a single deterministic output against that run's shared baseline. Every warm-up and measured repeat within each mode agreed. The benchmark returned `variantDrift` for each suite containing a differing output after writing the records. The table calls the combination of GDN, hyper-connections, MoE and grouped prefill “All four”. MTP and range prefill were tested separately.

| Prefix × requests | Option | Tokens/s | First token ms | Peak GiB | Changed IDs |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,097 × 64 | Shared | 103.51 | 2,410 | 30.14 | — |
| | Grouped prefill | 80.72 | 3,895 | 35.73 | 10/512 |
| 32,768 × 8 | Shared | 176.61 | 324 | 30.73 | — |
| | GDN | 185.38 | 320 | 30.73 | 232/384 |
| | Hyper-connections | 178.27 | 322 | 30.73 | 0/384 |
| | MoE | 180.79 | 319 | 30.73 | 0/384 |
| | Hyper-connections + MoE | 183.74 | 317 | 30.73 | 0/384 |
| | Grouped prefill | 205.81 | 244 | 31.42 | 196/384 |
| | All four | 229.35 | 233 | 31.42 | 233/384 |
| 524,288 × 4 | Shared | 79.48 | 824 | 43.38 | — |
| | MoE | 77.58 | 854 | 43.38 | 0/192 |
| | GDN | 78.96 | 885 | 43.38 | 92/192 |
| | Grouped prefill | 68.17 | 1,368 | 46.06 | 77/192 |
| | All four | 69.01 | 1,423 | 46.06 | 77/192 |
| 1,000,000 × 8 | Shared | 50.12 | 3,149 | 56.08 | — |
| | Hyper-connections + MoE | 50.87 | 3,079 | 56.17 | 0/384 |
| | GDN + hyper-connections + MoE | 51.91 | 3,056 | 56.10 | 198/384 |
| | Grouped prefill | 48.49 | 4,881 | 68.44 | 150/384 |
| | All four | 49.70 | 4,828 | 68.44 | 158/384 |

The 64-reader trial used eight outputs per row. All other batched runs used 48. At four requests the hyper-connection kernel is ineligible. Grouped prefill changes when each row starts decoding and which rows are batched together. GDN also changed the real model's output when tested on its own, despite exact kernel fixture tests. We have not established the source of the numerical difference. The small hyper-connection and MoE improvement at 1M repeated at 48.48 → 49.61 tokens/s in a separate process. There are too few runs to treat this as a reliable speedup across workloads.

### Range-sliced prefill

The comparison uses the full prompt at 64K and only the final forward work at the two checkpoint lengths. Each time is one observation per configuration and includes first-use costs. Checkpoint replay includes rebuilding pooled indexer keys. These are not full cold prefill rates for the long histories. At 1M the last 64-token chunk is below the range kernel threshold.

| Prefix | Work measured | Ordinary → range seconds | Changed IDs |
| --- | --- | ---: | ---: |
| 65,536 | 65,536 tokens | 21.608 → 22.338 | 198/384 |
| 524,288 | 512 tokens | 1.466 → 1.403 | 75/192 |
| 1,000,000 | 576 tokens | 4.431 → 4.381 | 215/384 |

A range run on its own checks repeatability. The differences here compare the recorded IDs across processes (`range64` against `cold64`, `range512` against `long512b`, and `range1` against `long1b`). The data does not justify enabling this path for parity-sensitive traffic.

### Multi-token prediction

The target uses the same 4-bit weights as above. Its checkpoint omits the optional head tensors. The benchmark loads the `mtp.*` tensors from [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1) separately, using that checkpoint's quantization and zero-centered normalization weights. The head consumes the pre-mixer target stream at each position paired with the next token. RoPE starts at one for both attention and pooled indexer keys.

Each measured round times ten four-token proposals from the same committed history, with scratch off and on in alternating order. Memory is the maximum increase over active MLX bytes immediately before the ten chains. Each branch separately verifies 48 greedy outputs against the target-only Swift iterator. The verifier evaluates target tokens sequentially. The acceptance count is diagnostic and may include proposals beyond the 48-token cut. The synthetic prompts can produce repetitive continuations. These measurements isolate draft work and do not establish end-to-end speculative decoding throughput.

| Prefix | Ordinary → scratch ms/chain | Peak extra MiB | Accepted / proposed | Matched verified IDs |
| --- | ---: | ---: | ---: | ---: |
| 32,768 | 4.90 → 4.89 | 217.92 → 153.94 | 37/48 | 48/48 |
| 524,288 | 73.74 → 77.85 | 3,220.78 → 2,200.83 | 38/48 | 48/48 |
| 1,000,000 | 173.60 → 199.71 | 6,001.73 → 4,181.60 | 40/44 | 48/48 |

Every scratch proposal matched the ordinary draft. At 1M, scratch reduced peak temporary memory by 1.78 GiB and increased median time per chain by 15%. For the long comparison, a separate paired prefill advanced the target and the head together, branching from 523,776 and 999,936 positions before the final 512 and 64 tokens respectively. Each branch used an independent target-only continuation for verification. No head history was inferred from the target-only checkpoint.

## Validation

The release benchmark built with Xcode. The selected fork tests passed (436 Swift Testing and 38 XCTest), as did 75 companion PicoCore tests against the local fork. The in-place cache buffer test intermittently saw an extra allocation under load. The test model now waits for Metal completion before recording buffer addresses. The pointer equality check and production prefill pipeline are unchanged.

AI assistance was used to implement and test these paths, inspect the upstream source, and prepare this report.

## Reproduce

Use the [release build instructions](qwen4-shared-prefix.md#reproduce) and run from its products directory. Set `MODEL` to the local target and `HEAD` to the local MTP checkpoint directory. The cache and profiling files need writable storage. Keep at least 40 GiB free for the two snapshots. The largest paired runs need substantial unified memory.

```sh
export QWEN4_BENCH_CACHE="$(mktemp -d)"
export QWEN4_BENCH_TOKENS=1
B=./Qwen4PrefixBench
QWEN4_BENCH_PREPARE=1 "$B" "$MODEL" 1000000 8 48 3 shared

QWEN4_BENCH_FILE_BACKED=1 "$B" "$MODEL" 524288 4 48 3 both
QWEN4_BENCH_FILE_BACKED=1 "$B" "$MODEL" 1000000 2 48 3 both
QWEN4_BENCH_SERIAL=1 "$B" "$MODEL" 524288 4 48 1 both
QWEN4_BENCH_SERIAL=1 "$B" "$MODEL" 1000000 8 48 1 both

QWEN4_BENCH_VARIANTS=shared,group "$B" "$MODEL" 4097 64 8 3 shared
QWEN4_BENCH_VARIANTS=shared,gdn,hc,moe,group,gdn+hc+moe,hc+moe,gdn+hc+moe+group \
  "$B" "$MODEL" 32768 8 48 3 shared
QWEN4_BENCH_VARIANTS=shared,moe,gdn,group,gdn+hc+moe+group \
  "$B" "$MODEL" 524288 4 48 3 shared
QWEN4_BENCH_VARIANTS=shared,hc+moe,gdn+hc+moe,group,gdn+hc+moe+group \
  "$B" "$MODEL" 1000000 8 48 3 shared
QWEN4_BENCH_VARIANTS=shared,hc+moe "$B" "$MODEL" 1000000 8 48 3 shared

for range in 0 1
do
  QWEN4_BENCH_RANGE="$range" "$B" "$MODEL" 65536 8 48 1 shared
  QWEN4_BENCH_RANGE="$range" "$B" "$MODEL" 524288 4 48 1 shared
  QWEN4_BENCH_RANGE="$range" "$B" "$MODEL" 1000000 8 48 1 shared
done
QWEN4_BENCH_MTP="$HEAD" "$B" "$MODEL" 32768 1 48 3 shared
QWEN4_BENCH_MTP="$HEAD" QWEN4_BENCH_MTP_SWEEP=1 "$B" "$MODEL" 1000000 1 48 3 shared
```

A variant suite exits with a nonzero status on any changed token or inconsistent repeat after logging all modes. Run those lines individually if the shell uses `set -e`. A serial control compares one pass per cache. For cross-process comparisons, use the SHA-256 digest of the ordered output rows or compare the warm-up's `tokens` arrays directly. The MTP sweep builds a fresh paired history because the ordinary snapshots lack the hidden streams needed for the head.

MLX-Serve's [published benchmarks](https://github.com/ddalcu/mlx-serve/pull/1692) use different model weights, prompts and scheduling. Their MTP-enabled wall rates and summed per-request decode rates measure different workloads from this direct Swift iterator benchmark.
