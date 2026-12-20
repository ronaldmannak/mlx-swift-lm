# Qwen4 long-context throughput

The [previous parity checks](qwen4-parity.md) used the existing shared cache as the baseline. They measured the extra GDN, grouped prefill and range switches. The largest gains in [MLX-Serve's benchmark](https://github.com/ddalcu/mlx-serve/pull/1692) include switching from copied histories to shared prefixes. Our earlier [matched comparison](qwen4-serving.md#ordinary-versus-shared-cache) already showed 4.12× at 524,288 × 4 and 3.60× at 1,000,000 × 2 from that change alone.

## Where the remaining time went

I checked MLX-Serve at `feba4997d1b185f5912ee3e48389980e669712a2`, including several paths that were already in the baseline for PR 1692.

- [Batched indexer](https://github.com/ddalcu/mlx-serve/blob/feba4997d1b185f5912ee3e48389980e669712a2/src/plugins/qwen4_exp/qsa/indexer.zig#L646-L727) and [score kernel](https://github.com/ddalcu/mlx-serve/blob/feba4997d1b185f5912ee3e48389980e669712a2/src/plugins/qwen4_exp/kernels/qsa_score_slots.metal). MLX-Serve groups up to 12 readers for scoring. Swift ran separate projections of every query against the same large bank. The [Swift change](../Libraries/MLXLMCommon/Models/Qwen4Exp.swift) batches the four query heads of 2–16 readers into one FP32 matrix multiply over the common bank. Tails keep their own block boundaries. Different banks, images, training, incompatible shapes and oversized score matrices use the existing path.
- [Block selection](https://github.com/ddalcu/mlx-serve/blob/feba4997d1b185f5912ee3e48389980e669712a2/src/sdk/blocks/attention/sparse_block/select.zig#L23-L49). In the pinned MLX backend (`mlx-swift` at `7687713`, `backend/metal/sort.cpp`), the fast edge path in `ArgPartition` handles up to 64 winners. Qwen4 wants 512. The prior code sorted every block for each query in ten layers. The [new Metal selector](../Libraries/MLXLMCommon/Models/Qwen4TopBlocks.swift) filters tiles using radix histograms. It preserves original indices on ties, then stable-sorts at most 2,048 candidates into Swift's score order. MLX-Serve emits in index order. Changing the accumulation order risks numerical drift.
- Prefix access. A diagnostic run that synchronized between operations showed far more time spent accessing the cache than selecting the blocks. The timings were distorted by those synchronizations, so the diagnostic is excluded from throughput. In the pinned Swift binding, `MLXArray+Indexing.swift` implements a lone integer subscript using an array-valued `take`. In `mlx/ops.cpp` that becomes a gather. Selecting row zero of both singleton BF16 banks could copy 2,048,000,000 bytes per layer at 1M. Squeezing the batch axis retains both buffers and their strides. The [regression test](../Tests/MLXLMTests/Qwen4SplitAttentionTests.swift) checks physical buffer reuse. The batched gather now shares each selected address across eight elements for width 256. Row removal reads Int32 indices directly.
- [Memory residency](https://github.com/ddalcu/mlx-serve/blob/feba4997d1b185f5912ee3e48389980e669712a2/src/mlx/ffi.zig#L966-L998). MLX-Serve manages a wired budget. The original standalone Swift harness left it unset. The benchmark can now use a scoped MLX ticket and a separate allocator cache limit. These are process settings in the benchmark only. PicoCore has its own admission and memory policy.

## Confirmation run

On this M5 Max with 128 GB, the fork reached both of MLX-Serve's published aggregate wall-clock rates. This is a comparison to published targets. [MLX-Serve PR 1692](https://github.com/ddalcu/mlx-serve/pull/1692) used the oQ4e-mtp checkpoint, a diverse corpus and a server with MTP enabled. Its 1M result was a capacity demonstration with 7.45M effective tokens across eight readers. The Swift harness uses the [original 4-bit model and synthetic prompts](qwen4-serving.md#method), a direct iterator and ordinary greedy decoding. These differences prevent ranking the two engines.

The following results compare the **same new release binary** with identical runtime settings and a warmed shared prefix. Both modes include the view and gather fixes. A is shared with all serving options off. B adds batched scoring, stable selection, GDN, hyper-connections and MoE. Hyper-connections require eight rows. Grouped suffix prefill, range prefill and MTP stayed off. Each reader generated 48 tokens after a distinct 20–24 token suffix. Timing covers reader creation, admission, suffix prefill, decoding, removal and synchronization. It excludes loading the weights, restoring the cache and preparing the common prompt. Each rate divides total generated tokens by elapsed batch time.

| Actual prefix × readers | A tokens/s | B tokens/s | Speedup | Published wall tokens/s | Matched IDs per B run |
| --- | ---: | ---: | ---: | ---: | ---: |
| 524,288 × 4 | 127.04 | 174.71 | 1.38× | 169.5 | 192/192 |
| 1,000,000 × 8 | 109.99 | 209.95 | 1.91× | 187.4 | 384/384 |

| Prefix | Median first token A → B | Median last reader’s first token A → B | Peak MLX GiB A → B | B measured range in tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 524,288 | 224.0 → 188.6 ms | 295.8 → 244.2 ms | 42.39 → 42.22 | 174.11–175.39 |
| 1,000,000 | 522.5 → 371.2 ms | 905.0 → 609.0 ms | 54.13 → 53.85 | 208.80–210.18 |

Each context ran A, B, B, A in one process. Each group included a warm-up and three timed rounds. Rates are medians of six timed rounds per mode. First-token medians pool the requests in those rounds. We used 52 GiB (512K) and 64 GiB (1M) MLX wired tickets, a 4 GiB allocator cache limit, a 4,096 MB Metal command buffer threshold, 128 operations per buffer and a 1,000 ms residency refresh. These process settings were held constant between A and B. They were chosen after exploratory runs. An earlier independent process with the same settings measured 173.27 and 201.76 tokens/s for B.

With the default benchmark runtime settings and only the two indexer options enabled, four alternating pairs gave 113.28 → 152.06 tokens/s (512K) and 91.03 → 168.76 (1M). The final results include both runtime tuning and the earlier decode switches. The comparisons cannot attribute the whole improvement to any single setting. The previous benchmark also had Xcode coverage counters enabled.

## Verification and limitations

The [machine-readable results](qwen4-throughput-results.json) include exploratory runs, timings, peak allocations, digests and separate logit checks. The confirmation runs are `verify512` and `verify1`. The four-pair comparisons are `lean512` and `lean1`. Earlier instrumented runs with concurrent GPU jobs varied dramatically. They are retained separately. We sampled the presence of Python and XCTest Metal clients about once per second in the final runs. None appeared in 25 checks at 512K or 47 at 1M during confirmation. Other activity on a shared Mac remains possible.

All 189 recorded 48-token batch trials, including warm-ups, matched the respective [original token arrays](qwen4-serving-results.json) from `long512b` and `long1b` in row order. Each recorded warm-up array was compared directly. Each round's digest was checked against SHA-256 of the original array. The original ordinary snapshots cover 523,776 and 999,424 tokens. Restoring them and processing the final 512 or 576 tokens exercises the actual long histories. These warm comparisons do not time a complete cold prefill.

In an additional test, ordinary prefill and range prefill with the new selector replayed the last chunks from independent copies of those snapshots. All 248,320 last-position vocabulary logits matched bit for bit at 524,288, 999,936 and 1,000,000 tokens, including the [earlier saved hashes](qwen4-parity-results.json). Each comparison had one warm-up pair and two measured pairs. These were correctness checks under load. They give no evidence about general task accuracy, other inputs, stochastic sampling or equivalence to a different model checkpoint.

Xcode passed 445 Swift Testing tests and 38 XCTest cases in the fork, plus 75 tests in the companion PicoCore workspace. These are targeted suites. The repository formatter passed.

## Current defaults

`Qwen4ServingOptions()` and the initial task-local value select B for decode and [NAX scoring](#nax-prefill-scoring) for eligible prefills. The five switches measured above are `batchedIndexer`, `fastBlockSelection`, `gdn`, `hyperConnection` and `moe`. Each path checks the input shape and hardware it supports. Grouped suffix prefill, NAX range prefill and MTP scratch remain opt-in. The shared-cache view and gather changes apply to both modes.

Use `Qwen4ServingOptions.disabled` for the reference kernels. In PicoCore, pass it as `qwen4ServingOptions` when configuring the host, before loading Qwen4 runners. In a direct iterator, scope it to the whole batch.

```swift
try Qwen4ServingOptions.$current.withValue(.disabled) {
    while let events = try iterator.next() {
        try consume(events)
    }
    iterator.synchronizeGeneration()
}
```

[Shared prompt snapshots](qwen4-shared-prefix.md) have a separate control. Request a prompt snapshot for each row you intend to keep. Setting `iterator.shareQwen4PromptCaches = false` disables promotion of those snapshots. The fork never decides who may read a checkpoint.

## Reproducing the measurements

Use the same model and Metal toolchain as the [previous benchmark](qwen4-serving.md#method). The product in this run was compiled without source coverage counters. The instrumented executable had `__llvm_prf_cnts`, `__llvm_covfun` and `__llvm_covmap` sections. The measured build had none of these.

```sh
BUILD="$(mktemp -d)"
xcodebuild build -scheme Qwen4PrefixBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$BUILD" \
  -skipPackagePluginValidation -skipMacroValidation \
  CLANG_ENABLE_CODE_COVERAGE=NO ENABLE_CODE_COVERAGE=NO
cd "$BUILD/Build/Products/Release"
export QWEN4_BENCH_TOKENS=1
B=./Qwen4PrefixBench

# Set MODEL to the local weights. A fresh cache needs roughly 33 GiB of disk space.
# Skip preparation when reusing the original ordinary snapshots for the same model.
export QWEN4_BENCH_CACHE="$(mktemp -d)"
QWEN4_BENCH_PREPARE=1 "$B" "$MODEL" 1000000 8 48 3 shared

ref512=b004e38b3b51b84cf1d2a0ad52e98b3fddcac9ef74039cef8a832acdcef8ffbb
ref1m=41a2dc282a274cc5337e206bd3b9d9ffa4b07e9be2cc01536518a91875d1217f
modes=shared,default,default,shared
(
  export MLX_MAX_MB_PER_BUFFER=4096 MLX_MAX_OPS_PER_BUFFER=128
  export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000
  export QWEN4_BENCH_CACHE_MB=4096 QWEN4_BENCH_VARIANTS="$modes"
  QWEN4_BENCH_WIRED_GIB=52 QWEN4_BENCH_EXPECT_SHA256="$ref512" \
    "$B" "$MODEL" 524288 4 48 3 shared
  QWEN4_BENCH_WIRED_GIB=64 QWEN4_BENCH_EXPECT_SHA256="$ref1m" \
    "$B" "$MODEL" 1000000 8 48 3 shared
)

# Default runtime settings, alternating the indexer-only comparison each round.
(
  export QWEN4_BENCH_ALTERNATE=1 QWEN4_BENCH_VARIANTS=shared,index+select
  QWEN4_BENCH_EXPECT_SHA256="$ref512" "$B" "$MODEL" 524288 4 48 4 shared
  QWEN4_BENCH_EXPECT_SHA256="$ref1m" "$B" "$MODEL" 1000000 8 48 4 shared
)

# Compare the last-position logits of the final prompt chunks, without generation.
QWEN4_BENCH_COMPARE_RANGE=1 QWEN4_BENCH_COMPARE_SELECT=1 "$B" "$MODEL" 524288 1 1 2 shared
QWEN4_BENCH_COMPARE_RANGE=1 QWEN4_BENCH_COMPARE_SELECT=1 "$B" "$MODEL" 1000000 1 1 2 shared
```

The benchmark's digest check is specific to this checkpoint, synthetic prompt, batch order and generation length. A changed warm-up or timed round makes it exit with a failure. The recorded wired limits and MLX encoder settings are experiments for this 128 GB Mac. No process-wide settings are changed by the library. Account for other applications and available working set before using a wired ticket.

## NAX prefill scoring

The December 14 change adapts [oMLX #6050](https://github.com/jundot/omlx/pull/6050) to the [Qwen4 block indexer](../Libraries/MLXLMCommon/Models/Qwen4Exp.swift). The [Metal scorer](../Libraries/MLXLMCommon/Models/Qwen4ExpSparseAttention.swift) reads BF16 inputs, accumulates dot products in FP32, applies ReLU to each head, then sums, scales and masks in the kernel. Writing one FP32 score per block lets the same 128 MiB per-tensor cap cover four times as many query rows. The stable selector still decides which blocks win.

`Qwen4ServingOptions().naxPrefillScoring` defaults to true. Eligibility requires inference on an MLX tensor-ops GPU and supported OS, one sequence, at least 32 input queries, four BF16 heads of width 128, four tokens per block and the default TF32 setting or `MLX_ENABLE_TF32=1`. A final slice of an eligible chunk can be smaller. The scorer accepts a single bank or [a shared text prefix and private continuation](qwen4-cached-prefill.md). The split path requires a prefix widened from BF16 and at least 64 complete blocks per segment. Decode and unsupported inputs keep the previous scorer. To isolate this change, set only `naxPrefillScoring` to false in the baseline. The independent `rangePrefill` option remains off.

Use the Release build and variables above to compare raw last-position logits, with one warm-up pair and one reversed pair. At 32K and 128K the comparison starts at position zero. At 512K and 1M it replays the final chunks if the ordinary snapshots are available. Inspect `from` to confirm the start position. On unsupported hardware both modes can use the fallback.

```sh
for n in 32768 131072 524288 1000000; do
  QWEN4_BENCH_COMPARE_SCORING=1 "$B" "$MODEL" "$n" 1 48 1 shared
done
```

For the [standalone scorer and selection benchmark](../Benchmarks/Qwen4IndexerBench/main.swift), set `LM` to the fork root, `P` to the Xcode Release products directory and `CHECKOUTS` to the corresponding Swift package checkouts. Compile against the same MLX objects and Metal bundle. The check compares 512 ordered block IDs per row for the last 512 queries and verifies the one-row tail. The timed rows give context length, trial, NAX flag and milliseconds. This benchmark excludes the rest of the model.

```sh
C="$LM/Libraries/MLXLMCommon"
swiftc -O -package-name MLXLM -target arm64-apple-macos15.0 \
  -I "$P" -I "$CHECKOUTS/mlx-swift/Source/Cmlx/include" \
  -I "$CHECKOUTS/swift-numerics/Sources/_NumericsShims/include" \
  "$LM/Benchmarks/Qwen4IndexerBench/main.swift" "$C/Qwen4ServingOptions.swift" \
  "$C/Models/Qwen4ExpSparseAttention.swift" "$C/Models/Qwen4TopBlocks.swift" \
  "$P"/{MLX,Cmlx,Numerics,RealModule,ComplexModule,_NumericsShims}.o \
  -lc++ -framework Metal -framework Accelerate -o "$P/ScoreBench"
(cd "$P" && ./ScoreBench)
```

AI assistance was used to review MLX-Serve and the pinned MLX sources, write the Swift and Metal changes, and run the comparisons.
