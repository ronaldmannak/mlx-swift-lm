# Qwen4 cached conversation prefill on M5 Max

The [NAX indexer](../Libraries/MLXLMCommon/Models/Qwen4ExpSparseAttention.swift) can now score a frozen conversation prefix and its private continuation together. Each key load reads the correct bank, including tiles that straddle the split. Both banks retain their logical block indices. The kernel accumulates in FP32, applies the causal mask and sends a single score matrix to the existing stable top-512 selector. No full prefix copy or second persistent bank is needed.

[Eligibility](../Libraries/MLXLMCommon/Models/Qwen4Exp.swift) follows the [single-bank path](qwen4-throughput.md#nax-prefill-scoring). For a split, the checkpoint must hold text keys widened exactly from BF16 to FP32 and the new keys must be BF16. This lets Metal recover the same BF16 inputs as the original projections. Each segment needs at least 64 complete blocks. Narrow products, decode and unsupported configurations use the existing scorer. Set only `naxPrefillScoring` to false to turn off both NAX indexer paths.

For a growing transcript that includes the previous reply on each turn, see
[incremental conversation prefill](qwen4-incremental.md).

## Results

At one million cached tokens, adding 8,192 new tokens took **4.04 s** with NAX and **11.98 s** with the baseline. Peak MLX allocations fell by 1.18 GiB. The benefit increased with the length of the cached history. The gains at 32K were small and variable.

The table shows the complete second grid. Each arrow runs from baseline to NAX. Time to first token (TTFT) includes prefill. Only the new tokens count toward throughput.

| Cached tokens | New tokens | Baseline ms | NAX ms | Speedup | New tokens/s | TTFT ms | Peak MLX GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 512 | 176.1 | 168.2 | 1.05× | 2,908 → 3,044 | 189.4 → 179.1 | 30.94 → 30.85 |
| 32,768 | 1,024 | 335.8 | 323.6 | 1.04× | 3,049 → 3,164 | 347.8 → 336.6 | 30.95 → 30.87 |
| 32,768 | 2,048 | 655.4 | 634.5 | 1.03× | 3,125 → 3,228 | 667.2 → 647.5 | 30.98 → 30.89 |
| 32,768 | 4,096 | 1,304.6 | 1,279.8 | 1.02× | 3,140 → 3,200 | 1,316.4 → 1,292.2 | 31.04 → 30.94 |
| 32,768 | 8,192 | 2,606.0 | 2,666.6 | 0.98× | 3,144 → 3,072 | 2,618.6 → 2,682.2 | 31.10 → 31.05 |
| 131,072 | 512 | 226.4 | 180.5 | 1.25× | 2,261 → 2,836 | 238.4 → 192.2 | 33.36 → 33.20 |
| 131,072 | 1,024 | 434.6 | 340.6 | 1.28× | 2,356 → 3,006 | 446.1 → 352.8 | 33.38 → 33.21 |
| 131,072 | 2,048 | 837.1 | 675.1 | 1.24× | 2,446 → 3,033 | 848.6 → 688.3 | 33.40 → 33.24 |
| 131,072 | 4,096 | 1,664.2 | 1,333.8 | 1.25× | 2,461 → 3,071 | 1,675.8 → 1,346.0 | 33.46 → 33.29 |
| 131,072 | 8,192 | 3,333.8 | 2,645.3 | 1.26× | 2,457 → 3,097 | 3,346.2 → 2,658.3 | 33.57 → 33.34 |
| 524,288 | 512 | 564.2 | 238.1 | 2.37× | 907 → 2,151 | 578.7 → 251.7 | 42.99 → 42.44 |
| 524,288 | 1,024 | 937.6 | 400.6 | 2.34× | 1,092 → 2,556 | 949.5 → 412.5 | 42.99 → 42.46 |
| 524,288 | 2,048 | 1,809.4 | 779.9 | 2.32× | 1,132 → 2,626 | 1,821.5 → 791.9 | 43.01 → 42.48 |
| 524,288 | 4,096 | 3,659.9 | 1,560.9 | 2.34× | 1,119 → 2,624 | 3,672.2 → 1,573.1 | 43.06 → 42.53 |
| 524,288 | 8,192 | 7,097.0 | 3,090.5 | 2.30× | 1,154 → 2,651 | 7,109.8 → 3,103.3 | 43.16 → 42.62 |
| 1,000,000 | 512 | 810.4 | 279.7 | 2.90× | 632 → 1,831 | 825.0 → 293.7 | 54.87 → 53.72 |
| 1,000,000 | 1,024 | 1,479.4 | 529.4 | 2.79× | 692 → 1,934 | 1,492.7 → 542.7 | 54.91 → 53.73 |
| 1,000,000 | 2,048 | 2,905.3 | 1,013.9 | 2.87× | 705 → 2,020 | 2,918.7 → 1,027.5 | 54.93 → 53.75 |
| 1,000,000 | 4,096 | 5,823.6 | 2,024.9 | 2.88× | 703 → 2,023 | 5,837.5 → 2,038.8 | 54.98 → 53.80 |
| 1,000,000 | 8,192 | 11,979.9 | 4,036.0 | 2.97× | 684 → 2,030 | 11,994.8 → 4,050.2 | 55.09 → 53.90 |

We repeated the full grid because a second GPU client running XCTest overlapped parts of the first 1M and 128K runs. Five-second GPU activity samples showed no such overlap in the confirmation grid. The [raw measurements](qwen4-cached-prefill-results.json) include both grids, warm-ups and an exploratory 32K run before adding warm-ups. Generated IDs and sampler digests also matched across runs.

The 32K + 8K case varied from 1.11× in the first grid to 0.98× in the confirmation grid. A separate six-pair check with only this suffix measured **1.02×** by median (2.596 → 2.545 s). Individual baseline times ranged from 2.587 to 2.602 s and NAX times from 2.526 to 2.548 s. These extra measurements are separate from the table. To repeat this check, set `QWEN4_BENCH_CACHED_SUFFIXES=8192` and use `32768 1 48 6 shared`.

## Parity

All 20 cases matched. Counts below refer to the confirmation grid and exclude warm-ups. The [benchmark](../Benchmarks/Qwen4PrefixBench/CachedPrefill.swift) uses two independent checks.

- In a separate untimed pass, run both modes with independent readers and project the entire vocabulary at every new input position. Compare the underlying bytes on device, chunk by chunk. All 63,488 positions × 248,320 logits matched, or **15,765,340,160 values**. Ordinary serving skips most of these projections.
- During generation, retain each exact sampler input until after timing. Compare the emitted IDs and every byte of every BF16 logit row across modes and repetitions. The two measured pairs per case matched at **1,920/1,920 emitted IDs** and **476,774,400/476,774,400 logits** for emitted tokens. Including one extra lookahead row per request, all **486,707,200** compared sampler values matched.

Each request checked the exact prefix hit and suffix progress. The benchmark build logged the prefix length in blocks, private bank length in blocks and query count at every eligible layer. We checked all ten layers per eligible chunk in the full projection and the timed runs. Across the 40 timed NAX requests there were 2,480 such layer calls. The baseline recorded zero. This verifies that both arms did real work and that the new arm used split scoring. The build flag adds some logging overhead to NAX. Production builds omit it.

## Method

We used a 128 GB M5 Max on macOS 27.2.1, MLX Swift revision `7687713` and Qwen4-35B-A3B-4bit revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`. We checked all 17 model files. The [base](https://github.com/ronaldmannak/mlx-swift-lm/pull/145) includes the cold NAX port. In each Release process both arms used the same weights, default serving options and immutable prompt checkpoint. Only the baseline disabled `naxPrefillScoring`. The allocator cache limit was 256 MiB and `MLX_ENABLE_TF32` was unset.

The benchmark built the shorter histories from token zero. For the two longer histories we used the [original ordinary snapshots](qwen4-throughput.md#verification-and-limitations) at 523,776 and 999,424. Since the weights had moved, a local replay build selected the historical cache directory explicitly. We validated all 80 layer headers, replayed the last 512 or 576 tokens and checked the last-row vocabulary hashes at every replay step against the [previous results](qwen4-throughput-results.json). The normal benchmark keeps the path and file identity check. The commands below generate new checkpoints.

Each suffix is a deterministic synthetic assistant continuation and user turn, including template IDs. A fresh shared-cache reader handles each single-conversation request in `BatchTokenIterator` with a 512-token prefill step and 48 greedy output tokens. Prefill time starts before creating the reader and ends when the final prefill event returns. First-token time starts at the same point and ends at the first emitted token. Total time includes generation synchronization. MLX peak bytes measure allocations for the entire request, including resident weights and prefix. Loading, preparing history, full-position verification, copying logits to the host, tokenization and HTTP transport are outside the timers.

For both grids we warmed each process once per mode at 512 new tokens and checked parity on those requests too. Timed order for each case was baseline, NAX, NAX, baseline. The table uses median elapsed times for each mode. Throughput divides the new token count by median prefill time. Speedup divides baseline time by NAX time. Treat small differences cautiously given two timings per arm and other activity on this shared Mac. These checks cover one synthetic conversation per shape on this checkpoint and device.

## Regression checks

The 12 targeted Qwen4 suites passed on an unchanged rerun (38 XCTest cases and 52 Swift Testing cases). In the first run, only `testNextTokenLogitsKeepTheLastRowAndTheCache` failed. The same assertions had failed intermittently during the earlier cold port. That fixture uses two indexer heads of width 16 and fresh caches, so it cannot exercise the split NAX kernel. The cause of the intermittent failure remains unresolved. The pinned formatter passed.

## Reproduce

Set `MODEL` to the local model directory and start at the fork root with the default MLX environment. Use a large enough scratch disk for the two snapshots (about 33 GiB). You can omit cache preparation and start from zero at all four lengths.

```sh
set -e
LM="$PWD"
D="$(mktemp -d)"
xcodebuild build -scheme Qwen4PrefixBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$D/Release" \
  -clonedSourcePackagesDirPath "$D/Packages" \
  -skipPackagePluginValidation -skipMacroValidation \
  CLANG_ENABLE_CODE_COVERAGE=NO ENABLE_CODE_COVERAGE=NO \
  'SWIFT_ACTIVE_COMPILATION_CONDITIONS=$(inherited) QWEN4_CACHE_BENCH'
cd "$D/Release/Build/Products/Release"
unset MLX_ENABLE_TF32
export QWEN4_BENCH_CACHE="$(mktemp -d)"
QWEN4_BENCH_PREPARE=1 ./Qwen4PrefixBench "$MODEL" 1000000 1 48 2 shared
export QWEN4_BENCH_CACHED_SUFFIXES=512,1024,2048,4096,8192
for n in 1000000 524288 131072 32768; do
  ./Qwen4PrefixBench "$MODEL" "$n" 1 48 2 shared > "$D/$n.log"
done
python3 "$LM/scripts/verify-qwen4-cached.py" "$D" \
  --compare "$LM/docs/qwen4-cached-prefill-results.json"
```

The verifier requires the split-scoring markers. Omit `--compare` to check within-run parity without comparing to the saved ID arrays and sampler digests. The Swift executable itself aborts on any hit, ID or logit mismatch. On unsupported hardware both modes can fall back, which the verifier rejects.

AI assistance was used to implement and review the Swift and Metal changes, run the comparisons and prepare this report.
