# Qwen4 incremental conversation prefill

A 16-turn conversation with 512 additional tokens per turn needed **15,872** prefill positions with incremental checkpoints. Replaying from the original prompt needed **69,632**. By turn 16 the model processed 1,024 positions instead of 8,192. Both paths use the same [cached NAX scorer](qwen4-cached-prefill.md).

The [variable-length follow-up](qwen4-variable-turns.md) describes the newer four-checkpoint policy, including short forwards. This page documents the original single-checkpoint benchmark.

## Why replay one block?

Forward boundaries affect Qwen4's recurrent state. In a separate probe at 32,768 cached tokens, processing a 512-token block as 511 tokens followed by one changed 241,474 of the 248,320 last-position logits compared with a single forward. The next token's logits also differed.

With the default balanced schedule, the second turn's 1,024 tokens run as 512, 511 and 1. The third turn's 1,536 run as 512, 512, 511 and 1. Only the first 512 have the same computation, so the iterator saves the state after that block. Turn three starts there and processes the remaining 1,024. This preserves the operation order of the fixed-root path.

[BatchTokenIterator](../Libraries/MLXLMCommon/BatchTokenIterator.swift) offers an earlier `qwen4Continuation` alongside the complete prompt snapshot. Include the row ID throughout prefill. Keep the original root, then keep only the latest successful continuation. Match scope, weights and the exact token prefix up to the continuation's `tokenCount`. Check [canResume](../Libraries/MLXLMCommon/Models/Qwen4SharedPrefix.swift) with the new total prompt length and the runner's prefill settings. A miss uses the original root. In particular, arbitrary turn lengths can change the balanced chunk widths. Expect fewer hits for irregular conversations.

Both checkpoints share the original attention and indexer banks. The continuation keeps a separate recurrent state and a growing private tail. Its `continuationBytes` counts the additional buffers. A writer can copy that tail, so admission needs room for both the checkpoint and the live row. This design bounds the number of retained checkpoints. Tail storage still grows with conversation length.

## Measurements

The [benchmark](../Benchmarks/Qwen4PrefixBench/Incremental.swift) used Qwen4-35B-A3B-4bit at revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209` on a 128 GB M5 Max. The two arms start from the same immutable prompt. After the first addition, each 512-token addition includes the actual 48-token greedy reply, chat markers and deterministic user content. Each arm warmed up for two turns before restarting. Measured order alternated by turn. Times exclude the initial prompt, include snapshot creation and evaluation, and sum the 16 measured turns. Peak memory is the maximum MLX allocation counter across those turns in the same process. Both arms can have a live checkpoint during comparison.

The table reports the confirmation sweep. Arrows show fixed root → incremental. End-to-end includes generation through the final device synchronization. Time to first token measures the first emitted token from the iterator.

| Initial tokens | Total prefill (s) | Speedup | Total end-to-end (s) | Turn 16 prefill (ms) | Turn 16 first token (ms) | Peak MLX (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 22.00 → 5.06 | 4.35× | 29.79 → 12.79 | 2585 → 328 | 2598 → 341 | 31.49 → 31.45 |
| 131,072 | 23.08 → 5.32 | 4.34× | 31.23 → 13.46 | 2721 → 344 | 2734 → 357 | 33.79 → 33.75 |
| 524,288 | 26.89 → 6.38 | 4.21× | 35.84 → 15.34 | 3130 → 410 | 3143 → 423 | 43.07 → 43.03 |
| 1,000,000 | 35.25 → 8.21 | 4.29× | 45.31 → 18.34 | 4110 → 531 | 4125 → 544 | 54.35 → 54.31 |

The [saved results](qwen4-incremental-results.json) include turn-level timings, token IDs and SHA-256 digests of inputs and sampler logits. The first sweep ran in ascending context order. After strengthening the checkpoint guards, the confirmation sweep ran in descending order. All output IDs and digests matched across sweeps. There was one measured conversation per mode at each length in each sweep. Results describe these synthetic histories and hardware.

The short histories started at token zero. For 512K and 1M we used the [previously validated snapshots](qwen4-cached-prefill.md#method) at positions 523,776 and 999,424. A local replay build selected the previous snapshot identity after the weights moved. We verified all 80 layer headers and matched the final replay chunk hashes against the earlier run. The checked-in benchmark uses the current model directory's identity.

## Parity

The confirmation sweep compared **3,072 generated IDs** and **778,731,520 BF16 logits** byte for byte. Each of 64 responses has 49 full vocabulary rows, including the sampler's one-token lookahead. These counts exclude warm-ups and the first sweep.

A separate pass projected the entire vocabulary at all **63,488 input positions** processed by the incremental path, including replayed positions. All **15,765,340,160 logits** matched byte for byte. For each turn, the fixed arm rebuilt the skipped history from the original root. The incremental arm started from its saved checkpoint. Each side then projected every common input row. Skipped positions have no incremental output to compare. The local replay harness used the measured 48-token replies to reconstruct each input and ran the iterator through the first new ID to capture the next checkpoint. It checked every input digest, first ID and checkpoint length. The reproduction command below combines this projection check with the full 48-token runs.

## Reproduce

Start at the fork root and set `MODEL` to the local weights. To reduce setup time for the longer contexts, optionally [prepare ordinary checkpoints](qwen4-cached-prefill.md#reproduce) with this binary and model directory. Set `QWEN4_BENCH_CACHE` to that directory. Without checkpoints the benchmark builds each history from token zero.

```sh
set -e
LM="$PWD"
D="$(mktemp -d)"
xcodebuild build -scheme Qwen4PrefixBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$D/Release" \
  -clonedSourcePackagesDirPath "$D/Packages" \
  -skipPackagePluginValidation -skipMacroValidation \
  CLANG_ENABLE_CODE_COVERAGE=NO ENABLE_CODE_COVERAGE=NO
cd "$D/Release/Build/Products/Release"
unset MLX_ENABLE_TF32 QWEN4_BENCH_CACHED_SUFFIXES QWEN4_BENCH_PREPARE QWEN4_BENCH_ADDITIONS
export QWEN4_BENCH_INCREMENTAL=1
export QWEN4_BENCH_INCREMENTAL_VERIFY=1
for n in 1000000 524288 131072 32768; do
  ./Qwen4PrefixBench "$MODEL" "$n" 1 48 1 shared > "$D/$n.log"
done
python3 "$LM/scripts/verify-qwen4-incremental.py" "$D" --rounds 1 --project \
  --compare "$LM/docs/qwen4-incremental-results.json"
```

For timings without intervening full-vocabulary passes, unset `QWEN4_BENCH_INCREMENTAL_VERIFY` and omit `--project`. Device dispatch markers are optional. To check them, build with `QWEN4_CACHE_BENCH` and use `--nax`.

AI assistance was used to implement and review the changes, run the tests and prepare these results.
