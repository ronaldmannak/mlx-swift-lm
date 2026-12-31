# Qwen continuous batching

This macOS benchmark compares whole-prompt admission with
`PrefillParameters.interleaveQwen35Text` on the same Release binary. It uses
`BatchTokenIterator` directly and timestamps each returned batch of events.
The gaps include time the caller waits for the iterator. HTTP, detokenization,
retrieval and model loading are outside the measured interval.

Build from this directory on Apple silicon with Xcode. Use the root package's
resolved dependency versions. If Xcode already resolved a different branch
revision, check the `mlx-swift` revision in the build log before collecting data.

```sh
cp ../../Package.resolved Package.resolved
xcodebuild -scheme Qwen35Prefill -configuration Release -destination 'platform=macOS,arch=arm64' \
  -onlyUsePackageVersionsFromResolvedFile -derivedDataPath "$TMPDIR/Qwen35Build" build
bin="$TMPDIR/Qwen35Build/Build/Products/Release/qwenprefill"
python3 -B -m unittest test_score
```

Set `MODELS` to a directory containing local MLX checkpoints named
`Qwen3.5-4B-4bit`, `Qwen3.5-9B-4bit` and `Qwen3.6-27B-4bit`. Record their exact
revisions and run on an idle machine. Use `check` in place of a JSON path for
a smoke test. A 1024-token prompt is supported for this purpose.

```sh
"$bin" "$MODELS/Qwen3.5-4B-4bit" 1024 resumable check
mkdir results
python3 -B score.py --stages > results/stages.txt
while IFS=- read -r q length mode repeat; do
  case "$q" in
    q4) name=Qwen3.5-4B-4bit ;;
    q9) name=Qwen3.5-9B-4bit ;;
    q27) name=Qwen3.6-27B-4bit ;;
  esac
  "$bin" "$MODELS/$name" "$length" "$mode" "results/$q-$length-$mode-$repeat.json" || exit 1
done < results/stages.txt
python3 -B score.py results
```

## Workload and interpretation

- Run each reader and length (8192 and 32768 tokens per prompt) in both
  orders, in fresh processes with a short warmup, 512-token prefill steps,
  greedy sampling, fixed output lengths and an 8 GiB MLX buffer cache limit.
- Submit four distinct synthetic token sequences, each after the previous
  stream returns eight tokens. When the first stream ends, admit a fifth.
  Use two synchronized 64-step windows with four active rows to isolate
  steady decode throughput before and after replacement.
- `interruptions.csv` covers nine peer/arrival pairs per process. Each interval
  starts with a peer's last token before submission and includes its token
  returned with the new stream's first token. The scorer verifies that every
  peer advances on each resumable step and that all five prompts finish.
- `stages.csv` includes the largest and pooled p95 consecutive token gaps,
  the worst gap during replacement, median of nine per-admission peaks,
  first-token latency, output tokens per wall second (including prefill),
  four-stream decode tokens per second and Darwin process footprint.
  Peak footprint includes loading and warmup. MLX active and cached bytes
  describe the allocator and overlap with process memory.
- `comparison.csv` reports medians of two observations per mode. These are
  descriptive measurements. Hashes flag any generated sequence differences
  from the first ordinary run. Batch shapes and numerical rounding can change
  greedy continuations. This synthetic workload does not measure answer quality.
