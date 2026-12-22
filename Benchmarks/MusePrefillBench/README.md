# GPU prefill for Muse Glimmer 1.5

This Release benchmark runs the MLX Swift Muse reader directly on a Mac. The
ordinary path leaves the prefill step unset (512) and compares ceilings of
1,024, 2,048 and 4,096. The optional `--window` sweep compares the existing
dense sliding mask with MLX's causal `windowSize` argument at 2,048 and 4,096.
The option applies only to this benchmark. It leaves the app defaults alone.

## Run

Use a clean, isolated MLX Swift LM worktree. Use the matching PicoServer
`mlx-swift` revision in the local Package.resolved when comparing against
Pico. Confirm the checkout in the build directory. The Duckets checkpoint is
`Duckets/Muse-Glimmer-1.5-30B-MLX-4bit` at
`abc57252e3b888a9ee9cf89c2658cc9d66e3e551`. The fixture generator uses
Python with Hugging Face `tokenizers` 0.23.3. Set `MODEL` to the local
checkpoint directory. Run with a quiet GPU, including other Pico processes.

```sh
B=$(mktemp -d)
D=Benchmarks/MusePrefillBench
xcodebuild -scheme MusePrefillBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$B/Derived" \
  -clonedSourcePackagesDirPath "$B/Packages" -onlyUsePackageVersionsFromResolvedFile \
  -skipPackageUpdates -skipMacroValidation -skipPackagePluginValidation build
git -C "$B/Packages/checkouts/mlx-swift" rev-parse HEAD
python3 "$D/fixtures.py" "$MODEL" "$B/inputs"
BENCH="$B/Derived/Build/Products/Release/MusePrefillBench"
export LLVM_PROFILE_FILE="$B/%p.profraw"
"$BENCH" "$MODEL" 4 32 Benchmarks/MuseVerificationBench/prompt.json \
  "$B/inputs/swift-4097.json" "$B/inputs/swift-8193.json" \
  "$B/inputs/swift-3001.json" > "$B/sizes.jsonl"
python3 "$D/summarize.py" 4 "$B/sizes.jsonl"
"$BENCH" --window "$MODEL" 4 32 "$B/inputs/swift-4097.json" \
  "$B/inputs/swift-8193.json" > "$B/window.jsonl"
python3 "$D/summarize.py" 4 "$B/window.jsonl"

# Diagnostic replay only. The last generated ID has its top five scores attached.
MUSE_PREFILL_SCORES=1 "$BENCH" "$MODEL" 1 21 "$B/inputs/swift-3001.json" > "$B/scores.jsonl"
```

For measurements and exact revisions, see [the M5 Max run](../../docs/muse-prefill-m5.md).

## Interpretation

* Each invocation loads the model once. Repetition zero warms each setting.
  Each group of four measured rounds balances order and adjacent pairs.
  Single text requests use fresh KV caches and greedy output including tokens
  after EOS. Prefix hits, images, DFlash, prompt copying, HTTP, queueing and
  concurrent serving are outside this test.
* Input is a rendered array of IDs. The longer fixtures insert a truncated
  excerpt of `KVCache.swift` into the sibling benchmark's chat template.
  Muse reserves one final input token for logits. The aligned cases therefore
  have 4,096 and 8,192 tokens to chunk. With the 3,001-token input, balanced
  forward sizes are 500, 1,000, 1,500 and 3,000. The 163-token control
  has just one 162-token chunk in every mode.
* Actual progress boundaries must match the requested schedule. Native window
  calls are counted. Only a plain, unpadded rotating cache with the architecture
  window and no pinned prefix or rewind reserve can use the experimental path.
  One-token decode goes through the original implementation.
* Time to first token includes iterator creation through the first returned ID.
  Effective input rate divides all input IDs by that interval. It includes the
  final forward and sampling. Output rate counts subsequent IDs through the
  final GPU synchronization, which includes the iterator's pending lookahead.
  `drainSeconds`, when present, records the final wait. MLX peak active bytes
  include the model and exclude allocator cache and non-MLX allocations.
* The summary compares each median with the stock median at 512, or with the
  same-size stock mask for `--window`. Compare ID sequences before accepting
  speedups. A match on these prompts cannot guarantee identical logits or
  general quality. Larger steps can increase memory requirements and
  cancellation latency. The PicoCore batched runner also sets its own
  prefill step, so deployment requires a separate serving and admission test.
