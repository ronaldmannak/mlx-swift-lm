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

## Idle GPU study and quality check

From the repository root, use the same Release build, model and Python
tokenizer as above. The study runner needs macOS Apple GPU counters from
`ioreg`. The output directory must be new. The script will wait as long
as other work occupies the GPU. Stop it with Ctrl-C if needed.

```sh
S=scripts/muse-prefill
python3 -B "$D/fixtures.py" "$MODEL" "$B/inputs"
python3 -B "$S/render.py" "$MODEL" "$B/inputs"
python3 -B "$S/idle.py" "$BENCH" "$MODEL" "$B/inputs" "$B/trials"
python3 -B "$D/summarize.py" 4 "$B/trials/sizes.jsonl"
python3 -B "$D/summarize.py" 4 "$B/trials/window.jsonl"
python3 -B "$S/score.py" "$MODEL" "$B/inputs/manifest.json" "$B/trials"
```

The runner watches device utilization and per-client Metal GPU time for
ten continuous seconds before loading the model, after loading it and
after any rejected request. Each interval must show at most 5% device
utilization and at most 1% client GPU time relative to wall time. It then
feeds one request at a time to the resident `--worker` over stdin.

During requests, the runner samples cumulative GPU times approximately
twice per second. It excludes the worker and allows the other clients
collectively at most 1% of wall time for both prefill and the full
request, with a 10 ms limit per sample. It charges the whole interval
crossing the first token to prefill. It requires positive GPU time for
the worker, sampling gaps under 1.5 seconds and nominal or fair thermal
states. The paired continuation check has one combined interval. Failed
checks go to `rejected.jsonl` and the runner repeats the same setting.
A short-lived client can escape observation between samples.

The two answer tracks share 36 questions. For ordinary chat, Muse chooses
when to switch to its final answer, up to 768 generated IDs. The direct
track pre-fills the user-facing answer header and allows 48 output IDs.
The renderer adjusts whitespace to keep input lengths matched across
tracks. Each ceiling sees identical IDs within each track. A missing end
token fails the task. The grader trims exterior whitespace and compares
case-sensitive answers. JSON must parse to the requested object with
unique keys and an integer quantity. The chat results retain only final
answer IDs and counts. The score script flags unexpected frame markers.

A separate continuation check evaluates two fresh caches against the same
64 tokens of source code or documentation following each input excerpt.
The first prediction comes from the prefill logits and the next 63 from
one causal forward on the known preceding IDs. The worker computes log
probabilities in float32. The summary compares average negative log
likelihood, perplexity, top choices and KL divergence from 512 to 1,024
in nats. These excerpts come from the checkout and may overlap. They
measure local sensitivity to chunk size. General accuracy remains untested.

For the separate exploratory length sweep, render a second manifest. It
uses 20 fixed lengths sampled without replacement, with different offsets
into two source files and two documents. Keep its outputs separate from
the initial set.

```sh
python3 -B "$S/irregular.py" "$MODEL" "$B/extra-inputs"
python3 -B "$S/idle.py" "$BENCH" "$MODEL" "$B/extra-inputs" "$B/extra"
python3 -B "$S/score.py" "$MODEL" "$B/extra-inputs/manifest.json" "$B/extra"
```

See [the idle M5 Max measurements](../../docs/muse-prefill-idle.md)
for the quality results and raw logs.

## Long-context comparison

For 16,384, 32,768 and 65,536 input IDs, the benchmark compares the default
512 and ordinary 1,024 paths against native sliding attention at a 2,048
ceiling. Use the build above with the pinned Pico revision, then run these
commands from the repository root. Both output directories must be new.
The runner can wait indefinitely for other GPU work to finish.

```sh
S=scripts/muse-prefill
python3 -B "$S/long_prompts.py" "$MODEL" "$B/long-inputs"
python3 -B "$S/long_run.py" "$BENCH" "$MODEL" "$B/long-inputs" "$B/long-runs"
python3 -B "$S/long_summary.py" "$MODEL" "$B/long-inputs/manifest.json" "$B/long-runs"
```

Each length has a separate Swift-code warmup with 32 output IDs per setting
and six ordinary-chat tasks. The six tasks cover every run order. Each
setting goes first, second and last twice per length. Each fact block is
placed near 4%, 33%, 64% or 95% of the prompt. The question and distractor
generator stay fixed as the archive grows. The runner checks input hashes
and records a digest of the full greedy output plus final answer IDs.
Generation stops on EOS or at 1,024 generated IDs. The grader reports both
exact JSON success and credit for individual fields with correct types.
Truncations are failures. The grader checks native dispatch counts,
chunk sizes, timings and GPU monitoring thresholds before summarizing.

The benchmark records peak active MLX bytes through the first returned ID
and over the full request. The physical footprint is the highest sampled
macOS process reading during the request. It can miss transient allocations
and includes allocator and process overhead. The two measurements overlap
and must not be summed. Time to first answer is the first generated content
ID after the public user header, measured from the same start as TTFT.

See [the long-context results](../../docs/muse-prefill-long.md).
