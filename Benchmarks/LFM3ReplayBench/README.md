# LFM3 DFlash2 greedy replay

This standalone Swift MLX executable measures how well Liquid's 16-position
DFlash2 block predicts Pico's 4-bit LFM3 text model. It implements the control
and offline replay from phases 1 and 2. The optional
[live benchmark](#live-greedy-generation-with-rollback) commits accepted rows
and rolls back rejected rows. Neither mode changes model registration,
generation settings, or server behavior.

## Reviewing the two verifiers

In [LiveGeneration.swift](LiveGeneration.swift), `runLive` runs all three
paths when invoked with `--live`. The ordinary path calls `TokenIterator`.
For both speculative paths, `generateLive` drafts a block,
`liveVerification` scores it, and `VerificationCheckpoint.commit` keeps
only the accepted prefix and its anchor.

* **Fast 15** uses the target's native block projections and attention.
  Their arithmetic can change the greedy output. See the
  [token investigation](../../docs/lfm3-token-parity.md).
* **Exact 7** uses [RowVerifier.swift](RowVerifier.swift) and
  [SharedRowProjection.swift](SharedRowProjection.swift) to preserve the
  single-token reduction order on the tested model and hardware.
* [RollbackAudit.swift](RollbackAudit.swift) checks every rejection
  position near attention window boundaries. The
  [live results](../../docs/lfm3-live.md) include the 8,192-token code run.

[TreeGeneration.swift](TreeGeneration.swift) runs draft trees when invoked with
`--tree`. See [Draft trees](#draft-trees).

## Inputs

Ordinary inference needs only the target. Both speculative modes use the
same separate DFlash2 checkpoint. The benchmark expects two local model
directories and does not download weights. The pinned draft file is
677,604,368 bytes. The benchmark quantizes its linear layers locally to
4 bits for live runs, leaving about 285 MB of draft weights in memory.
The target supplies the tokenizer, embedding and vocabulary projection.

Use these exact revisions and check both weight files before running.

| Component | Revision |
| --- | --- |
| mlx-swift-lm base | `f7534d3589fcea6e6d13283c32feeaad17bd7a4a` |
| mlx-swift used by Pico | `e8a749ff2b806e014e10c03574781db7dfc34d68` |
| [Target](https://huggingface.co/mlx-community/LFM3-1.7B-OptiQ-4bit/tree/82d0e45972a9343db2ab5534b257b2d6fb3edd46) | `82d0e45972a9343db2ab5534b257b2d6fb3edd46` |
| [Draft](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2/tree/2e5428869729d8afd7824b06d88c531d06593a92) | `2e5428869729d8afd7824b06d88c531d06593a92` |

Put `config.json` and `model.safetensors` in each model directory. Also put
`tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` in the target
directory. The SHA-256 digests of the two weight files in target, draft order are

```text
7d166c997a1e9fdd41659c5e63b46cc5e8243243f9767aa881b70d32c4699f58
1270d95484a5bdc4c241007403c93e801882736e82ac27c4048f21749aea2ce8
```

## Reproduce on Apple silicon

Start at the root of an isolated checkout with a clean `Package.resolved`.
The commands temporarily select Pico's mlx-swift revision and restore
the lockfile on exit.
Use a Python environment with `tokenizers==0.23.3` and `jinja2==3.1.6`.
Python renders fixed prompts, validates traces and generates tables.
All inference and local quantization use Swift MLX.

```sh
set -eu
B="$(mktemp -d)"
export TMPDIR="$B"
T=/path/to/target
D=/path/to/draft
S=Benchmarks/LFM3ReplayBench
cp Package.resolved "$B/original.resolved"
trap 'cp "$B/original.resolved" Package.resolved' EXIT
sed -i '' 's/9ff2b130a036b73ac7b33f811cfa3ccfff38434d/e8a749ff2b806e014e10c03574781db7dfc34d68/' Package.resolved
xcodebuild build -scheme LFM3ReplayBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$B/Derived" \
  -clonedSourcePackagesDirPath "$B/Packages" -onlyUsePackageVersionsFromResolvedFile \
  -skipPackageUpdates -skipMacroValidation -skipPackagePluginValidation -jobs 12 \
  CLANG_ENABLE_CODE_COVERAGE=NO ENABLE_CODE_COVERAGE=NO
test "$(git -C "$B/Packages/checkouts/mlx-swift" rev-parse HEAD)" = e8a749ff2b806e014e10c03574781db7dfc34d68
BIN="$B/Derived/Build/Products/Release/LFM3ReplayBench"
python -B "$S/test_report.py"
python -B "$S/prompts.py" "$T" > "$B/jobs.json"
mkdir "$B/raw"
run_trial() {
    trial="$1"
    shift
    for bits in "$@"
    do
        "$BIN" "$T" "$D" "$B/jobs.json" "$bits" "$trial" > "$B/raw/$trial-$bits.jsonl"
    done
}
run_trial 1 16 8 4
run_trial 2 8 4 16
run_trial 3 4 16 8
python -B "$S/report.py" "$T" "$B" "$B"/raw/*.jsonl
"$BIN" "$T" --diagnose "$B"/raw/1-*.jsonl > "$B/differences.jsonl"
echo "$B"
```

Run with a quiet machine on AC. Check for concurrent inference and compare
per-token control times before pooling runs. The separate `--held-out` option
to `prompts.py` is reserved for later validation. Keep its traces separate.

## What is measured

* Each process loads one target, warms all six prompts, measures target-only
  MLX peak memory, then loads a draft and warms replay. The 8- and 4-bit
  variants quantize only linear layers, in groups of 64. Both selector
  codebooks remain BF16. All variants use the same target embedding and
  output projection and require the same 677,604,368-byte draft download.
* The ordinary greedy control uses `TokenIterator`. It records the prompt,
  stop-inclusive IDs, arrival times, and completion after synchronization.
  The paired control runs with draft weights resident. Even trials reverse
  workload and width order and time the ordinary run after replay. The first
  nonblank output outside thinking spans counts as the visible answer,
  including tool markup. Blank means none before stop or the token limit.
* Replay feeds saved tokens through the target one at a time after its normal
  prefill chunks. It captures residuals after layers 2, 6, 10, 18 and 22.
  Each width has an independent draft cache. At anchor Y[i], only prompt
  features and features through Y[i−1] exist. The draft sees Y[i] as a token
  followed by 15 masks. An extra lane scores every position for diagnostics.
* Each timed round uses a fresh copy of the serial prefix cache prepared
  outside the timer. It times full proposal, context append, projection,
  selector and host readback. Verification runs the anchor and the actual
  proposed tokens in one pass, including all logits, taps and cache writes.
  All attempted rows are charged. Copying the full-attention cache discards
  its spare capacity. Its next write may pay extra allocation and copying.
  No cache restoration is measured.
* Consecutive accepted tokens plus a correction or bonus advance the next
  anchor, clipped at the stop. Width is capped by the remaining allowance
  minus one, without looking ahead for EOS. A single remaining slot uses
  an ordinary target step. The first token comes from prefill. The first
  draft call pays for projecting prompt features after that token.
* Replay always follows the ordinary IDs. Differences compare only verifier
  rows that could be emitted, through the first rejection or bonus. Later
  predictions following a rejected proposal have the wrong history.
  `--diagnose` re-evaluates differing rows with the same prefix, reporting
  each path's top two logit gap and signed difference between the two IDs.
  It also projects the block hidden row alone to isolate the effect of the
  output projection. Even a tie that changes the ID fails exactness.

## How to read the results

`samples.csv` has a row per prompt, precision, width and trial. `workloads.csv`
reports the median of each field by prompt with peak memory and the union
of all differing positions across trials. `summary.csv`
takes the median paired ratio within each workload and then the median
across the six equally weighted workloads. Tokens per verification are
pooled over non-overlapping rounds, excluding the prefill token and ordinary
tails. Acceptance divides matching prefix tokens by all attempted proposals.
`all_matches` is the separate all-position histogram. `last_speed` uses
arrival of the final ordinary ID instead of full synchronization. This
removes the remaining cost of the iterator’s lookahead after its last ID.

```text
estimated ms = capture prefill + sum(draft + verification) + ordinary tails
speed        = ordinary ms / estimated ms
budget ms    = ordinary ms / 1.30 − estimated ms
break_even   = mean round ms / ordinary ms per decoded token
```

A fixed configuration needs at least 1.30× median projected speedup and
positive median budget to justify further work. This is a feasibility
estimate. It excludes live cache recovery, streaming, server scheduling,
tokenization and sampling. First-token delta compares synchronized prefill
against the pipelined iterator's first return. It cannot establish a live
first-token bound. Peak bytes are MLX active allocations. Replay retains
five draft states and a disposable target cache, so this is a harness peak.
Check the independent reduced-size target and draft fixtures with
`LFM3ReferenceTests`, `LFM3DFlash2ReplayTests` and
`testLFM3DFlash2MatchesPythonReference`. Both generators under `tools/`
record the upstream reference revisions.

## Investigate a greedy mismatch

Use the original native traces as inputs. `--audit` reproduces each first
changed prediction in its original block with five settings. It measures
the maximum absolute error after each of the 24 layers, after final
normalization and over the full 128,000-token logit vector. Its comparison
ends at the changed prediction. The draft suffix remains in the forward
pass to preserve its shape. The separate records with no `index` compare
consecutive chunks of saved IDs against serial execution using independent
persistent caches, including three synthetic boundary checks. No failed
proposal ever enters the persistent caches.

```sh
"$BIN" "$T" --audit "$B"/raw/1-*.jsonl > "$B/audit.jsonl"
mkdir -p "$B/grouped"
for trial in 1 2 3
do
    "$BIN" "$T" "$D" "$B/jobs.json" 4 "$trial" --grouped > "$B/grouped/$trial-4.jsonl"
done
python -B "$S/report.py" "$T" "$B/grouped" "$B"/grouped/*.jsonl --check-audit "$B/audit.jsonl"
```

* `native` reproduces the original block. `projections` changes the 153
  quantized linear layers and the tied head to one-row reductions.
  `attention` changes only the grouping of queries.
* `grouped` combines both interventions and is timed by `--grouped`. `singleQuery` checks one query at a time with the same
  one-row projections. All variants keep prompt processing, the ordinary
  iterator, and the draft head on the original path.
* The grouping thresholds are experiments for this pinned checkpoint and
  M5 backend. Repeat the numerical checks after any model, backend or
  hardware change. The report rejects mixed verifier modes. Its
  `aggregate_speed` is the median of the per-trial ratios of summed times.

For the experimental MLXFast Metal implementation repeat the audit using
`--audit-shared` and the sweep using `--shared` in a separate directory.
JSON traces identify this variant as `metalProbe`. It loads the packed
weights once for two or four input rows, preserving the single-token
reduction within each row. Partial blocks with incompatible sizes fall
back to the grouped MLX implementation. The pinned arithmetic reference
is `affine_qmv_fast` in
[MLX quantized.h](https://github.com/PicoMLX/mlx-swift/blob/e8a749ff2b806e014e10c03574781db7dfc34d68/Source/Cmlx/mlx/mlx/backend/metal/kernels/quantized.h).

## Draft trees

`LFM3TreeDecoder` drafts 15 tokens as a tree of the likeliest paths and scores
them all in one target pass. The GPU decides which path to keep, so the next
round is already queued when the CPU reads the tokens.

```sh
"$BIN" "$T" "$D" "$B/jobs.json" 4 3 --tree > "$B/tree.jsonl"
```

Each mode adds one change to the one before it: `ordinary` is the `TokenIterator`,
`fast` is Fast 15 from the live benchmark, `queued` accepts the same chain on the
GPU, and `tree` drafts a tree. A block rounds differently from single tokens, so
the last three can change the output where the target's top two logits nearly tie.

## Live greedy generation with rollback

Use the Release build, weight digests and rendered jobs from the reproduction
steps above. Both live paths use the locally quantized 4-bit draft. Run the
audit separately so its serial references and extra cache copies stay out
of the timed process.

```sh
python -B "$S/test_live_report.py"
"$BIN" "$T" --audit-rollback
mkdir -p "$B/live/primary"
"$BIN" "$T" "$D" "$B/jobs.json" 4 6 --live > "$B/live/primary/data.jsonl"
python -B "$S/live_report.py" "$T" "$B/live/primary" "$B/live/primary/data.jsonl"
```

The last number before `--live` specifies the number of measured sweeps.
Each sweep has one ordinary MLX `TokenIterator` request, a fast request
with up to 15 proposals and an exact request with up to 7 proposals per
prompt. Six sweeps give each prompt all six orders. The benchmark first
warms all three paths on every prompt. Each request starts with a fresh
prompt cache. All three share one loaded target. The shared-weight
projection switch is enabled only for the exact verification graph.

Both speculative paths start with a real target prefill. Each round verifies
the last emitted token and the draft proposals in one target call. Compare
the target predictions and proposals until the first mismatch. Emit the
matched tokens and the target correction, or the target bonus if every
proposal matched. Stop immediately at EOS. The target consumes exactly as
many rows as were emitted, leaving the newest token as the next anchor.
Only committed feature rows go to the draft. A final single-token slot
uses regular target decode.

Full attention trims its suffix. Short convolutions retain the projected
inputs of the most recent block in `ConvolutionStatesCache`. Native
multirow sliding attention retains enough history to trim through the
anchor. Exact verification uses single-row writes at the ring boundary,
so it snapshots any ring that may overwrite its oldest row. On rejection,
it restores the snapshot and applies only the accepted key/value writes
in physical order. No target layers rerun during recovery.

The audit forces every prefix length at ten offsets near the 256, 512
and 1,024 boundaries. It checks the retained key/value rows against the
old context plus the committed writes. It also compares the next logits
against serial decoding for exact mode and against a block with a different
discarded suffix for fast mode. The fast comparison holds the arithmetic
shape fixed. The audit also checks rejection, bonus and EOS handling.

Timing begins after input tokenization, before allocating the request cache.
It includes prompt prefill, feature capture, drafting, verification, rollback,
token readback, stopping and final synchronization. Arrival times for tokens
verified together share a timestamp. Loading, local weight quantization,
warming, detokenization, server scheduling and transport are outside the
timer. Peak active MLX memory includes the resident draft even during
ordinary requests. The report checks exact-mode output against ordinary
IDs, and records fast-mode differences on the actual generated path.

The higher-limit run uses the same six rendered inputs, changing only each output limit to 2,048. For the separate code-only check, keep the code job alone and raise its limit to 8,192. Use three measured sweeps for the 2,048-token set and one for the code-only check. Each invocation first runs a full unmeasured warmup. Analyze each set in a separate directory.
