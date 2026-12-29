# Muse DFlash verification on Apple silicon

Build the MuseVerificationBench scheme in Release and run the executable with a
local Muse Glimmer 1.5 text-capable checkpoint, its matching DFlash assistant, a
flat JSON array of rendered input IDs, output count and positive repeat count.

```sh
"$BENCH" "$MUSE" "$ASSISTANT" Benchmarks/MuseVerificationBench/prompt.json 97 3
```

The fixture contains the low-reasoning chat template and a request to implement
a generic Swift binary min-heap with insertion, removal and tests. It was
rendered with Duckets/Muse-Glimmer-1.5-30B-MLX-4bit at abc57252. Use the
matching meta-models assistant at f8417c12. This measures greedy text, including
tokens after EOS. Do not pass image placeholders.

The executable writes JSON lines. Repetition zero warms every mode. The order
reverses on odd repetitions. Each request uses fresh caches. `firstMismatch`
is the zero-based index against the first ordinary run and is omitted on a
match. Missing proposals and silent passthrough fail the run. The first token
is timed separately. Decode timing includes the final synchronization. Check
thermal state and competing GPU work before using the rates.

## Exact greedy verification

Set `MUSE_EXACT=1` for the text-only greedy path with `enableExactDrafting()`.
It requires a compatible target, assistant and GPU. By default it runs ordinary
decode and fixed widths 4, 8 and 16. Keep `ordinary` first when narrowing
`MUSE_MODES` so each result compares its tokens against native decode.
Use `MUSE_CHECK=1` for an untimed check. Do not combine exact mode with trees
or sampled edits.

## What reproduced on the M5 Max without exact drafting

With the fixture above, widths 2, 4 and 8 disagreed at index 48. Width 16
matched all 97 IDs. Adaptive sizing also diverged on the initial test, but its
schedule depends on measured times. At index 48 ordinary and width 8 exchanged
the two highest-scoring tokens, 94686 and 44476, with a margin of 0.125 in
log probability in each direction.

A local experiment changed projection reductions to one-token order and
computed attention over each query's visible prefix. Either change alone
still diverged at width 8. Together they matched the fixture at widths 4,
8 and 16 but slowed decode. The benchmark uses the unchanged production
kernels. A single matching prompt gives no general guarantee of parity.

## Sampled edits

Set `MUSE_BENCH_SAMPLED_EDITS=1` with a rendered edit prompt. This compares
fixed and adaptive verification at Pico's width cap of eight, temperature 0.7
and top-p 0.9. Both use prompt lookup. The adaptive arm sizes only learned
rounds. Check `copyRounds`, `copyAccepted`, `plainSteps` and the sampled
outputs alongside decode throughput. There is no token identity comparison
for these unseeded draws. Exclude repetition zero.

## Sampled verification

Set `MUSE_BENCH_TREE=1` for one text request at temperature 1, top-p 0.95 and
top-k 64. Use the same target and assistant for all runs. This mode excludes
sampled edits. The default matrix covers the ordinary speculative chain and
a fixed tree at widths 8 and 16, including the anchor. Short final rounds
can fall back to a chain. The fixed tree reserves a quarter of its rows for
alternatives.

Set `MUSE_MODES` to a comma-separated list, for example
`ordinary,chain-8,tree-16,tree-range-16,tree-grow-compact-16,tree-all-16`.
Use a single supported width at the end of each mode except `ordinary`,
which performs target-only sampling. Combine the flags below with hyphens.

| Flag | GenerateParameters.museDecodeOptions | Effect |
| --- | --- | --- |
| range | .deviceRanges | Build fixed-tree vocabulary and window indices with MLX. |
| compact | .compactSampling | Verify on the top-k target support after accounting for full-vocabulary mass. |
| span | .spanAttention | Use the fp16 Metal kernel for tree attention and for sliding chain layers after window wrap. |
| grow | .adaptiveTree | Allocate rows by estimated path probability with up to three draws per parent. Requires a 16-candidate Glimmer assistant and GPU. |
| overlap | .overlapDraft | Submit one next draft after updating the assistant history, before target cache commit. |
| all | .all | Enable the original five switches on the tree. |
| group | .groupedAttention | Verify groups of 16 heads using Apple10 tensor operations. |
| direct | .directHistory | With group, read history and proposals separately. |

For example, compare `tree-grow-compact-overlap-16` with
`tree-grow-compact-overlap-group-16` and `tree-grow-compact-overlap-group-direct-16`.
Grouped verification takes priority over scalar span attention. It requires fp16,
head dimension 128 and 2 to 16 rows. On chains it applies only to sliding layers
past window wrap. Normal causal attention stays native. Unsupported requests
keep the existing fallback. Prefill and commit semantics are unchanged.

`MUSE_MICRO=1` runs a synthetic attention comparison before loading weights.
It prints prefix length, width, method, max absolute error against masked SDPA
and median microseconds over seven batches of 32. Numeric suffixes vary the
target number of SIMD groups. The default is 320. For full model phase timing
set `MUSE_PHASES=1` with overlap disabled. Standard error records milliseconds
for draft, verify, settle and commit per speculative round. The barriers change
scheduling. Disable phase timing for throughput measurements. Add
`MUSE_QUALITY_GROUP=1` to the quality check below to test grouped direct reads.

In application code, set `useMuseDraftTree` separately. All switches default
off. The optimized route requires plain caches, fixed block sizing, a solo
unseeded text request with top-k sampling, no prompt lookup, processor or
log-probability reporting, and compatible Glimmer models. Compact sampling
requires no min-p and top-k at most 256. The span kernel supports head
dimension 128, up to 16 queries and float16. A fallback retains the stock
path on unsupported shapes. Adaptive growth replaces the fixed tree's
vocabulary-wide sibling draw. The `range` flag has less work left to do
when the other switches are active.

Use `MUSE_CHECK=1` for untimed validation. Add `MUSE_QUALITY=1` with the
30B Glimmer target and a prompt of at least 16 tokens to compare original
and span attention on identical tree rows and after committing a sibling.
The output gives input length, width, phase, row count, argmax agreements,
maximum logit error, mean and maximum total variation. `MUSE_GUARD=1`
enables a controller handshake. Each request prints `ready` and waits for
`run` on stdin so the driver can check memory and competing workloads.

`MUSE_SEED` sets the initial private streams for benchmarking and advances
by 17 per repetition. It leaves probability-ratio acceptance active. The
ordinary public seed selects a separate replay algorithm. Changes to the
sampling support, arithmetic or tree shape may change the continuation.
Check `treeRounds`, `adaptiveRounds` and `overlappedRounds` for actual use.
Discard repetition zero. Divide the sum of tokens after the first by the
sum of decode durations, and report per-run variation and tokens per call
alongside throughput. The run includes final synchronization.

## Glimmer prompt processing

For sampled tree runs, add `p1024` to set the prefill step ceiling to 1024.
Other supported sizes are 256, 512, 1536, 2048, 4096 and 8192. Add `win`
to use native causal window attention on ordinary sliding caches, or
`norm` for fused centered RMS normalization on 6656-wide hidden states.
Both switches default off and target multi-token, single-request fp16
text chunks on GPU. Window attention requires 128-wide heads. Fusion
changes reduction order and can change generated tokens.

Compare modes on the same rendered text token IDs with fresh caches.
The first mode supplies greedy tokens for the quality check. Each mode
reports logit deltas, total variation over the full vocabulary and argmax
agreement for the first prediction and 16 more on this fixed continuation.

```sh
export MUSE_BENCH_TREE=1
MUSE_PREFILL_QUALITY=1 MUSE_MODES=base,win,p1024-win,p1024-win-norm \
  "$BENCH" "$MUSE" "$ASSISTANT" "$INPUT" 33 1
mode=tree-grow-compact-overlap-group-direct
MUSE_SEED=34 MUSE_MODES="$mode-16,$mode-p1024-win-16,$mode-p1024-win-norm-16" \
  "$BENCH" "$MUSE" "$ASSISTANT" "$INPUT" 33 3
```

Report `firstTokenSeconds` after warmup. This wall time includes iterator
setup and obtaining the first token. Model loading and tokenization are
excluded. Keep the remaining generation settings fixed between runs.
