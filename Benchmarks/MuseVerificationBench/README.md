# Muse DFlash verification on Apple silicon

Build the MuseVerificationBench scheme in Release and run the executable with a
local Muse Glimmer 1.5 text-capable checkpoint, its BF16 DFlash assistant, a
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

## What reproduced on the M5 Max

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
