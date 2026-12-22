# Muse Glimmer 1.5 on an idle M5 Max

**Keep 512 as the default.** On this Mac, 1,024 won every long-prompt pair
but saved less than 1% on those prompts and used up to 199 MiB more
peak active memory.
The final answers matched across the two settings on all 36 questions
in both modes. The token distributions differed, and the changes in
prediction quality were small and mixed. The 2,048 native-window path
merits a separate comparison if long requests dominate.

## First-token latency

A 1,024-token ceiling saved **10 to 46 ms** relative to the 512-token default.
It was faster in all 12 paired long-prompt trials. The median reductions
were 0.37–0.61%, far smaller than the 5.5–12.5% seen on the
[earlier run under load](muse-prefill-m5.md). Increasing the ceiling again
cost time for every long prompt.

Each cell is median milliseconds from iterator creation through the first
returned greedy token over four measured rounds. Model load and tokenization
are excluded. Percentages use the unrounded medians.

| Input IDs | 512 | 1,024 | 2,048 | 4,096 | Time saved at 1,024 | Extra peak MLX memory |
|---:|---:|---:|---:|---:|---:|---:|
| 163 | 229.55 | 229.38 | 229.48 | 229.46 | 0.17 ms (control) | 0 MiB |
| 3,001 | 2,796.88 | 2,786.66 | 2,810.78 | 2,839.15 | 10.22 ms (0.37%) | 198.6 MiB |
| 4,097 | 3,739.66 | 3,718.99 | 3,795.06 | 3,913.08 | 20.67 ms (0.55%) | 187.8 MiB |
| 8,193 | 7,526.34 | 7,480.47 | 7,626.82 | 7,872.85 | 45.87 ms (0.61%) | 154.3 MiB |

All settings used the same 162-token forward plus the final token in the
short control. For long prompts, Muse reserves the last input token and
balances the rest. At 3,001 IDs, for example, the default uses six chunks
of 500 and the 1,024 setting uses three of 1,000. Each timed call used
fresh KV state. Steady decode was similar. At 8,193 IDs the medians were
30.76 versus 30.70 tokens/s at 512 and 1,024 respectively, including the final
GPU drain. Peak memory includes the model and excludes MLX allocator cache
and non-MLX allocations.

The 80 requests including warmups took about 371 seconds in total. The
GPU counters attributed 56 ms to other clients, with a maximum of 0.213%
of any one request. In a stricter check, nine of the twelve long-prompt
pairs had zero observed time from any other GPU client on both requests.
All nine still favored 1,024, by 8.2–58.2 ms. All 80 output sequences
reproduced their counterparts from the previous run.

At 3,001 IDs the two ceilings differed at generated token 21 in all four
measured rounds. The other three fixtures matched through all 32 generated
IDs. The 3,001-token divergence alone cannot establish a change in answer
accuracy because the short trace ends before the answer. Two diagnostic
replays per ceiling reproduced the same 21-token prefixes. At that
position, 512 and 1,024 chose different IDs (4182 and 9870 respectively)
with the same 0.0625 log probability lead over their runner-up.

A separate timing observation comes from the 621-ID quality prompts.
The 1,024 setting used one forward of 620 instead of two of 310. It
won all six chat pairs, with a median paired saving of 24.8 ms (3.85%).
Direct mode saved 25.6 ms (3.97%). These single trials per question
suggest a larger relative gain when the entire prefix fits in one
forward. A dedicated sweep around 512–1,024 would test that hypothesis.

## Final answers

Both settings returned **36 of 36 correct answers in ordinary chat**.
In the separate direct-answer test both got **25 of 36**. Within each mode,
the two ceilings had identical user-facing answer IDs on every question,
including every mistake. There were no incomplete answers.

| Task | Chat 512 | Chat 1,024 | Direct 512 | Direct 1,024 |
|---|---:|---:|---:|---:|
| Lookup | 6/6 | 6/6 | 6/6 | 6/6 |
| Three linked lookups | 6/6 | 6/6 | 6/6 | 6/6 |
| Arithmetic | 6/6 | 6/6 | 2/6 | 2/6 |
| Python output | 6/6 | 6/6 | 2/6 | 2/6 |
| JSON extraction | 6/6 | 6/6 | 6/6 | 6/6 |
| Letter manipulation | 6/6 | 6/6 | 3/6 | 3/6 |

The suite has 36 synthetic questions. Each family has one question at
621, 1,025, 2,049, 3,001, 4,097 and 6,145 input IDs. Relevant facts move
from near the start to near the end of the filler records. Each question
runs once per setting with the first setting alternating across questions
and lengths. Both settings see the same input IDs in each pair.

Ordinary chat uses the rendered Muse prompt and permits up to 768 generated
IDs. Direct mode supplies the user-facing answer header up front, allows
48 output IDs and adjusts whitespace to preserve the input length.
We grade the final answer after trimming exterior whitespace. JSON is
checked for exactly the expected keys, values and types. The two modes
reuse questions, so the results represent 36 distinct problems.

On the 3,001-ID arithmetic question, the two chat runs generated 102 and
101 total IDs, respectively, before finishing with identical answer IDs.
The public answers alone cannot establish that every intermediate token
was identical. This small test also has a ceiling effect in ordinary chat.
It cannot rule out regressions on open-ended writing, multi-turn chats,
tools, images or more difficult code tasks.

## Identical continuations

The worker scored 64 known next tokens per passage under both ceilings.
Using the same preceding tokens at every position keeps one early change
from altering the rest of the test. Lower perplexity means higher average
likelihood of the recorded text. Top choices count changes in the model's
most likely token. Hits count matches to the actual token, and KL is the
average divergence from the 512 distribution to 1,024 in nats.

| Set | Tokens | Perplexity 512 | Perplexity 1,024 | Changed top choices | Hits 512 / 1,024 | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| 32 initial passages | 2,048 | 3.67775 | 3.67625 | 3 | 1,455 / 1,455 | 0.000093 |
| 20 extra lengths | 1,280 | 3.23312 | 3.23727 | 1 | 929 / 928 | 0.000450 |

Only the five 3,001-ID passages in the initial set changed any recorded
reference log probability. The other 27 showed no measured change.
Three passages had lower mean loss with 1,024 and two had higher loss.
The change in overall perplexity was -0.041%.

The second set is exploratory. After seeing that concentration at 3,001,
we sampled 20 irregular input lengths between 1,200 and 3,500 tokens
and used different offsets into two Swift files and two documents.
Reference log probabilities changed in 9 of 20 passages.
Perplexity rose 0.128%. The sole change of top choice in this follow-up
was at an input length of 3,298. Across both sets, four of 3,328 top
predictions changed. The 512 setting scored 2,384 hits and 1,024 scored
2,383.
The excerpts come from this checkout, can overlap and represent a narrow
domain. These differences do not demonstrate a general quality advantage.

## Sliding window

The native path won 16 of 16 pairwise comparisons against the existing
mask at the same ceiling. All 40 requests including warmups matched the
corresponding 512-token reference for 32 generated IDs. This comparison
has its own controls and covers only these two prompts. The answer-quality
tests below use the existing mask.

| Input IDs | Ceiling | Existing mask, ms | Native window, ms | Time saved |
|---:|---:|---:|---:|---:|
| 4,097 | 2,048 | 3,794.96 | 3,724.61 | 1.85% |
| 4,097 | 4,096 | 3,915.06 | 3,770.57 | 3.69% |
| 8,193 | 2,048 | 7,612.89 | 7,427.91 | 2.43% |
| 8,193 | 4,096 | 7,856.21 | 7,484.80 | 4.73% |

The 2,048 native window at 8,193 IDs had the best median in either sweep.
It was about 53 ms ahead of ordinary 1,024, a cross-sweep observation
that needs a direct paired comparison. The 4,096 ceiling had a larger
percentage gain because its own mask control was slower.

## How this was measured

The full rerun started on 22 December 2026 (Pacific time) on an Apple
M5 Max with 40 GPU cores and 128 GiB of unified memory. The benchmark
used macOS 27.2.1, Xcode 27.2 and arm64 Release, with the same model,
MLX versions and prompt IDs as the earlier run. The model was
`Duckets/Muse-Glimmer-1.5-30B-MLX-4bit`, group size 64, at revision
`abc57252e3b888a9ee9cf89c2658cc9d66e3e551`. The four downloaded weight
files matched the recorded sizes and SHA-256 hashes.

The prototype at `bd4ef4e0` is based on MLX Swift LM `f7534d35`, pinned
by PicoServer `eec69121`. This run changed only the benchmark harness
and used the Pico MLX Swift revision `e8a749ff2b806e014e10c03574781db7dfc34d68`.
The ordinary 512 baseline leaves the model step unset. The benchmark
verifies chunk boundaries during generation. The app defaults are unchanged.

The GPU worker runs a single text request at a time with fresh caches,
temperature zero and no ANE, DFlash, prefix sharing, HTTP or concurrent
serving. The timing sweeps use 32 output IDs, one warmup per setting and
four rounds that balance positions and preceding settings. The diagnostic
21-token replay and all quality checks are separate from the timing medians.

The controller waited for ten seconds of low activity both before and after
model loading, requiring at most 5% device utilization and 1% client time.
During each request it sampled per-client GPU time about twice a second.
Other clients could consume at most 1% of wall time across each request
and through the first token, with a 10 ms limit per sample. It repeated
requests that failed these checks after waiting for idle again. Short-lived
clients may escape sampling. Earlier partial runs between other workloads
are excluded.

All 304 main requests and 20 exploratory comparisons began and ended
at nominal thermal state. Other-client GPU time stayed below 0.37% of
every accepted request. Two window requests exceeded the per-sample
limit and were repeated. The main study ran from 00:33:51 to 00:58:56
Pacific. The follow-up finished at 01:01:00.

See the [run instructions](../Benchmarks/MusePrefillBench/README.md) and
[raw measurements](muse-prefill-idle/). The inputs are reproducible from
the recorded [manifest](muse-prefill-idle/manifest.json), local tokenizer
and pinned checkout.

Codex prepared the harness and questions, ran the experiments and checks,
and wrote this report. No serving configuration changed.
