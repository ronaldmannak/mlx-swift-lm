# LFM3 DFlash2 live generation on the M5 Max

December 21, 2026 · Native Swift MLX · Greedy text · One request at a time

**Fast at 15 proposals cut elapsed time by 42% on the longer benchmark and by 50% on the original token budgets. Exact at 7 saved 13% and 33%, respectively.** Fast changed the continuation on three of the six longer prompts. Exact preserved every ordinary token in both sets.

## Matched generation at the original token limits

Six warm sweeps measured 108 generations in one Release process. Each prompt ran once in every ordering of ordinary, fast and exact. Each path started with an empty cache. All three generated a total of 603 tokens per sweep. The control IDs matched the earlier reference. All measured thermal states were nominal.

| Method | Median total for six requests | Tokens/s including prefill | Speedup vs ordinary | Range across sweeps | Median time to first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary MLX | 15.30 s | 39.4 | 1.00× | — | 67 ms |
| Fast, 15 | 7.22 s | 83.7 | **2.00×** | 1.32–2.55× | 60 ms |
| Exact, 7 | 9.73 s | 62.0 | **1.49×** | 1.26–1.82× | 47 ms |

Fast won 34 of 36 requests against ordinary MLX and exact won 33. Fast beat exact in five of six sweeps, with a 1.35× median speedup or 26% less elapsed time. The earlier paired replay estimate for fast versus exact was 1.31×. Different loads prevent estimating the cost of rollback by subtracting the old timings.

| Sweep | Ordinary | Fast | Exact | Fast vs ordinary | Exact vs ordinary |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.60 s | 5.01 s | 4.72 s | 1.32× | 1.40× |
| 2 | 12.39 s | 7.53 s | 9.81 s | 1.64× | 1.26× |
| 3 | 15.49 s | 7.58 s | 8.79 s | 2.04× | 1.76× |
| 4 | 15.11 s | 7.69 s | 11.64 s | 1.96× | 1.30× |
| 5 | 15.53 s | 6.41 s | 9.82 s | 2.42× | 1.58× |
| 6 | 17.60 s | 6.91 s | 9.65 s | 2.55× | 1.82× |

Ending the timer at the last token's arrival instead of waiting for final GPU synchronization gives 1.99× fast and 1.48× exact. Ordinary MLX queues another step before yielding its token. Both timings include verification and rollback during generation.

The speedups are medians of paired ratios of summed request times within each sweep. Total times and throughput are independent medians across sweeps. Time to first token is the median across 36 individual requests per mode, including reasoning tokens. Other Pico server jobs were active in every load sample. Ordinary elapsed time varied by 2.67×. This makes the ratios load-sensitive, especially for short requests. Repeat on an idle machine before selecting defaults.

### Where the time went

| Prompt | Prompt / output IDs | Fast vs ordinary | Exact vs ordinary | Original stopping point |
| --- | ---: | ---: | ---: | --- |
| Extraction | 38 / 30 | 3.97× | 2.82× | EOS |
| Prose | 28 / 128 | 1.55× | 1.14× | Reasoning |
| Code | 28 / 160 | 1.51× | 1.20× | Reasoning |
| Math | 40 / 160 | 2.67× | 1.80× | Reasoning |
| Chat | 591 / 96 | 4.36× | 2.13× | Partial visible reply |
| XML tool | 92 / 29 | 3.50× | 2.67× | EOS |

Giving each prompt equal weight yields 3.09× for fast and 1.97× for exact. Longer, less predictable responses have more influence on elapsed time across all six prompts.

| Per six prompts | Fast | Exact |
| --- | ---: | ---: |
| Draft rounds | 151 | 166 |
| Rounds with discarded rows | 138 | 130 |
| Accepted proposals / attempted | 446 / 2,128 | 430 / 1,131 |
| Emitted tokens per round | 3.95 | 3.59 |
| Ordinary final steps | 0 | 1 |

After six first tokens, some rounds end at an accepted EOS and omit the usual bonus. Exact matched all 3,618 output IDs across the six sweeps. Fast produced identical IDs on five prompts. On code, output first changed at zero-based index 85 in all six sweeps. The next 75 positions including that token all differed. The earlier replay first changed at 117 because it restarted each round on the ordinary prefix. In live generation the native path carries its own block-computed cache and draft features forward, including earlier numerical differences even while the greedy choices still agree.

## Longer requests with a 2,048-token budget

The second run used the same input IDs, a 2,048-token ceiling and three measured sweeps after a full warmup. Each mode ran in each position six times across the 18 prompt comparisons. Individual prompts covered three of the six possible orders. Results are kept separate because the request lengths and machine load changed. Between one and three other Pico server processes were present.

| Method | Output tokens per sweep | Median total time | Median speedup | Range | Median tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 5,386 | 64.92 s | 1.00× | — | 83.0 |
| Fast, 15 | 5,273 | 39.75 s | **1.72×** | 1.38–1.85× | 132.7 |
| Exact, 7 | 5,386 | 51.64 s | **1.15×** | 1.07–1.43× | 104.3 |

Fast was 1.30× as fast as exact by elapsed time. Its output was 2.1% shorter than ordinary across all six requests. The median paired gain in tokens per second versus ordinary was 1.68× for fast and 1.15× for exact. On just the five requests that reached EOS in all three modes, fast measured 1.70× and exact 1.19× by elapsed time. These numbers include reasoning tokens. The code request hit the cap in each sweep and is excluded from the five-request comparison.

| Prompt | Ordinary and exact IDs | Fast IDs | Fast vs ordinary | Exact vs ordinary | First fast difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extraction | 30 | 30 | 3.80× | 3.08× | None |
| Prose | 1,566 | 1,777 | 1.11× | 0.93× | 192 |
| Code | 2,048 | 2,048 | 1.64× | 1.08× | 85 |
| Math | 1,611 | 1,287 | 2.58× | 1.49× | 332 |
| Chat | 102 | 102 | 3.44× | 2.24× | None |
| XML tool | 29 | 29 | 4.04× | 2.55× | None |

Exact matched all 16,158 ordinary IDs across three sweeps. Fast changed three of the six continuations every time. The prose response grew by 211 tokens, and the math response shrank by 324. Both math answers gave the correct round-trip average of approximately 51.4 mph. The prose answers differed in wording and content. Checking these outputs does not establish equivalent quality.

The per-request median time to the first visible math answer was 13.80 s ordinary, 4.62 s fast, and 8.47 s exact. For prose it was 15.64 s, 14.95 s, and 12.05 s, respectively. The code prompt remained in reasoning throughout the 2,048-token budget. Across all six prompts the median first-token times were 40 ms, 21 ms and 28 ms respectively. Large run-to-run variations prevent attributing small first-token differences to either verifier.

Fast emitted 3.31 tokens per draft round and exact emitted 3.12. The longer prompts spent more time on low-acceptance text. Across the three sweeps fast beat ordinary on 17 of 18 requests, exact on 16 of 18. Exact was slightly slower on prose in the median. This is why the result for the short prompts should not be used as a general latency estimate.

## Code at 8,192 tokens

This is one measured stress test after a full warmup. Every mode hit the limit. Ordinary and exact had started presenting a solution but stopped partway through an example. Fast was still inside the reasoning span. It produced **no visible answer** within the budget. Its 1.29× throughput gain on this prompt did not translate to a faster usable solution.

| Method | Time to 8,192 tokens | First visible answer | Output compared with ordinary |
| --- | ---: | ---: | --- |
| Ordinary | 90.31 s | 77.08 s | Reference |
| Fast, 15 | 69.91 s | None | First change at 85 |
| Exact, 7 | 79.76 s | 69.27 s | All IDs matched |

Across the original, longer and code-only measurements, exact matched all 27,968 ordinary output IDs. The repeated prompts establish repeatability on this hardware and checkpoint. They do not establish exactness for every prompt.

**Recommendation.** Retain ordinary MLX as the default. Exact is a candidate for a selective pilot on requests with high acceptance, such as extraction and tools. Fast should remain experimental. It clears the 1.30× timing target across both six-prompt sets, but the code example demonstrates that passing the throughput target can still leave the user without an answer. Before choosing a default, repeat under isolated load on held-out prompts and measure the share of completed, correct answers within a fixed time and token budget.

## What the measurement includes

Each timer starts with already rendered input IDs before cache allocation and ends after the last generated token and GPU synchronization. This includes prefill, draft proposals, target verification, accepting or correcting tokens, rollback, CPU readback, and any single-token tail. Loading the models, warming kernels, prompt rendering, decoding IDs into text, HTTP transport and the Pico user interface are outside the timer. These are end-to-end measurements of local generation in the native MLX harness. No EngineRouter or Pico server setting changed.

The comparison used the M5 Max with 128 GiB on AC power, macOS 27.2.1 and Xcode 27.2. The benchmark links Pico's pinned mlx-swift revision `e8a749ff` with the mlx-swift-lm fork based at `f7534d35`. One process hosts the same LFM3-1.7B OptiQ 4-bit target and locally quantized 4-bit DFlash2 draft for all three paths. Ordinary decoding uses the standard greedy `TokenIterator` with the draft resident but inactive. Peak active MLX allocations in the original runs were about 2.11 GB per mode. This arrangement does not measure the extra cost of loading a draft compared with an ordinary-only server. Ordinary MLX clears the allocator cache periodically and drains autoreleased objects per token. The speculative paths use a request-level autorelease pool. The MLX peak figures do not measure total host memory.

## Rollback checks

* The real checkpoint passed all 240 retained-prefix cases across ten starting offsets from 241 through 1,025. These include a first-token rejection, every intermediate rejection and full acceptance at each width. The checks cover retained key and value rows and the next token's full logits. Exact uses a one-row-at-a-time reference. Fast varies the rejected suffix while preserving block shape to isolate rejected-state leakage.
* Short convolution tests compare the retained state with independently sliced projected inputs, then compare the next convolution output. Explicit stop cases exercise EOS as a correction, a matched draft token and a bonus. The timed runs include actual EOS and token-limit exits.
* The [benchmark guide](../Benchmarks/LFM3ReplayBench/README.md#live-greedy-generation-with-rollback) lists the release revisions, weight digests, build commands and cache algorithm. The development prompts are synthetic. Performance on longer contexts, concurrent generation, sampled requests and prefix reuse remains unmeasured.
