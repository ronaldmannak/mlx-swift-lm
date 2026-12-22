# Native LFM3 DFlash2 replay on M5 Max

December 21, 2026 · Swift MLX · Phases 1 and 2

> [Live generation results](lfm3-live.md) include rollback, completed answers and the code stress test.

> **Follow-up.** The [token investigation](lfm3-token-parity.md) resolved the observed mismatches in the benchmark and measured the cost under different machine loads. The original results below describe the uncorrected verifier.

**Decision — hold rollback for an exactness decision.** The best timed
configuration was the locally quantized 4-bit drafter at width 15. Its
projected median was **3.16×**, with **106 ms** of median overhead available
before falling below 1.30×. It changed one greedy choice on code. Every
configuration that cleared the timing threshold changed at least one choice.
Only BF16 and 8-bit at width 1 preserved all tested IDs, at 0.97× and 1.04×.

This measures feasibility on saved greedy sequences. No live speculative
iterator, rollback, PicoCore changes or server integration were implemented.
The 1.30× timing threshold is for deciding whether to prototype. Exact ID
parity remains a separate release requirement.

## Timing and acceptance

The [benchmark instructions](../Benchmarks/LFM3ReplayBench/README.md)
give exact pins, checkpoint digests, commands, warmup, stopping and timing
rules. [Machine-readable results](lfm3-dflash2-replay-results.json) include
all 72 prompt and configuration pairs.

The primary sweep ran each configuration three times. Each speedup is the
median of six equally weighted workload medians. The last columns refer
to width 15. Tokens per verification pool the non-overlapping rounds.

| Draft | 1 proposal | 3 proposals | 7 proposals | 15 proposals | Emitted / round | Break-even | Budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 0.97× | 1.63× | 2.26× | 2.77× | 3.93 | 2.06 | +160 ms |
| 8-bit | 1.04× | 1.78× | 2.45× | 2.75× | 3.90 | 1.94 | +231 ms |
| 4-bit | 1.07× | 1.79× | 2.62× | 3.16× | 3.90 | 1.93 | +106 ms |

At 4-bit width 15, each sweep accepted 444 of 2,127 attempted proposals
(20.9%). The accepted prefixes plus corrections and bonuses emitted 597
tokens in 153 rounds. Prefill supplied another six. There were no ordinary
tail steps for that configuration. Mean draft and verification times were
5.11 ms and 10.89 ms per round. The separate every-position diagnostic lane
does not contribute to these estimates.

The next table uses the 4-bit draft at width 15.

| Prompt | In / out | Ordinary ms | Projected ms | Paired speedup | Emitted / round | Changed IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extraction | 38 / 30 | 193 | 49 | 3.85× | 9.67 | 0 |
| Prose | 28 / 128 | 752 | 491 | 1.55× | 2.95 | 0 |
| Code | 28 / 160 | 968 | 705 | 1.37× | 2.56 | 1 |
| Math | 40 / 160 | 1,061 | 398 | 2.51× | 4.97 | 0 |
| Chat | 591 / 96 | 705 | 209 | 3.81× | 9.50 | 0 |
| XML tool | 92 / 29 | 199 | 57 | 3.85× | 9.33 | 0 |

Times and paired ratios have independent medians. A different weighting
changes the headline. Dividing total ordinary time by total projected time
across the six requests in each trial gives 2.22×, 1.98× and 1.96× for the
4-bit width-15 configuration. Measuring to the last ordinary token instead
of the final GPU drain changes the equal-workload score from 3.16× to 3.12×.

Only extraction and tool calls reached EOS. Chat produced visible text
within the cap. Prose and code reopened a thinking span despite the
thinking-off template. Neither closed it before the limit. Math also
reached its cap during reasoning. Those three have no visible-answer
latency. Results describe token generation on six synthetic examples.
They do not establish completed-answer quality or production coverage.

## Where exactness failed

Serial feature capture matched all 603 ordinary output IDs per sweep,
including stops. Each trace starts verification from a disposable copy of
the serial prefix cache. Comparisons include the first correction or bonus
and exclude rows after a rejection. Identical prefixes reproduced all 16
configuration-specific discrepancies in the first sweep. They occurred at
four zero-based positions, all in code. The same positions recurred on the
next two sweeps.

| Index | Width | Precision | Ordinary ID | Block ID | Ordinary top-two gap | Block gap |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 104 | 7 | all | 310 | 690 | 0 | 0.125 |
| 117 | 3, 7, 15 | all | 1028 | 278 | 0.125 | 0 |
| 134 | 1 | 4-bit | 342 | 22 | 0.125 | 0 |
| 142 | 3 | all | 3021 | 2868 | 0.125 | 0 |

At index 117 the target preferred “ most” in serial decoding. Block
verification tied it with “ the” and selected the latter. Projecting just the affected hidden row from the
block restored the ordinary choice in 0 of 16 comparisons. The hidden
row itself differed from serial decoding in 16 of 16 comparisons.
No tie received an exemption. A live divergence could change the rest of
the reply. The estimates continue on the saved path. A useful next test
is whether an exact verifier can stay within the timing budget.

## Memory, controls and uncertainty

| Draft | Draft weights | Peak during draft load | Peak during replay |
| --- | ---: | ---: | ---: |
| BF16 | 678 MB | 2,019 MB | 2,507 MB |
| 8-bit | 422 MB | 2,309 MB | 2,251 MB |
| 4-bit | 285 MB | 2,173 MB | 2,115 MB |

Decimal MB, MLX active allocations. The target alone peaked at 1,824 MB.
Local quantization keeps both selector codebooks in BF16 and still needs
the 678 MB BF16 download. The peak during conversion can exceed the steady
replay peak. Replay retains five independent draft contexts, serial target
state and a disposable verifier cache. Live peak memory remains unknown.

* Apple M5 Max, 128 GiB, AC power, macOS 27.2.1, Xcode 27.2, arm64 Release,
  Swift coverage disabled. Ordinary and candidate calls were sequential.
  All recorded thermal states were nominal. Other Pico server processes
  were active. Ordinary decode varied from 3.49 to 16.65 ms per token.
  The three 4-bit width-15 trial medians were 3.13×, 2.85× and 3.14×.
  In a separate fourth sweep, two Pico AI Server processes were present in
  all 70 load samples. The 4-bit width-15 median was 3.10× and the ratio
  of total times was 1.96×. Code alone fell to 1.15×. This repeat reproduced
  the same acceptance counts and changed IDs. Recheck the timing under
  isolated load before choosing between precisions.
* The median 4-bit capture first token was 7.2 ms earlier than the ordinary
  iterator's first return. The iterator already schedules another step.
  Replay charges prompt context projection in the first draft call. This
  comparison cannot establish the live 95th-percentile first-token bound.
* Projection includes prompt capture, full drafting and selector, all
  attempted verifier rows, and ordinary tails. It excludes preparing copies
  of prefix caches, rollback, stream delivery, sampling and server work.
  A copied attention cache loses spare capacity and can make the timed
  append more expensive.
* The independent target fixture uses Liquid's PyTorch model with 24 small
  layers. The maximum absolute feature error was 5.96e−8 at selected rows
  around 256 and 512. The independent PyTorch DFlash2 fixture passed for
  context keys and values, five layer outputs, logits, candidate scores
  and greedy IDs in eager and compiled MLX. These fixtures use synthetic
  weights. Real-checkpoint acceptance and exactness are measured separately.
* The focused Xcode run passed 32 XCTest and 47 Swift Testing tests, including
  4K, 16K and 32K chunk comparisons on the small model. The convolution
  cache test now compares stored values exactly with an independent projection
  of each same-size chunk. The full-sequence output check remains in place.
  All seven Python accounting tests and the formatting check passed.
