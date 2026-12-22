# Muse Glimmer 1.5 prefill at 16K to 64K tokens

**Keep 512 as the default and drop the native sliding-attention switch.**
Larger steps are faster at every length, and the gain grows with the prompt.
At 65,536 input tokens an ordinary step of 1,024 saves 2.5 s of 69 s. Native
sliding attention at 2,048 saves another 1.2 s, for extra model code, more
memory and steps that hold the GPU about four times as long as today's.

## Time to first token

Each cell is the median of six questions. Percentages compare with 512.

| Input tokens | 512 | 1,024 | 2,048, native window |
|---:|---:|---:|---:|
| 16,384 | 15.33 s | 15.16 s (1.1% less) | 14.95 s (2.4% less) |
| 32,768 | 31.86 s | 31.27 s (1.9% less) | 30.73 s (3.6% less) |
| 65,536 | 69.02 s | 66.55 s (3.6% less) | 65.37 s (5.3% less) |

1,024 beat 512 on all 18 questions, and 2,048 beat both on all 18. Decode
speed was the same for all three settings, within 0.1 tokens/s.

There is no run of ordinary attention at 2,048, so these numbers do not
separate the larger step from native attention. The [idle study](muse-prefill-idle.md)
compared them at 8,193 tokens: native attention was 2.4% faster than the
existing mask at 2,048. Native attention at 512 or 1,024 has not been measured.

## Peak MLX memory

| Input tokens | 512 | 1,024 | 2,048, native window |
|---:|---:|---:|---:|
| 16,384 | 15.99 GiB | 16.14 GiB | 16.30 GiB |
| 32,768 | 16.32 GiB | 16.56 GiB | 16.72 GiB |
| 65,536 | 17.17 GiB | 17.36 GiB | 17.49 GiB |

## Answers

All three settings answered 18 of 18 questions correctly, with identical
final answers. 1,024 also matched 512 token for token in the full output,
reasoning included, on all 18. The 2,048 native path matched on 9 of 18 and
reasoned differently on the rest. With every answer correct, this small set
cannot show a small loss in quality.

## What this means for serving

A step cannot be interrupted, so other requests wait for it. At these speeds a
step takes roughly 0.5 s at 512, 1 s at 1,024 and 2 s at 2,048. This is
arithmetic from the throughput above, not a measurement with several users.
Before raising the step for long prompts, measure how much it delays other
users' tokens.

## Rejected runs

The runner repeats a request when other apps use too much GPU time. All 17
rejected attempts were at 2,048. One had real competing work (14.6 s of GPU
time). The other 16 only passed the limit of 10 ms in a half-second sample,
with at most 0.11 s of other GPU time over the whole request. Why this affects
only 2,048 is unknown. Small tasks from other apps may be charged more time
while they wait behind the longer steps.

It does not change the result. Counting the rejected attempts, or only the
first attempt at each question, keeps the same order at every length:

| Input tokens | 1,024 | 2,048 accepted | 2,048 with rejected | 2,048 first attempts |
|---:|---:|---:|---:|---:|
| 16,384 | 15.16 s | 14.95 s | 14.96 s | 15.02 s |
| 32,768 | 31.27 s | 30.73 s | 30.73 s | 30.73 s |
| 65,536 | 66.55 s | 65.37 s | 65.40 s | 65.51 s |

## How this was measured

The run took place on 22 December 2026, 11:37 to 12:43 Pacific, on an M5 Max
with 128 GiB. It used the Release build of this branch with MLX Swift
`9ff2b130`, one request at a time, temperature zero and BF16 weights, without
DFlash or prefix sharing. The 63 accepted requests include one warmup per
setting and length. Each setting ran first, second and last equally often.
Thermal state was nominal or fair. Results may differ with FP16.

See the [run instructions](../Benchmarks/MusePrefillBench/README.md#long-context-comparison)
and the [summary table](muse-prefill-long/summary.csv). The questions are
synthetic. Raw logs are kept outside the repository.

Codex prepared the harness and questions. Claude Code ran it and wrote this
report. No serving configuration changed.
