# Muse Glimmer 1.5 GPU prefill on M5 Max

**Keep the 512-token default.** For a latency experiment, start with a 1,024-token
ceiling. That setting beat the default in all 12 paired long-prompt trials. Its
median first-token time fell by 5.5–12.5%, with up to 199 MiB more peak active MLX
memory. On one prompt, every larger ceiling changed the generated sequence.

## Chunk-size sweep

Times are median seconds to the first returned token. Each column uses the same
four rounds and identical input IDs. Percentages compare medians with stock.
A negative change means less waiting.

| Input IDs | Stock 512 | 1,024 | 2,048 | 4,096 |
|---:|---:|---:|---:|---:|
| 163 | 0.413 | 0.464 | 0.364 | 0.490 |
| 3,001 | 4.800 | **4.199** (−12.5%) | 4.392 (−8.5%) | 4.429 (−7.7%) |
| 4,097 | 6.495 | 6.135 (−5.5%) | **6.063** (−6.7%) | 6.668 (+2.7%) |
| 8,193 | 12.810 | **11.651** (−9.0%) | 12.432 (−2.9%) | 12.295 (−4.0%) |

All 16 measured short requests used a single 162-token chunk plus the final
token. Their timings varied even though the computation was identical. Other
Pico instances and GPU clients were active during all 48 measured long requests.
Sampling Metal activity at roughly half-second intervals detected other clients
in every long run. These measurements describe this Mac under shared load.
An idle run is still needed to estimate isolated speedups.

| Input IDs | Peak MLX GiB at 512 | At 1,024 | At 2,048 | At 4,096 |
|---:|---:|---:|---:|---:|
| 163 | 14.990 | 14.990 | 14.990 | 14.990 |
| 3,001 | 15.620 | 15.814 | 15.797 | 15.995 |
| 4,097 | 15.669 | 15.852 | 15.874 | 16.056 |
| 8,193 | 15.775 | 15.925 | 16.024 | 16.259 |

On the 4,097-token fixture the stock time range was 6.436–6.602 s, compared
with 5.800–6.246 s at 1,024 and 5.759–6.157 s at 2,048. The latter two
overlap. On 8,193 IDs the stock range was 11.833–14.414 s and the 1,024
range was 11.291–14.123 s. The corresponding medians of effective input
tokens per second were 640 and 703. The four per-round gains at 1,024 were
11.7%, 2.0%, 3.5% and 7.4%. No setting reached a 20% median reduction.

The decode path was unchanged. For 4,097 input IDs, median post-first-token
rates including the last GPU drain were 9.95, 9.95, 9.95 and 10.04 tokens/s
in ascending ceiling order. At 8,193 they ranged from 9.55 to 10.89. Shared
load and the short output make this a coarse regression check.

## Greedy output

All 32 IDs matched stock for every measured 163-, 4,097- and 8,193-token
request. On the 3,001-token fixture each ceiling gave a repeatable sequence,
but all three larger settings changed the 21st token. Balanced chunks were
500, 1,000, 1,500 and 3,000 tokens respectively. A separate 21-token replay
with log probabilities enabled reproduced every prefix.

| Ceiling | Greedy ID at position 21 | Gap to runner-up in log probability |
|---:|---:|---:|
| 512 | 4182 | 0.0625 |
| 1,024 | 9870 | 0.0625 |
| 2,048 | 9870 | 0.2500 |
| 4,096 | 2500 | 0 (four-way tie) |

The first 20 IDs agree, so this difference precedes any change in the
generated context. Small numerical differences can change a close decision.
These checks establish a reproducibility difference. They do not measure
downstream answer quality.

## Separate sliding-window experiment

The optional path uses MLX's causal attention window for the sliding layers
when a dense mask would otherwise be needed. An ordinary rotating cache
exposes at most 2,047 older rows followed by the new rows. The native
window must exclude keys that are 2,048 or more positions behind each
query, including within an oversized chunk.

| Input IDs | Ceiling | Existing mask | Native window | Change | Faster pairs | Peak GiB, mask / window |
|---:|---:|---:|---:|---:|---:|---:|
| 4,097 | 2,048 | 5.977 s | 5.876 s | −1.7% | 2/4 | 15.874 / 15.899 |
| 4,097 | 4,096 | 6.435 s | 6.551 s | +1.8% | 2/4 | 16.056 / 16.040 |
| 8,193 | 2,048 | 13.291 s | 13.160 s | −1.0% | 3/4 | 16.024 / 16.084 |
| 8,193 | 4,096 | 14.084 s | 12.789 s | −9.2% | 4/4 | 16.259 / 16.236 |

The 8,193-ID, 4,096-ceiling case merits a repeat on an idle GPU. The
comparison uses its own same-size control. The gains cannot be added to
the chunk-size sweep. All 32 output IDs matched the stock 512 reference
on both prompts in every window run. Measured thermal states were nominal
in the chunk sweep and nominal or fair in this experiment. Other GPU clients
overlapped all measured window requests.

Counters on the Swift side recorded 39 window calls for each 4,097-ID
request, then 117 at the 2,048 ceiling and 78 at 4,096 for 8,193 IDs.
Controls recorded zero. They verify dispatch to the MLX window API.
The 18 Muse forward tests passed, including equivalence tests at head
dimensions 8 and 128, cache offsets and pinned-prefix fallback.

## Reproduction

Measured on 21 December 2026 on a 40-core GPU Apple M5 Max with 128 GiB of
unified memory, macOS 27.2.1 (26B131), Xcode 27.2 (27B52), arm64 Release.
PicoServer at `eec69121` pins PicoCore `68c06170`, MLX Swift LM
`f7534d3589fcea6e6d13283c32feeaad17bd7a4a` and MLX Swift
`e8a749ff2b806e014e10c03574781db7dfc34d68`. Both executables used that
MLX Swift checkout. The standalone package's `9ff2b130` has the same source
tree. Xcode emitted Swift profiling flags in both Release builds.

See [the benchmark commands](../Benchmarks/MusePrefillBench/README.md).
The Duckets 30B MLX affine 4-bit group-64 checkpoint and pre-rendered text
IDs were held fixed. Model load and tokenization were excluded. Each prompt
and mode had a warmup followed by four counterbalanced repetitions, a fresh
cache, temperature zero and 32 generated IDs. No ANE, speculative decoding,
prefix sharing, other requests in the benchmark process or HTTP were involved.

The first sweep ran the original reader. Its JSON uses step 0 for the unset
default, which resolved to 512. The second executable adds the window
experiment, records the effective step and times the final synchronization
separately within the decode interval. Compare modes within each invocation.
A score replay is diagnostic only. The [raw size runs](muse-prefill-m5/sizes.jsonl),
[score replays](muse-prefill-m5/scores.jsonl) and [paired window runs](muse-prefill-m5/window.jsonl)
include the warmups as repetition zero.

Codex prepared the prototype, ran the checks and summarized the measurements.
