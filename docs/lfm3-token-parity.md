# LFM3 greedy token investigation

December 21, 2026 · Apple M5 Max · Native MLX · Offline verification only

> [Live generation results](lfm3-live.md) include rollback, completed answers and the code stress test.

**The original mismatches came from shape-dependent rounding in the
quantized target.** With identical input IDs and cache prefixes, the
one-token and block calls used different reduction orders. The block
also changed attention arithmetic when it exceeded eight queries. No
rejection, cache rollback, tie waiver or draft token substitution was
needed to reproduce or remove the differences.

For the practical performance decision, see the [final Release measurements](#final-xcode-release-checks-under-lower-load). The size of the benefit depended strongly on concurrent work.

## The code prompt at output index 117

The 4-bit draft's 15 proposals followed token 116. The target cache
already held the 28 prompt tokens and 116 output tokens. The verifier
processed the anchor plus the 15 proposed tokens in one call.
Indices are zero-based.

1. The embedding and first operator normalization agreed exactly.
   The first difference was in layer 0's 8-bit convolution input projection.
   Of 6,144 values in the anchor row, 2,489 differed. The largest absolute
   change was 0.0078125. One-row projection math reduced the error to zero.
   The maximum absolute difference after layer 0 was 0.0009765625.
2. After 24 layers and final normalization the maximum absolute difference
   was 0.125. In ordinary decoding ID 1028 (“ most”) beat ID 278 (“ the”)
   by 0.125. The block tied the two scores and chose 278. Projecting that
   block's hidden row separately left the tie intact.
3. Using the one-token projection arithmetic restored ID 1028. At 16 rows
   the first remaining hidden difference moved to layer 2, the first
   attention layer. Limiting attention groups to eight removed it.

The [original investigation](lfm3-dflash2-replay.md) found four unique
positions on the code prompt. Their 16 cases across widths and draft
precisions all reproduced with the frozen original proposals. Each check
includes the whole proposed suffix in the block, comparing only through
the changed row. The serial reference sees exactly the valid prefix.

| Verifier setting | Changed choices / 16 | Cases with hidden differences | Cases with logit differences |
| --- | ---: | ---: | ---: |
| Original | 16 | 16 | 16 |
| Group attention only | 16 | 16 | 16 |
| One-row projections only | 0 | 3 | 3 |
| Both changes | 0 | 0 | 0 |
| One-row projections and one query at a time | 0 | 0 | 0 |

## What changed

Only the benchmark has new options. `--grouped` reshapes all 153 affine
target projections and the tied vocabulary projection for one row per
batch with shared weights. It groups output channels in tiles of 512
where possible. `--shared` uses an MLXFast Metal kernel for eligible BF16
inputs and the grouped implementation for other shapes. It loads the
same packed values once for two or four inputs while retaining the
single-token per-lane accumulation order, group scales, biases and SIMD
reduction. The draft, control and prefill stay on their original paths.

Both options split attention into at most eight queries. Sliding layers
use individual updates when a group reaches the 256-token ring boundary.
Full attention uses individual queries at and beyond 1,024 keys. This
keeps the tested cache ordering and attention reductions aligned with
ordinary decode. These cutoffs reflect this checkpoint and backend.

See the pinned MLX [quantized dispatch](https://github.com/PicoMLX/mlx-swift/blob/e8a749ff2b806e014e10c03574781db7dfc34d68/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp),
[one-row kernel](https://github.com/PicoMLX/mlx-swift/blob/e8a749ff2b806e014e10c03574781db7dfc34d68/Source/Cmlx/mlx/mlx/backend/metal/kernels/quantized.h)
and [attention dispatch](https://github.com/PicoMLX/mlx-swift/blob/e8a749ff2b806e014e10c03574781db7dfc34d68/Source/Cmlx/mlx/mlx/backend/metal/scaled_dot_product_attention.cpp).

## Numerical checks

Both approaches matched all 24 post-layer residuals, final hidden states
and 128,000 logits per row in the consecutive-block audit. The maximum
observed absolute error was zero. For each approach the audit compared
2,223 rows across three chunk sizes (4, 8, 16). Each size included 597
decode rows from six saved workloads and 144 synthetic rows in three
48-token sequences beginning at offsets 241, 497 and 1,009. The latter
cross 256, 512 and 1,024. Each run kept independent serial and grouped
caches across consecutive chunks. Rejected proposals never entered
those caches.

For timing, both variants used the same 4-bit drafter, six prompts and
three warm repetitions per width. The ordinary target IDs, all-position
matches and proposed sequences agreed with the original traces. Every
configuration preserved all 603 stop-inclusive IDs on each sweep. The
first ID per prompt comes from prefill. No logit tolerance was used for
greedy IDs.

## Timing under heavier load

| Verifier | Proposals | Median speedup | Aggregate speedup | Median budget |
| --- | ---: | ---: | ---: | ---: |
| Grouped MLX | 1 | 0.91× | 0.88× | −434 ms |
| Grouped MLX | 3 | 1.39× | 1.22× | +43 ms |
| Grouped MLX | 7 | 1.62× | 1.22× | +62 ms |
| Grouped MLX | 15 | 1.52× | 0.95× | −151 ms |
| MLXFast shared weights | 1 | 1.08× | 1.00× | −103 ms |
| MLXFast shared weights | 3 | 1.66× | 1.46× | +181 ms |
| **MLXFast shared weights** | **7** | **2.16×** | **1.69×** | **+282 ms** |
| MLXFast shared weights | 15 | 2.22× | 1.40× | +188 ms |

The two leading options differ most on prose and code.

| Workload | Shared weights, 7 proposals | Shared weights, 15 proposals |
| --- | ---: | ---: |
| Extraction | 3.01× | 3.13× |
| Prose | 1.71× | 1.31× |
| Code | 1.35× | 1.01× |
| Math | 2.01× | 1.91× |
| Chat | 2.89× | 2.93× |
| XML tool | 2.32× | 2.54× |

The workload median first takes the paired speedup median within each
prompt, then across the six prompts. The aggregate is the median over
trials of total ordinary time divided by total projected time. Budget
is the median remaining cost before falling below the 1.30× threshold.
The original faster verifier failed exactness and is excluded.

**Prefer seven proposals for a future prototype.** Its aggregate gain
was larger, its worst workload performed better and it left more
headroom. It emitted 3.59 tokens per verification against a measured
break-even of 2.12. Mean draft and verifier times were 7.83 and 20.11 ms.
Across the three primary trials, the workload medians ranged from 2.06×
to 2.45×.
## Final Xcode Release checks under lower load

The final executable repeated both 107-record audits and matched the
earlier numerical results exactly. Three additional six-prompt sweeps
of the shared-weight verifier again matched the original proposals and
preserved every greedy ID. Ordinary decode was faster. The other server
workload varied during these runs. The measurements do not isolate the
effect of background load from any build differences.

| Proposals | Workload median | Aggregate | Median budget |
| ---: | ---: | ---: | ---: |
| 1 | 0.79× | 0.85× | −272 ms |
| 3 | 1.36× | 1.22× | +11 ms |
| **7** | **1.83×** | **1.33×** | **+38 ms** |
| 15 | 1.65× | 1.01× | +8 ms |

Seven proposals had the best results across these runs. Chat, extraction,
math and tools had paired median speedups of 1.96×, 2.26×, 1.69× and
1.97×. Code and prose slowed down to 0.73× and 0.84×. The earlier
heavier-load results overstate the opportunity for these two workloads.

| Run, seven proposals | Median ordinary ms per decode token | Paired median | Aggregate | Budget |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 3.76 | 1.53× | 1.04× | +1.2 ms |
| 5 | 5.40 | 1.55× | 1.33× | +24 ms |
| 6 | 6.51 | 1.83× | 1.33× | +126 ms |

The preset feasibility criteria were met across the three final sweeps.
The fastest ordinary run left just 1.2 ms of median overhead budget
and nearly erased the aggregate benefit. Before investing in rollback,
repeat with other inference jobs idle and measure whether limiting
speculation on low-acceptance workloads protects code and prose.

These are conditional estimates using synchronized draft and verification
timings on the M5 Max with other Pico server processes active. The two
variants ran in separate sweeps, each paired with ordinary MLX. The heavier-load runs
used optimized Swift linked to the pinned Release MLX objects. The final
Xcode Release build repeated the numerical audits. This small development
set cannot establish exactness on every prompt, hardware revision or
context length. Three workloads hit their caps during reasoning. Live
cache recovery, streaming, sampled decoding and server overhead remain
unmeasured. No production model setting or dependency pin changed.

[Reproduce the checks](../Benchmarks/LFM3ReplayBench/README.md#investigate-a-greedy-mismatch)
with the same weight digests and toolchain. Keep each verifier's traces
and reports separate.
