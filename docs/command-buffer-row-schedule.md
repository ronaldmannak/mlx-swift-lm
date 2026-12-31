# Choose Metal submission limits by active decode rows

Use a dedicated benchmark build with `-DMLX_LM_BUFFER_BENCHMARK`.
The [fixed-phase experiment](command-buffer-benchmark.md) describes the
build and the scoped MLX binding. Ordinary builds ignore both settings.

## Example

Start a fresh process with a multi-request workload. These values illustrate
how to test a schedule. They have no measured performance advantage yet.

```sh
unset MLX_MAX_OPS_PER_BUFFER MLX_MAX_MB_PER_BUFFER MLX_LM_BENCH_BUFFERS
export MLX_LM_BENCH_BUFFER_ROWS='1:400:1048576,2:200:400,4:100:200,8:default:default'
```

| Active decode rows | Operations | MiB |
| --- | ---: | ---: |
| 1 | 400 | 1048576 |
| 2–3 | 200 | 400 |
| 4–7 | 100 | 200 |
| 8 or more | Enclosing MLX policy | Enclosing MLX policy |

Entries use `minimumRows:operations:MiB` in strictly increasing order.
Limits must both be positive Int32 values or both be `default`. One invalid
entry disables the entire row schedule and logs a warning. Discard that run.

Each GPU decode submission looks up the highest matching minimum using its
own iterator's current row count. This changes in either direction as rows
join and finish. There is no process-wide row count. Prefill, cache restore,
CPU submissions and speculative verification skip this schedule.

1. An explicit `solo` or `batch` entry in `MLX_LM_BENCH_BUFFERS` wins,
   including `default:default`. The separate `verify` setting still works.
2. A matching row band selects that pair. A pair of `default` values bypasses
   the model override and keeps any enclosing MLX settings.
3. Below the first minimum, or with neither setting, the usual model policy
   applies. Start at 2 to preserve the existing single-row tuning.

Each selected band logs once per process, even across concurrent iterators.
For example, a three-row step in the example logs
`MLX_LM_BENCH_BUFFER_ROWS applied 2:200:400`. The number is the band's
minimum. An overridden band emits no marker. Warm up all bands before
measurement and use a Metal trace to check actual command-buffer commits.

## Validate before changing a serving default

```sh
xcodebuild test -scheme mlx-swift-lm-Package -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  'OTHER_SWIFT_FLAGS=$(inherited) -DMLX_LM_BUFFER_BENCHMARK' \
  -only-testing:MLXLMTests/CommandBufferBenchmarkTests \
  -only-testing:MLXLMTests/CommandBufferRowScheduleTests
```

Replay identical resident prompts and greedy output lengths on one iterator
with a 1 → 2 → 4 → 8 → 4 → 2 → 1 transition. Compare a fresh process per
configuration, alternating the unchanged model policy, a fixed pair and
the row schedule. Check per-request token IDs and final cache state first.
Report aggregate tokens/s and per-request p95 token gaps at each width,
including the first step after each transition. Keep the fixed-phase
Python runner separate. It rejects inherited benchmark variables and does
not drive a variable-width batch.
