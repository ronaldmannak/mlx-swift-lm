# Measure Metal command-buffer thresholds

This experiment targets mlx-swift-lm at `a1f6e70c`. It uses the scoped MLX binding
already in the integration stack. No dependency updates are required.

## Build a separate benchmark binary

Add `-DMLX_LM_BUFFER_BENCHMARK` to Other Swift Flags for the package and
benchmark build. A normal build ignores the environment setting. Check the
focused tests on macOS before timing a Release build.

```sh
xcodebuild test -scheme mlx-swift-lm-Package -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  'OTHER_SWIFT_FLAGS=$(inherited) -DMLX_LM_BUFFER_BENCHMARK' \
  -only-testing:MLXLMTests/CommandBufferBenchmarkTests
```

Confirm that all five test methods ran. Use a fresh process for each
measurement. In Xcode, pass the setting to the benchmark process in the
scheme. With a standalone executable, set it in its environment.

```sh
export MLX_LM_BENCH_BUFFERS='solo:400:50,batch:50:1048576,verify:default:default'
```

A setting consists of comma-separated `phase:operations:MiB` entries.
Use positive Int32 values for both limits. A malformed entry or duplicate
phase invalidates the entire setting and logs a warning. Missing phases
use the normal model policy. A pair of `default` values skips the model
override and leaves the enclosing MLX policy in effect. Clear
`MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` and disable any outer
benchmark override before measuring platform defaults.

Each selected GPU phase logs once on first use, for example
`MLX_LM_BENCH_BUFFERS applied batch:50:1048576`. Discard a run with a
missing marker or a warning. Warm up each measured phase before timing.
The marker confirms selection of the hook. It cannot confirm which
kernels actually submitted work or how many buffers were committed.

## Scope

| Phase | Submission covered |
| --- | --- |
| solo | TokenIterator decode and BatchTokenIterator with one active row |
| batch | BatchTokenIterator with at least two decoding rows |
| verify | Classic speculative packed comparison, MTP packed greedy and categorical comparisons, DFlash2 unordered logits submission |

The decode hooks skip prefill, cache restoration and sampler setup. The
verification hooks follow lazy execution. Earlier forced evaluations,
ordered DFlash2, tree settlement and other verification variants can
bypass them. Disable per-stage profilers that force evaluation. Use a
Metal trace to check whether the target graph is still pending at the
hook. Lazy draft dependencies can be part of that graph.

## Paired trials

Determine the native operation and size thresholds for the GPU. For a
machine with 50 operations and 50 MiB, the four explicit pairs are
`50:50`, `400:50`, `50:1048576` and `400:1048576`. Include
`default:default` to check that the explicit control reproduces native
behavior. The large size limit effectively disables the size trigger.

Change one phase at a time, with identical resident weights, prompt,
cache state, greedy sampling, output cap and verification width. Run
the controls again in reverse order. Compare token IDs per request,
accepted drafts and final cache state before comparing tokens/s, p95
inter-token latency and commits/token. Include a 1 → 2 → 1 row transition
and confirm both markers. Keep streaming disabled for this first pass.
