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

See [the row schedule](command-buffer-row-schedule.md) for the separate multi-row tests.

Confirm that all six test methods ran. Use a fresh process for each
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

## Run the Qwen4 experiments serially

Use the [expert benchmark](qwen4-expert-benchmark.md) with a local compatible
checkpoint and file-backed n-grams. The Python checks and the default plan
below need neither a Mac nor a model.

```sh
python3 tools/test_qwen4_submission_trials.py
python3 tools/qwen4_submission_trials.py routes
```

On an idle Max or Ultra, build once. Set MODEL to the model directory,
PROMPT to a synthetic JSON array of token IDs and HEAD_DIR to the matching
MTP head directory. Use fresh output directories and keep the logs local.

```sh
BUILD="$(mktemp -d)"
xcodebuild build -scheme Qwen4ExpertBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$BUILD" \
  'OTHER_SWIFT_FLAGS=$(inherited) -DMLX_LM_BUFFER_BENCHMARK'
bench="$BUILD/Build/Products/Release/Qwen4ExpertBench"
python3 tools/qwen4_submission_trials.py routes --run --bench "$bench" \
  --model "$MODEL" --prompt "$PROMPT" --out "$HOME/qwen-routes-01"
python3 tools/qwen4_submission_trials.py solo --run --bench "$bench" \
  --model "$MODEL" --prompt "$PROMPT" --out "$HOME/qwen-solo-01"
python3 tools/qwen4_submission_trials.py verify --run --bench "$bench" \
  --model "$MODEL" --prompt "$PROMPT" --head "$HEAD_DIR" --out "$HOME/qwen-mtp-01"
```

Start with `routes`. This experiment leaves submission limits alone. The pooled
reader normally requests Int32 even when the router produced UInt32. Compare
`MLX_LM_BENCH_ROUTE_IDS=int32` and `native` on the same binary. The latter
widens UInt32 values on the host and preserves the original path for other
types. The marker requires an actual unsigned route. Full banks and the GPU
lookup path can bypass this code. The runner requires 128 slots, CPU lookup,
host readbacks, equal request and hit counts and no pressure trims. Compare
storage reads separately, since the OS page cache can change between runs.

The other two experiments keep the model resident. `solo` exercises single-row
batch decode. `verify` uses fixed two-draft greedy MTP. The runner rejects
changes in the verification rounds or accepted counts. Token parity and
matching counters do not establish equality of the underlying KV state.

Each process runs one warm-up and one measured request. Two rounds reverse
the order, giving four processes for routes and ten each for solo and verify.
Use `--rounds 1 --tokens 32` for a smoke test. The runner verifies the activation
marker and both token hashes against the corresponding first process before
writing a comparison. A failure leaves diagnostics without a summary.
`samples.jsonl` includes decode speed through the final drain, p95 token gaps,
request time and read bytes. `summary.json` reports the median paired change
in decode speed. Repeat promising results on more prompts before making any
policy decision.
