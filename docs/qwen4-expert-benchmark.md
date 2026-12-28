# Qwen 4 single-stream expert benchmark

Use a local Qwen 4 MLX checkpoint with supported file-backed n-grams and a JSON array of synthetic input token IDs. Run on a Mac that fits all routed experts for the controls. This executable selects the text backbone and uses one greedy row with no MTP, vision, shared prefix or stop-token list. The batch iterator runs until the requested output count. Run each case in a new process.

```sh
xcodebuild build -scheme Qwen4ExpertBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$BUILD" \
  -skipPackagePluginValidation
bench="$BUILD/Build/Products/Release/Qwen4ExpertBench"
"$bench" "$MODEL" resident 512 256 prompt.json
"$bench" "$MODEL" eager 512 256 prompt.json
"$bench" "$MODEL" sync 512 256 prompt.json
"$bench" "$MODEL" trace 512 256 prompt.json > trace.json
python3 tools/qwen4_expert_replay/replay.py trace.json
```

Use the same token file for all variants. Repeat with a 4096 step ceiling. Keep model and tokenizer revisions fixed and compare output hashes before timing. Different prefill boundaries can change rounding and greedy tokens. A new process can reuse the system page cache. Record storage, thermal and pressure conditions separately.

- `resident` uses the normal compiled expert path.
- `eager` bypasses the two decode traces containing the router, leaving the route IDs on device. Other kernels may still use compilation.
- `sync` additionally copies each layer's selected IDs to the host. Compare against eager to isolate that cost.
- `trace` records the IDs for replay. Tracing allocates memory and affects throughput. Keep these files local. Use only synthetic inputs, since routing can reveal information about a prompt.

Loading starts at model construction after config and n-gram preflight. Time to first token starts at insertion. Decode counts subsequent outputs through synchronization. The reported peak is MLX allocation across the process. It does not measure physical page residency.

Replay groups observed forwards by physical layer. It reports the number of distinct layer/expert pairs per prompt chunk, including the last prompt position when it runs separately. For decode it starts an empty LRU per layer and counts hits before updating that layer. All prompt forwards bypass retention. The iterator may evaluate one extra forward ahead of emitted output. Use the recorded forward count as the denominator. A view hit can still fault, and a miss can be served by the filesystem cache.

For 4-bit affine group size 64 with 40 layers of 256 experts at width 2048 and intermediate size 512, each expert uses 1.6875 MiB including scales and biases. Multiply a chunk's unique count by this size to estimate bytes touched once per selected expert. The default slot counts model approximately 0, 1, 2, 4, 5, 6, 7 and 8 GiB. Use `--slots` for other layouts. Check the replay with `python3 -B -m unittest discover -s tools/qwen4_expert_replay`.

## Streamed text prototype on macOS

The `streamed` mode supports local Qwen 4 35B A3B checkpoints with 40 layers, 256 routed experts, separate packed gate/up/down projections and affine 4-bit group-64 weights with BF16 scales and biases. It uses the text backbone, including when given a supported vision checkpoint. The public model initializer retains its original resident behavior. The experimental initializer is package-only. Use a trusted, immutable local checkpoint on a test machine. Do not truncate, replace or delete active shards.

```sh
export QWEN4_BENCH_MLX_CACHE_MIB=512
/usr/bin/time -l "$bench" "$MODEL" resident 4096 256 prompt.json
/usr/bin/time -l "$bench" "$MODEL" streamed 4096 256 prompt.json
```

Only run the resident control where it fits. The optional environment variable caps reusable MLX allocations for the benchmark process. It leaves the total process footprint, active allocations and macOS file cache uncapped. Measure all three separately. Use a fresh process for each variant, monitor pressure and swap, and stop on pressure. A larger prompt chunk may save repeated reads at the cost of higher peak memory.

The prototype excludes the routed projections from ordinary loading. It sorts prefill routes, gathers each selected expert once per layer per forward into tiles of up to 64 experts and restores route order for the existing reduction. Each full tile holds 108 MiB of packed tensors before temporary buffers. The final tile may need padding to preserve the matrix kernel selected by MLX 0.32.5. Recheck parity when changing MLX versions. During decode the reader copies the selected IDs to the CPU and advises the kernel of the byte ranges. Read-only, file-backed views retain the mapping through GPU completion. The selected bytes are still copied into aligned batches.

There is no application-level expert LRU in this first measurement. The OS can retain pages between steps. The benchmark does not enable speculative decoding, multi-user serving, model replacement or training. A fast run on a large-memory machine with warm pages says little about a cold SSD on a 16 GB Mac. Keep production admission and defaults unchanged until that hardware test passes.

## Reusable decode buffer

Compare `staged` against `streamed` with the same checkpoint, prompt IDs, prefill ceiling and MLX cache limit. Alternate the order across trials and compare the output hashes.

```sh
export QWEN4_BENCH_MLX_CACHE_MIB=512
/usr/bin/time -l "$bench" "$MODEL" streamed 4096 256 prompt.json
/usr/bin/time -l "$bench" "$MODEL" staged 4096 256 prompt.json
```

Both use tiled prefill for multiple rows. For one row, including a final prompt position evaluated alone, `staged` reads the selected IDs on the host and copies the packed projections in parallel from the read-only mappings. One aligned buffer holds the eight selected experts in route order (13.5 MiB). The shared pool retains up to two idle buffers (27 MiB). Pending MLX work owns its buffers separately until the final view is released. The pool reuses storage only. Every step copies the selected weights again.

Report wired memory changes as well as peak process footprint. Run warm and verified cold trials separately. Synchronous page faults on a small Mac can change the relative cost of staging. This mode is available only in the benchmark.

## Persistent MLX buffer

Use `persistent` to compare retaining the MLX array with the `staged` mode that retains just the allocation.

```sh
export QWEN4_BENCH_MLX_CACHE_MIB=512
/usr/bin/time -l "$bench" "$MODEL" staged 4096 256 prompt.json
/usr/bin/time -l "$bench" "$MODEL" persistent 4096 256 prompt.json
```

The serial single-row path keeps one 13.5 MiB MLX buffer across layers. Each call finishes the previous down projection before writing new bytes. Its result depends on the gate, up and down weights. The MLX array retains the backing allocation even if the model is released with work pending. Every layer still copies its eight selected experts. Multi-row prefill continues to use tiles. This benchmark does not enable concurrent requests or change the public model initializer.

## Adaptive expert caching

Use `adaptive` for the same serial text workload as `persistent`. Each physical layer can keep its own packed rows. A step protects all selected IDs, replaces only unselected rows in least-recently-used order and projects in the original route order. Multi-row prefill bypasses the cache. A single row can include the last prompt position.

```sh
export QWEN4_BENCH_MLX_CACHE_MIB=512
"$bench" "$MODEL" persistent 4096 256 prompt.json
for mib in 0 1080 2160 4320 8640 17280; do
  QWEN4_BENCH_EXPERT_CACHE_MIB=$mib "$bench" "$MODEL" adaptive 4096 256 prompt.json
done
```

The second setting caps the expert cache across all layers, independently of the MLX allocator cache. The benchmark accepts 0 through 17280 MiB, enough for all 256 experts per layer, and defaults to 2160. Each slot per layer costs 67.5 MiB across 40 layers. The policy rounds down to 0, 8, 16, 32, 48, 64, 96, 128, 192 or 256 slots. It admits none below 24 GiB of physical memory and up to 256 otherwise. Zero uses the single persistent staging buffer.

At the first single-row call and every 64 steps thereafter, the policy takes the minimum of physical memory, the recommended GPU working set and the MLX memory limit. It subtracts other active MLX allocations, the allocator cache and a 2 GiB reserve. Up to one quarter of the remaining space can hold experts. These are experimental ceilings. They cannot predict the footprint of other processes or guarantee a fit.

On a macOS memory warning, the limit halves. Layers above it shrink one at a time and keep their most recent experts, and no layer grows. A critical event discards the banks and uses shared staging. In-flight work can retain its inputs until released. After a normal event it waits 64 single-row steps before considering larger banks. Capacity changes copy the most recent experts to the new bank.

The JSON `expertCache` reports current slots per layer, allocated layer count, configured capacity in bytes, cumulative requests, hits and trims. Counters include any extra decode forward scheduled by the iterator. A hit means a route avoided a packed copy. Measure actual disk reads separately and compare hashes at the same prefill ceiling. Test the target memory tier under sustained pressure before considering application defaults.

## Fixed expert banks

Use `Qwen4ExpertPlan.prepareFixed(in:)` when all experts can stay resident for the model's lifetime. The existing `prepare(in:cacheBytes:)` always retains adaptive behavior, even at the maximum budget. Both plans use file-backed n-grams.

```sh
export QWEN4_BENCH_MLX_CACHE_MIB=512
"$bench" "$MODEL" resident 512 256 prompt.json
"$bench" "$MODEL" fixed 512 256 prompt.json
```

Opening the fixed plan checks that the adaptive headroom calculation admits all 256 slots per layer. It then copies 17,280 MiB into immutable MLX arrays before the first forward. This cost is included in `loadSeconds`. Reserve space for the other weights, buffers and context as well. The check cannot account for later allocations or other applications. Fixed banks never shrink under pressure. Release the model to reclaim them.

Single-position decode uses the router's expert IDs directly as GPU row indices. The compiled trace takes all nine planes per layer as inputs. Multi-position prompts still use the tiled file reader. Compare `tokenSHA256` and `decodeTPS` with the resident run at the same prompt and step size. Only adaptive runs report cache replacement counters.
