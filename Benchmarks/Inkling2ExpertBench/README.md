# Inkling 2 Mini expert streaming feasibility

This benchmark keeps the model resident and measures the work a file-backed
reader would need to do. The ordinary loader, KV cache policy and compiled
decode path remain unchanged. Use a Mac that can hold the resident model to
capture routes. Replay only needs a trace and the matching local checkpoint.

## Reproduce

Use the [oQ3e checkpoint](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp/tree/5552e32ec7a50fa8e9b0bfe2002aab72f8b78975).
Set `MODEL` to its local directory. The prompt generator uses Python
`tokenizers==0.23.3`. Replay uses only the Python standard library.

```sh
B=$(mktemp -d)
scripts=Benchmarks/Inkling2ExpertBench
python3 "$scripts/prompts.py" "$MODEL" "$B"
xcodebuild build -scheme Inkling2ExpertBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$B/Derived" \
  -clonedSourcePackagesDirPath "$B/Packages" -skipMacroValidation -skipPackagePluginValidation
bench="$B/Derived/Build/Products/Release/Inkling2ExpertBench"
for mode in resident eager sync trace; do
  "$bench" "$MODEL" "$mode" 4096 256 "$B/code4096.json" > "$B/$mode.json"
done
python3 "$scripts/replay.py" "$MODEL" "$B/trace.json"
python3 -B "$scripts/test_replay.py"
```

The arguments after the mode are prefill ceiling, output count and a JSON
array of input token IDs. Repeat with `story4096.json` and `extract4096.json`.
Use reverse order for paired timing. For prefill sweeps, change the ceiling
and use eight generated tokens. Time to first token starts after loading.
The single-row iterator uses greedy decoding, per-loop KV and no drafter.

- `resident` uses the normal compiled path.
- `eager` runs just the decoder output stage outside its compiled trace.
- `sync` also waits for the selected IDs on each visit.
- `trace` captures those IDs. Use it for coverage and replay only.

Check the output token hashes before comparing routes. The replay validates
the visit order, separates prefill by actual token counts and removes any
pipelined sample beyond the requested output. IDs refer to the original
physical layer on every pass. Prompt reads group unique experts per visit
and bypass decode storage. The cache starts empty except for explicitly
pinned layers. All budgets include any pinned weights.

Add `--read-gib 4` to replay the actual six tensor slices per expert with
serial reads into reusable scratch space for the simulated 4 GiB LRU.
This path retains only cache metadata. It measures file-read time including
the OS page cache and Python overhead. It does not measure physical SSD
throughput, GPU packing, contention or inference with streamed weights.
A fresh process can reuse warm file pages.

## Initial results

On an M5 Max with 128 GiB, macOS 27.2.1, Xcode 27.2 and AC power, all three
4,096-token prompts produced the same 256 token IDs across all four modes
for each prompt. These checks measure instrumentation parity. They do not
establish streamed inference parity or quality on smaller Macs.

Each affine 3-bit expert uses 3.322 MiB including scales and biases. The
24 physical layers hold 9.97 GiB. A token visits 48 layers, selecting eight
of 128 experts each time, for 1,275.75 MiB before reuse. Adjacent loop
passes agreed on 54–62% of the selected experts.

The first sweep showed large timing variation. Two additional 4K code trials
ran in opposite orders with the tests idle. All weights remained resident.

| Decode path | Forward order (tok/s) | Reverse order (tok/s) |
| --- | ---: | ---: |
| Compiled resident | 47.50 | 33.49 |
| Eager output | 45.53 | 24.29 |
| Eager output with 48 host synchronizations | 16.46 | 16.60 |

The synchronous path took about 61 ms/token before any storage or packing.
The baseline varied too much to assign a precise cost to each synchronization.
Run a GPU-routing control if the actual reader is synchronization-bound.
Predictive prefetch needs separate router inputs and measurements.

### Decode bytes avoided

Totals over 255 decode steps per prompt, then medians across three prompts.
Weighted LRU reserves 75% of the budget for the 12 repeated layers. The
resident-core policy pins all 4.98 GiB of those layers and uses the rest
for outer-layer LRU.

| Budget | Shared LRU | Weighted LRU | Resident core | Shared LRU miss MiB/token |
| ---: | ---: | ---: | ---: | ---: |
| 1 GiB | 61.3% | 54.4% | — | 494 |
| 2 GiB | 76.7% | 75.7% | — | 297 |
| 3 GiB | 85.6% | 84.2% | — | 184 |
| 4 GiB | 91.2% | 88.8% | — | 112 |
| 5 GiB | 94.1% | 91.3% | 75.0% | 75 |
| 6 GiB | 95.8% | 92.7% | 91.2% | 53 |
| 8 GiB | 97.4% | 94.8% | 98.3% | 33 |

### Prefill demand

Code prompt, logical expert reads in GiB. Pinning the core shifts its 4.98
GiB to load time. MLX peaks are from resident trace runs and exclude the
OS file cache. The iterator sometimes reserves a final one-token step.

| Input | Ceiling | All layers | Core pinned | Peak MLX GiB |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 512 | 112.03 | 27.29 | 12.49 |
| 4,096 | 1,024 | 61.30 | 15.16 | 13.09 |
| 4,096 | 2,048 | 34.09 | 8.68 | 13.52 |
| 4,096 | 4,096 | 17.46 | 4.51 | 16.94 |
| 16,384 | 4,096 | 65.35 | 16.09 | 14.92 |
| 16,384 | 8,192 | 35.59 | 9.00 | 17.01 |
| 16,384 | 16,384 | 17.98 | 4.60 | 33.85 |

## Decision

Start the library reader with one LRU keyed by physical layer and expert ID.
Try 3 and 4 GiB ceilings, bypass it for grouped prompt visits, and choose
the largest safe prefill step up to 4,096. A full 16K chunk reached 33.85 GiB
with resident weights. Do not extrapolate that setting to smaller Macs.

The separate serial read replay at 4 GiB took 4.1–4.8 ms per decode step and
0.67–3.64 seconds per 4K prompt on this host. The weights could fit in the
file cache. For a 5 token/s target, a hypothetical 1.5 GiB/s device would
spend 73 ms reading 112 MiB per token, leaving 127 ms for everything else.
The same device would spend about 12 seconds on one 17.46 GiB 4K sweep, or
75 seconds with 512-token chunks. These estimates assume no overlap.

Keep this experiment in the library until a real reader demonstrates a memory
or context gain over resident Inkling and matches greedy IDs on the control
Mac. Check measured 4K time to first token after load (≤30 s), decode (≥5
tokens/s), sustained pressure and swap on 16 GB hardware. Separate cold and
warm file-cache measurements. Record the SSD, power and thermal conditions.
Use a fixed quality set if comparing against a different resident model.
