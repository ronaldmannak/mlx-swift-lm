# Inkling 2 Mini expert streaming feasibility

Compare resident inference with an experimental file-backed affine Mini reader.
The ordinary loader, KV cache policy and compiled resident decode path
remain unchanged. Capture routes on a Mac that can hold the resident model.
Replay only needs a trace and the matching local checkpoint.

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

## Multi-user throughput

The prompt generator also writes `burst.json` (eight users requesting 96 tokens
each) and `queue.json` (twelve users requesting 40–96 tokens each). All requests
arrive together. One model and one expert cache serve a FIFO queue, admitting
one request at a time up to a fixed width. This measures the iterator, including
joins and the final drain. HTTP, tokenization and the server's adaptive admission
controller are outside this benchmark.

```sh
export INKLING_BENCH_MLX_CACHE_MIB=512
for cache in 0 10206 6144; do
  INKLING_MULTI_PARITY=1 "$bench" "$MODEL" multi 4096 96 "$B/burst.json" "$cache" 4
done
for width in 2 4 8; do
  "$bench" "$MODEL" multi 4096 96 "$B/queue.json" 6144 "$width"
done
```

The final arguments are the shared expert budget in MiB (0 for resident, 27–10206
for positional streaming) and the width cap (1–16). The cap may exceed the
number of requests. Supply a JSON array of distinct
nonempty token arrays to use the same output count for everyone. For different
lengths, supply an object with `prompts` and `limits`. Each limit must be between
two and the command-line output count, inclusive.

Check per-user `tokenSHA256` at matching widths with `INKLING_MULTI_PARITY=1`
before timing. Check `peakWidth` and `stepsByWidth` to confirm actual overlap.
`aggregateTPS` divides total output by elapsed time after load, including queue
wait and prefill. `decodeTPS` covers uninterrupted full-width decode steps only
and is omitted when none qualify. Per-user admission, first token (`ttftSeconds`)
and completion are offsets from the same start time, in input order.

## File-backed inference

The package-only `stream` mode reads the six packed expert arrays from
local oQ3e shards. Keep the files immutable throughout the run. The last
argument sets the decode budget in MiB (27–10206, enough for all experts). Compare equal prompt
files, actual step sizes, output counts and MLX allocator limits.

```sh
export INKLING_BENCH_MLX_CACHE_MIB=512
/usr/bin/time -l "$bench" "$MODEL" resident 4096 256 "$B/code4096.json" > "$B/control.json"
/usr/bin/time -l "$bench" "$MODEL" stream 4096 256 "$B/code4096.json" 3072 > "$B/3g.json"
/usr/bin/time -l "$bench" "$MODEL" stream 4096 256 "$B/code4096.json" 4096 > "$B/4g.json"
```

Check `tokenSHA256` first. Use the peak footprint reported by macOS alongside
`peakMLXBytes`. The latter omits reusable MLX allocations and file cache.
The environment setting only affects this executable and applies to all modes.

For one fresh request, the reader picks a step up to 4,096 using the smaller
of physical RAM, the recommended GPU working set and the MLX limit. It
deducts loaded allocations, estimated BF16 KV history and 1,280 MiB of
headroom. The remaining space must fit both phases separately. Prefill
allows 512 MiB of scratch and 1.5 MiB per token based on the sweep below.
This heuristic does not model other apps or guarantee a fit on 16 GB.

With `INKLING_BENCH_IO=positional` and the full 10,206 MiB grant, the
parallel checkpoint loader fills the expert cache during model load. The
reader keeps the original MLX arrays. Immutable layers can run prefill
without waiting for each projection and use compiled decode. Include load
time when comparing fresh requests. The expert cache already counts toward
loaded memory, so the step calculation charges those bytes only once.

With positional reads on oQ3e Mini, a 7 GiB grant pins the 12 core layers.
At 8 GiB the reader also pins layers 4 and 5. At 9 GiB it pins layers 0–18
and submits groups of eight core visits during single-token decode. This
leaves five layers that need route IDs on the CPU. Partial grants from
5 GiB use compiled projections for unsorted mutable decode and can fill
pins during prefill if the working set has room. Account for those layers
and the shared bank alongside prompt scratch when choosing a prefill step.

Mixed 2-bit and 3-bit projections keep the original per-layout pin policy.
Each distinct packed shape gets its own bank and at least eight mutable
slots when partially cached. A full positional cache can take ownership of
all layouts from the loader. On the published oQ2.5e layout that happens
at about 7.87 GiB. The reader sums scratch and resident bytes across banks.
Use `reader.completeBytes` for the combined size of the complete layers.

A prompt copies selected experts into a reusable 128-row scratch bank.
From 7 GiB, a single prompt can also seed the shared bank before decode.
The reader divides those slots between unpinned layers during prefill.
Decode uses a shared LRU keyed by physical layer and expert ID. The previous
projection finishes before any row is overwritten. A memory warning drops
the banks and halves the row limit. Critical pressure leaves eight rows.
The next prompt after pressure ends restores the full grant.

`reader.retainedRows` counts rows copied from prompt scratch into decode
slots. `reader.compiledProjections` counts compiled mutable projections.
Compare first token, decode and total request time including model load
to see how much work moved into prefill.

`reader.groupedBytes` counts logical copies into scratch and complete banks.
It excludes expert tensors already present at load time.
`reader.decodeRequests` and `reader.decodeMisses` include all one-token
forwards including a prompt tail or an extra pipelined sample. These can
differ slightly from the trimmed replay. Neither counter measures SSD I/O.

## Initial resident results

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

## Mapped reader measurements

M5 Max, 128 GiB, Release, original checkpoint, per-loop KV, greedy decoding,
no drafter. MLX allocator cache capped at 512 MiB in every mode. Each 4K
row reports medians over three prompts with 256 generated tokens, repeated
in reverse order. The 16K code prompt had one run per mode with 64 generated
tokens. Each used a 4,096 ceiling. All 21 runs matched the resident output
hash for their prompt. Time to first token excludes model load.

| Input | Experts | First token (s) | Decode (tok/s) | Peak footprint (GiB) | Max RSS (GiB) | Hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | Resident | 2.41 | 66.59 | 17.72 | 11.61 | — |
| 4K | 3 GiB | 3.14 | 28.60 | 8.32 | 13.88 | 85.62% |
| 4K | 4 GiB | 3.15 | 29.00 | 8.30 | 14.81 | 91.25% |
| 16K | Resident | 9.92 | 63.01 | 15.77 | 11.61 | — |
| 16K | 3 GiB | 12.36 | 27.13 | 6.20 | 13.95 | 81.37% |
| 16K | 4 GiB | 12.30 | 27.35 | 7.13 | 14.88 | 85.67% |

The two prompt lengths use different prefill schedules. At exactly 4K,
the iterator processes the entire input at once. At 16K it chunks and
reserves a final one-token step. The 4K peak can exceed the 16K peak.

Model allocations after loading dropped from 11.53 to 1.56 GiB. The
4 GiB bank copied a median 112 MiB per single-token forward at 4K.
Without the allocator cap, a separate 4K sweep retained about 9 GiB of
unused MLX allocations and reached a 15.4 GiB footprint with that bank.
The OS can also keep the whole checkpoint in its file cache on this host.
Mapped pages contribute to RSS, which measures different memory from the
macOS footprint. Neither figure establishes behavior on a 16 GB Mac.

The separate serial read replay at 4 GiB took 4.1–4.8 ms per decode step and
0.67–3.64 seconds per 4K prompt on this host. The weights could fit in the
file cache. For a 5 token/s target, a hypothetical 1.5 GiB/s device would
spend 73 ms reading 112 MiB per token, leaving 127 ms for everything else.
The same device would spend about 12 seconds on one 17.46 GiB 4K sweep, or
75 seconds with 512-token chunks. These estimates assume no overlap.

Keep this experiment in the library pending target-device tests.
Check measured 4K time to first token after load (≤30 s), decode (≥5
tokens/s), sustained pressure and swap on 16 GB hardware. Separate cold and
warm file-cache measurements. Record the SSD, power and thermal conditions.
Use a fixed quality set if comparing against a different resident model.

## Separating disk reads from file-cache hits

Select the transfer path for `stream` with `INKLING_BENCH_IO`.

- `mapped` (default) copies from the validated read-only mapping.
- `positional` uses `pread` into the same reusable buffers.
- `uncached` also sets macOS `F_NOCACHE` on the reader's file descriptors.

Both positional modes retry interrupted reads, loop over partial reads and
retain the immutable mapping as a fallback. The expert budget and MLX
allocator setting are independent of this switch. A new process or
`F_NOCACHE` alone cannot establish that the file pages were cold.

On macOS, `prefillDiskBytes` and `decodeDiskBytes` are deltas of the
process's `ri_diskio_bytesread` counter from request insertion to first
token and from first token through final synchronization. They exclude
model load, include other disk activity attributed to the process, and
can reflect pipelining across that boundary. They are omitted if unavailable.
Use them alongside the logical copy counters and macOS footprint and RSS.

For a fresh file identity, make a temporary APFS clone on the same volume
for each trial and verify the disk counter. The example assumes a local
checkpoint directory with regular shard files. Symlinks can still point
at warm originals.

```sh
trial=$(mktemp -d)
cp -cR "$MODEL" "$trial/checkpoint"
export INKLING_BENCH_MLX_CACHE_MIB=512
INKLING_BENCH_IO=positional /usr/bin/time -l "$bench" \
  "$trial/checkpoint" stream 4096 256 "$B/code4096.json" 4096
```

Remove the temporary clone after the benchmark exits. Compare each run's
token hash with the matching resident baseline.

### Fresh-clone results

Same 128 GiB M5 Max, code prompts, 4,096 prefill ceiling, 512 MiB MLX
allocator cache, 4 GiB expert bank. Each run used a separate APFS clone.
The 4K trials ran in both orders (mapped, positional, uncached and the
reverse) with 256 output tokens. The 16K trials ran once with 64 output
tokens. All matched the corresponding resident greedy hash.

| Input | Transfer | First token (s) | Decode (tok/s) | Max RSS (GiB) | Disk to first token (GiB) | Disk during decode (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | mapped | 5.23–9.56 | 29.47–33.87 | 14.81 | 9.35–9.36 | 0.27 |
| 4K | positional | 3.79–4.01 | 16.30–32.63 | 5.21 | 9.31 | 0.29 |
| 4K | uncached | 4.19–4.54 | 20.39–22.15 | 5.21 | 16.36 | 20.38 |
| 16K | positional | 13.69 | 13.71 | 5.21 | 9.50 | 0.17 |
| 16K | uncached | 16.51 | 9.83 | 5.21 | 51.66 | 7.87 |

The 4K footprint was 8.29–8.32 GiB across transfer modes. Positional
reads avoided mapping the source pages into the process working set,
but the OS could still cache them. Timings varied considerably. A separate
mapped trial on the original files took 30.60 s to first token with
9.36 GiB of attributed reads. Do not assume that fresh clones capture
the worst case or that these timings transfer to smaller machines.

For the first low-memory trial, try positional reads and 4 GiB of expert
storage. Include uncached mode as a disk-heavy comparison. In one 4K
uncached trial, shrinking to 3 GiB increased decode disk reads to 31.66 GiB
and lowered decode to 15.45 tok/s. The 4K footprint remained 8.30 GiB
because prefill dominated. Measure sustained swap and pressure on target
hardware before deciding on a shipping policy.

## Resident DSpark verification

```sh
MLX_INKLING2_DECODE_ORDER=1 INKLING_BENCH_MLX_CACHE_MIB=4096 \
  Inkling2ExpertBench "$MODEL" verify 5 256 prompt.json
```

Use a bundled DSpark checkpoint with a BF16 activation and affine Q8 head.
The two numbers are paired repetitions (1–100) and generated tokens (3–4096).
Repetition zero warms both paths. Subsequent runs alternate order on one loaded
target. The JSON lines include wall times, thermal state, token hash, target
calls and rounds as [proposed, accepted, prompt copy flag]. A mismatch against
ordered DSpark fails the run. Check ordinary decode separately with matched prefill.

Set `INKLING_BENCH_MIN_CONFIDENCE` to a number in (0, 1] for a third arm.
It uses the shared head and verifies the draft prefix up to the first token below
that probability. A low first score costs one ordinary step after drafting. The
timing includes the score readback. Compare `shortened` and `declined` with
the other arms and exclude repetition zero.
