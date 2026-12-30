# DeepSeek 1214 expert reader benchmark

Build the macOS `DeepSeekExpertBench` scheme in Release on Apple silicon. Use an intact local DeepSeek V4.1 Flash 1214 oQ2e checkpoint with all shards. A fresh process loads one model, runs a single long request, then submits two shorter requests together against the same expert cache with new KV caches.

```sh
export DEEPSEEK_WIRED_MIB=27648
DeepSeekExpertBench "$MODEL" parallel 16384 32 4096
DeepSeekExpertBench "$MODEL" mapped 16384 32 4096
```

Arguments after the directory are the reader, total expert budget in MiB, greedy output count per stream and first prompt length. The last two short inputs contain 32 and 48 synthetic tokens. Optionally pass a final JSON file containing three arrays of token IDs. Its first row must match the requested length. Avoid private input when sharing results. Omit the wired ticket variable when testing without a ticket. A ticket covers the whole model, including its expert budget, and must fit the device.

Both readers use the same fast prefill with a 4,096 token step and speculation disabled. `parallel` retains packed tensor copies. `mapped` retains read-only views of checkpoint pages and still assembles each routed batch. macOS manages the residency of those pages. An expert-cache miss need not cause disk I/O.

The three JSON lines separate model load, single request and pair. The pair reports aggregate throughput during steps that emit tokens for both rows without admission work. Wall time includes prefill and synchronization. Lookups and disk reads after the first tokens can include lookahead. Compare all emitted IDs, first-token latency, wall time and memory pressure alongside throughput. Report OS file cache conditions and measure whole-system reads separately from process I/O.

Run alternate orders when the GPU is idle. Repeat any trials contaminated by another workload. Reserve room for attention, KV state, prefill, filesystem cache and other applications. Stop a sweep on sustained memory pressure or swap growth.

## Direct decode from MLX-owned banks

`bank` fills private MLX storage with parallel positional reads. `mappedBank` copies missing rows directly from shared pages after advising their ranges. Decode uses slot indices into the packed weights, scales and biases of all three projections. The allocator protects every route required by the batch. The layer finishes the prior output before overwriting any of its rows. Prefill and oversized requests use compact projections, including any hits in the bank. Under memory pressure the bank shrinks at once and keeps the experts it would evict last. Critical pressure releases it. It grows back during later decode steps. `bankUncached` is `bank` without the macOS file cache, so every miss reads the disk.

## Initial layer allocation

Set `DEEPSEEK_ADAPTIVE=1` to collect the distinct experts for up to 32 prompt positions across the batch in each layer. Before the first decode, prefill uses temporary storage. Reserve half of the equal grant per layer and at least two rows of routes where possible. Split the remaining slots in proportion to demand, capping each layer at the expert count. Missing samples use equal grants. The plan stays fixed for later prompts. Memory pressure can still trim the cache.

Compare `slotsByLayer` and its sum across trials. These are planned ceilings, independent of current occupancy or physical page residency.

## Eviction preferences

`DEEPSEEK_FREQUENCY=1` counts each route once per single-position decode across batch rows. The shared Flash and DeepSeek policy prefers up to half the slots for long-term reuse and another quarter for recent reuse. Within each group, evict the oldest entries first. A preference cannot block a current route, and the policy never proactively reads a preferred expert. Prefill does not increase the counts. This option works independently of adaptive allocation. When memory pressure shrinks a cache or bank, the same preferences choose what stays.

## Comparing streamed decode changes

These switches affect only the benchmark. Start with a clean environment and
use the same three prompt ID arrays for each process. For a first prompt of
24 tokens and a 16 GiB expert bank, compare the existing frequency policy
with the four changes enabled together.

```sh
DEEPSEEK_FREQUENCY=1 DEEPSEEK_REPEAT=1 \
  DeepSeekExpertBench "$MODEL" bank 16384 24 24 prompts.json
DEEPSEEK_FREQUENCY=1 DEEPSEEK_REPEAT=1 DEEPSEEK_LEAN=1 DEEPSEEK_OVERLAP=1 \
  DEEPSEEK_ENGRAM=1 DEEPSEEK_SEED=1 \
  DeepSeekExpertBench "$MODEL" bank 16384 24 24 prompts.json
```

Use 32768 MiB for the 32 GiB comparison. Run each switch separately to
isolate its effect. Set `DEEPSEEK_FREQUENCY=0` to compare LRU eviction.

| Switch set to 1 | Behavior |
|---|---|
| `DEEPSEEK_LEAN` | Read unsigned route IDs without a device cast. On full bank hits defer evaluation of prior outputs until the next write or the limit of eight pending outputs. The CPU still reads the route IDs. |
| `DEEPSEEK_OVERLAP` | Submit route selection and shared-expert work early during single-position inference, including batched decode. |
| `DEEPSEEK_ENGRAM` | Share one host copy of the token IDs and history between Engram layers within each forward pass. |
| `DEEPSEEK_SEED` | Populate a cold fixed bank from frequent prompt routes, favoring the most recent occurrence on ties. Later prefills preserve the bank. Adaptive allocation disables this option. |
| `DEEPSEEK_REPEAT` | After the pair, repeat the first prompt with new KV state and the same expert bank. This adds a fourth JSON record to a timed run. |
| `DEEPSEEK_PARITY` | Omit the load record and timing fields. Compare each workload's `tokenIDs` and `slotsByLayer` against the reference before timing. |

`hitBlocks` counts full hits on direct bank projections. `bankDrains`
counts explicit evaluations of pending outputs before direct admission.
An evaluation may already be complete. Neither counter measures stall time.
Seeded rows are reused as hits during prefill. Add `seededRows` to
`misses` to count all staged rows for the workload. The separate
`missesAfterFirstTokens` counter starts after every row has produced its
first token, so it excludes initial seeding.
