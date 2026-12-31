# Streamed Nano decode parity

`NanoExpertBench parity` compares greedy token IDs as the active batch grows and shrinks. It loads the checkpoint once, then runs each requested width with a fresh iterator and the same expert cache. It emits one JSON line per width. Each line includes the generated IDs in input order, the peak active batch, elapsed seconds and the time to each first token from queue submission. The fixed token budget includes tokens after EOS. The per-trial `prefillBytes` and `decodeBytes` counters measure expert weights copied into staging memory. The operating system can serve those copies from its file cache.

Use a Release build on an idle GPU. Set `BENCH` to the executable and `MODEL` to the local Nano checkpoint directory. The fixture contains 16 tokenized coding, story, counting and planning prompts for `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` at `3b09b70894001fe8159a4e0965346aa809911d33`.

```sh
prompts=Benchmarks/NanoExpertBench/nano-prompts.json
"$BENCH" parity "$MODEL" "$prompts" 64 16384 stock 1 > serial.jsonl
"$BENCH" parity "$MODEL" "$prompts" 64 16384 stock 16 8 16 > stock.jsonl
"$BENCH" parity "$MODEL" "$prompts" 64 16384 default 16 8 16 > candidate.jsonl
python3 - <<'PY'
import json

reference = json.loads(open("serial.jsonl").readline())["tokens"]
for path in ["stock.jsonl", "candidate.jsonl"]:
    for i, line in enumerate(open(path)):
        trial = json.loads(line)
        tokens = trial["tokens"]
        assert len(tokens) == len(reference)
        misses = [j for j, (a, b) in enumerate(zip(tokens, reference)) if a != b]
        speed = sum(map(len, tokens)) / trial["elapsed"]
        print(path, i, trial["width"], trial["peak"], round(speed, 2), "mismatched rows", misses)
PY
```

Discard the first width in each process for timing and repeat in reverse order. Compare the entire generated sequence per prompt. A match does not establish bitwise logit equality or guarantee the same result with other prompts, hardware or checkpoints.

For a longer check, use `long-prompts.json`, 160 tokens, and widths `1` for the reference and `8 8` for each timed process. This fixture mixes four of the original requests with four country-capital questions. Some answers finish early. Compare through the first EOS token (ID 2) separately when interpreting user-visible differences. Timing includes the full fixed workload.

## Modes

Use `default` to test the public streaming loader. For Nano it enables `share+padding+dense+reuse`. Use `stock` to reproduce the previous behavior, or combine individual options with `+` to isolate their effects.

- `padding` starts attention at each row’s first real key in single-token decode before the sparse cutoff. Quantized caches and sparse attention retain their existing masks.
- `reuse` lets prompts use the existing expert cache when the full set of experts fits and the gather kernel stays the same. Larger sets still use temporary storage.
- `dense` evaluates bias-free dense layers as independent column vectors.
- `rows` evaluates affine quantized layers as independent rows sharing the same weights.
- `share` and `wide` replace `rows` with a shared Q8 reduction for eligible projections, in groups of up to four and eight rows respectively. Other affine projections use the row path.

Only the benchmark accepts overrides. The streaming loader selects these defaults for Nano on a single device. Resident Nano uses `share`, `dense` and `padding` during repeatable decode. It keeps its own prefill policy. Flash is unchanged.

The shared path reuses affine Q8 weights across two to sixteen single-token rows with BF16 activations, group size 64 and compatible dimensions. Each row has its own reduction. Other eligible affine projections retain independent row evaluation. Check both admission orders against serial token IDs, including the transition back to one row. The fixtures cover greedy text generation with unquantized KV caches. Long contexts across the sparse cutoff and quantized caches need separate checks.

## Verified lookup with Mistral 5

The ordinary benchmark accepts `lookup` in its list of depths. It runs
fixed depth four and replaces the predictor with a matching continuation
when a verified suffix of at least six tokens repeats. It can copy two to
four tokens. The target verifies all positions and only the committed
prefix updates the recurrent cache and predictor state.

For the copy control below, render one user message with low reasoning
effort using the checkpoint's own chat template. Ask for an exact copy of
a numbered list of records. Store the rendered IDs as a JSON array
containing one array of integers. Compare several orders with fresh
generation caches. The prompt, expert cache warmth and available memory
affect the results.

```sh
"$BENCH" "$MODEL" copy.json 128 1 resident 0 0,1,4,lookup,lookup,4,1,0
"$BENCH" "$MODEL" copy.json 128 1 demand 16384 0,1,4,lookup,lookup,4,1,0
```

Check every output ID against depth zero. The benchmark reports
`lookup_rounds` and `lookup_accepted` separately from total proposals.
Compare the per-run staged bytes and expert misses on streamed models.
These are logical copies and misses. They do not measure physical SSD
traffic. Time after the first token excludes loading and prefill.

To use the library directly, pass `usePromptLookup: true` to
`NemoChonkMTPGreedyIterator` with a single prompt, one rank and
`policy: .fixed(4)`. Depths two and three are also supported. Adaptive
sizing and multi-row batches reject this explicit option. The default
remains off. The per-request index grows linearly with sequence length.

## Dense NemoChonk Flash expert cache

Use the ordinary benchmark with an unpacked Flash 422B MXFP4 checkpoint
and `MLX_NEMO_FLASH_CACHE=frequencyMLX`. Like `streamingFlash`, this selects
`combined` when `PICO_FLASH_POLICY` is unset. Set it to `legacy` to restore
the previous behavior. For a matched comparison, start a new
process for each policy and use the same tokenized requests in the same
order. Supply one batch per request in a JSON array, for example
`[[[1, 2, 3]], [[4, 5, 6]]]`. The expert bank persists across batches.
Each request starts with a fresh KV cache.

```sh
MLX_NEMO_FLASH_CACHE=frequencyMLX \
  "$BENCH" "$MODEL" flash-requests.json 64 1 early 16384 0
```

Here `16384` is the expert bank budget in MiB. The process also needs
memory for the rest of the model and temporary buffers. Use `32768`
for a 32 GiB bank. Change the final argument from `0` to `1` for
depth-one MTP with a compatible checkpoint.

| PICO_FLASH_POLICY | Behavior |
|---|---|
| `legacy` | Use the previous dense frequency cache without parallel projection reads or prefill retention. |
| `cpu` | Track slots and recency in per-layer tables. Defer up to eight pending readers and finish them before overwriting rows. |
| `parallel` | Add separate up and down projection reads to `cpu` with at most eight workers per layer. |
| `retain` | Add prefill seeding and reuse to `cpu`. When memory permits, seed banks up to 32 GiB from the most recent distinct prefill routes. |
| `combined` (default) | Enable both parallel reads and prefill retention. |
| `verifyHeat` | Also update frequency protection from verification windows, including rejected drafts. |

Compare first-token time as well as decode throughput. Seeding can slow
the first request and help later requests. The `flash_counts` values
per request are rows seeded, rows reused during prefill, decode or
verification layer calls using the new policy, and calls among those
served entirely from the bank. Use `PICO_FLASH_PARITY=1` in a separate
run to print `parity_tokens` for exact output comparisons.
