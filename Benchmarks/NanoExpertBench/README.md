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

Only the benchmark accepts overrides. The streaming loader selects these defaults for Nano on a single device. Resident models and Flash keep their existing behavior. Projection changes apply to multi-row, single-token decode and preserve the original vocabulary head for long prompts. The parity fixtures cover greedy text generation with unquantized KV caches.
