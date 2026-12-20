# Inkling 2 Mini greedy verification, December 19, 2026

With `MLX_INKLING2_DECODE_ORDER=1`, the resident oQ4e target reproduced every ordinary greedy token in these tests. The speed benefit depends on the prompt and system load. Keep this experiment opt-in pending idle runs on more prompts and checkpoints.

The [earlier comparison](speculative-comparison.md) bypassed the normal inference setup. The standalone tool now calls `train(false)` on the loaded models as the runtime does. On the 512-token code prompt in inference mode, ordinary and stock DSpark both produced a comma at output 13. They first split at 37. On the story they split at 22. Both results repeated with the ordered expert optimization from #195. Extraction matched with all four paths.

## Follow-up on default prefill and sliding windows

The original measurements below forced unchunked prefill. For the follow-up, leave the
ordinary iterator unchanged and compare the two paths **under each prefill policy**.
A 960-token prompt can produce a different ordinary continuation when split. Before
this change, the ordered DSpark run with default settings used a single forward and
diverged at output 111 on the M5 Max. Matching the chunk schedule alone still left
differences after the sliding window filled.

With the existing opt-in, the target now concatenates the hidden taps from the caller's
chunks. Once the 1,024-key window fills, each verification row uses the physical key,
value and position order of the ordinary rotating cache. The rewindable cache has extra
slots for rejected proposals. Masking those slots alone leaves a different reduction
order. Reconstructing the windows costs bandwidth, so time long prompts separately.

Use the fixture generator below with `[512, 960, 4096]` for code. Run in inference mode
on a resident Inkling 2 Mini oQ4e checkpoint. Each row starting with `BENCH` ends with
the token IDs. Compare each draft run against depth zero from the same invocation.
For timings, discard the first run of each mode and alternate the remaining pairs.

```sh
unset MATCH_PREFILL UNCHUNKED_PREFILL MLX_INKLING2_ORDERED_VERIFY_EXPERTS
export MLX_INKLING2_DECODE_ORDER=1
for input in code512 story512 extract512 code960 code4096
do
  "$P/compare" "$INKLING" "$input.json" 128 0 3 0 3 3 0 1 2
done
for input in code960 code4096
do
  UNCHUNKED_PREFILL=1 "$P/compare" "$INKLING" "$input.json" 128 0 3 1 2
done
```

## What changed

In the first layers, attention and projections in a multi-token forward pass can accumulate in a different order. This also affects routing and the state carried into later positions. Reordering expert work alone did not fix the differences.

The new path keeps one target call per block. It groups short queries into heads with their own sinks, uses per-position attention for histories of at least 1,024 keys, and keeps the matrix-vector reduction for projections and routing. Expert projections span the block. Their convolution then consumes the rows in order, retaining the rewind window.

In a separate diagnostic, both target paths processed the same 128 code tokens after prefill, singly or in blocks of four. Across all positions, the maximum absolute differences at the 49 captured hidden states and the output logits were zero. The generation checks below also exercise draft rejection and cache rewind.

## Throughput and parity

The [raw trials](inkling-decode-order.csv) include timing, acceptance counts, the first differing output (one-based, blank for an exact match) and SHA-256 over Python's default `json.dumps` of the token IDs. Each case uses its first ordinary run as reference. All ordinary repeats matched it.

**Main comparison.** Each 512-token prompt produced 128 greedy tokens at a fixed depth of three proposals for DSpark. Rates are total tokens after the first divided by total decode time in each cell, in tokens per second. Each prompt has four ordinary runs and two per DSpark mode. The last column counts matching outputs for the new path across both repeats.

| Prompt | Ordinary | Stock DSpark | Decode order | Matching tokens |
| --- | ---: | ---: | ---: | ---: |
| Code | 17.73 | 21.91 | 18.41 | 256/256 |
| Story | 13.75 | 29.55 | 26.54 | 256/256 |
| Extraction | 14.62 | 16.51 | 28.05 | 256/256 |
| All | 15.19 | 21.42 | 23.50 | 768/768 |

The new path beat ordinary decoding in aggregate. Compared with stock it lost speed on code and story and gained on extraction. Output differences change acceptance and the amount of work. This is an end-to-end decode comparison.

**Direct comparison with #195.** An additional series alternated just the two experimental settings on the same prompts. The new path reproduced all 768 tokens again. It was 14% slower overall than ordered experts in this series.

| Prompt | Ordered experts | Decode order |
| --- | ---: | ---: |
| Code | 24.35 | 18.23 |
| Story | 18.45 | 23.10 |
| Extraction | 28.47 | 18.73 |
| All | 23.01 | 19.80 |

**Verification alone.** To control for different continuations, I fed both targets the same 128 ordinary code output IDs, four at a time, with separate caches in one process. [Paired block timings](inkling-target-timing.csv) cover embedding, the 48 layer visits, the four requested taps (5, 23, 41, 48), vocabulary projection and synchronized evaluation of logits, taps and caches. The test calls the two internal verification paths with ordered experts enabled on the baseline. It excludes drafting, acceptance, rewind and sampling. Each pass starts with fresh prefill and alternates which path runs first at each block. Pass zero warmed both paths.

Across 96 measured pairs, median time was 85.77 ms for ordered experts and 85.67 ms for decode order. Total time differed by 0.23%. Both paths slowed to about 152 ms median in pass two. This isolates target cost on one forced sequence. It cannot explain the whole generation gap. For example, story acceptance fell from 85/124 to 78/144 after the continuation changed.

**Additional checks.** Code matched at one, two and three proposals (128 outputs each). At 4,096 prompt tokens and three proposals, it matched all 80 outputs. Those are single checks. In the extra 512-token depth sweep ordinary decoding reached 23.37 tok/s while three proposals reached 17.38. At 4,096 tokens the rates were 12.80 and 19.91 respectively.

## Conditions and reproduction

M5 Max, 128 GB, macOS arm64 Release, mlx-swift `3d05745`, Inkling-2-Mini-oQ4e-mtp, local resident weights. The machine had concurrent workloads and about 10.7 GiB of swap in use. Identical code runs with the new path ranged from 14.77 to 24.44 tok/s in the main comparison. These timings cannot establish a reliable speed advantage over either DSpark baseline.

- The new path requires single-row, unpadded, rewindable BF16 verification with supported attention geometry and blocks of two to four. No change to the public API or defaults. Streamed experts, tensor parallelism, sampling and other quantizations are outside this result.
- The Release harness loaded target and draft once per process, set inference mode and a 512 MiB MLX cache limit, used fresh iterators, one unchunked prefill, temperature zero, the normal ordinary cache and a four-token rewind window for DSpark. It counted a fixed number of outputs without stopping at EOS. Timing started after model load, with GPU synchronization before each run and after iterator teardown. Proposal counts include lookahead.
- In the main series (`pairA` through `pairD`), the process order was stock, new, new, stock. Each process warmed both modes with 32 code tokens, then alternated ordinary and speculative order across prompts. C and D reversed prompt order. The `verify` series compared ordered, new, new, ordered with a 32-token speculative warmup in each process. Warmups are excluded. The separate `finalwidths` checks do not enter the tables.
- Checkpoint config SHA-256 is `748bb4b83536f53a6088efa7c227a0ff33a0177214b306d46e6659d0ffa058a4`. The weight index SHA-256 is `b4004624596ed521094a7b2c054e12687d91a85082d5cb73e8b4935b96488e7d`.

Build [SpeculativeComparison.swift](speculative-comparison.md#reproduction) and export `INKLING` to the local checkpoint directory. Generate the synthetic prompt IDs in a temporary directory with Python and the `tokenizers` package.

```python
import json, os
from pathlib import Path
from tokenizers import Tokenizer

t = Tokenizer.from_file(str(Path(os.environ["INKLING"]) / "tokenizer.json"))

def ids(s):
    return t.encode(s, add_special_tokens=False).ids

for name, instruction, body, end in [
    ("code", "Review the following Python functions for correctness.",
     "".join(f"def f{i}(x):\n    return (x * {i+1} + {i%31}) % 101\n" for i in range(1800)),
     "Explain how the modulus affects output and propose tests for five functions."),
    ("story", "Use these notes to tell a fairy tale.",
     "".join(f"On day {i}, a young shepherd found a brass key under the oak tree and heard bells ring {i%5+1} times.\n" for i in range(1800)),
     "Write a story of at least 500 words about the mystery."),
    ("extract", "Extract the store inventory into a list.",
     "".join(f"Product {i} shelf {i%15} price {i%89+2} dollars stock {i%47} units.\n" for i in range(1800)),
     "Return a JSON array of product id, shelf and price for the first 24 products."),
]:
    pre = ids("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>" + instruction + "\n")
    post = ids("\n" + end + "<|end_message|>")
    for n in ([512, 4096] if name == "code" else [512]):
        prompt = pre + ids(body)[:n-len(pre)-len(post)] + post
        assert len(prompt) == n
        Path(f"{name}{n}.json").write_text(json.dumps(prompt))
```

For a parity replay, start a new process for each switch setting. The tool arguments count proposals. The CSV records block size including the anchor, with zero for ordinary decoding. The commands below run one fixture at a time, so warmup differs from the multi-prompt timing series.

```sh
export UNCHUNKED_PREFILL=1
unset MATCH_PREFILL MLX_INKLING2_DECODE_ORDER MLX_INKLING2_ORDERED_VERIFY_EXPERTS
for input in code512 story512 extract512
do
  "$P/compare" "$INKLING" "$input.json" 128 0 3
  MLX_INKLING2_ORDERED_VERIFY_EXPERTS=1 "$P/compare" "$INKLING" "$input.json" 128 3
  MLX_INKLING2_DECODE_ORDER=1 "$P/compare" "$INKLING" "$input.json" 128 3 0
done
MLX_INKLING2_DECODE_ORDER=1 "$P/compare" "$INKLING" code512.json 128 0 1 2 3
MLX_INKLING2_DECODE_ORDER=1 "$P/compare" "$INKLING" code4096.json 80 0 3
```
