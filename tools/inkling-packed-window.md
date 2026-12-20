# Packing Inkling 2 Mini sliding windows on Metal

The ordered DSpark path reconstructs each query’s physical key order to keep the same floating-point reductions as one-token decoding. A single Metal dispatch now gathers keys, values and positions from the rewind ring into the expected contiguous layout. MLX still computes the mask and attention. The opt-in, default decoding and API are unchanged.

## December 20, 2026 results

M5 Max, 128 GiB unified memory, macOS 27.2.1, Xcode 27.2, Release. Resident Inkling 2 Mini oQ4e with bundled DSpark, single request, greedy generation, default prefill, three proposals. Rates are decode tokens per second. First-token times in seconds exclude loading weights. The parent column is a fresh run of #202 at `45e0f622` with three proposals. Dashes mark prompts without a parent rerun. The ordinary column comes from the new binary.

| Prompt | Ordinary | Packed | vs ordinary | Parent | vs parent | First ordinary | First packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code 512 | 70.88 | 83.76 | +18.2% | 83.60 | +0.2% | 0.278 | 0.265 |
| Story 512 | 70.68 | 81.75 | +15.7% | — | — | 0.281 | 0.264 |
| Extraction 512 | 71.32 | 92.48 | +29.7% | — | — | 0.277 | 0.264 |
| Code 960 | 70.65 | 75.44 | +6.8% | 68.45 | +10.2% | 0.544 | 0.552 |
| Code 4,096 | 69.88 | 68.64 | -1.8% | 56.85 | +20.7% | 2.305 | 2.379 |
| All five | 70.68 | 79.61 | +12.6% | — | — | 0.737 | 0.745 |

Each process warmed both modes, then ran two pairs in opposite orders. Rates divide total post-first tokens by total decode time, 127 positions per run. Means are used for first-token latency. The five-prompt row gives each prompt equal output length. The short fixtures end before the window fills and serve as controls. Two pairs on one host give limited evidence, especially for small differences. This experiment does not justify changing defaults.

## Reproduction and correctness

Use the [comparison tool and fixtures](inkling-decode-order.md#follow-up-on-default-prefill-and-sliding-windows) with `MLX_INKLING2_DECODE_ORDER=1`. Use arguments `128 0 3 0 3 3 0 1 2` for code and omit the trailing `1 2` for story and extraction. For the additional checks run code of lengths 960 and 4,096 with `UNCHUNKED_PREFILL=1` and lengths 1,026 through 1,028 with a 512-token prefill step and `.remainder` chunking in the tool. Use `128 0 1 2 3` for each of these checks.

All 36 drafted generations, including warmups and repeats, matched ordinary greedy output under the same prefill policy (4,608 positions, 26 distinct prompt, policy and depth combinations). No fallback occurred. The [trial data](inkling-packed-window.csv) include the parent code controls and all new trials. Digests use SHA-256 over Python’s default `json.dumps` of token IDs. A blank first-difference field means all IDs match. Only rows marked `timed` contribute to the table. Every timed process passed the pre-launch GPU screen with no competing inference or compiler activity above threshold. The `quiet` screen allows more background CPU and storage work than `idle`. Rows marked `untimed` check parity only.
