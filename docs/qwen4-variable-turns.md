# Variable-length Qwen4 conversation turns

The earlier [aligned benchmark](qwen4-incremental.md) added exactly 512 tokens per turn. Real follow-ups change length. Rebalancing the remaining suffix after a cache hit can change recurrent state, even if every token matches.

## Reuse rules

For a 512-token step, suppose a conversation adds 350 tokens, then 162, then 188. The first two prompts run in single forwards of 350 and 512 tokens. Replaying all 700 additions on the third request would run 350, 349 and 1. A batch reader can use the first checkpoint and finish in 349 and 1. Running the remaining 350 together would change the last two forwards.

- Keep the original bank and identify each captured tail by the full forward width it represents. A single forward of 257–512 positions can seed a later request. With multiple chunks, capture after the last complete chunk and before the terminal row.
- Match the full model and conversation scope, the exact token prefix and the original balanced width. Use `canResumeInBatch` when submitting to `BatchTokenIterator`. Its text and vision-language text paths preserve the rest of that schedule. The stricter `canResume` still applies to a caller balancing the remaining input independently.
- A changed width can force replay from the root. PicoCore keeps up to four distinct widths per entry, replacing the oldest when necessary. The original bank stays shared. Each saved tail and recurrent state costs additional memory and remains subject to the cache and admission budgets.
- For eligible short additions with 1–63 private indexer blocks, NAX scores the widened shared BF16 keys. The small private product keeps MLX's original reduction and slicing. Both segments feed the same causal selection. The short path requires the existing NAX hardware and precision checks and can be disabled with `naxShortPrefillScoring`.

## Results

The control uses the original shared prompt for every request, with the prior scorer for narrow products. The candidate uses the four most recently captured widths and the short scorer. Both keep normal NAX scoring for wider cached products. These speedups compare the combined changes to **fixed-root replay**. For comparison, applying the [single-checkpoint rule](qwen4-incremental.md#why-replay-one-block) to the same lengths predicts one hit in the mixed sequence (turn 8, skipping 1,024 positions) and none in the seeded sequence. These are schedule calculations. The earlier incremental build was not timed here.

Each row represents 16 measured follow-ups. Arrows show fixed → variable. A hit here means reuse beyond the original root. Times sum across all follow-ups except the separate turn 16 column. Total elapsed includes generating 48 greedy IDs per turn and synchronizing the device. The peak measures MLX allocations in the paired process. During a control trial, the candidate's saved checkpoints can still be resident.

| Sequence | Root tokens | Hits | Prefill (s) | Speedup | Elapsed (s) | Turn 16 prefill (s) | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 32,768 | 6/16 | 13.20 → 8.86 | 1.49× | 22.45 → 18.37 | 1.766 → 0.486 | 31.73 → 31.70 |
| Mixed | 131,072 | 6/16 | 13.42 → 9.08 | 1.48× | 24.88 → 20.24 | 1.828 → 0.512 | 34.04 → 34.00 |
| Mixed | 524,288 | 6/16 | 15.82 → 10.81 | 1.46× | 25.80 → 20.82 | 2.251 → 0.620 | 43.31 → 43.28 |
| Mixed | 1,000,000 | 6/16 | 24.16 → 16.22 | 1.49× | 35.09 → 27.18 | 3.433 → 1.065 | 54.59 → 54.56 |
| Seeded | 32,768 | 2/16 | 11.50 → 9.82 | 1.17× | 20.36 → 18.82 | 1.278 → 0.329 | 31.53 → 31.51 |
| Seeded | 131,072 | 2/16 | 11.90 → 10.21 | 1.17× | 20.43 → 18.58 | 1.334 → 0.346 | 33.87 → 33.85 |
| Seeded | 524,288 | 2/16 | 14.01 → 12.82 | 1.09× | 23.29 → 22.03 | 1.569 → 0.400 | 43.14 → 43.12 |
| Seeded | 1,000,000 | 2/16 | 19.34 → 16.12 | 1.20× | 29.81 → 27.83 | 2.150 → 0.532 | 54.37 → 54.37 |

- [Mixed](qwen4-variable-mixed.json) adds 112–896 tokens per turn. Six matches reduce prefill work from 38,256 to 26,096 positions. The earlier 384-token single forward is reused on turn four, leaving 383 and 1 to process.
- [Seeded](qwen4-variable-seeded.json) uses 16 independent draws from Python's `random.Random(6050).randint(96, 384)` with a single generator. Two matches reduce prefill work from 34,600 to 29,437 positions. Neither sequence guarantees a hit for any other conversation.

For each row, summing prefill times only on turns with a reusable continuation gives 2.44–3.74× speedup over those same turns in the control. The corresponding range on misses is 0.93–1.10×. On the seeded 512K run, prefill on two hits fell from 2.83 s to 0.77 s. The other 14 turns took 12.05 s against 11.18 s for fixed replay. Checkpoint work and competing GPU activity both contribute to timing variability. This comparison does not isolate the effect of the short scorer.

The first mixed addition has 112 tokens and cannot skip a continuation. After warm-up, its prefill times in milliseconds (with root token count in parentheses) were 98.5 → 98.4 (32,768), 249.0 → 113.9 (131,072), 175.1 → 118.5 (524,288), 228.8 → 137.4 (1,000,000). A separate 32K HTTP test uses a different transcript and starts each mode in its own process without warm-up. It includes first-use costs.

## Validation and limitations

The benchmark compares the bytes of the complete BF16 vocabulary on each replayed or new input position in a separate untimed pass. The fixed arm recomputes all skipped positions first. A skipped position has no incremental row to compare. It also compares the generated IDs and all 49 sampler rows per reply, including lookahead. All **6,144 IDs**, **1,557,463,040 sampler logits** and **55,159,818,240 input logits across 222,132 positions** matched. Warm-ups are excluded. The verifier reconstructs each turn from the preceding 48 IDs and checks hashes, chunk boundaries and saved positions independently.

One measured pair per turn on the 128 GB M5 Max with Qwen4-35B-A3B-4bit revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`. Each schedule ran in a fresh process at each context length and warmed up with two turn pairs. Order alternated by turn. The mixed sweep ran in ascending context order. The seeded sweep ran in reverse. Both use the MLX integration branch at `8b2215a3` plus the variable-turn changes here. Initial setup is excluded. The local builds used [the same verified long-prefix snapshots](qwen4-incremental.md#measurements) at 512K and 1M and checked the hashes of the final replay chunks. The two benchmark arms shared the GPU with other activity on this Mac. These are synthetic transcripts and single timings. Hit rates depend on the sequence of token counts, and a miss still incurs checkpoint bookkeeping.

All 128 follow-ups also matched the input digests, generated IDs and sampler digests from the previous local runs before integration with the new media prefill path. Projected input logits are checked bytewise between the two arms in this run. Their full tensors are not retained for comparison across runs.

## Reproduce

Use the [Release build and setup](qwen4-incremental.md#reproduce), including the local weights and optional prefix preparation. Run from the directory containing `Qwen4PrefixBench` with `LM` set to the fork root and `D` to the scratch directory.

```sh
set -e
unset MLX_ENABLE_TF32 QWEN4_BENCH_CACHED_SUFFIXES QWEN4_BENCH_PREPARE
export QWEN4_BENCH_INCREMENTAL=1 QWEN4_BENCH_INCREMENTAL_VERIFY=1
for schedule in mixed seeded; do
  if [ "$schedule" = mixed ]; then
    export QWEN4_BENCH_ADDITIONS=112,144,128,384,192,320,256,512,128,384,256,768,448,576,896,128
    set -- 32768 131072 524288 1000000
  else
    export QWEN4_BENCH_ADDITIONS=361,297,384,213,207,144,219,215,329,97,213,134,315,284,168,324
    set -- 1000000 524288 131072 32768
  fi
  mkdir -p "$D/$schedule"
  for n in "$@"; do
    ./Qwen4PrefixBench "$MODEL" "$n" 1 48 1 shared > "$D/$schedule/$n.log"
  done
  python3 "$LM/scripts/verify-qwen4-variable.py" "$D/$schedule" --project \
    --additions "$QWEN4_BENCH_ADDITIONS" \
    --compare "$LM/docs/qwen4-variable-$schedule.json"
done
```

Codex assisted with the implementation, tests, benchmarking and write-up.
