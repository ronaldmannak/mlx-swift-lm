# Speculative decoding comparison, December 19, 2026

**Correction.** This historical run loaded the modules directly without calling `train(false)`. It therefore bypassed inference kernels. The Inkling split at token 13 applies to that harness. See [the corrected inference replay](inkling-decode-order.md) for the comparison with Pico's runtime settings. The current tool sets inference mode explicitly.

These Release runs on an M5 Max with 128 GB test loading and token behavior. Other workloads and swap were active. The timings in [the run log](speculative-comparison.csv) are diagnostic only. Do not use them for default selection or marketing. No private prompts or output text are included.

- Qwen4-35B-A3B-oQ4e-mtp, snapshot 1818a053, used a 17-ID synthetic input and 64 outputs. Stock Qwen at dd9d655b used the same Swift fork 3d05745 and macOS deployment target, with zero or one proposal. Pico used zero, one or three proposals. All three configurations (stockQ, forkQ, backQ) agreed on all 64 IDs. The comparison caught a missing shared n-gram scale on Pico before this fix. Checkpoint layouts storing preconverted norms need a different head setting. Pico keeps its deeper private history and per-token target checks pending broader validation.
- Inkling-2-Mini-oQ4e-mtp used a 512-token code input, 64 outputs and block size four. The stock and ordered DSpark paths agreed exactly. Both diverged from ordinary greedy at output index 12 even with the same prefill and rewind settings. Keep the ordered path opt-in. This is one replay, separate from the older 27-run kernel comparison.
- NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp, snapshot 3b09b708, used the historical 4,096-token Swift input and 128 outputs. In the initial nanoA and nanoB series ordinary generation split the prompt and MTP processed it in one pass. They diverged at output index 58. With matched, unchunked prefill (pairedNano and pairedBulk), depths one and three and the experimental vocabulary projection matched ordinary generation. Timing variance precludes a speed claim. No Flash or quantization-wide rollout.

The earlier idle control on the same hardware measured 54.21 vs 54.65 tok/s on resident Nano, 34.54 vs 34.92 on streamed Nano and 7.08 vs 6.31 on streamed Flash (off vs adaptive). Those numbers predate the sync.

## Reproduction

Use the same local token IDs in each arm. Compare outputs before interpreting timing. The Qwen fixture is `[151644,872,198,9707,11,1246,374,279,6722,315,9822,30,151645,198,151644,77091,198]`. No model downloads are performed. Build the MLXLLM scheme for macOS arm64 in Release with Xcode. Set P to its Build/Products/Release directory and Q to the SourcePackages/checkouts directory. For stock Qwen, compile the same tool with `-D STOCK_QWEN` against the control build.

```sh
swiftc -parse-as-library -O -target arm64-apple-macosx15.0 -I "$P" \
  -I "$Q/mlx-swift/Source/Cmlx/include" -I "$Q/swift-numerics/Sources/_NumericsShims/include" \
  tools/SpeculativeComparison.swift \
  "$P"/{MLXLLM,MLXLMCommon,MLXOptimizers,MLXNN,MLX,Cmlx,ComplexModule,Numerics,RealModule,_NumericsShims}.o \
  -lc++ -framework Accelerate -framework Foundation -framework Metal -framework MetalPerformanceShaders \
  -framework MetalPerformanceShadersGraph -framework IOKit -framework CoreML -framework CoreGraphics \
  -framework CoreImage -o "$P/compare"
"$P/compare" "$QWEN" "$QWEN_IDS" 64 0 1 3 3 1 0
BACKED_NGRAM=1 "$P/compare" "$QWEN" "$QWEN_IDS" 64 0 1 3
MATCH_PREFILL=1 "$P/compare" "$INKLING" "$INKLING_IDS" 64 0 3 3 0
MATCH_PREFILL=1 MLX_INKLING2_ORDERED_VERIFY_EXPERTS=1 "$P/compare" "$INKLING" "$INKLING_IDS" 64 3 3
MATCH_PREFILL=1 "$P/compare" "$NANO" "$NANO_IDS" 128 0 1 3 3 1 0
MATCH_PREFILL=1 MLX_NEMO_BULK_VERIFY_HEAD=1 "$P/compare" "$NANO" "$NANO_IDS" 128 1 3 3 1
```

The harness prints token IDs locally. Each series loads the draft weights once, including for the depth-zero control. Counts include any proposal lookahead. TTFT excludes model load. Throughput counts tokens after the first, including iterator teardown. Hashes are SHA-256 over Python's default JSON list serialization. Differences compare with the first ordinary run within the corresponding series. The initial inkA and inkB series used default prefill. The paired series controls prefill and rewind settings. A blank difference means every ID matched.
