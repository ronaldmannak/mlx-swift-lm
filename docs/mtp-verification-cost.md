# Experimental MTP verification cost policy

The existing adaptive sizer estimates prefix yield from one acceptance probability and interpolates total round times. This experiment measures actual yield and two host intervals at each candidate width. It can learn that a particular width costs more even when acceptance stays high.

## Enable for one request

Use the Pico SPI in a client that already constructs a greedy MTP iterator.

    @_spi(Pico) import MLXLMCommon

    var parameters = GenerateParameters(maxTokens: 256, temperature: 0)
    parameters.mtpMeasureVerificationCost = true
    let iterator = try MTPSpeculativeTokenIterator(
        input: input, mainModel: target, drafter: drafter, parameters: parameters,
        blockSize: 8, blockSizing: .adaptive)

Only greedy adaptive MTP uses this option. Fixed widths, ordinary adaptive sampling, fixed Qwen4 chat retirement and the independent DFlash2 iterator keep their existing behavior. All state belongs to this iterator. No process-wide settings change.

## How to read the results

Width includes the correction position. The policy probes ordinary decoding (one), the effective maximum, then 2, 4, 6, 8, 3, 16 and 32 when below the maximum. Each candidate gets two rounds before comparison. Short replies can spend most of their time probing. After warm-up the policy tries the least recently measured alternative every eighth decision. Switching the preferred width requires more than a 5% estimated reduction in time per token.

For each requested width it keeps the last three samples. Price is the lower median of the paired verification and remaining time totals, divided by mean emitted tokens. Plain steps assign all their time to verification. The verification clock covers target setup through acceptance readback and can include lazy draft execution. It adds no GPU fence. These timings cannot isolate kernel execution or expert-loading latency.

The optional Sendable callback parameters.mtpVerificationObserver receives requestedWidth, verifiedWidth, emitted, verification, round and nextWidth after selection. Buffer these records in memory to avoid I/O during generation. A shortened proposal is priced against its requested width using the actual tokens emitted. Prompt copies, Qwen4 copy rounds and output-budget-clipped probes do not train the measured policy.

## Validation on Apple silicon

    xcodebuild test -scheme mlx-swift-lm-Package -destination 'platform=macOS' \
        -skipPackagePluginValidation -only-testing:MLXLMTests/MTPVerificationCostSizerTests \
        -only-testing:MLXLMTests/MTPBlockSizerTests -only-testing:MLXLMTests/MTPAdaptiveBlockSizingTests

Compare ordinary greedy decode, fixed MTP, current adaptive MTP and measured adaptive MTP on the same model, cache budget, context and prompts. Alternate run order and include probing overhead in whole-reply throughput. Record per-width yield and verification duration, time to first token, p95 inter-token latency and the first divergent token ID. Compare resident and streamed experts separately. Different verification shapes can change quantized logits even with greedy decoding. No production default should follow from synthetic timing tests.
