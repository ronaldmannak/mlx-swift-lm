// Copyright © 2025 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXGuidedGeneration

/// Unit tests for the relocated grammar-mask build (Approach B): the mask
/// array is now constructed in the eval loop's overlap window and passed into
/// `applyMaskAndSample`, instead of being built inside it.
@Suite
struct MaskRelocationTests {

    @Test(arguments: [(1, 32), (31, 64), (32, 32), (33, 96), (65, 35), (65, 96), (96, 96)])
    func packedWordsRespectBothBoundaries(vocab: Int, logits: Int) throws {
        let mask = MaskResult(
            mask: [Int32.min | 1, Int32.min | 3, -1], isTerminated: false, needsApply: true)
        let result = try #require(
            GuidedGenerationLoop.buildMaskArray(for: mask, vocabSize: vocab, logitDim: logits))
        let expected = (0 ..< logits).map {
            GuidedGenerationLoop.maskAllows(mask, tokenId: $0, vocabSize: vocab)
                ? Float(0) : -Float.infinity
        }
        #expect(result.dtype == .float32)
        #expect(result.shape == [logits])
        #expect(result.asArray(Float.self) == expected)
    }

    @Test func packedMaskPreservesSeededSamplingAndExcludesPadding() throws {
        let mask = MaskResult(mask: [Int32.min, 1, -1], isTerminated: false, needsApply: true)
        let dense = MLXArray(
            (0 ..< 96).map { [31, 32, 64].contains($0) ? Float(0) : -Float.infinity })
        let logits = MLXArray((0 ..< 96).map { $0 < 65 ? Float(0) : Float(100) }, [1, 1, 96])
        let reference = CategoricalSampler(temperature: 0.6, seed: 127)
        let sampler = CategoricalSampler(temperature: 0.6, seed: 127)
        for _ in 0 ..< 12 {
            let lazy = try #require(
                GuidedGenerationLoop.buildMaskArray(for: mask, vocabSize: 65, logitDim: 96))
            let actual = GuidedGenerationLoop.applyMaskAndSample(
                logits: logits, maskArray: lazy, logitSampler: sampler)
            let expected = GuidedGenerationLoop.applyMaskAndSample(
                logits: logits, maskArray: dense, logitSampler: reference)
            #expect(actual == expected)
            #expect([31, 32, 64].contains(Int(actual)))
        }
    }

    @Test
    func buildMaskArrayMapsAllowedToZeroAndRestToNegInf() {
        // vocab 8, allow only token id 5.
        var words = [Int32](repeating: 0, count: 1)  // ceil(8 / 32) == 1 word
        words[0] |= Int32(1 << 5)
        let mask = MaskResult(mask: words, isTerminated: false, needsApply: true)

        let arr = GuidedGenerationLoop.buildMaskArray(for: mask, vocabSize: 8, logitDim: 8)
        let values = arr!.asArray(Float.self)

        #expect(values.count == 8)
        #expect(values[5] == 0.0)
        for i in [0, 1, 2, 3, 4, 6, 7] {
            #expect(values[i] == -Float.infinity)
        }
    }

    @Test
    func buildMaskArrayReturnsNilWhenNeedsApplyFalse() {
        let mask = MaskResult(
            mask: [Int32](repeating: 0, count: 1), isTerminated: false, needsApply: false)
        #expect(GuidedGenerationLoop.buildMaskArray(for: mask, vocabSize: 8, logitDim: 8) == nil)
    }

    @Test
    func applyMaskAndSampleWithPrecomputedMaskSelectsAllowedToken() {
        // Token 65 has the highest raw logit but is masked out; only 123 allowed.
        var floats = [Float](repeating: 0.0, count: 256)
        floats[123] = 10.0
        floats[65] = 20.0
        let logits = MLXArray(floats)

        var words = [UInt32](repeating: 0, count: 256 / 32)
        words[123 / 32] |= (UInt32(1) << (123 % 32))
        let maskArray = words.withUnsafeBufferPointer {
            GuidedGenerationLoop.bitmaskToMLXArray(
                $0.baseAddress!, maskBitCount: 256, totalCount: 256)
        }

        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...], maskArray: maskArray)
        #expect(result == 123)
    }

    @Test
    func applyMaskAndSampleWithNilMaskIsArgmax() {
        var floats = [Float](repeating: 0.0, count: 256)
        floats[42] = 100.0
        let logits = MLXArray(floats)

        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...], maskArray: nil)
        #expect(result == 42)
    }
}
