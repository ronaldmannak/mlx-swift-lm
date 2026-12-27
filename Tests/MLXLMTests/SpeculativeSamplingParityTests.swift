// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import Testing

@testable import MLXLMCommon

@Suite("Speculative sampling filters")
struct SpeculativeSamplingParityTests {
    @Test("A rounded nucleus threshold cannot discard the last token", arguments: [1, 2])
    func smallestNucleus(rows: Int) {
        let allLogits = MLXArray([Float(-1000), -1000, 0, -1000, -1000, 0, -1000, -1000], [2, 4])
        let logits = allLogits[0 ..< rows]
        let expected = [Int32(2), 1].prefix(rows)
        let sampler = TopPSampler(temperature: 1, topP: 1e-9, seed: 42)
        let probabilities = speculativeSamplingProbabilities(
            logits, temperature: 1, topP: 1e-9, minP: 0, topK: 0)
        let finite = probabilities.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(finite)
        #expect(probabilities.sum(axis: -1).asArray(Float.self) == Array(repeating: 1, count: rows))
        #expect(argMax(probabilities, axis: -1).asArray(Int32.self) == Array(expected))
        #expect(sampler.sample(logits: logits).asArray(Int32.self) == Array(expected))
    }

    @Test("Mixed filters keep the ordinary support in every verification row")
    func mixedFilters() {
        let logits = MLXArray([Float(2), 1, 1.5, -1, 0, 3, -5, 2], [2, 4])
        let sampler = TopPSampler(temperature: 0.6, topP: 0.9, topK: 2, minP: 0.2, seed: 7)
        let expected = exp(sampler.logProbabilities(logits: logits))
        let probabilities = speculativeSamplingProbabilities(
            logits, temperature: 0.6, topP: 0.9, minP: 0.2, topK: 2)
        #expect((probabilities .> 0).asArray(Bool.self) == (expected .> 0).asArray(Bool.self))
        #expect(abs(probabilities - expected).max().item(Float.self) < 1e-6)
    }
}
