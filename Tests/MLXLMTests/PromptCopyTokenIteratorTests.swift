// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN
import Testing

@_spi(Pico) @testable import MLXLMCommon

/// Predicts `script[p + 1]` at position `p`. Its cache keeps the tokens it read, so a wrong
/// commit or rewind shows in the cache as well as in the output.
private final class ScriptedModel: Module, LanguageModel, KVCacheDimensionProvider {
    let script: [Int32]
    var kvHeads: [Int] { [1] }

    init(_ script: [Int32]) {
        self.script = script
        super.init()
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let (start, count) = (cache![0].offset, inputs.dim(1))
        let read = inputs.asType(.float32).reshaped(1, 1, count, 1)
        _ = cache![0].update(keys: read, values: read)
        let next = (start + 1 ..< start + 1 + count).map { $0 < script.count ? script[$0] : 0 }
        return (MLXArray(next)[.newAxis, 0..., .newAxis] .== MLXArray(Int32(0) ..< 128))
            .asType(.float32) * 200
    }
}

@Suite(.serialized) struct PromptCopyTokenIteratorTests {
    private let prompt = Array(Int32(1) ... 40)
    /// Copies 10–20, changes two tokens, copies 23–38, then writes new text.
    private var script: [Int32] {
        prompt + Array(Int32(10) ... 20) + [90, 91] + Array(Int32(23) ... 38)
            + Array(Int32(100) ... 110)
    }

    private func iterator(
        _ model: ScriptedModel, _ parameters: GenerateParameters, blockSize: Int = 16
    ) throws -> PromptCopyTokenIterator {
        PromptCopyTokenIterator(
            try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: parameters),
            prompt: prompt.map { Int($0) }, blockSize: blockSize)
    }

    @Test(arguments: [Float(0), 0.6], [4, 16])
    func copiesKeepTheOrdinaryTokens(temperature: Float, blockSize: Int) throws {
        let count = script.count - prompt.count
        var it = try iterator(
            ScriptedModel(script), .init(maxTokens: count, temperature: temperature),
            blockSize: blockSize)
        var output = [Int32]()
        while let token = it.next() { output.append(Int32(token)) }
        #expect(output == Array(script[prompt.count...]))
        #expect(it.tokenCount == count)
        let stats = try #require(it.speculativeDecodingTelemetry)
        #expect(stats.acceptedDraftTokenCount > 10)
        #expect(stats.rejectedDraftTokenCount > 0)
        #expect(stats.draftModelCallCount == 0)
        #expect(stats.targetModelCallCount < count - 5)
    }

    @Test func stoppingAnywhereLeavesOnlyReturnedTokensInTheCache() throws {
        for count in 1 ..< script.count - prompt.count {
            var it = try iterator(ScriptedModel(script), .init(temperature: 0))
            let storage = Mirror(reflecting: it).descendant("base", "cacheStorage")
            let cache = try #require(storage as? KVCacheStorage).cache[0]
            for _ in 0 ..< count { _ = it.next() }
            it.finalizeGeneration()
            let length = prompt.count + count
            #expect(cache.offset == length)
            #expect(
                cache.state[0][0..., 0..., ..<length, 0...].asArray(Float.self)
                    == script[..<length].map(Float.init))
        }
    }

    @Test func newTextNeverStartsARound() throws {
        let model = ScriptedModel(prompt + Array(Int32(60) ... 90))
        var it = try iterator(model, .init(maxTokens: 30, temperature: 0))
        while it.next() != nil {}
        #expect(it.tokenCount == 30)
        #expect(it.speculativeDecodingTelemetry == nil)
    }

    @Test func logProbabilitiesAndPenaltiesDecodeOrdinarily() throws {
        var scored = GenerateParameters(maxTokens: 30, temperature: 0)
        scored.logProbabilities = 1
        let penalized = GenerateParameters(maxTokens: 30, temperature: 0, presencePenalty: 0.1)
        for parameters in [scored, penalized] {
            var it = try iterator(ScriptedModel(script), parameters)
            var output = [Int32]()
            while let token = it.next() { output.append(Int32(token)) }
            #expect(output == Array(script[prompt.count ..< prompt.count + 30]))
            #expect(it.speculativeDecodingTelemetry == nil)
        }
    }

    @Test func fiveMatchingTokensAnnounceACopy() {
        // The lookup mutates, which `#expect` can't do to its argument.
        var history = VerifiedPromptLookup()
        history.append([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4])
        let afterFour = history.expectsCopy()
        #expect(!afterFour)
        history.append([5])
        let afterFive = history.expectsCopy()
        #expect(afterFive)
        let early = history.copied(limit: 7)
        #expect(early == nil)
        history.append([6])
        let copy = history.copied(limit: 7)
        #expect(copy == [7, 8, 1, 2, 3, 4, 5])
        // A copy with no accepted token pauses the lookup.
        history.append([9], accepted: 0)
        history.append([1, 2, 3, 4, 5])
        for _ in 0 ..< 8 {
            let paused = history.expectsCopy()
            #expect(!paused)
        }
        let resumed = history.expectsCopy()
        #expect(resumed)
    }
}
