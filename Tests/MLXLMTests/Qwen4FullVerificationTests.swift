// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .enabled(if: Device.defaultDevice().deviceType == .gpu))
struct Qwen4FullVerificationTests {
    @Test(arguments: [DType.bfloat16, .float32])
    func retainedStateMatchesIndependentPrefix(dtype: DType) throws {
        func input(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            MLXRandom.normal(shape, scale: 0.1, key: MLXRandom.key(seed)).asType(dtype)
        }
        let q = input([1, 3, 16, 128], 1)
        let k = input(q.shape, 2)
        let v = input([1, 3, 32, 128], 3)
        let a = input([1, 3, 32], 4)
        let b = input(a.shape, 5)
        let log = input([32], 6)
        let bias = input([32], 7)
        let initial = input([1, 32, 128, 128], 8).asType(.float32)
        let result = try #require(
            Qwen4DeltaReplay.run(
                q: q, k: k, v: v, a: a, b: b, aLog: log, dtBias: bias, initial: initial))
        for count in 1 ... 3 {
            func rows(_ x: MLXArray) -> MLXArray { x[0..., ..<count, .ellipsis] }
            let (output, state) = gatedDeltaUpdate(
                q: rows(q), k: rows(k), v: rows(v), a: rows(a), b: rows(b),
                aLog: log, dtBias: bias, state: initial)
            let actual = count == 3 ? result.state : result.replay(count)
            #expect(actual.asData().data == state.asData().data)
            if count == 3 {
                #expect(result.output.asData().data == output.asData().data)
            } else {
                #expect(
                    Qwen4DeltaReplay.run(
                        q: rows(q), k: rows(k), v: rows(v), a: rows(a), b: rows(b),
                        aLog: log, dtBias: bias, initial: initial) == nil)
            }
        }
    }

    @Test func fullBankVerificationMatchesEagerAcrossRejectionAndEviction() throws {
        let config = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""hidden_size": 64"#, with: #""hidden_size": 128"#)
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 32"#)
            .replacingOccurrences(of: #""num_experts": 8"#, with: #""num_experts": 256"#)
            .replacingOccurrences(
                of: #""num_experts_per_tok": 2"#, with: #""num_experts_per_tok": 8"#
            )
            .replacingOccurrences(
                of: #""moe_intermediate_size": 32"#, with: #""moe_intermediate_size": 128"#)
        let args = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(config.utf8))
            .text
        let cache = Qwen4ExpertPages.AdaptiveCache(
            budget: 256 * Qwen4ExpertPages.AdaptiveCache.bytesPerSlot, monitor: false
        ) { _ in (128 << 30, 100 << 30) }
        let layer = try Qwen4ExpertFixture.layer()
        let pages = (0 ..< args.hiddenLayers).map { i in
            var l = layer
            l.pool = Qwen4ExpertPages.DecodePool(persistent: true)
            l.cache = cache
            l.layer = i
            return l
        }
        let model = Qwen4ExpModelInner(args, expertLayers: pages)
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        var params = GenerateParameters()
        params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 8))
        let initial = try model.newCache(parameters: params)
        let prompt = MLXArray(Int32(0) ..< 12).reshaped(1, -1)
        eval(model.forwardStreams(prompt, cache: initial), initial)
        #expect(cache.statistics["fullPrefillLayers"] == args.hiddenLayers)
        #expect(cache.statistics["fullBanks"] == args.hiddenLayers)

        func run(_ tokens: MLXArray, keeping count: Int) throws -> [Data] {
            let storage = KVCacheStorage(
                initial.map { $0.copy() }, plan: .disabled, processedTokenCount: 12)
            let round = try #require(storage.beginRound(maximumPositions: 3))
            let output = Qwen4Verification.$chatQ4.withValue(true) {
                model.forwardStreams(tokens, cache: round.caches, decodeOrder: true)
            }
            try #require(round.writtenPositions == 3)
            storage.commit(round, retaining: count)
            return ([output] + storage.cache.flatMap { $0.state }).map { $0.asData().data }
        }
        let observer: @Sendable (Int, Int, String, Double) -> Void = { _, _, _, _ in }
        for count in 0 ... 3 {
            let ids = MLXArray([Int32(12), Int32(15 + count), 17]).reshaped(1, 3)
            let eager = try Qwen4Verification.$observeLayer.withValue(observer) {
                try run(ids, keeping: count)
            }
            if count == 0 { #expect(model.compiledVerificationLayerCount == 0) }
            let compiled = try run(ids, keeping: count)
            #expect(model.compiledVerificationLayerCount == args.hiddenLayers)
            #expect(compiled == eager)
        }
        #expect(cache.statistics["decodeHostReadbacks"] == 0)
        #expect(cache.statistics["hits"] == args.hiddenLayers * 24 * 8)
        model.invalidateCompiledTraces()
        cache.adjust(to: .warning)
        let ids = MLXArray([Int32(8), 13, 14]).reshaped(1, 3)
        let expected = try Qwen4Verification.$observeLayer.withValue(observer) {
            try run(ids, keeping: 2)
        }
        let partial = try run(ids, keeping: 2)
        #expect(partial == expected)
        #expect(model.compiledVerificationLayerCount == 0)
        #expect(cache.statistics["fullBanks"] == 0)
        #expect((cache.statistics["decodeHostReadbacks"] ?? 0) > 0)
    }
}
#endif
