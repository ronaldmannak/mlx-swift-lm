// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

enum Qwen4ExpertFixture {
    private typealias Pages = Qwen4ExpertPages

    static func layer() throws -> Qwen4ExpertPages.Layer {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let prefix = "model.layers.0.mlp.switch_mlp."
        var arrays = [String: MLXArray]()
        for (i, name) in ["gate", "up", "down"].enumerated() {
            let matrix = MLXRandom.normal(
                [256, 128, 128], scale: 0.1, key: MLXRandom.key(UInt64(i)))
            let (w, s, b) = quantized(matrix.asType(.bfloat16), groupSize: 64, bits: 4)
            arrays[prefix + name + "_proj.weight"] = w
            arrays[prefix + name + "_proj.scales"] = s
            arrays[prefix + name + "_proj.biases"] = b
        }
        try MLX.save(arrays: arrays, url: url)
        let shard = try #require(try Pages.Shard.open(url))
        func projection(_ name: String) throws -> Pages.Projection {
            func tensor(_ plane: String) throws -> Pages.Tensor {
                let spec = try #require(shard.header[prefix + name + "_proj." + plane])
                return Pages.Tensor(shard: shard, spec: spec)
            }
            return try Pages.Projection(
                weight: tensor("weight"), scales: tensor("scales"), biases: tensor("biases"))
        }
        return try Pages.Layer(
            gate: projection("gate"), up: projection("up"), down: projection("down"))
    }
}

@Suite(.serialized) struct Qwen4PrefillRetentionTests {
    private typealias Pages = Qwen4ExpertPages
    private let mapped: Pages.Layer

    init() throws {
        mapped = try Qwen4ExpertFixture.layer()
    }

    private func cached(slots: Int = 96, retainPrefill: Bool = true) -> (
        Pages.Layer, Pages.AdaptiveCache
    ) {
        let cache = Pages.AdaptiveCache(
            budget: slots * Pages.AdaptiveCache.bytesPerSlot, monitor: false,
            retainPrefill: retainPrefill
        ) { _ in (128 << 30, 100 << 30) }
        var layer = mapped
        layer.pool = Pages.DecodePool(persistent: true)
        layer.cache = cache
        return (layer, cache)
    }

    private func check(_ layer: Pages.Layer, _ ids: [Int], access: Pages.Access? = nil) {
        let tokens = ids.count / 8
        let x = MLXRandom.normal([1, tokens, 128], key: MLXRandom.key(17)).asType(.bfloat16)
        let routes = MLXArray(ids.map(Int32.init)).reshaped(1, tokens, 8)
        let expected = mapped.project(x, indices: routes)
        let result = layer.project(x, indices: routes, access: access)
        #expect(result.output.shape == expected.output.shape)
        #expect(result.output.asData().data == expected.output.asData().data)
        #expect(
            result.inverseOrder?.asArray(Int32.self) == expected.inverseOrder?.asArray(Int32.self))
    }

    @Test func retainsLastDistinctRoutesInPromptOrderAcrossTiles() {
        let (layer, cache) = cached()
        // The final token revisits the first eight experts. Sorting would drop those eight.
        check(layer, Array(0 ..< 104) + Array(0 ..< 8))
        #expect(cache.statistics["retainedPrefillRows"] == 96)
        #expect(cache.statistics["retainedPrefillLayers"] == 1)
        #expect(cache.statistics["requests"] == 0)
        #expect(cache.statistics["decodeHostReadbacks"] == 0)

        check(layer, [0, 103, 1, 102, 2, 101, 3, 100])
        #expect(cache.statistics["hits"] == 8)
        check(layer, Array(8 ..< 16))
        #expect(cache.statistics["hits"] == 8)
        // The misses evicted the oldest surviving prompt rows.
        check(layer, Array(16 ..< 24))
        #expect(cache.statistics["hits"] == 8)
        #expect(cache.statistics["requests"] == 24)
    }

    @Test func onlyTheFirstSinglePromptSeedsTheBank() throws {
        let (layer, cache) = cached()
        try layer.prepareFullBank()
        let verification = MLXArray.ones([1, 2, 128], dtype: .bfloat16)
        let access = layer.access(for: verification, topK: 8, retainPrompt: false)
        check(layer, Array(32 ..< 48), access: access)
        _ = layer.access(for: MLXArray.ones([2, 2, 128], dtype: .bfloat16), topK: 8)
        #expect(cache.statistics["layers"] == 0)

        check(layer, Array(0 ..< 16))
        check(layer, Array(64 ..< 80))
        #expect(cache.statistics["retainedPrefillRows"] == 16)
        #expect(cache.statistics["retainedPrefillLayers"] == 1)
        check(layer, Array(0 ..< 8))
        #expect(cache.statistics["hits"] == 8)
        check(layer, Array(64 ..< 72))
        #expect(cache.statistics["hits"] == 8)
    }

    @Test func interveningDecodeKeepsItsBank() {
        let (layer, cache) = cached()
        let access = layer.access(for: MLXArray.ones([1, 2, 128], dtype: .bfloat16), topK: 8)
        check(layer, Array(64 ..< 72))
        check(layer, Array(0 ..< 16), access: access)
        #expect(cache.statistics["retainedPrefillRows"] == 0)
        check(layer, Array(64 ..< 72))
        #expect(cache.statistics["hits"] == 8)
        check(layer, Array(0 ..< 8))
        #expect(cache.statistics["hits"] == 8)
    }

    @Test func pressureDuringStagingDiscardsTheSeedEvenAfterRecovery() throws {
        let (layer, cache) = cached()
        let pool = try #require(cache.pool(for: 0, prefill: true, retainPrompt: true))
        try #require(cache.beginPrefill(pool, layer: 0))
        #expect(!cache.beginPrefill(pool, layer: 0))
        let planes = [mapped.gate, mapped.up, mapped.down].flatMap {
            [$0.weight.plane, $0.scales.plane, $0.biases.plane]
        }
        let seed = ExpertBank.PromptSeed(
            capacity: pool.capacity, planes: planes, experts: 256, routes: ArraySlice(0 ..< 16))
        cache.adjust(to: .warning)
        cache.adjust(to: .normal)
        cache.finishPrefill(seed, pool: pool, layer: 0)
        #expect(cache.statistics["slotsPerLayer"] == 48)
        #expect(cache.statistics["retainedPrefillRows"] == 0)
        // Neither the replacement nor a reader holding the stale pool can see unfilled rows.
        check(layer, Array(0 ..< 8))
        check(layer, Array(0 ..< 8), access: .pooled(pool))
        #expect(cache.statistics["hits"] == 0)
    }

    @Test(arguments: [(32, true), (64, true), (96, false), (256, true)])
    func smallDisabledAndFullCachesBypassRetention(slots: Int, retainPrefill: Bool) {
        let (layer, cache) = cached(slots: slots, retainPrefill: retainPrefill)
        check(layer, Array(0 ..< 16))
        #expect(cache.statistics["retainedPrefillRows"] == 0)
        #expect(cache.statistics["retainedPrefillLayers"] == 0)
        check(layer, Array(0 ..< 8))
        let full = slots == 256
        #expect(cache.statistics["fullPrefillLayers"] == (full ? 1 : 0))
        #expect(cache.statistics["decodeHostReadbacks"] == (full ? 0 : 1))
        #expect(cache.statistics["hits"] == (full ? 8 : 0))
    }
}
#endif
