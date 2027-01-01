// Copyright © 2026 PicoMLX
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

struct CascadeCacheTests {
    @Test func automaticSelectionRespectsLayoutAndCapacity() {
        var layers = (0 ..< 23).map {
            (index: $0, input: 2688, width: 1856, experts: 128, topK: 6)
        }
        let slot = 23 * 5_612_544
        for count in 6 ... 129 {
            let bytes = count * slot + slot - 1
            let expected: CascadeCache =
                count < 16 || count >= 128 ? .base : (count < 64 ? .mapped : .mappedPrefix)
            let actual = CascadeCache.preferred(layouts: layers, cacheBytes: bytes)
            #expect(actual == expected)
            let rows = (0 ..< 23).map {
                actual.capacity(at: $0, layers: 23, experts: 128, topK: 6, uniform: min(count, 128))
            }
            #expect(rows.reduce(0, +) == min(count, 128) * 23)
            if count == 96 {
                #expect(rows == Array(repeating: 128, count: 15) + Array(repeating: 36, count: 8))
            }
            if count == 112 {
                #expect(rows == Array(repeating: 128, count: 19) + Array(repeating: 36, count: 4))
            }
            #expect(rows.allSatisfy { (6 ... 128).contains($0) })
        }
        layers[8].width = 1920
        #expect(CascadeCache.preferred(layouts: layers, cacheBytes: 64 * slot) == .base)
        #expect(CascadeCache.preferred(layouts: [], cacheBytes: .max) == .base)
    }

    @Test(arguments: [6, 16, 32, 64, 96, 112, 128])
    func exactBudget(_ uniform: Int) {
        for policy in [CascadeCache.prefix, .suffix, .overlap, .mappedPrefix, .mappedSuffix] {
            let grants = (0 ..< 23).map {
                policy.capacity(at: $0, layers: 23, experts: 128, topK: 6, uniform: uniform)
            }
            #expect(grants.allSatisfy { (6 ... 128).contains($0) })
            #expect(grants.reduce(0, +) == uniform * 23)
            if uniform > 6 && uniform < 128 {
                if policy == .prefix || policy == .mappedPrefix { #expect(grants.first == 128) }
                if policy == .suffix || policy == .mappedSuffix { #expect(grants.last == 128) }
            }
        }
    }

    @Test(arguments: [6, 16, 32, 64, 96])
    func indexedLRUMatchesReference(_ limit: Int) {
        let slots = CascadeSlots(experts: 128, capacity: limit, heat: false)
        var reference = ExpertSlots(limit)
        for i in 0 ..< 280 {
            var ids = (0 ..< 6).map { (i * 29 + $0 * 17) % 128 }
            if i.isMultiple(of: 3) { ids[5] = ids[1] }
            let expected = reference.select(ids)
            let actual = slots.select(ids[...], prompt: i < 10)
            #expect(actual.rows == expected.rows.map(UInt32.init))
            #expect(actual.copies.map(\.id) == expected.copies.map(\.id))
            #expect(actual.copies.map(\.row) == expected.copies.map(\.row))
        }
    }

    @Test func retainLastPromptPositions() {
        let ids = [6, 7, 3, 4, 1, 4, 6, 0, 1]
        let order = CascadeSlots.order(ids, experts: 8)
        #expect(order.sorted() == Array(ids.indices))
        let sorted = order.map { ids[$0] }
        let slots = CascadeSlots(experts: 8, capacity: 3, heat: false)
        var loads = 0
        for group in expertRowGroups(sorted, rows: ids.count, capacity: 3) {
            loads += slots.select(sorted[group], prompt: true).copies.count
        }
        #expect(loads == Set(ids).count)
        #expect(slots.select([6, 0, 1], prompt: false).copies.isEmpty)
    }

    @Test func frequencyProtectsActiveRoutes() {
        let slots = CascadeSlots(experts: 128, capacity: 6, heat: true)
        var rows = [Int](repeating: -1, count: 6)
        for i in 0 ..< 260 {
            let ids = [0, i % 127 + 1, (i + 1) % 127 + 1, 0, (i + 2) % 127 + 1]
            let plan = slots.select(ids[...], prompt: false)
            for copy in plan.copies { rows[copy.row] = copy.id }
            #expect(plan.rows.map { rows[Int($0)] } == ids)
        }
    }

    #if os(macOS)
    private func expertFixture(in dir: URL) throws -> (
        stride: Int, layer: (CascadeCache, Int) throws -> NemotronHExpertPages.Layer
    ) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var values = [String: MLXArray]()
        for i in 1 ... 2 {
            let x = MLXRandom.normal([32, 64, 64], key: MLXRandom.key(UInt64(i))) / 32
            let (w, s, b) = quantized(x.asType(.bfloat16), groupSize: 64, bits: 4)
            let prefix = "backbone.layers.0.mixer.switch_mlp.fc" + String(i)
            values[prefix + ".weight"] = w
            values[prefix + ".scales"] = s
            values[prefix + ".biases"] = b
        }
        try save(arrays: values, url: dir.appendingPathComponent("model.safetensors"))
        let stride = values.values.reduce(0) { $0 + $1.nbytes } / 32
        func make(_ strategy: CascadeCache, _ count: Int) throws -> NemotronHExpertPages.Layer {
            let pages = try NemotronHExpertPages(
                directory: dir,
                quantization: .init(
                    quantization: .init(groupSize: 64, bits: 4), perLayerQuantization: [:]),
                layouts: [(0, 64, 64, 32, 2)], cacheBytes: count * stride, strategy: strategy)
            return try #require(pages.layers[0])
        }
        return (stride, make)
    }

    // Prompts take the bank without leasing it, so one release must wake every waiter.
    @Test func releasingALeaseWakesEveryWaiter() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        let (_, make) = try expertFixture(in: dir)
        nonisolated(unsafe) let layer = try make(.overlap, 6)
        let forward = ExpertForward()
        let token = MLXRandom.normal([1, 1, 64], key: MLXRandom.key(7)).asType(.bfloat16)
        let routes = MLXArray([UInt32(1), 2]).reshaped(1, 1, 2)
        let held = layer(token, indices: routes, forward: forward, activation: { $0 })

        let done = DispatchGroup()
        for seed in 0 ..< 3 {
            done.enter()
            let worker = Thread {
                let x = MLXRandom.normal([1, 33, 64], key: MLXRandom.key(UInt64(seed)))
                    .asType(.bfloat16)
                let ids = MLXArray((0 ..< 66).map { UInt32(($0 * 7 + seed) % 32) })
                    .reshaped(1, 33, 2)
                eval(layer(x, indices: ids, activation: { $0 }))
                done.leave()
            }
            worker.qualityOfService = .userInitiated
            worker.start()
        }
        #expect(done.wait(timeout: .now() + 1) == .timedOut)
        forward.finish()
        #expect(done.wait(timeout: .now() + 20) == .success)
        eval(held)
    }

    @Test func projectedRowsSurvivePromptSortingAndReplacement() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        let (stride, make) = try expertFixture(in: dir)
        let full = try make(.base, 32)
        let prompt = MLXRandom.normal([1, 33, 64], key: MLXRandom.key(5)).asType(.bfloat16)
        let ids = MLXArray((0 ..< 66).map { UInt32(($0 * 7) % 32) }).reshaped(1, 33, 2)
        let expected = full(prompt, indices: ids, activation: { $0 })
        for policy in [CascadeCache.indexed, .uint, .retain, .drain, .overlap, .mapped, .heat] {
            let partial = try make(policy, 6)
            let result = partial(prompt, indices: ids, activation: { $0 })
            #expect(arrayEqual(result, expected).item(Bool.self))
            let x = prompt[0..., 32..., 0...]
            let first = ids[0..., 32..., 0...]
            let forward = ExpertForward()
            // A read of the next layer's *dependent* IDs ends the first lease.
            // Reuse every row of that bank before finishing the second layer.
            if policy.forward {
                let next = try make(policy, 6)
                let firstOutput = partial(x, indices: first, forward: forward, activation: { $0 })
                let dependent = argSort(firstOutput[.ellipsis, ..<32], axis: -1)[.ellipsis, 0]
                let second = next(x, indices: dependent, forward: forward, activation: { $0 })
                let replacement = MLXArray((10 ..< 16).map(UInt32.init)).reshaped(1, 1, 6)
                let overwrite = partial(x, indices: replacement, activation: { $0 })
                eval(overwrite)
                forward.finish()
                let reference = full(x, indices: first, activation: { $0 })
                let expectedIDs = argSort(reference[.ellipsis, ..<32], axis: -1)[.ellipsis, 0]
                let expectedNext = full(x, indices: expectedIDs, activation: { $0 })
                #expect(arrayEqual(firstOutput, reference).item(Bool.self))
                #expect(arrayEqual(second, expectedNext).item(Bool.self))
            }
            let held = (0 ..< 10).map { _ in
                let output = partial(x, indices: first, forward: forward, activation: { $0 })
                forward.finish()
                return output
            }
            for i in 0 ..< 12 {
                let routes = MLXArray([UInt32(i + 8), UInt32(i + 9)]).reshaped(1, 1, 2)
                let output = partial(x, indices: routes, forward: forward, activation: { $0 })
                forward.finish()
                #expect(
                    arrayEqual(output, full(x, indices: routes, activation: { $0 })).item(Bool.self)
                )
            }
            let original = full(x, indices: first, activation: { $0 })
            for output in held { #expect(arrayEqual(output, original).item(Bool.self)) }
            #expect(partial.cascadeStats[2] == 6 * stride)
            #expect(partial.cascadeStats[5] >= 9)
        }
    }
    #endif
}
