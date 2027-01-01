// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Cmlx
import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

final class Qwen4ExpertPagesTests: XCTestCase {
    private typealias Pages = Qwen4ExpertPages
    private let prefix = "model.layers.0.mlp.switch_mlp.gate_proj."
    private let count = 65
    private let width = 128

    private func file(overlap: Bool = false, truncated: Bool = false, experts: Int? = nil) throws
        -> URL
    {
        let count = experts ?? self.count
        let url = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        // Start on an odd byte and give every expert a distinct packed matrix.
        var payload = Data([0])
        var header: [String: Any] = [
            "pad": ["dtype": "U8", "shape": [1], "data_offsets": [0, 1]]
        ]
        func append(_ key: String, _ dtype: String, _ cols: Int, _ bytes: Data) {
            let offset = overlap && key == "scales" ? 1 : payload.count
            payload.append(bytes)
            header[prefix + key] = [
                "dtype": dtype, "shape": [count, width, cols],
                "data_offsets": [offset, offset + bytes.count],
            ]
        }
        let packed = (0 ..< count).reduce(into: Data()) { result, id in
            result.append(Data(repeating: UInt8(id), count: width * width / 2))
        }
        append("weight", "U32", width / 8, packed)
        // BF16 scale 1/128 and bias zero.
        let n = count * width * (width / 64)
        append("scales", "BF16", width / 64, Data((0 ..< n).flatMap { _ in [UInt8(0), 0x3c] }))
        append("biases", "BF16", width / 64, Data(repeating: 0, count: 2 * n))
        var json = try JSONSerialization.data(withJSONObject: header)
        if !json.count.isMultiple(of: 2) { json.append(32) }
        var size = UInt64(json.count).littleEndian
        var data = withUnsafeBytes(of: &size) { Data($0) }
        data.append(json)
        data.append(payload)
        if truncated { data.removeLast() }
        try data.write(to: url)
        return url
    }

    private func projection(_ url: URL) throws -> Pages.Projection {
        let file = try XCTUnwrap(Pages.Shard.open(url))
        func tensor(_ name: String) throws -> Pages.Tensor {
            Pages.Tensor(shard: file, spec: try XCTUnwrap(file.header[prefix + name]))
        }
        return try Pages.Projection(
            weight: tensor("weight"), scales: tensor("scales"),
            biases: tensor("biases"))
    }

    func testUnalignedRepeatedSlicesOutliveReader() throws {
        let url = try file()
        let pending = try projection(url).weight.batch([64, 0, 17, 64])
        let bytes = pending.asData().data
        let stride = width * width / 2
        for (row, id) in [64, 0, 17, 64].enumerated() {
            XCTAssertEqual(
                bytes[row * stride ..< (row + 1) * stride],
                Data(repeating: UInt8(id), count: stride))
        }
        let single = try projection(url).weight.batch([3])
        XCTAssertEqual(single.asData().data, Data(repeating: 3, count: stride))
    }

    func testTiledRoutesMatchOneGatherIncludingLastPartialTile() throws {
        let proj = try projection(file())
        let layer = Pages.Layer(gate: proj, up: proj, down: proj)
        // Exercise both sides of the resident matrix threshold. In the longer
        // case, the last expert has fewer than 16 routes in its own tile.
        for tokens in [10, 40] {
            let x = MLXArray.ones([1, tokens, width], dtype: .bfloat16)
            let routes = MLXArray((0 ..< tokens * 8).map { Int32((37 * $0) % count) }).reshaped(
                1, tokens, 8)
            let result = layer.project(x, indices: routes)
            let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
            let (rows, sorted, inverse) = gatherSort(x: expanded, indices: routes)
            let full = Array(0 ..< count)
            let gate = proj.project(rows, full, sorted, sorted: true)
            let expected = proj.project(compiledSiluProduct(gate, gate), full, sorted, sorted: true)
            XCTAssertEqual(
                try XCTUnwrap(result.inverseOrder).asArray(Int32.self), inverse.asArray(Int32.self))
            XCTAssertEqual(result.output.shape, expected.shape)
            XCTAssertEqual(result.output.asData().data, expected.asData().data)
            let staged = Pages.Layer(
                gate: proj, up: proj, down: proj, pool: Pages.DecodePool(persistent: true))
            let packed = staged.project(x, indices: routes)
            XCTAssertEqual(
                try XCTUnwrap(packed.inverseOrder).asArray(Int32.self), inverse.asArray(Int32.self))
            XCTAssertEqual(packed.output.asData().data, expected.asData().data)
        }
    }

    func testDecodePreservesRouteOrderAndDuplicates() throws {
        let proj = try projection(file())
        let layer = Pages.Layer(gate: proj, up: proj, down: proj)
        let x = MLXArray.ones([1, 1, width], dtype: .bfloat16)
        let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let full = Array(0 ..< count)
        for ids: [Int32] in [[64, 3, 64, 0, 6, 1, 61, 4], Array(repeating: 7, count: 8)] {
            let routes = MLXArray(ids).reshaped(1, 1, 8)
            let result = layer.project(x, indices: routes)
            let gate = proj.project(expanded, full, routes, sorted: false)
            let expected = proj.project(
                compiledSiluProduct(gate, gate), full, routes, sorted: false)
            XCTAssertNil(result.inverseOrder)
            XCTAssertEqual(result.output.shape, [1, 1, 8, width])
            XCTAssertEqual(result.output.asData().data, expected.asData().data)
        }
    }

    func testStagedDecodeMatchesMappedRoutesAndLeavesPrefillUnchanged() throws {
        let p = try projection(file())
        let mapped = Pages.Layer(gate: p, up: p, down: p)
        let staged = Pages.Layer(gate: p, up: p, down: p, pool: Pages.DecodePool())
        let routes: [[Int32]] = [
            [64, 3, 64, 0, 6, 1, 61, 4], Array(repeating: 7, count: 8),
            (0 ..< 80).map { Int32(($0 * 37) % count) },
            [3, 2, 1, 5, 64, 6, 7, 8],
        ]
        for ids in routes {
            let rows = ids.count / 8
            let x = MLXArray.ones([1, rows, width], dtype: .bfloat16)
            let indices = MLXArray(ids).reshaped(1, rows, 8)
            let reference = mapped.project(x, indices: indices)
            let result = staged.project(x, indices: indices)
            XCTAssertEqual(result.output.shape, reference.output.shape)
            XCTAssertEqual(result.output.asData().data, reference.output.asData().data)
            XCTAssertEqual(
                result.inverseOrder?.asArray(Int32.self),
                reference.inverseOrder?.asArray(Int32.self))
        }
    }

    func testPendingStagedViewsRetainDistinctStorageAcrossLayers() throws {
        let p = try projection(file())
        let tensors = [p, p, p].flatMap { [$0.weight, $0.scales, $0.biases] }
        let pool = Pages.DecodePool()
        let ids = [64, 0, 17, 64, 9, 2, 1, 5]
        let first = pool.stage(tensors, ids: ids)
        let second = pool.stage(tensors, ids: ids.reversed())
        for i in tensors.indices {
            XCTAssertEqual(second[i].asData().data, tensors[i].batch(ids.reversed()).asData().data)
            XCTAssertEqual(first[i].asData().data, tensors[i].batch(ids).asData().data)
        }
    }

    func testPersistentBufferWaitsForLazyAndScheduledOutputsBeforeReuse() throws {
        let p = try projection(file())
        let reference = Pages.Layer(gate: p, up: p, down: p)
        let x = MLXArray.ones([1, 1, width], dtype: .bfloat16)
        let routes = [
            [64, 3, 64, 0, 6, 1, 61, 4], Array(repeating: 7, count: 8),
            [4, 3, 2, 1, 0, 63, 6, 8],
        ].map { MLXArray($0.map(Int32.init)).reshaped(1, 1, 8) }
        let expected = routes.map { reference.project(x, indices: $0).output.asData().data }
        XCTAssertNotEqual(expected[0], expected[1])

        weak var released: Pages.DecodePool?
        func pending() -> [MLXArray] {
            let pool = Pages.DecodePool(persistent: true)
            released = pool
            let first = Pages.Layer(gate: p, up: p, down: p, pool: pool)
            let second = Pages.Layer(gate: p, up: p, down: p, pool: pool)
            let lazy = first.project(x, indices: routes[0]).output
            let scheduled = second.project(x, indices: routes[1]).output
            asyncEval(scheduled)
            let last = first.project(x, indices: routes[2]).output
            return [lazy, scheduled, last]
        }

        let outputs = pending()
        XCTAssertNil(released)
        for i in outputs.indices.reversed() {
            XCTAssertEqual(outputs[i].asData().data, expected[i])
        }
    }

    func testPersistentPoolNeverEvaluatesAnotherRequestsGraph() throws {
        let projection = try projection(file())
        let shared = Pages.DecodePool(persistent: true, slots: 8)
        @Sendable func run(_ index: Int, pool: Pages.DecodePool?, forward: ExpertForward?) -> [Data]
        {
            let layer = Pages.Layer(gate: projection, up: projection, down: projection, pool: pool)
            var outputs = [MLXArray]()
            for step in 0 ..< 8 {
                let batch = 1 + step % 2
                let x = MLXArray.ones([batch, 1, 128], dtype: .bfloat16)
                let routes = (0 ..< batch * 8).map { Int32(($0 + step * 8 + index * 3) % 65) }
                let ids = MLXArray(routes).reshaped(batch, 1, 8)
                let output = layer.project(x, indices: ids, forward: forward).output
                if batch == 2, let previous = outputs.last, forward != nil {
                    var ready = false
                    XCTAssertEqual(_mlx_array_is_available(&ready, previous.ctx), 0)
                    XCTAssertTrue(ready)
                }
                outputs.append(output)
            }
            forward?.finish()
            return outputs.map { $0.asData().data }
        }
        let expected = (0 ..< 3).map { run($0, pool: Pages.DecodePool(), forward: nil) }
        DispatchQueue.concurrentPerform(iterations: 3) { index in
            XCTAssertEqual(run(index, pool: shared, forward: ExpertForward()), expected[index])
        }
    }

    func testAdaptiveCapacityRespectsPhysicalMemoryHeadroomAndBudget() {
        let gib = 1 << 30
        let unit = Pages.AdaptiveCache.bytesPerSlot
        func slots(_ ram: Int, _ spare: Int, _ budget: Int) -> Int {
            Pages.AdaptiveCache.capacity(
                physical: ram * gib, available: spare * gib, budget: budget)
        }
        XCTAssertEqual(32 * unit, 2160 << 20)
        XCTAssertEqual(slots(16, 16, 32 * unit), 0)
        XCTAssertEqual(slots(24, 16, 32 * unit), 32)
        XCTAssertEqual(slots(32, 16, 32 * unit), 32)
        XCTAssertEqual(slots(64, 16, 0), 0)
        XCTAssertEqual(slots(64, 16, 8 * unit - 1), 0)
        XCTAssertEqual(slots(64, 16, 8 * unit), 8)
        XCTAssertEqual(slots(64, 2, 32 * unit), 0)
        XCTAssertEqual(slots(64, 6, 32 * unit), 8)
        XCTAssertEqual(slots(64, 10, 32 * unit), 16)
    }

    func testAdaptiveCacheRechecksHeadroomAndIsolatesPhysicalLayers() throws {
        let cache = Pages.AdaptiveCache(budget: 2160 << 20, monitor: false) { allocated in
            (64 << 30, allocated == 0 ? 16 << 30 : 2 << 30)
        }
        let first = try XCTUnwrap(cache.pool(for: 0))
        let second = try XCTUnwrap(cache.pool(for: 1))
        XCTAssertFalse(first === second)
        XCTAssertEqual(cache.statistics["layers"], 2)
        for _ in 0 ..< 63 { XCTAssertTrue(cache.pool(for: 0) === first) }
        XCTAssertNil(cache.pool(for: 0))
        XCTAssertEqual(cache.statistics["layers"], 0)
        XCTAssertEqual(cache.statistics["trims"], 1)
    }

    func testFullBankReusesPromptWeightsAndKeepsDecodeRoutesOnDevice() throws {
        let p = try projection(file(experts: 256))
        let reference = Pages.Layer(
            gate: p, up: p, down: p, pool: Pages.DecodePool(persistent: true))
        let cache = Pages.AdaptiveCache(
            budget: 256 * Pages.AdaptiveCache.bytesPerSlot, monitor: false
        ) { _ in (128 << 30, 100 << 30) }
        var layer = reference
        layer.cache = cache
        try layer.prepareFullBank()
        XCTAssertEqual(cache.statistics["fullBanks"], 1)
        XCTAssertEqual(cache.statistics["requests"], 0)
        weak var first: MLXArray?
        // Exercise both sides of GatherQMM's sorted matrix threshold, then
        // repeated experts in single-row and batched decode.
        for (batch, length) in [(1, 20), (1, 129), (1, 1), (4, 1)] {
            let x = MLXRandom.normal([batch, length, width], key: MLXRandom.key(2))
                .asType(.bfloat16)
            var routes = (0 ..< batch * length * 8).map { Int32(($0 * 37) % 256) }
            routes[0] = 255
            routes[2] = 255
            let indices = MLXArray(routes).reshaped(batch, length, 8)
            let expected = reference.project(x, indices: indices)
            let access = layer.access(for: x, topK: 8)
            let weights = try XCTUnwrap(access.traceInputs)
            XCTAssertEqual(weights.count, 9)
            if length == 20 { first = weights.first }
            XCTAssertTrue(first === weights.first)
            let result = layer.project(x, indices: indices, access: access)
            XCTAssertEqual(result.output.shape, expected.output.shape)
            XCTAssertEqual(result.output.asData().data, expected.output.asData().data)
            XCTAssertEqual(
                result.inverseOrder?.asArray(Int32.self), expected.inverseOrder?.asArray(Int32.self)
            )
        }
        XCTAssertEqual(cache.statistics["fullBanks"], 1)
        XCTAssertEqual(cache.statistics["fullPrefillLayers"], 2)
        XCTAssertEqual(cache.statistics["decodeHostReadbacks"], 0)
        XCTAssertEqual(cache.statistics["requests"], 40)
        XCTAssertEqual(cache.statistics["hits"], 40)
    }

    private final class ProjectionTrace: Module {
        let layer: Pages.Layer

        init(_ layer: Pages.Layer) {
            self.layer = layer
            super.init()
        }

        let trace = CompiledTrace<ProjectionTrace> { owner, inputs in
            let access = Pages.Access.traced(inputs.dropFirst(2))
            return [owner.layer.project(inputs[0], indices: inputs[1], access: access).output]
        }
    }

    func testCompiledFullBankSurvivesEvictionAndUsesFreshWeightsAfterGrowth() throws {
        let p = try projection(file(experts: 256))
        let cache = Pages.AdaptiveCache(
            budget: 256 * Pages.AdaptiveCache.bytesPerSlot, monitor: false
        ) { _ in (128 << 30, 100 << 30) }
        let layer = Pages.Layer(
            gate: p, up: p, down: p, pool: Pages.DecodePool(persistent: true), cache: cache)
        let owner = ProjectionTrace(layer)
        let x = MLXArray.ones([1, 1, width], dtype: .bfloat16)
        let ids = MLXArray([Int32(255), 19, 19, 0, 1, 7, 88, 123]).reshaped(1, 1, 8)
        let reference = Pages.Layer(gate: p, up: p, down: p)
        let expected = reference.project(x, indices: ids).output.asData().data
        try layer.prepareFullBank()
        XCTAssertEqual(cache.statistics["fullBanks"], 1)
        XCTAssertEqual(cache.statistics["requests"], 0)
        weak var first: MLXArray?
        func pending() throws -> MLXArray {
            let weights = try XCTUnwrap(layer.access(for: x, topK: 8).traceInputs)
            first = weights.first
            return owner.trace(owner, [x, ids] + weights)[0]
        }
        let lazy = try pending()
        XCTAssertNotNil(first)
        cache.adjust(to: .warning)
        XCTAssertEqual(cache.statistics["slotsPerLayer"], 128)
        XCTAssertEqual(cache.statistics["fullBanks"], 0)
        XCTAssertNil(first)
        // Put high IDs in low-numbered slots before growing back to a full bank.
        XCTAssertEqual(layer.project(x, indices: ids).output.asData().data, expected)
        XCTAssertEqual(lazy.asData().data, expected)
        XCTAssertEqual(cache.statistics["decodeHostReadbacks"], 1)
        cache.adjust(to: .normal)
        for _ in 0 ..< 64 { _ = cache.pool(for: 0) }
        var weights = try XCTUnwrap(layer.access(for: x, topK: 8).traceInputs)
        let grown = owner.trace(owner, [x, ids] + weights)[0]
        // A different gate of the same shape catches traces holding stale constants.
        weights[0] = MLXArray.zeros(weights[0].shape, dtype: weights[0].dtype)
        let changed = owner.trace(owner, [x, ids] + weights)[0]
        cache.adjust(to: .critical)
        XCTAssertEqual(cache.statistics["layers"], 0)
        XCTAssertEqual(grown.asData().data, expected)
        XCTAssertNotEqual(changed.asData().data, expected)
        XCTAssertEqual(layer.project(x, indices: ids).output.asData().data, expected)
        XCTAssertEqual(cache.statistics["decodeHostReadbacks"], 2)
    }

    func testEvictionProtectsLaterRoutesAndPreservesDuplicates() {
        var slots = ExpertSlots(3)
        XCTAssertEqual(slots.select([0, 1, 2]).rows, [0, 1, 2])
        let mixed = slots.select([3, 0, 3])
        XCTAssertEqual(mixed.rows, [1, 0, 1])
        XCTAssertEqual(mixed.copies.map { $0.id }, [3])
        XCTAssertTrue(slots.select([2, 3, 0]).copies.isEmpty)
        XCTAssertEqual(slots.select([1, 0]).rows, [2, 0])
    }

    func testPressureDropsCachedExpertsWithoutInvalidatingPendingOutput() throws {
        let cache = Pages.AdaptiveCache(budget: 540 << 20, monitor: false) { _ in
            (32 << 30, 16 << 30)
        }
        let p = try projection(file())
        let mapped = Pages.Layer(gate: p, up: p, down: p)
        let layer = Pages.Layer(
            gate: p, up: p, down: p,
            pool: Pages.DecodePool(persistent: true), cache: cache)
        let x = MLXArray.ones([1, 1, width], dtype: .bfloat16)
        let a = MLXArray((0 ..< 8).map(Int32.init)).reshaped(1, 1, 8)
        let b = MLXArray([Int32(8), 7, 6, 5, 4, 3, 2, 0]).reshaped(1, 1, 8)
        let cold = layer.project(x, indices: a).output
        let mixed = layer.project(x, indices: b).output
        let hit = layer.project(x, indices: b).output
        XCTAssertEqual(cache.statistics["hits"], 15)
        XCTAssertEqual(cache.statistics["requests"], 24)
        cache.adjust(to: .warning)
        XCTAssertEqual(cache.statistics["layers"], 0)
        let fallback = layer.project(x, indices: a).output
        XCTAssertEqual(cache.statistics["hits"], 15)
        XCTAssertEqual(cache.statistics["requests"], 32)
        let expectedA = mapped.project(x, indices: a).output.asData().data
        let expectedB = mapped.project(x, indices: b).output.asData().data
        XCTAssertEqual(fallback.asData().data, expectedA)
        XCTAssertEqual(hit.asData().data, expectedB)
        XCTAssertEqual(mixed.asData().data, expectedB)
        XCTAssertEqual(cold.asData().data, expectedA)

        cache.adjust(to: .normal)
        for _ in 0 ..< 64 { XCTAssertNil(cache.pool(for: 0)) }
        XCTAssertNotNil(cache.pool(for: 0))
        XCTAssertEqual(layer.project(x, indices: b).output.asData().data, expectedB)
        XCTAssertEqual(cache.statistics["hits"], 15)
        cache.adjust(to: .critical)
        XCTAssertNil(cache.pool(for: 0))
        XCTAssertEqual(cache.statistics["trims"], 2)
    }

    func testResizingKeepsRecentExpertsAndPendingOutputs() throws {
        let cache = Pages.AdaptiveCache(budget: 1080 << 20, monitor: false) { _ in
            (32 << 30, 16 << 30)
        }
        let p = try projection(file())
        let mapped = Pages.Layer(gate: p, up: p, down: p)
        let layer = Pages.Layer(
            gate: p, up: p, down: p, pool: Pages.DecodePool(persistent: true), cache: cache)
        let x = MLXArray.ones([1, 1, width], dtype: .bfloat16)
        let a = MLXArray((0 ..< 8).map(Int32.init)).reshaped(1, 1, 8)
        let b = MLXArray((8 ..< 16).map(Int32.init)).reshaped(1, 1, 8)
        let expected = mapped.project(x, indices: b).output.asData().data
        _ = layer.project(x, indices: a).output
        let pending = layer.project(x, indices: b).output
        XCTAssertEqual(cache.statistics["slotsPerLayer"], 16)

        cache.adjust(to: .warning)
        XCTAssertEqual(cache.statistics["slotsPerLayer"], 8)
        let shrunk = layer.project(x, indices: b).output
        XCTAssertEqual(cache.statistics["hits"], 8)
        XCTAssertEqual(shrunk.asData().data, expected)
        XCTAssertEqual(pending.asData().data, expected)

        cache.adjust(to: .normal)
        for _ in 0 ..< 64 { XCTAssertNotNil(cache.pool(for: 0)) }
        let grown = layer.project(x, indices: b).output
        XCTAssertEqual(cache.statistics["slotsPerLayer"], 16)
        XCTAssertEqual(cache.statistics["hits"], 16)
        XCTAssertEqual(grown.asData().data, expected)
    }

    func testPressureShrinksOneLayerAtATimeAndNeverGrowsABank() throws {
        nonisolated(unsafe) var available = 5 << 30
        let cache = Pages.AdaptiveCache(budget: 32 << 30, monitor: false) { _ in
            (64 << 30, available)
        }
        let p = try projection(file())
        let layer = Pages.Layer(
            gate: p, up: p, down: p, pool: Pages.DecodePool(persistent: true), cache: cache)
        let x = MLXArray.ones([1, 1, width], dtype: .bfloat16)
        let ids = MLXArray((0 ..< 8).map(Int32.init)).reshaped(1, 1, 8)
        eval(layer.project(x, indices: ids).output)
        let tensors = [p, p, p].flatMap { [$0.weight, $0.scales, $0.biases] }
        let row = tensors.reduce(0) { $0 + $1.stride }
        func use(_ index: Int) throws -> Int {
            let pool = try XCTUnwrap(cache.pool(for: index))
            let expanded = expandedDimensions(x, axes: [-2, -3])
            eval(pool.decode(expanded, indices: ids, tensors: tensors))
            return pool.capacity
        }
        let small = try use(0)
        XCTAssertEqual(try use(9), small)

        // Grow every layer except the last one, as if the warning arrived in between.
        // Keep this 65-expert fixture on partial banks (128 slots, then 64).
        available = 40 << 30
        while try use(0) == small {}
        for index in 1 ..< 9 { _ = try use(index) }
        let grown = try use(0)
        XCTAssertGreaterThan(grown, 2 * small)
        // The next step returns the storage that growing replaced.
        XCTAssertLessThan(Memory.cacheMemory, 9 * small * row)

        Memory.clearCache()
        Memory.peakMemory = 0
        let before = Memory.activeMemory
        cache.adjust(to: .warning)
        XCTAssertLessThan(Memory.peakMemory - before, 2 * (grown / 2) * row)
        XCTAssertEqual(try use(0), grown / 2)
        XCTAssertEqual(try use(9), small)
    }

    /// Every row gets the bytes it gets alone, also when the rows' experts exceed the cache.
    func testBatchedDecodeMatchesEachRowAlone() throws {
        let p = try projection(file())
        let mapped = Pages.Layer(gate: p, up: p, down: p)
        let x = MLXRandom.normal([4, 1, width], key: MLXRandom.key(3)).asType(.bfloat16)
        let distinct = (0 ..< 32).map { Int32(($0 * 37) % count) }
        let shared = (0 ..< 4).flatMap { row in (0 ..< 8).map { Int32((row + $0) % 11) } }
        for slots in [0, 8, 16, 32] {
            let cache = Pages.AdaptiveCache(
                budget: slots * Pages.AdaptiveCache.bytesPerSlot, monitor: false
            ) { _ in (64 << 30, 60 << 30) }
            let layer = Pages.Layer(
                gate: p, up: p, down: p, pool: Pages.DecodePool(persistent: true), cache: cache)
            var pending = [(output: MLXArray, alone: [Data])]()
            for ids in [distinct, shared, distinct] {
                let routes = MLXArray(ids).reshaped(4, 1, 8)
                let alone = (0 ..< 4).map { row in
                    mapped.project(x[row ..< row + 1], indices: routes[row ..< row + 1])
                        .output.asData().data
                }
                let result = layer.project(x, indices: routes)
                XCTAssertNil(result.inverseOrder)
                XCTAssertEqual(result.output.shape, [4, 1, 8, width])
                pending.append((result.output, alone))
            }
            XCTAssertEqual(cache.statistics["slotsPerLayer"], slots)
            // Later calls reuse the bank, so earlier outputs must keep their values.
            for (output, alone) in pending.reversed() {
                for row in 0 ..< 4 {
                    XCTAssertEqual(output[row ..< row + 1].asData().data, alone[row])
                }
            }
            if slots == 32 {
                XCTAssertEqual(cache.statistics["requests"], 96)
                XCTAssertGreaterThanOrEqual(cache.statistics["hits"]!, 42)
            }
        }
    }

    /// One row needs eight experts at once, so a cache holds at least eight per layer or none.
    func testCacheNeverHoldsLessThanOneRow() throws {
        for budget in stride(from: 0, through: 20 << 30, by: 41 << 20) {
            for available in [1, 2, 3, 5, 11, 90].map({ $0 << 30 }) {
                let slots = Pages.AdaptiveCache.capacity(
                    physical: 64 << 30, available: available, budget: budget)
                XCTAssertTrue(slots == 0 || slots >= 8, "\(budget) \(available)")
            }
        }

        let p = try projection(file())
        let mapped = Pages.Layer(gate: p, up: p, down: p)
        let x = MLXRandom.normal([1, 1, width], key: MLXRandom.key(5)).asType(.bfloat16)
        // Between 48 and 64 slots, then half of that after each warning.
        let cache = Pages.AdaptiveCache(
            budget: 63 * Pages.AdaptiveCache.bytesPerSlot + 1, monitor: false
        ) { _ in (64 << 30, 60 << 30) }
        let layer = Pages.Layer(
            gate: p, up: p, down: p, pool: Pages.DecodePool(persistent: true), cache: cache)
        var sizes = [Int]()
        for step in 0 ..< 5 {
            let routes = MLXArray((0 ..< 8).map { Int32((step * 8 + $0) % count) })
                .reshaped(1, 1, 8)
            let output = layer.project(x, indices: routes).output
            XCTAssertEqual(
                output.asData().data, mapped.project(x, indices: routes).output.asData().data)
            sizes.append(cache.statistics["slotsPerLayer"]!)
            cache.adjust(to: .warning)
            cache.adjust(to: .normal)
        }
        XCTAssertEqual(sizes, [48, 16, 8, 0, 0])
    }

    func testPlainReadsMatchTheMapping() throws {
        let shard = try XCTUnwrap(Pages.Shard.open(file()))
        let spec = try XCTUnwrap(shard.header[prefix + "weight"])
        let bytes = spec.count / count
        // The fixture starts its tensors on an odd byte.
        for id in [0, 3, count - 1] {
            var mapped = [UInt8](repeating: 0, count: bytes)
            var plain = [UInt8](repeating: 255, count: bytes)
            mapped.withUnsafeMutableBytes {
                shard.copy(at: spec.offset + id * bytes, count: bytes, to: $0.baseAddress!)
            }
            plain.withUnsafeMutableBytes {
                shard.read(at: spec.offset + id * bytes, count: bytes, to: $0.baseAddress!)
            }
            XCTAssertEqual(plain, mapped)
            XCTAssertEqual(plain, [UInt8](repeating: UInt8(id), count: bytes))
        }
    }

    func testRejectsOverlappingAndTruncatedSpans() throws {
        let overlap = try file(overlap: true)
        let short = try file(truncated: true)
        XCTAssertThrowsError(try Pages.Shard.open(overlap))
        XCTAssertThrowsError(try Pages.Shard.open(short))
    }
}
#endif
