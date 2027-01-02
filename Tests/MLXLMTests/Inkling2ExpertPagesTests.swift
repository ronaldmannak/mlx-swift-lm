// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Cmlx
import Foundation
import MLX
import Testing
import XCTest

@testable import MLXLMCommon

final class Inkling2ExpertPagesTests: XCTestCase {
    private typealias Pages = Inkling2ExpertPages

    private func fixture(_ layer: Int, bits: [Int] = [3, 3], experts: Int = 16) throws
        -> ([Pages.Tensor], [MLXArray])
    {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        let prefix = "model.layers.\(layer).mlp.experts."
        var arrays = [MLXArray]()
        var names = [String]()
        for (projection, rows) in [("w13", 256), ("w2", 128)] {
            let matrix = (MLXRandom.normal([experts, rows, 128]) * 0.1).asType(.bfloat16)
            let (w, s, b) = quantized(
                matrix, groupSize: 64, bits: bits[projection == "w13" ? 0 : 1])
            arrays += [w, s, try XCTUnwrap(b)]
            names += ["weight", "scales", "biases"].map { prefix + projection + "." + $0 }
        }
        try save(arrays: Dictionary(uniqueKeysWithValues: zip(names, arrays)), url: url)
        let shard = try XCTUnwrap(
            try Qwen4ExpertPages.Shard.open(url, matching: { $0.hasPrefix(prefix) }))
        let tensors = try names.map { name in
            Pages.Tensor(shard: shard, spec: try XCTUnwrap(shard.header[name]))
        }
        return (tensors, arrays)
    }

    private func checkpointPlanes(_ arrays: [MLXArray], layer: Int = 0) -> [String: MLXArray] {
        let suffixes = [
            "w13.weight", "w13.scales", "w13.biases", "w2.weight", "w2.scales", "w2.biases",
        ]
        let names = suffixes.map { "model.layers.\(layer).mlp.experts." + $0 }
        return Dictionary(uniqueKeysWithValues: zip(names, arrays))
    }

    func testFullPositionalLoadTakesTheOriginalPlanesInOrder() throws {
        let (a, first) = try fixture(0)
        let (b, second) = try fixture(1)
        let bytes = 2 * a.reduce(0) { $0 + $1.spec.count }
        let pool = Pages.Pool(
            layout: a, cacheBytes: bytes, readMode: .positional, layerIndices: [0, 1])
        XCTAssertTrue(pool.loadsCompleteLayers)
        var weights = checkpointPlanes(first)
        weights.merge(checkpointPlanes(second, layer: 1)) { old, _ in old }
        weights["model.norm.weight"] = MLXArray([1])
        try pool.install([a, b], from: &weights)
        XCTAssertEqual(Array(weights.keys), ["model.norm.weight"])
        XCTAssertEqual(pool.loadedExpertBytes, bytes)
        XCTAssertEqual(pool.statistics["groupedBytes"], 0)
        for (index, expected) in [first, second].enumerated() {
            let planes = try XCTUnwrap(pool.decodeWeights(layer: index, requests: 8))
            XCTAssertEqual(planes.count, expected.count)
            for (actual, original) in zip(planes, expected) { XCTAssertTrue(actual === original) }
        }
    }

    func testInvalidCheckpointNeverPublishesAnIncompleteLayer() throws {
        let (layout, arrays) = try fixture(0)
        let bytes = layout.reduce(0) { $0 + $1.spec.count }
        let pool = Pages.Pool(
            layout: layout, cacheBytes: bytes, readMode: .positional, layerIndices: [0])
        let last = arrays[5]
        let invalid: [MLXArray?] = [nil, last.reshaped(-1), last.asType(.float16)]
        for replacement in invalid {
            var weights = checkpointPlanes(arrays)
            weights["model.layers.0.mlp.experts.w2.biases"] = replacement
            XCTAssertThrowsError(try pool.install([layout], from: &weights))
            XCTAssertNil(pool.decodeWeights(layer: 0, requests: 8))
            XCTAssertEqual(pool.loadedExpertBytes, 0)
        }
    }

    func testPartialAndNonPositionalLoadsLeaveExpertsExcluded() throws {
        let (layout, arrays) = try fixture(0)
        let bytes = layout.reduce(0) { $0 + $1.spec.count }
        for (mode, grant) in [
            (Pages.ReadMode.positional, bytes - 1), (.mapped, bytes), (.uncached, bytes),
        ] {
            let pool = Pages.Pool(
                layout: layout, cacheBytes: grant, readMode: mode, layerIndices: [0])
            XCTAssertFalse(pool.loadsCompleteLayers)
            var weights = checkpointPlanes(arrays)
            XCTAssertThrowsError(try pool.install([layout], from: &weights))
            XCTAssertEqual(weights.count, arrays.count)
            XCTAssertEqual(pool.loadedExpertBytes, 0)
        }
    }

    func testTrimDuringLoadDefersRecoveryUntilTheNextPrompt() throws {
        let (layout, arrays) = try fixture(0)
        let bytes = layout.reduce(0) { $0 + $1.spec.count }
        let pool = Pages.Pool(
            layout: layout, cacheBytes: bytes, readMode: .positional, layerIndices: [0])
        var weights = checkpointPlanes(arrays)
        pool.adjust(to: .critical)
        try pool.install([layout], from: &weights)
        XCTAssertTrue(weights.isEmpty)
        XCTAssertEqual(pool.loadedExpertBytes, 0)
        XCTAssertNil(pool.decodeWeights(layer: 0, requests: 8))
        pool.adjust(to: .normal)
        XCTAssertEqual(pool.statistics["capacityBytes"], bytes / 2)
        let layer = Pages.Layer(index: 0, tensors: layout, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 2, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 16).reshaped(1, 2, 8)
        let expected = layer.project(x, indices: ids, weights: arrays, prompt: true)
        XCTAssertEqual(layer(x, indices: ids).asData().data, expected.asData().data)
        XCTAssertEqual(pool.loadedExpertBytes, bytes)
        XCTAssertEqual(pool.statistics["groupedBytes"], bytes)
    }

    func testLazyInstalledPrefillSurvivesTrimBeforeEvaluation() throws {
        let (layout, arrays) = try fixture(0)
        let bytes = layout.reduce(0) { $0 + $1.spec.count }
        let pool = Pages.Pool(
            layout: layout, cacheBytes: bytes, readMode: .positional, layerIndices: [0])
        var weights = checkpointPlanes(arrays)
        try pool.install([layout], from: &weights)
        let layer = Pages.Layer(index: 0, tensors: layout, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 2, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 16).reshaped(1, 2, 8)
        let forward = Pages.Forward()
        let pending = layer(x, indices: ids, forward: forward)
        var ready = false
        XCTAssertEqual(_mlx_array_is_available(&ready, pending.ctx), 0)
        XCTAssertFalse(ready)
        pool.adjust(to: .critical)
        XCTAssertEqual(pool.loadedExpertBytes, 0)
        let fallback = layer(x, indices: ids, forward: forward)
        forward.finish()
        XCTAssertEqual(pending.asData().data, fallback.asData().data)
    }

    func testMixedFullLoadUsesPhysicalLayerIDs() throws {
        let fixtures = try [
            fixture(0, bits: [2, 3]), fixture(1, bits: [2, 2]), fixture(2, bits: [2, 3]),
        ]
        let weights = fixtures.map { $0.0 }
        let bytes = weights.map { $0.reduce(0) { $0 + $1.spec.count } }
        let pools = try Pages.allocatePools(
            weights, cacheBytes: bytes.reduce(0, +), readMode: .positional)
        XCTAssertTrue(pools[0] === pools[2])
        XCTAssertFalse(pools[0] === pools[1])
        var checkpoint = ["model.norm.weight": MLXArray([1])]
        for i in fixtures.indices {
            checkpoint.merge(checkpointPlanes(fixtures[i].1, layer: i)) { old, _ in old }
        }

        try pools[0].install(weights, from: &checkpoint)
        XCTAssertEqual(pools[0].loadedExpertBytes, bytes[0] + bytes[2])
        XCTAssertNil(pools[0].decodeWeights(layer: 1, requests: 8))
        XCTAssertEqual(checkpoint.count, fixtures[1].1.count + 1)
        for (key, array) in checkpointPlanes(fixtures[1].1, layer: 1) {
            XCTAssertTrue(checkpoint[key] === array)
        }
        try pools[1].install(weights, from: &checkpoint)
        XCTAssertEqual(Array(checkpoint.keys), ["model.norm.weight"])
        XCTAssertEqual(pools[1].loadedExpertBytes, bytes[1])
        for i in fixtures.indices {
            let planes = try XCTUnwrap(pools[i].decodeWeights(layer: i, requests: 8))
            XCTAssertEqual(planes.count, fixtures[i].1.count)
            for (plane, original) in zip(planes, fixtures[i].1) {
                XCTAssertTrue(plane === original)
            }
            XCTAssertEqual(pools[i].statistics["groupedBytes"], 0)
        }
    }

    func testMixedTrimDuringLoadRecoversOnlyTheAffectedLayout() throws {
        let fixtures = try [
            fixture(0, bits: [2, 3]), fixture(1, bits: [2, 2]), fixture(2, bits: [2, 3]),
        ]
        let weights = fixtures.map { $0.0 }
        let bytes = weights.map { $0.reduce(0) { $0 + $1.spec.count } }
        let pools = try Pages.allocatePools(
            weights, cacheBytes: bytes.reduce(0, +), readMode: .positional)
        var checkpoint = [String: MLXArray]()
        for i in fixtures.indices {
            checkpoint.merge(checkpointPlanes(fixtures[i].1, layer: i)) { old, _ in old }
        }
        try pools[1].install(weights, from: &checkpoint)
        let affected = pools[2]
        affected.adjust(to: .critical)
        try affected.install(weights, from: &checkpoint)
        XCTAssertTrue(checkpoint.isEmpty)
        XCTAssertEqual(affected.loadedExpertBytes, 0)
        XCTAssertEqual(pools[1].loadedExpertBytes, bytes[1])
        XCTAssertNil(affected.decodeWeights(layer: 2, requests: 8))

        // Alternating routes force each of the six rows to replace all eight slots.
        let x = MLXArray.ones([6, 1, 128], dtype: .bfloat16)
        let ids = MLXArray((0 ..< 48).map { Int32($0 % 16) }).reshaped(6, 1, 8)
        let layer = Pages.Layer(
            index: 2, tensors: weights[2], pool: affected, gateCap: 4, upCap: 25)
        let reference = layer.project(x, indices: ids, weights: fixtures[2].1)
        XCTAssertEqual(layer(x, indices: ids).asData().data, reference.asData().data)
        XCTAssertEqual(affected.statistics["decodeMisses"], 48)
        affected.adjust(to: .normal)
        XCTAssertEqual(affected.loadedExpertBytes, 0)

        let prompt = MLXArray.ones([1, 2, 128], dtype: .bfloat16)
        let routes = MLXArray(0 ..< 16).reshaped(1, 2, 8)
        for i in [2, 0] {
            let page = Pages.Layer(
                index: i, tensors: weights[i], pool: pools[i], gateCap: 4, upCap: 25)
            let expected = page.project(
                prompt, indices: routes, weights: fixtures[i].1, prompt: true)
            XCTAssertEqual(page(prompt, indices: routes).asData().data, expected.asData().data)
        }
        XCTAssertEqual(affected.loadedExpertBytes, bytes[0] + bytes[2])
        XCTAssertEqual(pools[1].statistics["groupedBytes"], 0)
        let untouched = try XCTUnwrap(pools[1].decodeWeights(layer: 1, requests: 8))
        XCTAssertTrue(untouched.first === fixtures[1].1.first)
    }

    func testMixedPoolsRespectBudgetAndProjectionWidths() throws {
        let bits = [[2, 3], [2, 2], [2, 3]]
        let fixtures = try bits.enumerated().map { try fixture($0, bits: $1) }
        let weights = fixtures.map { $0.0 }
        let strides = weights.map { row in row.reduce(0) { $0 + $1.stride } }
        let minimum = 8 * (strides[0] + strides[1])
        let full = 16 * strides.reduce(0, +)
        XCTAssertThrowsError(
            try Pages.allocatePools(weights, cacheBytes: minimum - 1, readMode: .mapped))
        for budget in [minimum, full / 2, full] {
            let pools = try Pages.allocatePools(weights, cacheBytes: budget, readMode: .positional)
            XCTAssertTrue(pools[0] === pools[2])
            XCTAssertFalse(pools[0] === pools[1])
            let used = pools.prefix(2).reduce(0) { $0 + ($1.statistics["capacityBytes"] ?? 0) }
            XCTAssertLessThanOrEqual(used, budget)
            if budget == full { XCTAssertEqual(used, full) }
            let resident = pools[0].prefillResidentBytes + pools[1].prefillResidentBytes
            XCTAssertEqual(resident, budget == full ? full : 0)
            for i in [0, 1, 2, 0] {
                let layer = Pages.Layer(
                    index: i, tensors: weights[i], pool: pools[i], gateCap: 4, upCap: 25)
                let arrays = fixtures[i].1
                for length in [2, 1] {
                    let x = MLXArray.ones([1, length, 128], dtype: .bfloat16)
                    let ids = MLXArray(0 ..< (8 * length)).reshaped(1, length, 8)
                    func project(_ p: Int, _ x: MLXArray, _ ids: MLXArray, _ sorted: Bool)
                        -> MLXArray
                    {
                        gatherQuantizedMM(
                            x, arrays[p], scales: arrays[p + 1], biases: arrays[p + 2],
                            rhsIndices: ids, transpose: true, groupSize: 64, bits: bits[i][p / 3],
                            sortedIndices: sorted)
                    }
                    let reference = Inkling2Experts.project(
                        x, indices: ids, quantized: true, gateCap: 4, upCap: 25,
                        gateUp: { project(0, $0, $1, $2) }, down: { project(3, $0, $1, $2) })
                    XCTAssertEqual(layer(x, indices: ids).asData().data, reference.asData().data)
                }
            }
        }
    }

    func testSharedPoolFinishesProjectionsBeforeReturning() throws {
        let (tensors, _) = try fixture(0)
        let pool = Pages.Pool(layout: tensors, cacheBytes: 0)
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        // A two-row decode and an image prefill must each own a finished result.
        for (batch, length) in [(2, 1), (1, 2)] {
            let x = MLXArray.ones([batch, length, 128], dtype: .bfloat16)
            let routes = MLXArray((0 ..< 16).map(Int32.init)).reshaped(batch, length, 8)
            let result = layer(x, indices: routes)
            var ready = false
            XCTAssertEqual(_mlx_array_is_available(&ready, result.ctx), 0)
            XCTAssertTrue(ready, "batch=\(batch), length=\(length)")
        }
    }

    func testForwardFinishesBeforeReuseAndAtExit() throws {
        let (tensors, _) = try fixture(0)
        let pool = Pages.Pool(layout: tensors, cacheBytes: 0)
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let first = MLXArray(0 ..< 8).reshaped(1, 1, 8)
        let second = MLXArray(8 ..< 16).reshaped(1, 1, 8)
        let reference = layer(x, indices: first).asData().data
        let other = layer(x, indices: second).asData().data

        func available(_ result: MLXArray) -> Bool {
            var ready = false
            XCTAssertEqual(_mlx_array_is_available(&ready, result.ctx), 0)
            return ready
        }

        let forward = Pages.Forward()
        let a = layer(x, indices: first, forward: forward)
        XCTAssertFalse(available(a))
        // Independent routes force the explicit wait before all eight slots turn over.
        let b = layer(x, indices: second, forward: forward)
        XCTAssertTrue(available(a))
        XCTAssertFalse(available(b))
        forward.finish()
        XCTAssertTrue(available(b))
        XCTAssertEqual(a.asData().data, reference)
        XCTAssertEqual(b.asData().data, other)
    }

    func testConcurrentForwardsShareOneBank() throws {
        let fixtures = try [fixture(0), fixture(1)].map { $0.0 }
        let stride = fixtures[0].reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: fixtures[0], cacheBytes: 16 * stride)
        @Sendable func run(_ index: Int, pool: Pages.Pool, forward: Pages.Forward?) -> [Data] {
            let layer = Pages.Layer(
                index: index, tensors: fixtures[index], pool: pool, gateCap: 4, upCap: 25)
            var outputs = [MLXArray]()
            for step in 0 ..< 12 {
                let length = (step + index).isMultiple(of: 3) ? 2 : 1
                let x = MLXArray.ones([2, length, 128], dtype: .bfloat16)
                let ids = (0 ..< 16 * length).map { Int32(($0 + step) % 16) }
                let routes = MLXArray(ids).reshaped(2, length, 8)
                let output = layer(x, indices: routes, forward: forward)
                outputs.append(output)
                if step.isMultiple(of: 2) { asyncEval(output) }
                if step == 3 { pool.adjust(to: .critical) }
            }
            forward?.finish()
            return outputs.map { $0.asData().data }
        }

        let expected = fixtures.indices.map {
            run($0, pool: Pages.Pool(layout: fixtures[$0], cacheBytes: 16 * stride), forward: nil)
        }
        DispatchQueue.concurrentPerform(iterations: 2) { index in
            XCTAssertEqual(run(index, pool: pool, forward: Pages.Forward()), expected[index])
        }
    }

    func testLoopReuseAndEvictionPreserveLazyOutputs() throws {
        try verifyReuse(.mapped)
    }

    func testPositionalReadsPreserveLazyOutputs() throws {
        try verifyReuse(.positional)
        try verifyReuse(.uncached)
    }

    private func verifyReuse(_ mode: Pages.ReadMode) throws {
        let fixtures = try [fixture(0), fixture(1)]
        if mode == .uncached {
            for (tensors, _) in fixtures {
                XCTAssertEqual(fcntl(tensors[0].shard.file.fileDescriptor, F_NOCACHE, 1), 0)
            }
        }
        let layout = fixtures[0].0
        let pool = Pages.Pool(
            layout: layout, cacheBytes: 8 * layout.reduce(0) { $0 + $1.stride }, readMode: mode)
        let ids = (0 ..< 8).map(Int32.init)
        var pending = [(MLXArray, MLXArray)]()
        for (index, routes) in [
            (0, ids), (0, ids + ids), (0, ids), (1, ids), (0, ids),
            (0, [8, 9, 0, 1, 9, 2, 10, 3] as [Int32]),
        ] {
            let (tensors, arrays) = fixtures[index]
            let layer = Pages.Layer(
                index: index, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
            let x = MLXArray.ones([1, routes.count / 8, 128], dtype: .bfloat16)
            let indices = MLXArray(routes).reshaped(1, -1, 8)
            func project(_ i: Int, _ x: MLXArray, _ ids: MLXArray, _ sorted: Bool) -> MLXArray {
                gatherQuantizedMM(
                    x, arrays[i], scales: arrays[i + 1], biases: arrays[i + 2],
                    rhsIndices: ids, transpose: true, groupSize: 64, bits: 3, sortedIndices: sorted)
            }
            let reference = Inkling2Experts.project(
                x, indices: indices, quantized: true, gateCap: 4,
                upCap: 25, gateUp: { project(0, $0, $1, $2) }, down: { project(3, $0, $1, $2) })
            let output = layer(x, indices: indices)
            if index == 1 { asyncEval(output) }
            pending.append((output, reference))
        }
        for (actual, reference) in pending.reversed() {
            XCTAssertEqual(actual.asData().data, reference.asData().data)
        }
        XCTAssertEqual(pool.statistics["decodeRequests"], 40)
        XCTAssertEqual(pool.statistics["decodeMisses"], 27)
        XCTAssertEqual(pool.statistics["groupedBytes"], 8 * layout.reduce(0) { $0 + $1.stride })
    }

    /// Every row gets the bytes it gets alone, also when the rows' experts exceed the bank.
    /// The bank never holds less than the eight experts of one row.
    func testBatchedDecodeMatchesEachRowAlone() throws {
        let (tensors, _) = try fixture(1)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let x = MLXRandom.normal([4, 1, 128]).asType(.bfloat16)
        let batches: [[Int32]] = [
            (0 ..< 4).flatMap { row in (0 ..< 8).map { Int32((row * 5 + $0) % 16) } },
            (0 ..< 4).flatMap { row in (0 ..< 8).map { Int32((row + $0 * 2) % 16) } },
        ]
        for (bytes, level, rows) in [
            (0, ExpertPressure.normal, 8), (9 * stride + 1, .normal, 9), (16 * stride, .normal, 16),
            (16 * stride, .warning, 8), (12 * stride, .warning, 8), (32 * stride, .critical, 8),
        ] {
            func layer(_ bytes: Int) -> (Pages.Pool, Pages.Layer) {
                let pool = Pages.Pool(layout: tensors, cacheBytes: bytes)
                return (
                    pool,
                    Pages.Layer(index: 1, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
                )
            }
            let (pool, together) = layer(bytes)
            let (_, single) = layer(16 * stride)
            pool.adjust(to: level)
            var pending = [(output: MLXArray, alone: [Data])]()
            for ids in batches + batches {
                let routes = MLXArray(ids).reshaped(4, 1, 8)
                let alone = (0 ..< 4).map { row in
                    single(x[row ..< row + 1], indices: routes[row ..< row + 1]).asData().data
                }
                pending.append((together(x, indices: routes), alone))
            }
            XCTAssertEqual(pool.statistics["capacityBytes"], rows * stride)
            XCTAssertEqual(pool.statistics["groupedBytes"], 0)
            XCTAssertEqual(pool.statistics["decodeRequests"], 128)
            if rows == 16 { XCTAssertEqual(pool.statistics["decodeMisses"], 16) }
            for (output, alone) in pending.reversed() {
                for row in 0 ..< 4 {
                    XCTAssertEqual(output[row ..< row + 1].asData().data, alone[row])
                }
            }
        }
    }

    func testRepeatableRowsShareExpertPages() throws {
        let (tensors, _) = try fixture(1)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 16 * stride)
        let batch = Pages.Layer(index: 1, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXRandom.normal([2, 1, 128]).asType(.bfloat16)
        let ids = MLXArray(Array(0 ..< 8) + Array(4 ..< 12)).asType(.int32).reshaped(2, 1, 8)
        let together = batch(x, indices: ids, orderRows: true)
        XCTAssertEqual(pool.statistics["decodeRequests"], 16)
        XCTAssertEqual(pool.statistics["decodeMisses"], 12)
        for row in 0 ..< 2 {
            let range = row ..< row + 1
            let solo = batch(x[range], indices: ids[range])
            XCTAssertEqual(together[range].asData().data, solo.asData().data)
        }
        XCTAssertEqual(pool.statistics["decodeMisses"], 12)
    }

    func testFullGrantPromotesOnFirstVisitEvenWithAShortPrompt() throws {
        let (tensors, _) = try fixture(0)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let small = Pages.Pool(layout: tensors, cacheBytes: 8 * stride, layerIndices: [0])
        func layer(_ pool: Pages.Pool) -> Pages.Layer {
            Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        }
        // Even seven tokens fall below the old threshold of 64 routes for this fixture.
        for length in [1, 2, 7] {
            let pool = Pages.Pool(layout: tensors, cacheBytes: 16 * stride, layerIndices: [0])
            let x = MLXArray.ones([1, length, 128], dtype: .bfloat16)
            let ids = MLXArray((0 ..< length * 8).map { Int32($0 % 8) }).reshaped(1, length, 8)
            let expected = layer(small)(x, indices: ids).asData().data
            let forward = Pages.Forward()
            let lazy = ids + 0
            let result = layer(pool)(x, indices: lazy, forward: forward)
            if length == 1 {
                var ready = false
                XCTAssertEqual(_mlx_array_is_available(&ready, lazy.ctx), 0)
                XCTAssertFalse(ready)
            }
            XCTAssertEqual(pool.statistics["completeLayers"], 1)
            XCTAssertEqual(result.asData().data, expected)
            // The other half of the layer must already be resident.
            let next = MLXArray(8 ..< 16).reshaped(1, 1, 8)
            let one = x[0 ..< 1, 0 ..< 1]
            let decoded = layer(pool)(one, indices: next, forward: forward)
            XCTAssertEqual(decoded.asData().data, layer(small)(one, indices: next).asData().data)
            XCTAssertEqual(pool.statistics["groupedBytes"], 16 * stride)
            XCTAssertEqual(pool.statistics["decodeReadbacks"], 0)
            XCTAssertEqual(pool.statistics["decodeMisses"], 0)
            XCTAssertEqual(pool.statistics["decodeRequests"], length == 1 ? 16 : 8)
        }
    }

    func testLongPromptAfterShortDecode() throws {
        let (tensors, _) = try fixture(0)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 16 * stride, layerIndices: [0])
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 8).reshaped(1, 1, 8)
        _ = layer(x, indices: ids).asData()
        let prompt = MLXArray.ones([1, 8, 128], dtype: .bfloat16)
        let routes = MLXArray((0 ..< 64).map { Int32($0 % 16) }).reshaped(1, 8, 8)
        let first = layer(prompt, indices: routes).asData().data
        let loaded = pool.statistics["groupedBytes"]
        XCTAssertEqual(loaded, 16 * stride)
        XCTAssertEqual(layer(prompt, indices: routes).asData().data, first)
        XCTAssertEqual(pool.statistics["groupedBytes"], loaded)
    }

    func testConcurrentPromotionWaitsForPendingDecode() throws {
        let tensors = try fixture(0).0
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 16 * stride, layerIndices: [0])
        @Sendable func call(_ length: Int, pool: Pages.Pool, forward: Pages.Forward?) -> MLXArray {
            let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
            let x = MLXArray.ones([1, length, 128], dtype: .bfloat16)
            let ids = (0 ..< length * 8).map { Int32(15 - $0 % 16) }
            return layer(x, indices: MLXArray(ids).reshaped(1, length, 8), forward: forward)
        }
        let reference = Pages.Pool(layout: tensors, cacheBytes: 8 * stride)
        let decoded = call(1, pool: reference, forward: nil).asData().data
        let expected = call(8, pool: reference, forward: nil).asData().data
        let first = Pages.Forward()
        pool.adjust(to: .critical)
        let pending = call(1, pool: pool, forward: first)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 1)
        pool.adjust(to: .normal)
        let prompt = call(8, pool: pool, forward: first)
        first.finish()
        XCTAssertEqual(pending.asData().data, decoded)
        XCTAssertEqual(prompt.asData().data, expected)
        pool.adjust(to: .critical)
        XCTAssertEqual(call(1, pool: pool, forward: nil).asData().data, decoded)
        XCTAssertEqual(pool.statistics["capacityBytes"], 8 * stride)
        pool.adjust(to: .normal)
        XCTAssertEqual(call(1, pool: pool, forward: nil).asData().data, decoded)
        XCTAssertEqual(pool.statistics["completeLayers"], 0)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 3)
        DispatchQueue.concurrentPerform(iterations: 2) { _ in
            let result = call(8, pool: pool, forward: nil)
            XCTAssertEqual(result.asData().data, expected)
        }
        XCTAssertEqual(pool.statistics["groupedBytes"], 32 * stride)
    }

    func testDecoderTracesOnlyPublishedPagesWithoutAnObserver() throws {
        let json = inkling2ConfigJSON(loop: false)
            .replacingOccurrences(of: #""hidden_size": 64"#, with: #""hidden_size": 128"#)
            .replacingOccurrences(
                of: #""intermediate_size": 64"#, with: #""intermediate_size": 128"#
            )
            .replacingOccurrences(of: #""n_routed_experts": 4"#, with: #""n_routed_experts": 16"#)
        let config = try JSONDecoder().decode(Inkling2Configuration.self, from: Data(json.utf8))
        let (tensors, _) = try fixture(0)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 16 * stride, layerIndices: [0])
        let pages = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        let layer = Inkling2DecoderLayer(config.text, index: 0, pages: pages)
        layer.train(false)
        let x = MLXArray.ones([1, 1, 128])
        let forward = Pages.Forward()
        func step(_ cache: Inkling2VisitCache) -> MLXArray {
            defer { forward.finish() }
            return layer(x, blocks: nil, cache: cache, mask: nil, messages: nil, forward: forward).0
        }
        func cache() -> Inkling2VisitCache {
            Inkling2VisitCache(
                keyValues: KVCacheSimple(), positions: KVCacheSimple(),
                convolutions: [ArraysCache(size: 4)])
        }

        let traced = cache()
        eval(step(traced))
        XCTAssertEqual(pool.statistics["decodeTraceVisits"], 0)
        let actual = step(traced)
        XCTAssertEqual(pool.statistics["decodeTraceVisits"], 1)

        var visits = 0
        layer.mlp.routeObserver = { _ in visits += 1 }
        let observed = cache()
        eval(step(observed))
        let expected = step(observed)
        XCTAssertTrue(allClose(actual, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
        XCTAssertEqual(visits, 2)
        layer.mlp.routeObserver = nil
        pool.adjust(to: .critical)
        eval(step(traced))
        XCTAssertEqual(pool.statistics["decodeTraceVisits"], 1)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 1)
    }

    func testCompiledDecodeUsesCurrentBankAfterPressure() throws {
        let tensors = try withRandomState(MLXRandom.RandomState(seed: 41)) {
            try [fixture(0).0, fixture(1).0]
        }
        let stride = tensors[0].reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors[0], cacheBytes: 32 * stride, layerIndices: [0, 1])
        let small = Pages.Pool(layout: tensors[0], cacheBytes: 8 * stride, layerIndices: [0, 1])
        func layer(_ index: Int, _ pool: Pages.Pool) -> Pages.Layer {
            Pages.Layer(index: index, tensors: tensors[index], pool: pool, gateCap: 4, upCap: 25)
        }
        let forward = Pages.Forward()
        func weights(_ layer: Pages.Layer) -> [MLXArray]? {
            layer.decodeWeights(batchSize: 2, topK: 8, forward: forward)
        }
        let x = MLXArray.ones([2, 1, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 16).reshaped(2, 1, 8)
        func warm(_ layer: Pages.Layer) {
            _ = layer(x.reshaped(1, 2, 128), indices: ids.reshaped(1, 2, 8))
        }

        let first = layer(0, pool)
        let partial = layer(0, small)
        XCTAssertNil(weights(first))
        warm(first)
        let expected = partial(x, indices: ids, forward: forward)
        XCTAssertNil(weights(partial))
        let trace = MLX.compile(inputs: []) { (args: [MLXArray]) in
            [first.project(args[0], indices: args[1], weights: Array(args.dropFirst(2)))]
        }
        let pending = trace([x, ids] + (try XCTUnwrap(weights(first))))[0]
        var ready = false
        XCTAssertEqual(_mlx_array_is_available(&ready, expected.ctx), 0)
        XCTAssertTrue(ready)
        forward.finish()
        XCTAssertEqual(pool.statistics["decodeRequests"], 16)

        // Reuse the trace with different planes before evaluating the old output.
        pool.adjust(to: .critical)
        XCTAssertNil(weights(first))
        pool.adjust(to: .normal)
        XCTAssertNil(weights(first))
        let second = layer(1, pool)
        warm(second)
        let next = trace([x, ids] + (try XCTUnwrap(weights(second))))[0]
        let other = layer(1, small)(x, indices: ids)
        XCTAssertTrue(allClose(next, other, rtol: 0.02, atol: 0.02).item(Bool.self))
        XCTAssertTrue(allClose(pending, expected, rtol: 0.02, atol: 0.02).item(Bool.self))
        XCTAssertEqual(pool.statistics["decodeRequests"], 32)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 0)
        XCTAssertEqual(pool.statistics["decodeMisses"], 0)
    }

    func testCompleteLayerSkipsRouteReadbackAndSurvivesPressure() throws {
        let (tensors, _) = try fixture(0)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 16 * stride, layerIndices: [0])
        let small = Pages.Pool(layout: tensors, cacheBytes: 8 * stride, layerIndices: [0])
        func layer(_ pool: Pages.Pool) -> Pages.Layer {
            Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        }
        let prompt = MLXArray.ones([1, 8, 128], dtype: .bfloat16)
        let routes = MLXArray((0 ..< 64).map { Int32($0 % 8) }).reshaped(1, 8, 8)
        let reference = layer(small)(prompt, indices: routes).asData().data
        for _ in 0 ..< 3 {
            XCTAssertEqual(layer(pool)(prompt, indices: routes).asData().data, reference)
        }
        XCTAssertEqual(pool.statistics["groupedBytes"], 16 * stride)

        let x = MLXRandom.normal([2, 1, 128]).asType(.bfloat16)
        let ids = MLXArray(0 ..< 16).reshaped(2, 1, 8)
        let expected = layer(small)(x, indices: ids, orderRows: true).asData().data
        let lazy = ids + 0
        let forward = Pages.Forward()
        let pending = layer(pool)(x, indices: lazy, orderRows: true, forward: forward)
        var ready = false
        XCTAssertEqual(_mlx_array_is_available(&ready, lazy.ctx), 0)
        XCTAssertFalse(ready)
        XCTAssertEqual(pool.statistics["decodeMisses"], 0)
        pool.adjust(to: .critical)
        let trimmed = layer(pool)(x, indices: ids, orderRows: true)
        XCTAssertEqual(pool.statistics["capacityBytes"], 8 * stride)
        XCTAssertEqual(pool.statistics["decodeMisses"], 16)
        XCTAssertEqual(trimmed.asData().data, expected)
        XCTAssertEqual(pending.asData().data, expected)
    }

    func testPartialGrantsPinTheMeasuredMiniLoopByBudget() throws {
        func pins(
            _ bytes: Int, mode: Pages.ReadMode = .positional, start: Int = 6, passes: Int = 3
        ) throws -> Range<Int> {
            let data = Data(
                """
                {"core_start":\(start),"core_end":18,"num_passes":\(passes),"gate_rank":64}
                """.utf8)
            let loop = try JSONDecoder().decode(Inkling2LoopConfiguration.self, from: data)
            return Pages.pinnedLayers(loop: loop, cacheBytes: bytes, readMode: mode)
        }
        let full = Inkling2ExpertPlan.maximumCacheBytes
        for (lower, upper, prefix) in [
            (4 << 30, full / 2, 6 ..< 8), (full / 2, 6 << 30, 6 ..< 12),
            (6 << 30, 7 << 30, 6 ..< 16), (7 << 30, 8 << 30, 6 ..< 18),
            (8 << 30, 9 << 30, 4 ..< 18), (9 << 30, full, 0 ..< 19),
        ] {
            XCTAssertEqual(try pins(lower), prefix)
            XCTAssertEqual(try pins(upper - 1), prefix)
            XCTAssertTrue(try pins(lower, mode: .mapped).isEmpty)
            XCTAssertTrue(try pins(lower, mode: .uncached).isEmpty)
            XCTAssertTrue(try pins(lower, start: 5).isEmpty)
            XCTAssertTrue(try pins(lower, passes: 1).isEmpty)
        }
        XCTAssertTrue(try pins((4 << 30) - 1).isEmpty)
        XCTAssertTrue(try pins(full).isEmpty)
    }

    func testPipelinedPrefixMaintainsUnsignedRoutesAcrossTrims() throws {
        let (layout, weights) = try fixture(19)
        let stride = layout.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: layout, cacheBytes: (19 * 16 + 16) * stride, readMode: .positional,
            layerIndices: Array(0 ..< 24), pinned: 0 ..< 19, compileProjection: true)
        XCTAssertTrue(pool.pipelinesDecode)
        let tail = Pages.Layer(index: 19, tensors: layout, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXRandom.normal([2, 1, 128]).asType(.bfloat16)
        let ids = MLXArray((0 ..< 16).map(UInt32.init)).reshaped(2, 1, 8)
        let expected = tail.project(x, indices: ids, weights: weights).asData().data
        let forward = Pages.Forward()
        let pending = tail(x, indices: ids, forward: forward)
        pool.adjust(to: .critical)
        let split = tail(x, indices: ids, forward: forward)
        forward.finish()
        XCTAssertEqual(pending.asData().data, expected)
        XCTAssertEqual(split.asData().data, expected)
        XCTAssertEqual(pool.statistics["mutableBytes"], 8 * stride)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 2)
        XCTAssertEqual(pool.statistics["decodeMisses"], 32)
    }

    func testUnsignedSoloRoutesOnBothSidesOfTheCoreAcrossTrims() throws {
        let (first, firstWeights) = try fixture(0)
        let (last, lastWeights) = try fixture(23)
        let stride = first.reduce(0) { $0 + $1.stride }
        let x = MLXRandom.normal([1, 1, 128]).asType(.bfloat16)
        let ids = MLXArray([UInt32(15), 2, 11, 0, 13, 6, 9, 4]).reshaped(1, 1, 8)
        for pins in [6 ..< 18, 4 ..< 18] {
            let pool = Pages.Pool(
                layout: first, cacheBytes: (pins.count * 16 + 16) * stride,
                readMode: .positional, layerIndices: Array(0 ..< 24), pinned: pins,
                compileProjection: true)
            let head = Pages.Layer(index: 0, tensors: first, pool: pool, gateCap: 4, upCap: 25)
            let tail = Pages.Layer(index: 23, tensors: last, pool: pool, gateCap: 4, upCap: 25)
            let expectedHead = head.project(x, indices: ids, weights: firstWeights).asData().data
            let expectedTail = tail.project(x, indices: ids, weights: lastWeights).asData().data
            let forward = Pages.Forward()
            let initial = head(x, indices: ids, forward: forward)
            let pending = tail(x, indices: ids, forward: forward)
            XCTAssertEqual(pool.statistics["decodeMisses"], 16)
            // The trimmed bank must replace all eight rows despite identical expert IDs.
            pool.adjust(to: .critical)
            let trimmedHead = head(x, indices: ids, forward: forward)
            let trimmedTail = tail(x, indices: ids, forward: forward)
            forward.finish()
            XCTAssertEqual(initial.asData().data, expectedHead)
            XCTAssertEqual(pending.asData().data, expectedTail)
            XCTAssertEqual(trimmedHead.asData().data, expectedHead)
            XCTAssertEqual(trimmedTail.asData().data, expectedTail)
            XCTAssertEqual(pool.statistics["mutableBytes"], 8 * stride)
            XCTAssertEqual(pool.statistics["decodeReadbacks"], 4)
            XCTAssertEqual(pool.statistics["decodeMisses"], 32)
        }
    }

    func testGroupedDecodeAcceptsOnlyTheResidentPrefix() throws {
        let fixtures = try (19 ..< 24).map { try fixture($0, experts: 128) }
        let layout = fixtures[0].0
        let stride = layout.reduce(0) { $0 + $1.stride }
        // Exactly one top-eight route fits for each of the five mutable layers.
        let pool = Pages.Pool(
            layout: layout, cacheBytes: (19 * 128 + 40) * stride, readMode: .positional,
            layerIndices: Array(0 ..< 24), pinned: 0 ..< 19, compileProjection: true)
        let layers = fixtures.indices.map { i in
            Pages.Layer(
                index: 19 + i, tensors: fixtures[i].0, pool: pool, gateCap: 4, upCap: 25)
        }
        let forward = Pages.Forward()
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let hits = MLXArray((0 ..< 8).map(UInt32.init)).reshaped(1, 1, 8)
        let miss = MLXArray([UInt32(0), 1, 2, 3, 4, 5, 6, 127]).reshaped(1, 1, 8)
        let expected = layers.indices.map { i in
            layers[i].project(x, indices: hits, weights: fixtures[i].1).asData().data
        }

        func expectFallback() {
            let count = pool.speculate(start: 19, forward: forward) { _ in
                XCTFail("A cold or trimmed bank must use ordinary decode")
            }
            XCTAssertEqual(count, 0)
        }
        expectFallback()
        for layer in layers { _ = layer(x, indices: hits, forward: forward) }
        // Leave the final lease pending. The probe must fence it before reading the bank.
        for firstMiss in 0 ... layers.count {
            var outputs = [MLXArray]()
            let count = pool.speculate(start: 19, forward: forward) { _ in
                for i in layers.indices {
                    let ids = i == firstMiss ? miss : hits
                    outputs.append(layers[i](x, indices: ids, forward: forward))
                }
            }
            XCTAssertEqual(count, firstMiss)
            for i in outputs.indices.prefix(count) {
                XCTAssertEqual(outputs[i].asData().data, expected[i])
            }
            XCTAssertEqual(pool.statistics["decodeMisses"], 40)
            // No speculative miss may evict a warm row, even in a rejected suffix.
            for i in layers.indices {
                let actual = layers[i](x, indices: hits, forward: forward)
                XCTAssertEqual(actual.asData().data, expected[i])
            }
            forward.finish()
            XCTAssertEqual(pool.statistics["decodeMisses"], 40)
        }
        XCTAssertEqual(pool.statistics["probeGroups"], 6)
        XCTAssertEqual(pool.statistics["verifiedLayers"], 15)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 5 + 6 * (1 + 5))
        XCTAssertEqual(pool.statistics["decodeRequests"], (5 + 15 + 6 * 5) * 8)

        pool.adjust(to: .critical)
        _ = layers[0](x, indices: hits)
        expectFallback()
        pool.adjust(to: .normal)
        expectFallback()
        XCTAssertEqual(pool.statistics["probeGroups"], 6)
    }

    private func pinnedLoadFixture(
        mode: Pages.ReadMode = .positional, spareRows: Int = 8, pins: Range<Int> = 0 ..< 19
    ) throws -> (pool: Pages.Pool, layers: [[Pages.Tensor]], planes: [[MLXArray]], stride: Int) {
        let (layout, arrays) = try fixture(0)
        let stride = layout.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: layout, cacheBytes: (pins.count * 16 + spareRows) * stride, readMode: mode,
            layerIndices: Array(0 ..< 24), pinned: pins, retainPrefill: true,
            prefillPins: true, compileProjection: true)
        // Different objects for each layer catch incorrect physical layer indices.
        let planes = pins.map { _ in
            arrays.map { MLXArray.zeros($0.shape, dtype: $0.dtype) }
        }
        return (pool, Array(repeating: layout, count: 24), planes, stride)
    }

    private func pinnedCheckpoint(_ planes: [[MLXArray]], start: Int = 0) -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (i, arrays) in planes.enumerated() {
            weights.merge(checkpointPlanes(arrays, layer: start + i)) { old, _ in old }
        }
        return weights
    }

    func testPinnedLoadTakesOnlyTheOriginalPrefixPlanes() throws {
        let (pool, layers, planes, stride) = try pinnedLoadFixture()
        var weights = pinnedCheckpoint(planes)
        // Layer 19 is a sentinel. The other mutable layers are absent, as at load time.
        let untouched = checkpointPlanes(planes[0], layer: 19)
        weights.merge(untouched) { old, _ in old }
        try pool.install(layers, from: &weights, pinnedOnly: true)
        XCTAssertEqual(weights.count, untouched.count)
        for (name, original) in untouched { XCTAssertTrue(weights[name] === original) }
        for (i, expected) in planes.enumerated() {
            let installed = try XCTUnwrap(pool.decodeWeights(layer: i, requests: 8))
            XCTAssertEqual(installed.count, expected.count)
            for (actual, original) in zip(installed, expected) {
                XCTAssertTrue(actual === original)
            }
        }
        for i in 19 ..< 24 { XCTAssertNil(pool.decodeWeights(layer: i, requests: 8)) }
        XCTAssertEqual(pool.loadedExpertBytes, 19 * 16 * stride)
        XCTAssertEqual(pool.statistics["groupedBytes"], 0)
        XCTAssertEqual(pool.statistics["mutableBytes"], 0)
        XCTAssertEqual(pool.prefillResidentBytes, pool.loadedExpertBytes + 8 * stride)
        pool.adjust(to: .critical)
        XCTAssertEqual(pool.loadedExpertBytes, 0)
        XCTAssertNil(pool.decodeWeights(layer: 18, requests: 8))
    }

    func testPinnedLoadPreservesPhysicalIndicesBetweenMutableLayers() throws {
        for pins in [6 ..< 18, 4 ..< 18] {
            let (pool, layers, planes, stride) = try pinnedLoadFixture(spareRows: 24, pins: pins)
            XCTAssertTrue(pool.supportsPinnedPrefill)
            XCTAssertFalse(pool.pipelinesDecode)
            var weights = pinnedCheckpoint(planes, start: pins.lowerBound)
            // Sentinels on both sides must stay in the checkpoint.
            let before = pins.lowerBound - 1
            let after = pins.upperBound
            let sentinels = checkpointPlanes(planes[0], layer: before)
                .merging(checkpointPlanes(planes[1], layer: after)) { old, _ in old }
            weights.merge(sentinels) { old, _ in old }
            try pool.install(layers, from: &weights, pinnedOnly: true)
            XCTAssertEqual(weights.count, sentinels.count)
            for (name, original) in sentinels { XCTAssertTrue(weights[name] === original) }
            XCTAssertNil(pool.decodeWeights(layer: before, requests: 8))
            XCTAssertNil(pool.decodeWeights(layer: after, requests: 8))
            for (layer, expected) in zip(pins, planes) {
                let actual = try XCTUnwrap(pool.decodeWeights(layer: layer, requests: 8))
                XCTAssertEqual(actual.count, expected.count)
                for (a, b) in zip(actual, expected) { XCTAssertTrue(a === b) }
            }
            XCTAssertEqual(pool.loadedExpertBytes, pins.count * 16 * stride)
            XCTAssertEqual(pool.prefillResidentBytes, pool.loadedExpertBytes + 24 * stride)
            pool.adjust(to: .critical)
            XCTAssertEqual(pool.loadedExpertBytes, 0)
            XCTAssertNil(pool.decodeWeights(layer: pins.lowerBound, requests: 8))
            XCTAssertEqual(pool.statistics["capacityBytes"], 8 * stride)
        }
    }

    func testTruncatedCoreCannotTakeCheckpointPins() throws {
        for pins in [6 ..< 18, 4 ..< 18] {
            let (pool, layers, planes, _) = try pinnedLoadFixture(spareRows: 7, pins: pins)
            XCTAssertFalse(pool.supportsPinnedPrefill)
            XCTAssertFalse(pool.splitsRoute(0))
            XCTAssertFalse(pool.splitsRoute(23))
            var weights = pinnedCheckpoint(planes, start: pins.lowerBound)
            XCTAssertThrowsError(try pool.install(layers, from: &weights, pinnedOnly: true))
            XCTAssertEqual(weights.count, pins.count * 6)
            XCTAssertEqual(pool.loadedExpertBytes, 0)
        }
    }

    func testPinnedLoadHonorsATrimDuringCheckpointRead() throws {
        let (pool, layers, planes, stride) = try pinnedLoadFixture()
        var weights = pinnedCheckpoint(planes)
        pool.adjust(to: .critical)
        pool.adjust(to: .normal)
        try pool.install(layers, from: &weights, pinnedOnly: true)
        XCTAssertTrue(weights.isEmpty)
        XCTAssertEqual(pool.loadedExpertBytes, 0)
        XCTAssertEqual(pool.statistics["capacityBytes"], 8 * stride)
        XCTAssertNil(pool.decodeWeights(layer: 0, requests: 8))
    }

    func testMalformedLastPinPublishesNoEarlierLayers() throws {
        let (pool, layers, planes, _) = try pinnedLoadFixture()
        let last = planes[18][5]
        let invalid: [MLXArray?] = [nil, last.reshaped(-1), last.asType(.float16)]
        for replacement in invalid {
            var weights = pinnedCheckpoint(planes)
            weights["model.layers.18.mlp.experts.w2.biases"] = replacement
            XCTAssertThrowsError(try pool.install(layers, from: &weights, pinnedOnly: true))
            XCTAssertEqual(pool.loadedExpertBytes, 0)
            XCTAssertEqual(pool.statistics["completeLayers"], 0)
            XCTAssertNil(pool.decodeWeights(layer: 0, requests: 8))
        }
        var retry = pinnedCheckpoint(planes)
        try pool.install(layers, from: &retry, pinnedOnly: true)
        XCTAssertTrue(retry.isEmpty)
        XCTAssertEqual(pool.statistics["completeLayers"], 19)
    }

    func testPinnedLoadRequiresPositionalReadsAndOneSpareRoute() throws {
        for (mode, spare) in [(Pages.ReadMode.mapped, 8), (.uncached, 8), (.positional, 7)] {
            let (pool, layers, planes, _) = try pinnedLoadFixture(mode: mode, spareRows: spare)
            var weights = pinnedCheckpoint(planes)
            XCTAssertThrowsError(try pool.install(layers, from: &weights, pinnedOnly: true))
            XCTAssertEqual(weights.count, 19 * 6)
            XCTAssertEqual(pool.loadedExpertBytes, 0)
        }
    }

    func testOrderedBatchTracesOnlyPublishedPinsWithoutAnObserver() throws {
        let json = inkling2ConfigJSON(loop: false)
            .replacingOccurrences(of: #""hidden_size": 64"#, with: #""hidden_size": 128"#)
            .replacingOccurrences(
                of: #""intermediate_size": 64"#, with: #""intermediate_size": 128"#
            )
            .replacingOccurrences(of: #""n_routed_experts": 4"#, with: #""n_routed_experts": 16"#)
            .replacingOccurrences(
                of: #""num_experts_per_tok": 2"#, with: #""num_experts_per_tok": 8"#)
        let config = try JSONDecoder().decode(Inkling2Configuration.self, from: Data(json.utf8))
        let tensors = try fixture(0).0
        let stride = tensors.reduce(0) { $0 + $1.stride }

        for width in [2, 8] {
            let pool = Pages.Pool(
                layout: tensors, cacheBytes: (19 * 16 + 8) * stride, readMode: .positional,
                layerIndices: Array(0 ..< 24), pinned: 0 ..< 19, compileProjection: true)
            let pages = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
            let layer = Inkling2DecoderLayer(config.text, index: 0, pages: pages)
            layer.train(false)
            let x = MLXRandom.normal([width, 1, 128])
            let forward = Pages.Forward()
            func cache() -> Inkling2VisitCache {
                let padding = Array(repeating: 0, count: width)
                return Inkling2VisitCache(
                    keyValues: BatchKVCache(leftPadding: padding),
                    positions: BatchKVCache(leftPadding: padding),
                    convolutions: [ArraysCache(size: 4)])
            }
            func step(_ stored: Inkling2VisitCache) throws -> MLXArray {
                defer { forward.finish() }
                var visit = stored
                visit.decodeRows = try XCTUnwrap(
                    RepeatableDecode.$isOn.withValue(true) {
                        Inkling2DecodeRows(embeddings: x, cache: [stored.keyValues])
                    })
                return layer(
                    x, blocks: nil, cache: visit, mask: nil, messages: nil, forward: forward
                ).0
            }

            // An observer forces eager execution even with the immutable layer installed.
            var visits = 0
            layer.mlp.routeObserver = { _ in visits += 1 }
            let observed = cache()
            eval(try step(observed))
            let expected = try step(observed)
            let next = try step(observed)
            eval(expected, next)
            XCTAssertEqual(visits, 3)
            XCTAssertEqual(pool.statistics["completeLayers"], 1)
            XCTAssertEqual(pool.statistics["decodeTraceVisits"], 0)

            layer.mlp.routeObserver = nil
            let traced = cache()
            eval(try step(traced))
            let actual = try step(traced)
            XCTAssertEqual(pool.statistics["decodeTraceVisits"], 1)
            XCTAssertEqual(pool.statistics["decodeReadbacks"], 0)
            // A pending trace owns its planes, but the next step must fetch the routes.
            pool.adjust(to: .critical)
            let fallback = try step(traced)
            XCTAssertEqual(pool.statistics["decodeTraceVisits"], 1)
            XCTAssertEqual(pool.statistics["decodeReadbacks"], 1)
            XCTAssertTrue(allClose(actual, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            XCTAssertTrue(allClose(fallback, next, rtol: 1e-4, atol: 1e-4).item(Bool.self))
        }
    }

    func testLaterPromptUsesOnlyMatchingDecodeRowsWithoutEviction() throws {
        let (layout, planes) = try fixture(19)
        let (other, _) = try fixture(20)
        let stride = layout.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: layout, cacheBytes: (19 * 16 + 8) * stride, readMode: .positional,
            layerIndices: Array(0 ..< 24), pinned: 0 ..< 19, compileProjection: true)
        let layer = Pages.Layer(index: 19, tensors: layout, pool: pool, gateCap: 4, upCap: 25)
        let next = Pages.Layer(index: 20, tensors: other, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let ids = MLXArray((0 ..< 8).reversed().map(UInt32.init)).reshaped(1, 1, 8)
        let forward = Pages.Forward()
        let before = layer(x, indices: ids, forward: forward)
        let prompt = MLXRandom.normal([1, 2, 128]).asType(.bfloat16)
        let routes = MLXArray((0 ..< 16).map(UInt32.init)).reshaped(1, 2, 8)
        let expected = layer.project(prompt, indices: routes, weights: planes, prompt: true)
        let actual = layer(prompt, indices: routes, forward: forward)
        _ = next(prompt, indices: routes, forward: forward)
        forward.finish()
        XCTAssertEqual(actual.asData().data, expected.asData().data)
        XCTAssertEqual(pool.statistics["reusedRows"], 8)
        XCTAssertEqual(pool.statistics["groupedBytes"], 24 * stride)
        XCTAssertEqual(layer(x, indices: ids).asData().data, before.asData().data)
        XCTAssertEqual(pool.statistics["decodeMisses"], 8)
    }

    func testSixRowDecodeWithUniformAndInterleavedPools() throws {
        let loop = try JSONDecoder().decode(
            Inkling2LoopConfiguration.self,
            from: Data(#"{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}"#.utf8))
        let x = MLXRandom.normal([6, 1, 128]).asType(.bfloat16)
        let ids = MLXArray(0 ..< 48).reshaped(6, 1, 8)
        for mixed in [false, true] {
            // Concentrate five of the first ten candidates in a pool that can keep only four.
            let narrow = [6, 8, 10, 12, 14, 16]
            let fixtures = try (0 ..< 24).map { i in
                let bits = mixed ? (narrow.contains(i) ? [2, 2] : [2, 3]) : [3, 3]
                return try fixture(i, bits: bits, experts: 128)
            }
            let tensors = fixtures.map { $0.0 }
            for gib in (mixed ? [5, 6, 7] : [5, 6, 7, 8, 9]) {
                let grant = gib << 30
                let pins = Pages.pinnedLayers(
                    loop: loop, cacheBytes: grant, readMode: .positional, uniform: !mixed)
                // Both projections shrink by the same factor, preserving Mini's slot counts.
                let scale = (2304 * 2304) / (256 * 128)
                let pools = try Pages.allocatePools(
                    tensors, cacheBytes: grant / scale, readMode: .positional, pinned: pins,
                    optimize: !mixed)
                XCTAssertEqual(pools[0].supportsPinnedPrefill, !mixed && gib >= 7)
                XCTAssertEqual(pools[0].pipelinesDecode, !mixed && gib == 9)
                let banks = mixed ? [0, 6] : [0]
                let expected: Set<Int>
                switch gib {
                case 9: expected = Set(0 ..< 19)
                case 8: expected = Set(4 ..< 18)
                case 7 where !mixed: expected = Set(6 ..< 18)
                case 5: expected = Set(6 ..< 12)
                default: expected = Set(6 ..< 16).subtracting(mixed && gib == 6 ? [14] : [])
                }
                let forward = Pages.Forward()
                for i in tensors.indices.reversed() {
                    let split = !mixed && gib >= 7 && !expected.contains(i)
                    XCTAssertEqual(pools[i].splitsRoute(i), split, "layer \(i) at \(gib) GiB")
                    let layer = Pages.Layer(
                        index: i, tensors: tensors[i], pool: pools[i], gateCap: 4, upCap: 25)
                    let reference = layer.project(x, indices: ids, weights: fixtures[i].1)
                    let decoded = layer(x, indices: ids, forward: forward)
                    XCTAssertEqual(decoded.asData().data, reference.asData().data)
                    let weights = layer.decodeWeights(batchSize: 6, topK: 8, forward: forward)
                    XCTAssertEqual(weights != nil, expected.contains(i), "layer \(i) at \(gib) GiB")
                }
                forward.finish()
                var total = 0
                for i in banks {
                    let stats = pools[i].statistics
                    let stride = tensors[i].reduce(0) { $0 + $1.stride }
                    let mutable = try XCTUnwrap(stats["mutableBytes"])
                    let pinned = try XCTUnwrap(stats["completeLayers"])
                    let capacity = try XCTUnwrap(stats["capacityBytes"])
                    XCTAssertGreaterThanOrEqual(mutable, 8 * stride)
                    XCTAssertEqual(mutable + pinned * 128 * stride, capacity)
                    total += capacity
                }
                XCTAssertLessThanOrEqual(total * scale, grant)
            }
        }
    }

    func testPartialPinsShareBudgetWithoutEvictingMutableHits() throws {
        let (outer, outerWeights) = try fixture(0)
        let (core, coreWeights) = try fixture(1)
        let stride = outer.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: outer, cacheBytes: 24 * stride, layerIndices: [0, 1], pinned: 1 ..< 2)
        let streamed = Pages.Layer(index: 0, tensors: outer, pool: pool, gateCap: 4, upCap: 25)
        let pinned = Pages.Layer(index: 1, tensors: core, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([2, 1, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 16).reshaped(2, 1, 8)
        let forward = Pages.Forward()
        let initial = streamed(x[0 ..< 1], indices: ids[0 ..< 1], forward: forward)
        XCTAssertEqual(pool.statistics["mutableBytes"], 8 * stride)
        let repeated = pinned(x, indices: ids, forward: forward)
        XCTAssertEqual(pool.statistics["completeLayers"], 1)
        XCTAssertNotNil(pinned.decodeWeights(batchSize: 2, topK: 8, forward: forward))
        XCTAssertNil(streamed.decodeWeights(batchSize: 2, topK: 8, forward: forward))

        // The first row still hits. The second replaces all eight shared slots.
        let batch = streamed(x, indices: ids, forward: forward)
        forward.finish()
        XCTAssertEqual(pool.statistics["mutableBytes"], 8 * stride)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 2)
        XCTAssertEqual(pool.statistics["decodeMisses"], 16)
        let expected = streamed.project(x, indices: ids, weights: outerWeights)
        XCTAssertEqual(initial.asData().data, expected[0 ..< 1].asData().data)
        XCTAssertEqual(batch.asData().data, expected.asData().data)
        let coreExpected = pinned.project(x, indices: ids, weights: coreWeights)
        XCTAssertEqual(repeated.asData().data, coreExpected.asData().data)

        // A warning drops the reservation. Both rows now share twelve mutable slots.
        pool.adjust(to: .warning)
        XCTAssertNil(pinned.decodeWeights(batchSize: 2, topK: 8, forward: forward))
        XCTAssertEqual(pinned(x, indices: ids).asData().data, coreExpected.asData().data)
        XCTAssertEqual(pool.statistics["completeLayers"], 0)
        XCTAssertEqual(pool.statistics["mutableBytes"], 12 * stride)
    }

    func testPartialReservationMustLeaveRoomForAllEightRoutes() throws {
        let (tensors, weights) = try fixture(0)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: tensors, cacheBytes: 23 * stride, layerIndices: [0, 1], pinned: 0 ..< 1)
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 8).reshaped(1, 1, 8)
        let expected = layer.project(x, indices: ids, weights: weights)
        XCTAssertEqual(layer(x, indices: ids).asData().data, expected.asData().data)
        XCTAssertEqual(pool.statistics["completeLayers"], 0)
        XCTAssertEqual(pool.statistics["mutableBytes"], 23 * stride)
    }

    func testPartialPinsWaitForDecodeAndRecoverAfterPressure() throws {
        let (tensors, weights) = try fixture(0)
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: tensors, cacheBytes: 24 * stride, layerIndices: [0, 1], pinned: 0 ..< 1)
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let ids = MLXArray(0 ..< 8).reshaped(1, 1, 8)
        let expected = layer.project(x, indices: ids, weights: weights).asData().data
        func prompt() {
            let input = MLXArray.ones([1, 2, 128], dtype: .bfloat16)
            eval(layer(input, indices: MLXArray(0 ..< 16).reshaped(1, 2, 8)))
            XCTAssertEqual(pool.statistics["capacityBytes"], 24 * stride)
            XCTAssertEqual(pool.statistics["completeLayers"], 0)
        }

        prompt()
        let forward = Pages.Forward()
        let pending = layer(x, indices: ids, forward: forward)
        XCTAssertEqual(pool.statistics["completeLayers"], 1)
        pool.adjust(to: .critical)
        XCTAssertEqual(pool.statistics["completeLayers"], 0)
        XCTAssertNil(layer.decodeWeights(batchSize: 1, topK: 8, forward: forward))
        eval(layer(x, indices: ids + 8))
        pool.adjust(to: .normal)
        XCTAssertEqual(layer(x, indices: ids).asData().data, expected)
        XCTAssertEqual(pool.statistics["capacityBytes"], 8 * stride)
        XCTAssertEqual(pool.statistics["mutableBytes"], 8 * stride)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 2)
        prompt()
        XCTAssertEqual(layer(x, indices: ids).asData().data, expected)
        XCTAssertEqual(pool.statistics["completeLayers"], 1)
        XCTAssertEqual(pool.statistics["decodeReadbacks"], 2)
        XCTAssertEqual(pending.asData().data, expected)
    }

    func testPressureShrinksDecodeStorageUntilTheNextPrompt() throws {
        let (tensors, _) = try fixture(0)
        let row = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 32 * row)
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        func run(_ routes: [Int32]) -> MLXArray {
            layer(
                MLXArray.ones([1, routes.count / 8, 128], dtype: .bfloat16),
                indices: MLXArray(routes).reshaped(1, -1, 8))
        }
        func rows() -> Int { pool.statistics["capacityBytes"]! / row }
        let ids = (0 ..< 8).map(Int32.init)
        let expected = run(ids).asData().data
        let pending = run(ids)
        XCTAssertEqual(rows(), 32)

        for (level, count) in [(ExpertPressure.warning, 16), (.critical, 8), (.normal, 8)] {
            pool.adjust(to: level)
            XCTAssertEqual(rows(), count)
            XCTAssertEqual(run(ids).asData().data, expected)
        }
        XCTAssertEqual(pending.asData().data, expected)
        XCTAssertEqual(pool.statistics["trims"], 2)

        eval(run(ids + ids))
        XCTAssertEqual(rows(), 32)
        XCTAssertEqual(run(ids).asData().data, expected)
    }

    func testPressureReturnsABankThatAPendingOutputStillHeld() throws {
        let (tensors, _) = try fixture(0)
        let row = tensors.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(layout: tensors, cacheBytes: 1024 * row)
        let layer = Pages.Layer(index: 0, tensors: tensors, pool: pool, gateCap: 4, upCap: 25)
        func run() -> MLXArray {
            layer(
                MLXArray.ones([1, 1, 128], dtype: .bfloat16),
                indices: MLXArray((0 ..< 8).map(Int32.init)).reshaped(1, 1, 8))
        }
        let pending = run()
        pool.adjust(to: .critical)
        Memory.clearCache()
        let next = [run(), run()]
        XCTAssertLessThan(Memory.cacheMemory, 512 * row)
        for output in next { XCTAssertEqual(output.asData().data, pending.asData().data) }
    }

    func testMutableProjectionSurvivesPressureBeforeEvaluation() throws {
        typealias Pages = Inkling2ExpertPages
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        var weights = [MLXArray]()
        for channels in [256, 128] {
            let sequence = MLXArray(0 ..< 16 * channels * 128).reshaped(16, channels, 128)
            let values = ((sequence % 97 - 48).asType(.float32) / 512).asType(.bfloat16)
            let (w, s, b) = quantized(values, groupSize: 64, bits: 3)
            weights += [w, s, try XCTUnwrap(b)]
        }
        let names = weights.indices.map { "plane_\($0)" }
        try save(arrays: Dictionary(uniqueKeysWithValues: zip(names, weights)), url: url)
        let shard = try XCTUnwrap(
            try Qwen4ExpertPages.Shard.open(url, matching: { $0.hasPrefix("plane_") }))
        let layout = try names.map { name in
            Pages.Tensor(shard: shard, spec: try XCTUnwrap(shard.header[name]))
        }
        let stride = layout.reduce(0) { $0 + $1.stride }
        let all = MLXArray(0 ..< 16).reshaped(1, 2, 8)
        let high = MLXArray(8 ..< 16).reshaped(1, 1, 8)
        let both = all.reshaped(2, 1, 8)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let batch = MLXArray.ones([2, 1, 128], dtype: .bfloat16)
        let prompt = MLXArray.ones([1, 2, 128], dtype: .bfloat16)
        for compiled in [false, true] {
            let pool = Pages.Pool(
                layout: layout, cacheBytes: 16 * stride, readMode: .positional,
                layerIndices: [0, 1], retainPrefill: true, compileProjection: compiled)
            let layer = Pages.Layer(index: 0, tensors: layout, pool: pool, gateCap: 4, upCap: 25)
            let forward = Pages.Forward()
            _ = layer(prompt, indices: all, forward: forward)
            let hit = layer(x, indices: high, forward: forward)
            let repaired = layer(batch, indices: both, forward: forward)
            XCTAssertEqual(pool.statistics["decodeMisses"], 8)
            pool.adjust(to: .critical)
            // Finish the old forward before splitting the batch under the smaller grant.
            let split = layer(batch, indices: both, forward: forward)
            forward.finish()
            XCTAssertEqual(pool.statistics["capacityBytes"], 8 * stride)
            pool.adjust(to: .normal)
            _ = layer(prompt, indices: all, forward: forward)
            let restored = layer(x, indices: high, forward: forward)
            forward.finish()
            XCTAssertEqual(pool.statistics["mutableBytes"], 16 * stride)
            let expected = layer.project(batch, indices: both, weights: weights).asData().data
            XCTAssertEqual(repaired.asData().data, expected)
            XCTAssertEqual(split.asData().data, expected)
            XCTAssertEqual(hit.asData().data, restored.asData().data)
            XCTAssertEqual(
                hit.asData().data, layer.project(x, indices: high, weights: weights).asData().data)
            XCTAssertEqual((pool.statistics["compiledProjections"] ?? 0) > 0, compiled)
        }
    }

    func testPrefillBudgetIncludesEarlyExpertStorage() throws {
        let gib = 1 << 30
        // The oQ2.5e bank is complete below the uniform oQ3e ceiling.
        let mixed = 8_450_998_272
        XCTAssertThrowsError(
            try Pages.prefillStep(
                ceiling: 4096, available: mixed + 2 * gib, decodeBytes: mixed,
                prefillBytes: mixed, scratchBytes: 648 << 20))
        // The two packed layouts together need more scratch than the uniform minimum.
        let available = (8 << 30) + (1280 << 20) + (512 << 20) + (768 << 20)
        XCTAssertThrowsError(
            try Pages.prefillStep(
                ceiling: 512, available: available, decodeBytes: 8 * gib, prefillBytes: 8 * gib,
                scratchBytes: 648 << 20))
        XCTAssertEqual(
            try Pages.prefillStep(
                ceiling: 4096, available: 11 * gib, decodeBytes: 9 * gib, prefillBytes: 4 * gib),
            2048)
        XCTAssertEqual(
            try Pages.prefillStep(
                ceiling: 4096, available: 13 * gib, decodeBytes: 9 * gib, prefillBytes: 9 * gib),
            1024)
    }

    func testPrefillBudgetRespectsCeilingAndDecodeStorage() throws {
        let gib = 1 << 30
        XCTAssertEqual(
            try Pages.prefillStep(ceiling: 16384, available: 9 * gib, decodeBytes: 4 * gib), 4096)
        XCTAssertEqual(
            try Pages.prefillStep(ceiling: 4096, available: 6 * gib, decodeBytes: 4 * gib), 2048)
        XCTAssertEqual(
            try Pages.prefillStep(ceiling: 512, available: 9 * gib, decodeBytes: 4 * gib), 512)
        XCTAssertThrowsError(
            try Pages.prefillStep(ceiling: 4096, available: 5 * gib, decodeBytes: 4 * gib))
        let full = Inkling2ExpertPlan.maximumCacheBytes
        XCTAssertEqual(
            try Pages.prefillStep(ceiling: 4096, available: full + 4 * gib, decodeBytes: full), 1024
        )
        XCTAssertThrowsError(
            try Pages.prefillStep(ceiling: 4096, available: full + 2 * gib, decodeBytes: full))
    }

    func testPlanRejectsMissingExperts() throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        try Data("{}".utf8).write(to: directory.appending(component: "config.json"))
        try save(
            arrays: ["unrelated": MLXArray([1])],
            url: directory.appending(component: "model.safetensors"))
        XCTAssertThrowsError(try Inkling2ExpertPlan.prepare(in: directory, cacheBytes: 4 << 30))
    }

    func testLocalPlanSurvivesResolutionAndRejectsChangedLoad() throws {
        guard let path = ProcessInfo.processInfo.environment["PICO_INKLING_STREAM"] else {
            throw XCTSkip("Set PICO_INKLING_STREAM to a local oQ3e or oQ2.5e directory")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let data = try Data(contentsOf: directory.appending(component: "config.json"))
        let plan = try Inkling2ExpertPlan.prepare(in: directory, cacheBytes: 4 << 30)
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let layout = try XCTUnwrap(base.perLayerQuantization)
        let mixed = layout.quantization(layer: "model.layers.0.mlp.experts.w13")?.bits == 2
        let two = 128 * 2304 * 1152 * 3 * 5 / 16
        let split = two + 128 * 2304 * 1152 / 8
        let total = mixed ? 19 * split + 5 * two : 24 * 445_906_944
        let scratch = mixed ? split + two : 445_906_944
        XCTAssertEqual(plan.offloadedBytes, total)
        XCTAssertEqual(plan.scratchBytes, scratch)
        XCTAssertEqual(plan.bufferBytes, (4 << 30) + scratch + (1 << 20))
        XCTAssertEqual(plan.minimumCacheBytes, mixed ? scratch / 16 : 27 << 20)
        let full = try Inkling2ExpertPlan.prepare(
            in: directory, cacheBytes: Inkling2ExpertPlan.maximumCacheBytes)
        XCTAssertEqual(full.bufferBytes, total + scratch + (1 << 20))
        var config = ModelConfiguration(directory: directory)
        let resident = config
        config.inkling2ExpertPlan = plan
        XCTAssertNotEqual(config, resident)
        var resolved = config.resolved(modelDirectory: directory, tokenizerDirectory: directory)
        XCTAssertEqual(resolved.inkling2ExpertPlan, plan)
        XCTAssertEqual(try plan.open(resolved, data: data).layers.count, 24)
        XCTAssertThrowsError(try plan.open(resolved, data: data + Data([32])))
        resolved.weightFileSelection = .none
        XCTAssertThrowsError(try plan.open(resolved, data: data))
    }

    func testRejectsWrongShapeAndQuantization() throws {
        let (layout, _) = try fixture(0)
        let name = "model.layers.0.mlp.experts"
        for bits in [2, 3, 4] {
            var weights = [name + ".w13.weight": layout[0]]
            let q = BaseConfiguration.PerLayerQuantization(
                quantization: .init(groupSize: 64, bits: bits), perLayerQuantization: [:])
            XCTAssertThrowsError(try Pages.take(&weights, name: name, quantization: q)) { error in
                let reason = bits <= 3 ? "invalid tensor" : "expected 2- or 3-bit"
                XCTAssertTrue(error.localizedDescription.contains(reason))
            }
        }
    }
}
@Suite(.serialized)
struct Inkling2PrefillRetentionTests {
    private typealias Pages = Inkling2ExpertPages
    private let low = Array(0 ..< 8)
    private let high = Array(8 ..< 16)

    // Give every plane of every expert a recognizable value, including the scales and biases.
    private func fixture(_ layer: Int) throws -> [Pages.Tensor] {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        var arrays = [String: MLXArray]()
        for plane in 0 ..< 6 {
            let base = 64 * layer + 16 * plane
            let values = MLXArray(base ..< base + 16).reshaped(16, 1, 1)
            arrays[String(plane)] = values.asType(plane.isMultiple(of: 3) ? .uint32 : .bfloat16)
        }
        try save(arrays: arrays, url: url)
        let file = try Qwen4ExpertPages.Shard.open(url, matching: { Int($0) != nil })
        let shard = try #require(file)
        return try (0 ..< 6).map { plane in
            Pages.Tensor(shard: shard, spec: try #require(shard.header[String(plane)]))
        }
    }

    private func check(
        _ pool: Pages.Pool, _ layer: Int, _ tensors: [Pages.Tensor], _ ids: [Int], batch: Int = 1
    ) {
        let routes = MLXArray(ids.map(Int32.init)).reshaped(batch, -1, 8)
        let x = MLXArray.ones([batch, routes.dim(1), 1])
        let actual = pool.withWeights(
            layer: layer, tensors: tensors, x, indices: routes, forward: nil
        ) { weights, _, slots, _ in
            concatenated(weights.map { $0.take(slots.flattened()).asType(.int32) })
        }
        let expected = (0 ..< 6).flatMap { plane in
            ids.map { Int32(64 * layer + 16 * plane + $0) }
        }
        #expect(actual.asArray(Int32.self) == expected)
    }

    @Test func keepsRecentDistinctRowsWithinTheUnpinnedBudget() throws {
        let a = try fixture(0)
        let b = try fixture(1)
        let c = try fixture(2)
        let stride = a.reduce(0) { $0 + $1.stride }
        // One complete layer, ten rows per mutable layer and one spare slot.
        let pool = Pages.Pool(
            layout: a, cacheBytes: 37 * stride, readMode: .positional, layerIndices: [0, 1, 2],
            pinned: 1 ..< 2, retainPrefill: true)
        let recent = [7, 14, 1, 12, 3, 8, 5, 15]
        check(pool, 0, a, low + high + recent)
        #expect(pool.statistics["retainedRows"] == 10)
        check(pool, 1, b, low + high)
        check(pool, 0, a, high + low)
        #expect(pool.statistics["retainedRows"] == 10)
        check(pool, 2, c, low + high)
        #expect(pool.statistics["retainedRows"] == 20)
        #expect(pool.statistics["mutableBytes"] == 21 * stride)
        #expect(pool.statistics["completeLayers"] == 0)

        // Skip duplicates 15, 14 and 12 when walking back through the previous token.
        check(pool, 0, a, [13, 11, 7, 1, 3, 8, 5, 15])
        check(pool, 1, b, high)
        check(pool, 2, c, high)
        #expect(pool.statistics["decodeMisses"] == 0)
        #expect(pool.statistics["completeLayers"] == 1)
        #expect(pool.statistics["capacityBytes"] == 37 * stride)
        #expect(pool.statistics["mutableBytes"] == 21 * stride)
        check(pool, 0, a, [0] + Array(recent.dropLast()))
        #expect(pool.statistics["decodeMisses"] == 1)
    }

    @Test func warmDecodeExcludesLaterPromptsUntilPressureRecovery() throws {
        let a = try fixture(0)
        let b = try fixture(1)
        let stride = a.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: a, cacheBytes: 16 * stride, readMode: .positional, layerIndices: [0, 1],
            retainPrefill: true)
        check(pool, 0, a, low + high)
        check(pool, 0, a, high)
        check(pool, 1, b, high + low)
        check(pool, 0, a, high + low)
        check(pool, 0, a, high)
        #expect(pool.statistics["retainedRows"] == 8)
        #expect(pool.statistics["decodeMisses"] == 0)

        pool.adjust(to: .critical)
        check(pool, 1, b, high + low)
        #expect(pool.statistics["retainedRows"] == 8)
        #expect(pool.statistics["mutableBytes"] == 0)
        check(pool, 0, a, high)
        #expect(pool.statistics["decodeMisses"] == 8)
        pool.adjust(to: .normal)
        check(pool, 1, b, high + low)
        check(pool, 1, b, low)
        #expect(pool.statistics["retainedRows"] == 16)
        #expect(pool.statistics["mutableBytes"] == 16 * stride)
        #expect(pool.statistics["decodeMisses"] == 8)
    }

    @Test func pinsDuringPrefillAndRestoresAfterPressure() throws {
        let a = try fixture(0)
        let b = try fixture(1)
        let stride = a.reduce(0) { $0 + $1.stride }
        let pool = Pages.Pool(
            layout: a, cacheBytes: 24 * stride, readMode: .positional, layerIndices: [0, 1],
            pinned: 0 ..< 1, retainPrefill: true, prefillPins: true)
        #expect(pool.prefillResidentBytes == 24 * stride)
        check(pool, 0, a, low + high)
        check(pool, 0, a, high + low)
        #expect(pool.statistics["completeLayers"] == 1)
        #expect(pool.statistics["groupedBytes"] == 16 * stride)
        check(pool, 1, b, low + high)
        check(pool, 1, b, high)
        #expect(pool.statistics["decodeMisses"] == 0)
        pool.adjust(to: .critical)
        check(pool, 0, a, low + high)
        #expect(pool.statistics["completeLayers"] == 0)
        pool.adjust(to: .normal)
        check(pool, 0, a, high + low)
        #expect(pool.statistics["completeLayers"] == 1)
    }

    @Test func disabledBatchedAndFullyResidentPrefillsSkipSeeding() throws {
        let a = try fixture(0)
        let stride = a.reduce(0) { $0 + $1.stride }
        for (enabled, batch, rows) in [(false, 1, 8), (true, 2, 8), (true, 1, 16)] {
            let pool = Pages.Pool(
                layout: a, cacheBytes: rows * stride, readMode: .positional, layerIndices: [0],
                retainPrefill: enabled)
            check(
                pool, 0, a, Array(repeating: low + high, count: batch).flatMap { $0 }, batch: batch)
            #expect(pool.statistics["retainedRows"] == 0)
            #expect(pool.statistics["mutableBytes"] == 0)
        }
    }
}
#endif
