// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Cmlx
import Foundation
import MLX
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
        for (lower, upper, count) in [
            (4 << 30, full / 2, 2), (full / 2, 6 << 30, 6),
            (6 << 30, 8 << 30, 10), (8 << 30, full, 12),
        ] {
            let prefix = 6 ..< (6 + count)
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
            for gib in [5, 6] {
                let grant = gib << 30
                let pins = Pages.pinnedLayers(loop: loop, cacheBytes: grant, readMode: .positional)
                // Both projections shrink by the same factor, preserving Mini's slot counts.
                let scale = (2304 * 2304) / (256 * 128)
                let pools = try Pages.allocatePools(
                    tensors, cacheBytes: grant / scale, readMode: .positional, pinned: pins)
                let banks = mixed ? [0, 6] : [0]
                let expected = Set(6 ..< (gib == 5 ? 12 : 16)).subtracting(
                    mixed && gib == 6 ? [14] : [])
                let forward = Pages.Forward()
                for i in tensors.indices.reversed() {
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
#endif
