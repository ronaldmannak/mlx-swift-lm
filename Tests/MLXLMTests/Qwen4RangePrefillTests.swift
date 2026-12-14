// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

private var qwen4RangeNAX: Bool {
    Qwen4ExpSparseAttention.defaultVariant?.name == Qwen4ExpSparseAttention.tensorOps.name
        && Device.defaultDevice().deviceType == .gpu
}

@Suite(.serialized)
struct Qwen4RangePrefillTests {
    private typealias Attention = Qwen4ExpSparseAttention

    private func withRange<T>(_ enabled: Bool, _ body: () -> T) -> T {
        var options = Qwen4ServingOptions()
        options.rangePrefill = enabled
        return Qwen4ServingOptions.$current.withValue(options, operation: body)
    }

    @Test func rangeDispatchIsOptInAndRestrictedToLongNAXPrefills() {
        func eligible(
            queries: Int = 512, keys: Int = 32768, picks: Int = 2052, split: Bool = false,
            heads: Int = 16, dtype: DType = .bfloat16, logicalKeyCount: Int? = nil
        ) -> Bool {
            Attention.usesRangePrefill(
                queries: .zeros([heads, queries, 256], dtype: dtype),
                keys: .zeros([2, keys, 256], dtype: dtype), picks: picks, split: split,
                logicalKeyCount: logicalKeyCount)
        }
        #expect(!eligible())
        withRange(true) {
            #expect(eligible() == qwen4RangeNAX)
            #expect(!eligible(queries: 511))
            #expect(!eligible(keys: 32767))
            #expect(!eligible(logicalKeyCount: 32767))
            #expect(!eligible(picks: 2053))
            #expect(!eligible(split: true))
            #expect(!eligible(heads: 32))
            #expect(!eligible(dtype: .float16))
        }
        #expect(!eligible())
    }

    @Test(.enabled(if: qwen4RangeNAX))
    func exactMeansAcrossBoundariesAndEmptyRanges() {
        // The last query forces a partial dispatch. The last physical keys
        // are allocation slack and the value view has broadcast strides.
        let q = MLXArray.zeros([16, 2049, 256], dtype: .bfloat16)
        let k = MLXArray.zeros([2, 33024, 256], dtype: .bfloat16)
        let v = broadcast(
            (MLXArray.arange(0, 33024, dtype: .int32) % 16).asType(.bfloat16).reshaped(1, -1, 1),
            to: k.shape)
        let patterns: [[Int32]] = [
            [32768, 8191, 24576, 16383, 8192, 16384, 24575, 16383],
            [32769, -1, 32767, 32767, -1, 32769, 32767, 32767],
            [Int32](repeating: -1, count: 8),
        ]
        let picks = MLXArray(patterns.flatMap { $0 }).reshaped(3, 8)
        let indices = tiled(picks, repetitions: [683, 1])
        func run(_ enabled: Bool) -> MLXArray {
            withRange(enabled) {
                Attention.attention(
                    queries: q, keys: enabled ? k : k[0..., ..<32769, 0...],
                    values: enabled ? v : v[0..., ..<32769, 0...], indices: indices,
                    scale: 1 / 16, logicalKeyCount: 32769)
            }
        }
        let actual = run(true)
        #expect(arrayEqual(actual, run(false)).item(Bool.self))
        let means = tiled(MLXArray([Float(7.5), 15, 0]), repetitions: [683])
        let expected = broadcast(means.asType(.bfloat16).reshaped(1, -1, 1), to: actual.shape)
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }

    @Test(.enabled(if: qwen4RangeNAX))
    func unsortedDuplicatesAndPaddingPreserveBlockBoundaries() {
        // Non-unit K/V strides and an extra query exercise the final dispatch.
        let queries = MLXRandom.normal([16, 513, 256], key: MLXRandom.key(81)).asType(.bfloat16)
        let cache = MLXRandom.normal([2, 256, 33280], key: MLXRandom.key(82))
            .asType(.bfloat16).swappedAxes(1, 2)
        let keys = cache[0..., ..<33024, 0...]
        let values = cache[0..., 256..., 0...]
        let boundaries = MLXArray([Int32(32768), 8191, 24576, -1, 8192, 16384, 0, 8191, 32769])
        let picks = tiled(boundaries.reshaped(1, -1), repetitions: [513, 33])
        func run(_ enabled: Bool) -> MLXArray {
            withRange(enabled) {
                Attention.attention(
                    queries: queries, keys: enabled ? keys : keys[0..., ..<32769, 0...],
                    values: enabled ? values : values[0..., ..<32769, 0...], indices: picks,
                    scale: 1 / 16, logicalKeyCount: 32769)
            }
        }
        let stock = run(false)
        let ranged = run(true)
        #expect(ranged.asData().data == stock.asData().data)
    }

    // Independent FP32 reference for four queries on every head. Use explicit
    // elementwise products and reductions instead of the NAX matrix instructions.
    private func checkAgainstReference(
        queries: MLXArray, keys: MLXArray, values: MLXArray, indices: MLXArray,
        stock: MLXArray, ranged: MLXArray
    ) {
        let picks = indices[..<4]
        let reference = concatenated(
            (0 ..< 2).map { kv -> MLXArray in
                let q = queries[(kv * 8) ..< ((kv + 1) * 8), ..<4, 0...].asType(.float32)
                let k = take(keys[kv], picks, axis: 0).asType(.float32)
                let v = take(values[kv], picks, axis: 0).asType(.float32)
                let scores = (expandedDimensions(q, axis: 2) * k).sum(axis: -1) / Float(16)
                let weights = softmax(scores, axis: -1)
                return (expandedDimensions(weights, axis: -1) * v).sum(axis: -2)
            })
        func errors(_ result: MLXArray) -> (worst: Float, rms: Float) {
            let delta = result[0..., ..<4, 0...].asType(.float32) - reference
            return (
                abs(delta).max().item(Float.self),
                (delta * delta).mean().item(Float.self).squareRoot()
            )
        }
        let baseline = errors(stock)
        let candidate = errors(ranged)
        print("[QSA range] FP32 errors stock \(baseline), ranged \(candidate)")
        // MLX-Serve's gather.zig uses this absolute-error gate. Also check
        // aggregate error so many small discrepancies cannot hide behind it.
        #expect(candidate.worst <= Swift.max(4.9e-4, 1.5 * baseline.worst))
        #expect(candidate.rms <= 1.1 * baseline.rms)
    }

    @Test(.enabled(if: qwen4RangeNAX))
    func randomFullBudgetMatchesStockBitForBit() {
        let queries = MLXRandom.normal([16, 512, 256], key: MLXRandom.key(13)).asType(.bfloat16)
        let keys = MLXRandom.normal([2, 65536, 256], key: MLXRandom.key(14)).asType(.bfloat16)
        let values = MLXRandom.normal([2, 65536, 256], key: MLXRandom.key(15)).asType(.bfloat16)
        let blocks = MLXRandom.randInt(
            Int32(0) ..< 16384, [512, 513, 1], key: MLXRandom.key(16))
        let indices = (blocks * Int32(4) + MLXArray.arange(0, 4, dtype: .int32)).reshaped(512, -1)
        func run(_ enabled: Bool, picks: MLXArray? = nil) -> MLXArray {
            withRange(enabled) {
                Attention.attention(
                    queries: queries, keys: keys, values: values, indices: picks ?? indices,
                    scale: 1 / 16)
            }
        }
        let stock = run(false)
        let ranged = run(true)
        eval(stock, ranged)
        #expect(ranged.asData().data == run(true).asData().data)
        let mismatches = (ranged .!= stock).asType(.int32).sum().item(Int.self)
        let maxError = abs(ranged.asType(.float32) - stock.asType(.float32)).max().item(Float.self)
        print("[QSA range] changed \(mismatches)/\(stock.size) BF16 outputs, max abs \(maxError)")
        #expect(ranged.asData().data == stock.asData().data)
        checkAgainstReference(
            queries: queries, keys: keys, values: values, indices: indices,
            stock: stock, ranged: ranged)

        // When a single slab holds the full list, the stock order is unchanged.
        let concentrated = (indices % Int32(16384)) + Int32(32768)
        let single = run(true, picks: concentrated)
        #expect(single.asData().data == run(false, picks: concentrated).asData().data)

        // Diagnostic timings only. Reuse evaluated inputs and alternate order after warmup.
        var samples = [[Double]](repeating: [], count: 2)
        for round in 0 ..< 6 {
            for arm in (round.isMultiple(of: 2) ? [0, 1] : [1, 0]) {
                let start = ProcessInfo.processInfo.systemUptime
                eval(run(arm == 1))
                samples[arm].append((ProcessInfo.processInfo.systemUptime - start) * 1000)
            }
        }
        let ms = samples.map { values in
            let ordered = values.sorted()
            return (ordered[2] + ordered[3]) / 2
        }
        print("[QSA range] 512 queries, 65536 keys, stock \(ms[0]) ms, ranged \(ms[1]) ms")
    }
}
