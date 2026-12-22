// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

private var canTestIndexer: Bool {
    Device.defaultDevice().deviceType == .gpu
        && Qwen4ExpSparseAttention.defaultVariant?.name == Qwen4ExpSparseAttention.tensorOps.name
        && (ProcessInfo.processInfo.environment["MLX_ENABLE_TF32"] ?? "1") == "1"
}

/// MLX multiplies a single row with its gemv kernels, which add in another order than the
/// indexer kernel. The scores then differ by rounding, ~1.5e-6 here; larger products match
/// bit for bit. The selected blocks must be the same either way.
private func expectSingleRowScores(_ actual: MLXArray, _ expected: MLXArray) {
    expectClose(actual, expected, atol: 1e-5, reducedAtol: 1e-5)
}

@Suite(.serialized)
struct Qwen4NAXIndexerTests {
    @Test func eligibility() {
        func supported(
            batch: Int = 1, heads: Int = 4, rows: Int = 32, width: Int = 128, ratio: Int = 4,
            dtype: DType = .bfloat16, keyType: DType = .bfloat16
        ) -> Bool {
            Qwen4ExpSparseAttention.supportsIndexer(
                queries: .zeros([batch, heads, rows, width], dtype: dtype),
                keys: .zeros([batch, 521, width], dtype: keyType), ratio: ratio)
        }
        #expect(supported() == canTestIndexer)
        #expect(!supported(batch: 2))
        #expect(!supported(heads: 8))
        #expect(!supported(rows: 31))
        #expect(!supported(ratio: 8))
        #expect(!supported(width: 64))
        #expect(!supported(dtype: .float16))
        #expect(!supported(keyType: .float32))
        Qwen4ServingOptions.$current.withValue(.disabled) {
            #expect(!supported())
        }
    }

    @Test(.enabled(if: canTestIndexer))
    func scoresAndOrderedBlocks() {
        for (rows, blocks, offset) in [
            (33, 521, 2051), (64, 4096, 16320), (131, 10007, 39899),
            (33, 250000, 999967),
        ] {
            let q = MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(33))
                .asType(.bfloat16).swappedAxes(1, 2)
            let keys = MLXRandom.normal([1, 128, blocks], key: MLXRandom.key(34))
                .asType(.bfloat16).swappedAxes(1, 2)
            let result = Qwen4ExpSparseAttention.indexerScores(
                queries: q, keys: keys, offset: offset)
            let k = expandedDimensions(keys.asType(.float32), axis: 1).swappedAxes(-1, -2)
            let dots = matmul(q.asType(.float32), k)
            let scores = maximum(dots, 0).sum(axis: 1) / Float(128).squareRoot()
            let positions = MLXArray.arange(0, rows, dtype: .int32) + Int32(offset)
            let valid =
                MLXArray.arange(0, blocks, dtype: .int32)
                .< expandedDimensions(floorDivide(positions + 1, 4), axis: 1)
            let expected = MLX.where(valid, scores, MLXArray(-Float.infinity))
            #expect(result.shape == [1, rows, blocks])
            #expect(result.dtype == .float32)
            #expect(arrayEqual(expected, result).item(Bool.self))
            let top = Qwen4TopBlocks.select(result)
            let reference = Qwen4TopBlocks.select(expected)
            #expect(arrayEqual(reference, top).item(Bool.self))

            // The last slice of a capped prefill can be a single noncontiguous row.
            let tail = Qwen4ExpSparseAttention.indexerScores(
                queries: contiguous(q)[0..., 0..., (-1)..., 0...], keys: keys,
                offset: offset + rows - 1)
            #expect(arrayEqual(tail, expected[0..., (-1)..., 0...]).item(Bool.self))
            let picks = Qwen4TopBlocks.select(tail)
            #expect(arrayEqual(picks, reference[0..., (-1)..., 0...]).item(Bool.self))
        }
    }

    @Test(.enabled(if: canTestIndexer))
    func tiedScoresAndFullyMaskedTiles() {
        let q = MLXArray.zeros([1, 4, 65, 128], dtype: .bfloat16)
        let keys = MLXArray.ones([1, 521, 128], dtype: .bfloat16)
        let scores = Qwen4ExpSparseAttention.indexerScores(queries: q, keys: keys, offset: 0)
        let actual = scores.asArray(Float.self)
        let expected = (0 ..< 65).flatMap { row in
            (0 ..< 521).map { $0 < (row + 1) / 4 ? Float(0) : -Float.infinity }
        }
        #expect(actual == expected)
    }

    @Test func cachedEligibility() {
        let q = MLXArray.zeros([1, 4, 512, 128], dtype: .bfloat16)
        let keys = MLXArray.zeros([1, 128, 128], dtype: .bfloat16)
        let prefix = MLXArray.zeros([1, 4097, 128], dtype: .float32)
        func supported(_ bank: MLXArray, _ tail: MLXArray) -> Bool {
            Qwen4ExpSparseAttention.supportsIndexer(
                queries: q, keys: tail, ratio: 4, prefix: bank)
        }
        #expect(supported(prefix, keys) == canTestIndexer)
        #expect(!supported(prefix.asType(.float16), keys))
        #expect(!supported(prefix, keys.asType(.float32)))
        let short = keys[0..., ..<63, 0...]
        #expect(supported(prefix, short) == canTestIndexer)
        #expect(!supported(prefix, MLXArray.zeros([1, 0, 128], dtype: .bfloat16)))
        #expect(!supported(prefix, short.asType(.float16)))
        #expect(
            !Qwen4ExpSparseAttention.supportsIndexer(
                queries: q[0..., 0..., ..<31, 0...], keys: short, ratio: 4, prefix: prefix))
        #expect(!supported(prefix[0..., ..<63, 0...], keys))
        #expect(!supported(prefix[0..., 0..., ..<64], keys))
        var options = Qwen4ServingOptions()
        options.naxShortPrefillScoring = false
        Qwen4ServingOptions.$current.withValue(options) {
            #expect(!supported(prefix, short))
            #expect(supported(prefix, keys[0..., ..<64, 0...]) == canTestIndexer)
        }
        options.naxShortPrefillScoring = true
        options.naxPrefillScoring = false
        Qwen4ServingOptions.$current.withValue(options) {
            #expect(!supported(prefix, keys))
            #expect(!supported(prefix, short))
        }
    }

    @Test(.enabled(if: canTestIndexer))
    func narrowCachedTailKeepsMLXReductionAndCausalMask() {
        for (shared, rows, remainder) in [
            (8192, 32, 0), (4097, 47, 1), (8195, 128, 2), (32768, 249, 3),
            (250000, 67, 0),
        ] {
            let offset = shared * 4 + remainder
            let blocks = (offset + rows) / 4
            let prefix = MLXRandom.normal([1, shared, 128], key: MLXRandom.key(31))
                .asType(.bfloat16).asType(.float32)
            let tail = MLXRandom.normal([1, blocks - shared, 128], key: MLXRandom.key(32))
                .asType(.bfloat16)
            let q = MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(33))
                .asType(.bfloat16).swappedAxes(1, 2)
            #expect(
                Qwen4ExpSparseAttention.supportsIndexer(
                    queries: q, keys: tail, ratio: 4, prefix: prefix))
            #expect(Qwen4ExpSparseAttention.scoresOnlyPrefix(keys: tail, prefix: prefix))

            // At one million tokens the reference runs 33 + 33 + 1 rows.
            let step = (128 << 20) / (4 * blocks * 4)
            for start in stride(from: 0, to: rows, by: step) {
                let range = start ..< min(rows, start + step)
                let queries = q[0..., 0..., range, 0...]
                let actual = Qwen4ExpSparseAttention.indexerScores(
                    queries: queries, keys: tail.asType(.float32), offset: offset + start,
                    prefix: prefix)
                let parts = [prefix, tail].map { keys in
                    let k = expandedDimensions(keys.asType(.float32), axis: 1).swappedAxes(-1, -2)
                    return maximum(matmul(queries.asType(.float32), k), 0).sum(axis: 1)
                }
                let scores = concatenated(parts, axis: -1) / Float(128).squareRoot()
                let positions =
                    MLXArray.arange(0, range.count, dtype: .int32)
                    + Int32(offset + start)
                let visible =
                    MLXArray.arange(0, blocks, dtype: .int32)
                    .< expandedDimensions(floorDivide(positions + 1, 4), axis: 1)
                let expected = MLX.where(visible, scores, MLXArray(-Float.infinity))
                if range.count == 1 {
                    expectSingleRowScores(actual, expected)
                } else {
                    #expect(
                        arrayEqual(actual.view(dtype: .uint32), expected.view(dtype: .uint32))
                            .item(Bool.self))
                }
                #expect(
                    arrayEqual(Qwen4TopBlocks.select(actual), Qwen4TopBlocks.select(expected)).item(
                        Bool.self))
            }
        }
    }

    @Test(.enabled(if: canTestIndexer))
    func cachedScoresRespectBothBlockBoundaries() throws {
        for remainder in 0 ..< 4 {
            // The prefix ends mid-tile. Its incomplete block belongs to the private bank.
            let offset = (4097 + remainder) * 4 + remainder
            let rows = 511
            let raw = MLXRandom.normal([1, offset + rows, 128], key: MLXRandom.key(19))
                .asType(.bfloat16)
            func pool(_ x: MLXArray, _ first: Int, _ positions: MLXArray?) -> MLXArray {
                x.reshaped(1, -1, 4, 128).mean(axis: 2).asType(.bfloat16)
            }
            let source = Qwen4ExpIndexerKeyCache()
            _ = source.append(raw[0..., ..<offset, 0...], positions: nil)
            _ = source.pooledSegments(ratio: 4, pool: pool)
            let frozen = try #require(source.sharedPrefixCopy())
            let row = frozen.copyRow()
            _ = row.append(raw[0..., offset..., 0...], positions: nil)
            let segments = row.pooledSegments(ratio: 4, pool: pool)
            try #require(segments.count == 2)
            let prefix = segments[0]
            let tail = segments[1].asType(.float32)
            #expect(prefix.dim(1) == offset / 4)
            #expect(tail.dim(1) == (offset + rows) / 4 - offset / 4)
            let q = MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(20))
                .asType(.bfloat16).swappedAxes(1, 2)
            let scores = Qwen4ExpSparseAttention.indexerScores(
                queries: q, keys: tail, offset: offset, prefix: prefix)
            let dots = [prefix, tail].map {
                let k = expandedDimensions($0, axis: 1).swappedAxes(-1, -2)
                return maximum(matmul(q.asType(.float32), k), 0).sum(axis: 1)
            }
            let ref = concatenated(dots, axis: -1) / Float(128).squareRoot()
            let positions = MLXArray.arange(0, rows, dtype: .int32) + Int32(offset)
            let valid =
                MLXArray.arange(0, (offset + rows) / 4, dtype: .int32)
                .< expandedDimensions(floorDivide(positions + 1, 4), axis: 1)
            let expected = MLX.where(valid, ref, MLXArray(-Float.infinity))
            #expect(arrayEqual(scores, expected).item(Bool.self))
            #expect(
                arrayEqual(Qwen4TopBlocks.select(scores), Qwen4TopBlocks.select(expected)).item(
                    Bool.self))
            let last = Qwen4ExpSparseAttention.indexerScores(
                queries: contiguous(q)[0..., 0..., (-1)..., 0...], keys: tail,
                offset: offset + rows - 1, prefix: prefix)
            #expect(arrayEqual(last, expected[0..., (-1)..., 0...]).item(Bool.self))
            #expect(frozen.offset == offset)
        }
    }

    @Test(.enabled(if: canTestIndexer))
    func cachedLastRowMatchesSingleRowReference() {
        // At this width the original 128 MiB cap leaves one row after two 255-row slices.
        let prefix = MLXRandom.normal([1, 32768, 128], key: MLXRandom.key(51))
            .asType(.bfloat16).asType(.float32)
        let tail = MLXRandom.normal([1, 127, 128], key: MLXRandom.key(52))
            .asType(.bfloat16).asType(.float32)
        let q = MLXRandom.normal([1, 4, 511, 128], key: MLXRandom.key(53))
            .asType(.bfloat16)[0..., 0..., (-1)..., 0...]
        let scores = Qwen4ExpSparseAttention.indexerScores(
            queries: q, keys: tail, offset: 131072 + 510, prefix: prefix)
        let parts = [prefix, tail].map {
            let keys = expandedDimensions($0, axis: 1).swappedAxes(-1, -2)
            return maximum(matmul(q.asType(.float32), keys), 0).sum(axis: 1)
        }
        let expected = concatenated(parts, axis: -1) / Float(128).squareRoot()
        expectSingleRowScores(scores, expected)
        #expect(
            arrayEqual(Qwen4TopBlocks.select(scores), Qwen4TopBlocks.select(expected)).item(
                Bool.self))
    }

    @Test(.enabled(if: canTestIndexer))
    func tiedScoresKeepChronologicalOrderAcrossBanks() {
        let prefix = MLXArray.zeros([1, 489, 128], dtype: .float32)
        let tail = MLXArray.zeros([1, 4096, 128], dtype: .float32)
        let q = MLXArray.ones([1, 4, 33, 128], dtype: .bfloat16)
        let scores = Qwen4ExpSparseAttention.indexerScores(
            queries: q, keys: tail, offset: (489 + 4096) * 4 - 33, prefix: prefix)
        let picked = Qwen4TopBlocks.select(scores)
        let expected = broadcast(MLXArray.arange(0, 512, dtype: .int32), to: [1, 33, 512])
        #expect(arrayEqual(picked, expected).item(Bool.self))
    }
}
