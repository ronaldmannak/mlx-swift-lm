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
}
