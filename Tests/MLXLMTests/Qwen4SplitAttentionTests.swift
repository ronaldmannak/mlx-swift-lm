// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .enabled(if: Qwen4ExpSparseAttention.defaultVariant != nil))
struct Qwen4SplitAttentionTests {
    // An unaligned split within a block, with different backing capacities and column
    // strides for K and V. Keep the views lazy until the tested kernels evaluate.
    private func cache(_ dtype: DType) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        func view(_ rows: Int, _ extra: Int, _ stride: Int, _ seed: UInt64) -> MLXArray {
            let storage = MLXRandom.normal(
                [2, rows + extra, 256 * stride], key: MLXRandom.key(seed)
            ).asType(dtype)
            return storage[0..., 1 ..< (rows + 1), .stride(by: stride)]
        }
        return (view(163, 93, 1, 1), view(163, 7, 2, 2), view(17, 6, 2, 3), view(17, 35, 1, 4))
    }

    @Test func singleReaderKeepsThePaddedPrefixBuffers() {
        let (keys, values, _, _) = cache(.bfloat16)
        let prefix = Qwen4KVPrefix(keys: keys[.newAxis], values: values[.newAxis])
        let views = [prefix.unbatchedKeys, prefix.unbatchedValues]
        eval(views, keys, values)
        #expect(views[0].shape == keys.shape)
        #expect(views[1].shape == values.shape)
        let storage = [keys, values]
        for (view, original) in zip(views, storage) {
            #expect(
                view.asData(access: .noCopy).strides == original.asData(access: .noCopy).strides)
        }
        #expect(Memory.bufferSize(storage + views) == Memory.bufferSize(storage))
    }

    @Test(arguments: [DType.bfloat16, .float16])
    func gatherMatchesContiguousPicks(_ dtype: DType) {
        let (pk, pv, k, v) = cache(dtype)
        let picks: [Int32] = [162, 163, 179, 0, 163, 48, 167, 161, 55]
        let indices = MLXArray(picks.flatMap { [$0, 0] }).reshaped(1, -1)[0..., .stride(by: 2)]
        let (actualK, actualV) = Qwen4ExpSparseAttention.gather(
            prefixKeys: pk, prefixValues: pv, keys: k, values: v, indices: indices)
        let expectedK = take(concatenated([pk, k], axis: 1), MLXArray(picks), axis: 1)
        let expectedV = take(concatenated([pv, v], axis: 1), MLXArray(picks), axis: 1)
        #expect(arrayEqual(actualK, expectedK).item(Bool.self))
        #expect(arrayEqual(actualV, expectedV).item(Bool.self))
    }

    @Test(arguments: [DType.bfloat16, .float16])
    func gatherBatchMatchesUnpaddedHistories(_ dtype: DType) {
        let (pk, pv, _, _) = cache(dtype)
        let k = MLXRandom.normal([3, 2, 25, 512], key: MLXRandom.key(5))
            .asType(dtype)[0..., 0..., 2 ..< 19, .stride(by: 2)]
        let v = MLXRandom.normal([3, 2, 40, 256], key: MLXRandom.key(6))
            .asType(dtype)[0..., 0..., 4 ..< 21, 0...]
        let padding = [5, 0, 16]
        let left = MLXArray(padding.flatMap { [Int32($0), 0] })[.stride(by: 2)]
        let picks: [[Int32]] = [
            [163, 162, 174, 0, 163, 166],
            [179, 170, 161, 163, 162, 1],
            [1, 0, 163, 163, 162, 62],
        ]
        let indices = MLXArray(picks.flatMap { $0 }.flatMap { [$0, 0] })
            .reshaped(3, 1, -1)[0..., 0..., .stride(by: 2)]
        let (actualK, actualV) = Qwen4ExpSparseAttention.gatherBatch(
            prefixKeys: pk[.newAxis], prefixValues: pv[.newAxis], keys: k, values: v,
            indices: indices, leftPadding: left)
        func expected(_ prefix: MLXArray, _ tail: MLXArray) -> MLXArray {
            stacked(
                padding.indices.map { b in
                    let history = concatenated(
                        [prefix, tail[b, 0..., padding[b]..., 0...]], axis: 1)
                    return take(history, MLXArray(picks[b]), axis: 1)
                })
        }
        #expect(arrayEqual(actualK, expected(pk, k)).item(Bool.self))
        #expect(arrayEqual(actualV, expected(pv, v)).item(Bool.self))
    }

    @Test(arguments: [DType.bfloat16, .float16])
    func prefillMatchesContiguousAttentionExactly(_ dtype: DType) {
        let (pk, pv, k, v) = cache(dtype)
        let queries = MLXRandom.normal([4, 16, 256], key: MLXRandom.key(10))
            .asType(dtype).transposed(1, 0, 2)
        let picks = (0 ..< 267).map { Int32(($0 * 23) % 180) }
        let prefixOnly = picks.map { $0 < 163 ? $0 : -1 }
        let tailOnly = picks.map { $0 >= 163 ? $0 : 180 }
        let masked = [Int32](repeating: -1, count: picks.count)
        let indices = MLXArray(picks + prefixOnly + tailOnly + masked).reshaped(4, -1)
        let actual = Qwen4ExpSparseAttention.attention(
            queries: queries, prefixKeys: pk, prefixValues: pv, keys: k, values: v,
            indices: indices, scale: 1 / 16)
        let expected = Qwen4ExpSparseAttention.attention(
            queries: queries, keys: concatenated([pk, k], axis: 1),
            values: concatenated([pv, v], axis: 1), indices: indices, scale: 1 / 16)
        #expect(actual.asData().data == expected.asData().data)
    }
}
