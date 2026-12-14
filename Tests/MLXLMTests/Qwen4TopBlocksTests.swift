// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .enabled(if: Device.defaultDevice().deviceType == .gpu))
struct Qwen4TopBlocksTests {
    private func check(_ scores: MLXArray) {
        let expected = argPartition(-scores, kth: 511, axis: -1)[.ellipsis, ..<512].asType(.int32)
        let actual = Qwen4TopBlocks.select(scores)
        #expect(actual.dtype == .int32)
        #expect(actual.shape == [scores.dim(0), scores.dim(1), 512])
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }

    @Test func longDecodeAndSuffix() {
        for (batch, length, width) in [(1, 1, 131072), (8, 1, 250019), (1, 23, 131079)] {
            let x = MLXRandom.normal([batch, length, width], key: MLXRandom.key(152))
            let visible = MLXArray.arange(width, dtype: .int32) .< Int32(width - 3)
            check(MLX.where(visible, maximum(x, 0), MLXArray(-Float.infinity)))
        }
    }

    @Test func stableTiesAndNoncontiguousInput() {
        for width in [4096, 4097, 16384, 16385, 250001] {
            let column = MLXArray.arange(width, dtype: .int32)
            let equal = MLXArray.zeros([width], dtype: .float32)
            let sparse = (column % 17).asType(.float32)
            let hidden = MLXArray.full([width], values: MLXArray(-Float.infinity))
            let input = stacked([equal, sparse, hidden], axis: 1).transposed(1, 0)
            check(expandedDimensions(input, axis: 1))
            let result = Qwen4TopBlocks.select(input[0].reshaped(1, 1, -1))
            #expect(result.asArray(Int32.self) == Array(Int32(0) ..< Int32(512)))
        }
    }

    @Test func oneTileCanContainAllWinners() {
        let width = 131101
        let near = (0 ..< 512).map { Float(bitPattern: Float(1).bitPattern + UInt32($0)) }
        for start in [0, 3898, width - 512] {
            var scores = [Float](repeating: 0, count: width)
            scores.replaceSubrange(start ..< start + 512, with: near)
            let order = Qwen4TopBlocks.select(MLXArray(scores).reshaped(1, 1, -1))
            #expect(order.asArray(Int.self) == Array((start ..< start + 512).reversed()))
        }
    }

    @Test func negativeScoresAndNonfiniteValues() {
        let values: [Float] = [.infinity, 3, 0, -0.0, -1, -.infinity, .nan]
        let scores = MLXArray(
            (0 ..< 4103).map { i in
                i < 407 ? values[i % values.count] : Float.nan
            })
        check(scores.reshaped(1, 1, -1))
    }
}
