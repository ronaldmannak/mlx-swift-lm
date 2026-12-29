import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

struct MultimodalTokenRowsTests {
    private enum Mismatch: Error, Equatable {
        case count(prompt: Int, features: Int)
    }

    @Test(arguments: [DType.bfloat16, .float16, .float32])
    func interleavedMediaAcrossBatch(_ dtype: DType) throws {
        let ids = MLXArray([0, 9, 1, 8, 8, 2, 9, 3], [2, 4])
        let selected = MultimodalTokenRows(mask: (ids .== 8) .|| (ids .== 9))
        let indices = try #require(selected.indices)
        #expect(indices.asArray(Int32.self) == [1, 3, 4, 6])

        let original = MLXArray(0 ..< 16).reshaped(2, 4, 2).asType(dtype)
        let features = MLXArray(16 ..< 24).reshaped(4, 2).asType(.float32)
        let merged = try selected.replacing(original, with: features, mismatch: Mismatch.count)
        #expect(merged.shape == original.shape)
        #expect(merged.dtype == dtype)
        #expect(
            merged.asArray(Int32.self) == [
                0, 1, 16, 17, 4, 5, 18, 19, 20, 21, 10, 11, 22, 23, 14, 15,
            ])
        #expect(original.asArray(Int32.self) == Array(Int32(0) ..< 16))
    }

    @Test func videoTurnBeforeImageTurn() throws {
        let rows = try Qwen3VLMoE.visualRows(
            inputIds: MLXArray([0, 9, 0, 8], [1, 4]), imageToken: 8, videoToken: 9,
            imageFrames: [THW(1, 2, 2)], videoFrames: [THW(1, 2, 2)], mergeSize: 2)
        let features = MLXArray([81, 82, 91, 92], [2, 2])
        let text = MLXArray.zeros([1, 4, 2])
        let result = try rows.replacing(text, with: features, mismatch: Mismatch.count)
        #expect(result.asArray(Int32.self) == [0, 0, 91, 92, 0, 0, 81, 82])

        let hidden = MLXArray(0 ..< 8).reshaped(1, 4, 2)
        let deepstack = rows.adding(features, to: hidden)
        #expect(deepstack.asArray(Int32.self) == [0, 1, 93, 95, 4, 5, 87, 89])
    }

    @Test func groupedFeaturesKeepOrderWithinEachModality() throws {
        let rows = try Qwen3VLMoE.visualRows(
            inputIds: MLXArray([8, 9, 0, 9, 8, 8, 0, 9], [2, 4]), imageToken: 8, videoToken: 9,
            imageFrames: [THW(1, 2, 2), THW(1, 4, 2)],
            videoFrames: [THW(2, 2, 2), THW(1, 2, 2)], mergeSize: 2)
        let indices = try #require(rows.indices)
        #expect(indices.asArray(Int32.self) == [0, 4, 5, 1, 3, 7])
    }

    @Test(arguments: [[8, 8], [9, 9]])
    func matchingTotalsCannotHideAnIncorrectModality(_ ids: [Int]) {
        #expect(throws: (any Error).self) {
            try Qwen3VLMoE.visualRows(
                inputIds: MLXArray(ids), imageToken: 8, videoToken: 9,
                imageFrames: [THW(1, 2, 2)], videoFrames: [THW(1, 2, 2)], mergeSize: 2)
        }
    }

    @Test func videoUsesOnlyTheLeadingRowsOfEachFrame() throws {
        let original = MLXArray.zeros([1, 6, 2])
        let mask = MLXArray([true, true, false, true, false, true], [1, 6])
        let frames = MLXArray(1 ... 12).reshaped(2, 3, 2)
        let merged = try MultimodalTokenRows(mask: mask).replacing(
            original, with: frames[0..., ..<2, 0...], mismatch: Mismatch.count)
        #expect(merged.asArray(Int32.self) == [1, 2, 3, 4, 0, 0, 7, 8, 0, 0, 9, 10])
    }

    @Test func singleRowAndEmptyMask() throws {
        let embeddings = MLXArray([1, 2, 3, 4], [2, 2])
        let selected = MultimodalTokenRows(mask: MLXArray([false, true]))
        let merged = try selected.replacing(
            embeddings, with: MLXArray([5, 6], [1, 2]), mismatch: Mismatch.count)
        #expect(merged.asArray(Int32.self) == [1, 2, 5, 6])
        let empty = MultimodalTokenRows(mask: MLXArray([false, false]))
        #expect(empty.indices == nil)
        let unchanged = try empty.replacing(
            embeddings, with: MLXArray.zeros([0, 2]), mismatch: Mismatch.count)
        #expect(unchanged === embeddings)
        #expect(throws: Mismatch.count(prompt: 0, features: 1)) {
            try empty.replacing(embeddings, with: MLXArray.zeros([1, 2]), mismatch: Mismatch.count)
        }
    }

    @Test(arguments: [[1, 3], [3, 3], [3, 2]])
    func rejectsInvalidFeatureShapes(_ shape: [Int]) {
        let mask = MultimodalTokenRows(mask: MLXArray([true, false, true]))
        #expect(throws: Mismatch.count(prompt: 2, features: shape[0])) {
            try mask.replacing(
                MLXArray.zeros([1, 3, 3]), with: MLXArray.zeros(shape), mismatch: Mismatch.count)
        }
    }
}
