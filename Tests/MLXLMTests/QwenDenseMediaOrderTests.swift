import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

struct QwenDenseMediaOrderTests {
    @Test func videoBeforeImageAcrossTurns() throws {
        let rows = try Qwen3VL.VisualRows(
            inputIds: MLXArray([0, 9, 0, 8], [1, 4]), imageToken: 8, videoToken: 9,
            imageFrames: [THW(1, 2, 2)], videoFrames: [THW(1, 2, 2)], mergeSize: 2)
        let text = MLXArray.zeros([1, 4, 2])
        let imageThenVideo = MLXArray([81, 82, 91, 92], [2, 2]).asType(.float32)
        let merged = try rows.replacing(text, with: imageThenVideo)
        #expect(rows.indices == [1, 3])
        #expect(merged.asArray(Int32.self) == [0, 0, 91, 92, 0, 0, 81, 82])
        let deepstack = try rows.ordered(imageThenVideo + 10, like: text)
        #expect(deepstack.asArray(Int32.self) == [101, 102, 91, 92])
    }

    @Test func deepStackAddsOnlyToTheSelectedBatchRows() throws {
        let rows = try Qwen3VL.VisualRows(
            inputIds: MLXArray([0, 9, 8, 0], [2, 2]), imageToken: 8, videoToken: 9,
            imageFrames: [THW(1, 2, 2)], videoFrames: [THW(1, 2, 2)], mergeSize: 2)
        let hidden = MLXArray(0 ..< 8).reshaped(2, 2, 2).asType(.float32)
        let features = try rows.ordered(MLXArray([81, 82, 91, 92], [2, 2]), like: hidden)
        let output = Qwen3VLLanguage.Model.applyDeepstack(
            hiddenStates: hidden, visualIndices: MLXArray(rows.indices.map(UInt32.init)),
            visualEmbeds: features)
        #expect(output.shape == hidden.shape)
        #expect(output.asArray(Int32.self) == [0, 1, 93, 95, 85, 87, 6, 7])
    }

    @Test func mixedVideoGroupsKeepTheirOwnTimeOrder() throws {
        let rows = try Qwen3VL.VisualRows(
            inputIds: MLXArray([8, 9, 0, 9, 8, 8, 0, 9]), imageToken: 8, videoToken: 9,
            imageFrames: [THW(1, 2, 2), THW(1, 2, 4)],
            videoFrames: [THW(2, 2, 2), THW(1, 2, 2)], mergeSize: 2)
        let features = MLXArray([81, 82, 83, 91, 92, 93], [6, 1])
        let ordered = try rows.ordered(features, like: .zeros([1, 8, 1]))
        #expect(rows.indices == [0, 1, 3, 4, 5, 7])
        #expect(ordered.asArray(Int32.self) == [81, 91, 92, 82, 83, 93])
    }

    @Test(arguments: [[8, 8], [9, 9]])
    func rejectsMismatchedModalitiesWithEqualTotal(_ ids: [Int]) {
        #expect(throws: (any Error).self) {
            try Qwen3VL.VisualRows(
                inputIds: MLXArray(ids), imageToken: 8, videoToken: 9,
                imageFrames: [THW(1, 2, 2)], videoFrames: [THW(1, 2, 2)], mergeSize: 2)
        }
    }
}
