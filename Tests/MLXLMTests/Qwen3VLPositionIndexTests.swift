import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

struct Qwen3VLPositionIndexTests {
    private func indices(
        _ ids: MLXArray, images: [THW]? = nil, videos: [THW]? = nil,
        mask: MLXArray? = nil, offset: Int = 0
    ) -> (MLXArray, MLXArray) {
        Qwen3VLLanguage.getRopeIndex(
            inputIds: ids, imageGridTHW: images, videoGridTHW: videos,
            spatialMergeSize: 2, imageTokenId: 4, videoTokenId: 3, visionStartTokenId: 1,
            attentionMask: mask, positionOffset: offset)
    }

    @Test func wideImageAndTallVideoShareAnAnchor() {
        let tokens = MLXArray([
            9, 1, 4, 4, 4, 4, 4, 4, 2,
            7, 1, 3, 3, 3, 3, 3, 3, 2,
            8, 1, 3, 3, 3, 3, 3, 3,
        ]).reshaped(1, -1)
        let (positions, deltas) = indices(
            tokens, images: [THW(1, 4, 6)], videos: [THW(2, 6, 4)], offset: 11)
        #expect(positions.shape == [3, 1, 26])
        #expect(positions.dtype == .int32)
        #expect(
            positions.asArray(Int32.self) == [
                11, 12, 13, 13, 13, 13, 13, 13, 16, 17, 18, 19, 19, 19, 19, 19, 19, 22, 23, 24, 25,
                25, 25, 25, 25, 25,
                11, 12, 13, 13, 13, 14, 14, 14, 16, 17, 18, 19, 19, 20, 20, 21, 21, 22, 23, 24, 25,
                25, 26, 26, 27, 27,
                11, 12, 13, 14, 15, 13, 14, 15, 16, 17, 18, 19, 20, 19, 20, 19, 20, 22, 23, 24, 25,
                26, 25, 26, 25, 26,
            ])
        #expect(deltas.asArray(Int32.self) == [2])
    }

    @Test func maskedMarkersDoNotConsumeAnotherRowsGrid() {
        let tokens = MLXArray(
            [
                3, 4, 1, 4, 4, 4, 4, 2, 5, 0,
                9, 1, 3, 3, 3, 2, 4, 3, 1, 3,
                5, 6, 7, 8, 9, 8, 7, 6, 5, 2,
            ], [3, 10])
        let mask = MLXArray(
            [
                0, 0, 1, 1, 1, 1, 1, 1, 1, 0,
                1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            ], [3, 10])
        let (positions, deltas) = indices(
            tokens, images: [THW(1, 4, 4)], videos: [THW(1, 6, 2)], mask: mask, offset: 5)
        #expect(positions.shape == [3, 3, 10])
        #expect(
            positions.asArray(Int32.self) == [
                1, 1, 7, 8, 8, 8, 8, 10, 11, 1,
                5, 6, 7, 7, 7, 10, 1, 1, 1, 1,
                5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                1, 1, 7, 8, 8, 9, 9, 10, 11, 1,
                5, 6, 7, 8, 9, 10, 1, 1, 1, 1,
                5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                1, 1, 7, 8, 9, 8, 9, 10, 11, 1,
                5, 6, 7, 7, 7, 10, 1, 1, 1, 1,
                5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            ])
        #expect(deltas.asArray(Int32.self) == [3, 5, 5])
    }

    @Test func longVideoRestartsAtTheCarriedPosition() {
        let group = [8, 1, 3, 3, 3, 3, 3, 3, 3, 3, 2]
        let groups = 384
        let ids = MLXArray(Array(repeating: group, count: groups).flatMap { $0 }).reshaped(1, -1)
        let (positions, deltas) = indices(ids, videos: [THW(groups, 4, 8)], offset: 37)
        let time = positions[0, 0].asArray(Int32.self)
        let starts = (0 ..< groups).map { time[$0 * group.count] }
        #expect(starts == (0 ..< groups).map { Int32(37 + 7 * $0) })
        #expect(deltas.asArray(Int32.self) == [Int32(37 - 4 * groups)])
    }

    @Test func textOnlyBroadcastsTheOffsetAcrossRowsAndAxes() {
        let (positions, deltas) = indices(MLXArray.zeros([2, 3], dtype: .int32), offset: 17)
        #expect(positions.shape == [3, 2, 3])
        #expect(
            positions.asArray(Int32.self)
                == Array(repeating: [17, 18, 19], count: 6).flatMap { $0 })
        #expect(deltas.asArray(Int32.self) == [17, 17])
    }
}
