import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

struct NoemaVisionTests {
    @Test func positionsJoinOrdinaryDecode() throws {
        let ids = [1, 248053] + Array(repeating: 248056, count: 4) + [248054, 5]
        let (indices, positions) = try NoemaVision.layout(
            ids: ids, frames: [THW(1, 4, 4)], patches: 16)
        #expect(indices == [2, 3, 4, 5])
        #expect(positions[2].asArray(Int.self) == [4, 4, 4])
        #expect(positions[5].asArray(Int.self) == [4, 5, 5])
        #expect(positions[7].asArray(Int.self) == [7, 7, 7])
        let data = TensorParallelImageInput(
            features: .ones([4, 8]), indices: indices, positions: positions)
        let warm = data.slice(4 ..< 8).afterPrefix(17)
        #expect(warm.indices == [0, 1])
        #expect(warm.positions?[3].asArray(Int.self) == [24, 24, 24])
        let (_, video) = try NoemaVision.layout(ids: ids, frames: [THW(2, 2, 4)], patches: 16)
        #expect(video[5].asArray(Int.self) == [5, 4, 5])
        #expect(throws: VLMError.self) {
            try NoemaVision.layout(ids: ids, frames: [THW(1, 2, 4)], patches: 16)
        }
    }

    @Test func localNoemaVision() throws {
        guard let path = ProcessInfo.processInfo.environment["NOEMA_VISION"] else { return }
        let vision = try NoemaVision(directory: URL(fileURLWithPath: path))
        let ids = [1, 248053] + Array(repeating: 248056, count: 4) + [248054, 5]
        for frame in [THW(1, 4, 4), THW(2, 2, 4)] {
            let input = LMInput(
                text: .init(tokens: MLXArray(ids)),
                image: .init(pixels: MLXArray.ones([16, 1536]), frames: [frame]))
            let result = try vision.encode(input)
            #expect(result.features.shape == [4, 5120])
            #expect(abs(result.features).max().item(Float.self).isFinite)
        }
    }
}
