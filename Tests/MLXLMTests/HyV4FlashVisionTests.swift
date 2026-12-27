// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

@Suite(.serialized)
struct HyV4FlashVisionTests {
    typealias Processor = HyV4FlashProcessor

    @Test func patchOrderAndSizing() throws {
        let square = try Processor.imageGrid(CGSize(width: 12, height: 12))
        #expect(square.values == (1, 4, 4))
        let wide = try Processor.imageGrid(CGSize(width: 4096, height: 2048))
        #expect(wide.values == (1, 90, 180))
        let clip = try Processor.videoGrid(CGSize(width: 1920, height: 1080), frames: 120)
        #expect(clip.values == (120, 32, 60))
        #expect(try Processor.tokenCount(clip, video: true) == 59_520)
        #expect(throws: VLMError.self) {
            try Processor.imageGrid(CGSize(width: CGFloat.infinity, height: 50))
        }
        #expect(throws: VLMError.self) {
            try Processor.tokenCount(THW(Int.max, Int.max, 2), video: true)
        }
        try Device.withDefaultDevice(.cpu) {
            let x = MLXArray(0 ..< 3 * 32 * 64).asType(.float32).reshaped(1, 3, 32, 64)
            let (patches, grid) = try Processor.patchify([x])
            #expect(grid.values == (1, 2, 4))
            #expect(patches.shape == [8, 768])
            #expect(patches[0..., 0].asArray(Int.self) == [0, 16, 32, 48, 1024, 1040, 1056, 1072])
            #expect(patches[0, 256].item(Int.self) == 2048)
        }
    }

    @Test func mixedPromptAndMalformedMedia() throws {
        let image = THW(1, 4, 2)
        let video = THW(2, 2, 4)
        let prompt = [1, 120122, 120124, 120123, 120118, 120120, 120119, 2]
        let ids = try Processor.expand(prompt, images: [image], videos: [video])
        #expect(
            ids == [
                1, 120122, 120124, 120124, 120124, 120124, 120124, 120124, 120123,
                120118, 120120, 120120, 120120, 120120, 120119, 2,
            ])
        let layout = try HyV4FlashVisionModel.layout(ids: ids, images: [image], videos: [video])
        #expect(layout.indices == [2, 3, 4, 5, 6, 7, 10, 11, 12, 13])
        #expect(layout.frames.map(\.video) == [true, false])
        #expect(
            layout.positions == [
                0, 0, 0, 1, 1, 1,
                2, 2, 2, 2, 2, 3, 2, 2, 4,
                5, 5, 5, 5, 5, 6, 5, 5, 7,
                8, 8, 8, 9, 9, 9,
                10, 10, 10, 10, 10, 11,
                10, 11, 10, 10, 11, 11,
                12, 12, 12, 13, 13, 13,
            ])
        #expect(throws: VLMError.self) {
            try Processor.expand(prompt, images: [image], videos: [])
        }
        #expect(throws: VLMError.self) {
            try Processor.expand([120120], images: [image], videos: [])
        }
        #expect(throws: VLMError.self) {
            try HyV4FlashVisionModel.layout(ids: prompt, images: [image], videos: [video])
        }
        #expect(throws: VLMError.self) {
            try HyV4FlashVisionModel.layout(ids: ids, images: [THW(1, 3, 2)], videos: [video])
        }
    }

    @Test func interleavesFrequencyAxesAndRotatesAdjacentPairs() {
        Device.withDefaultDevice(.cpu) {
            let positions = MLXArray([1, 2, 3]).reshaped(1, 1, 3)
            let rotation = HyV4FlashRotation(positions: positions, width: 64, theta: 1)
            let values = MLXArray(Array(repeating: [Float(1), 0], count: 32).flatMap { $0 })
            let result = rotation(values.reshaped(1, 1, 1, 64)).asArray(Float.self)
            for i in 0 ..< 32 {
                let angle = Float(i < 30 ? i % 3 + 1 : 1)
                #expect(abs(result[2 * i] - cos(angle)) < 1e-6)
                #expect(abs(result[2 * i + 1] - sin(angle)) < 1e-6)
            }
        }
    }

    @Test func releasedRotaryHeadShapes() {
        Device.withDefaultDevice(.cpu) {
            let positions = MLXArray(0 ..< 66).reshaped(1, 22, 3)
            // Shared keys, compressed indexer, sparse attention and sliding attention.
            for heads in [1, 16, 32, 64] {
                let theta: Float = heads == 64 ? 1e4 : 1e7
                let rotation = HyV4FlashRotation(positions: positions, width: 64, theta: theta)
                let input = MLXArray.ones([1, heads, 22, 64])
                let output = rotation(input)
                #expect(output.shape == input.shape)
                let expected = cos(Float(63)) - sin(Float(63))
                let last = output[0, heads - 1, 21, 0].item(Float.self)
                #expect(abs(last - expected) < 1e-5)
            }
        }
    }

    @Test func towerMappingAndLearnedNewlines() throws {
        try Device.withDefaultDevice(.cpu) {
            let tower = HyV4FlashVision(
                width: 8, hiddenSize: 8, intermediateSize: 16, layers: 1, heads: 1, edge: 4)
            let weights = try tower.sanitize(weights: [
                "vit.embeddings.patch_embedding.weight": MLXArray.zeros([8, 3, 16, 16]),
                "vit.layers.0.self_attn.o_proj.weight": MLXArray.zeros([8, 8]),
                "vit.perceive.proj.0.weight": MLXArray.zeros([32, 8, 2, 2]),
                "vit.perceive.proj.2.weight": MLXArray.zeros([8, 32, 1, 1]),
                "vit.perceive.image_newline": MLXArray.ones([8]) * Float(5),
            ])
            #expect(weights["embeddings.patch_embedding.weight"]?.shape == [8, 768])
            #expect(weights["layers.0.self_attn.out_proj.weight"]?.shape == [8, 8])
            #expect(weights["perceive.merge.weight"]?.shape == [32, 32])
            #expect(weights["perceive.output.weight"]?.shape == [8, 32])
            try tower.update(
                parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys])
            let features = tower.encode(MLXArray.zeros([24, 768]), frame: THW(1, 4, 6))
            #expect(features.shape == [8, 8])
            for index in [3, 7] {
                #expect(features[index].asArray(Float.self) == Array(repeating: 5, count: 8))
            }
            let grid = MLXArray(0 ..< 16).reshaped(4, 4, 1)
            let resized = HyV4FlashVision.interpolate(grid, frame: THW(1, 2, 2))
            let expected: [Float] = [2.261905, 4.166667, 9.880952, 11.785714]
            #expect(abs(resized.reshaped(-1) - MLXArray(expected)).max().item(Float.self) < 1e-5)
        }
    }
}
