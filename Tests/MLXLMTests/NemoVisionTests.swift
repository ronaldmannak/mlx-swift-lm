import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM
@testable import MLXVLM

struct NemoVisionTests {
    @Test func expandsRectangularImagesInOrder() throws {
        let frames = try [CGSize(width: 29, height: 28), CGSize(width: 10, height: 51)].map(
            NemoImageProcessor.grid)
        let ids = try NemoImageProcessor.expand([1, 10, 5, 10, 7], frames: frames)
        #expect(ids == [1, 10, 10, 13, 5, 10, 12, 10, 13, 7])
        #expect(try NemoImageProcessor.grid(CGSize(width: 2400, height: 1600)).w == 1540)
        #expect(throws: VLMError.self) { try NemoImageProcessor.expand([10], frames: frames) }
        #expect(throws: VLMError.self) { try NemoImageProcessor.grid(.zero) }
    }

    @Test func refusesVideoByName() async throws {
        let tokenizer = ReasoningOnlyTokenizer()
        let processor = NemoImageProcessor(
            tokenizer: tokenizer,
            text: LLMUserInputProcessor(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator()))
        let error = await #expect(throws: VLMError.self) {
            try await processor.prepare(
                input: UserInput(prompt: "What happens?", videos: [.frames([])]))
        }
        #expect(error?.errorDescription?.contains("not video or audio") == true)
    }

    @Test func projectedRowsSurviveChunkingAndBatching() throws {
        let model = try NemoChonkTests.makeModel()
        let tokens = MLXArray([Int32(3), 10, 10, 4, 5]).reshaped(1, 5)
        let features = MLXArray.ones([2, model.imageFeatureWidth])
        let image = TensorParallelImageInput(features: features, indices: [1, 2], positions: nil)
        let a = try model.newCache(parameters: nil)
        let b = try model.newCache(parameters: nil)
        let expected = model.imageLogits(tokens: tokens, input: image, cache: a)
        for range in [0 ..< 2, 2 ..< 4, 4 ..< 5] {
            let output = model.imageLogits(
                tokens: tokens[0..., range], input: image.slice(range), cache: b)
            if range.lowerBound == 4 {
                #expect(abs(output - expected[0..., (-1)..., 0...]).max().item(Float.self) < 0.01)
            }
        }
        let text = try model.newCache(parameters: nil)
        eval(model(tokens[0..., ..<3], cache: text))
        let batch = try a.indices.map { try mergeCaches([b[$0], text[$0]]) }
        let next = MLXArray([Int32(4)]).reshaped(1, 1)
        let both = model(concatenated([next, next]), cache: batch)
        let separate = concatenated([model(next, cache: a), model(next, cache: text)])
        #expect(abs(both - separate).max().item(Float.self) < 0.01)
    }

    @Test func localImageEncoder() throws {
        guard let path = ProcessInfo.processInfo.environment["NEMO_VISION"] else { return }
        let directory = URL(fileURLWithPath: path)
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let width = try NemoChonkModel.parseConfig(config).hiddenSize
        #expect(throws: VLMError.self) {
            try NemoVision(directory: directory, width: width == 3072 ? 5632 : 3072)
        }
        let tower = try NemoVision(directory: directory, width: width)
        let key = "vision_tower.patch_conv.weight"
        let conv = MLXArray.zeros([2048, 3, 14, 14])
        let converted = tower.sanitize(weights: [key: conv])
        #expect(converted[key]?.shape == [2048, 14, 14, 3])
        #expect(tower.sanitize(weights: converted)[key]?.shape == [2048, 14, 14, 3])
        let wrapped = ProjectedVisionModel(
            try NemoChonkTests.makeModel(), vision: tower, encode: tower.encode)
        #expect(wrapped.parameters().flattened().contains { $0.0 == "vision." + key })
        let frame = THW(1, 56, 84)
        let ids = try NemoImageProcessor.expand([1, 10, 5], frames: [frame])
        let pixels = MLXArray.ones([56 * 84, 3])
        let input = LMInput(
            text: .init(tokens: MLXArray(ids)), image: .init(pixels: pixels, frames: [frame]))
        let result = try tower.encode(input)
        #expect(result.features.shape == [6, width])
        #expect(result.indices == [1, 2, 3, 5, 6, 7])
        #expect(abs(result.features).max().item(Float.self).isFinite)
        #expect(abs(result.features).max().item(Float.self) > 0)
    }
}
