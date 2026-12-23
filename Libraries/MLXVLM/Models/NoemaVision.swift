// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Normalize the two media kinds before entering the image batch and cluster transport.
/// Each temporal group of a video has its own grid, in the original order.
struct NoemaProcessor: UserInputProcessor {
    let text: any UserInputProcessor
    let visual: Qwen3VLProcessor

    func prepare(input: UserInput) async throws -> LMInput {
        guard input.audios.isEmpty, input.images.isEmpty || input.videos.isEmpty else {
            throw VLMError.processing("Use either images or video in a Noema prompt")
        }
        if input.images.isEmpty && input.videos.isEmpty {
            return try await text.prepare(input: input)
        }
        let prepared = try await visual.prepare(input: input)
        guard let video = prepared.video else { return prepared }
        let ids = prepared.text.tokens.asArray(Int.self).map { $0 == 248057 ? 248056 : $0 }
        return LMInput(
            text: .init(tokens: MLXArray(ids)),
            image: .init(
                pixels: video.pixels, frames: video.frames.map(QwenVL.temporalGroups)))
    }
}

final class NoemaVision {
    private struct Configuration: Decodable {
        let vision_config: Qwen3VLConfiguration.VisionConfiguration
        let image_token_id, video_token_id, vision_start_token_id, vision_end_token_id: Int
    }
    let tower: Qwen3VLVision.VisionModel
    let processor: Qwen3VLProcessorConfiguration

    init(directory: URL) throws {
        let config = try JSONDecoder().decode(
            Configuration.self,
            from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let v = config.vision_config
        guard v.depth == 27, v.hiddenSize == 1152, v.outHiddenSize == 5120, v.patchSize == 16,
            v.spatialMergeSize == 2, v.temporalPatchSize == 2, v.inChannels == 3,
            v.numHeads == 16, v.intermediateSize == 4304, v.numPositionEmbeddings == 2304,
            v.deepstackVisualIndexes.isEmpty, config.image_token_id == 248056,
            config.video_token_id == 248057,
            config.vision_start_token_id == 248053, config.vision_end_token_id == 248054
        else { throw VLMError.processing("Incompatible Noema vision component") }
        processor = Qwen3VLProcessorConfiguration(qwen35VisionConfiguration: v)
        tower = Qwen3VLVision.VisionModel(v)
        let weights = try loadArrays(url: directory.appendingPathComponent("vision.safetensors"))
        let sanitized = tower.sanitize(weights: weights)
        try tower.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        tower.train(false)
        eval(tower)
    }

    /// Shift all three axes together so the following text starts at cache.offset.
    /// Relative distances stay intact even when two rows have different image sizes.
    static func layout(ids: [Int], frames: [THW], patches: Int) throws -> ([Int], MLXArray) {
        let invalid = VLMError.processing("Noema media grid does not match its placeholders")
        var positions = [Int32]()
        var indices = [Int]()
        var offset = 0
        var index = 0
        var frameIndex = 0
        guard !frames.isEmpty, ids.count <= Int(Int32.max) else { throw invalid }
        while index < ids.count {
            guard ids[index] == 248056 else {
                positions += repeatElement(Int32(offset), count: 3)
                offset += 1
                index += 1
                continue
            }
            guard frameIndex < frames.count, index > 0, ids[index - 1] == 248053 else {
                throw invalid
            }
            let frame = frames[frameIndex]
            frameIndex += 1
            guard frame.t > 0, frame.h >= 2, frame.w >= 2, frame.h % 2 == 0, frame.w % 2 == 0,
                frame.t <= (patches - indices.count * 4) / frame.h / frame.w
            else { throw invalid }
            let rows = frame.h / 2
            let cols = frame.w / 2
            for t in 0 ..< frame.t {
                for y in 0 ..< rows {
                    for x in 0 ..< cols {
                        guard index < ids.count, ids[index] == 248056 else { throw invalid }
                        positions += [Int32(offset + t), Int32(offset + y), Int32(offset + x)]
                        indices.append(index)
                        index += 1
                    }
                }
            }
            guard index < ids.count, ids[index] == 248054 else { throw invalid }
            offset += max(frame.t, rows, cols)
        }
        guard frameIndex == frames.count, patches == indices.count * 4 else { throw invalid }
        let shift = Int32(ids.count - offset)
        return (indices, MLXArray(positions.map { $0 + shift }).reshaped(-1, 3))
    }

    func encode(_ input: LMInput) throws -> TensorParallelImageInput {
        guard let image = input.image, let frames = image.frames,
            image.pixels.ndim == 2, image.pixels.dim(1) == 1536
        else { throw VLMError.processing("Expected Noema patch rows") }
        let (indices, positions) = try Self.layout(
            ids: input.text.tokens.asArray(Int.self), frames: frames, patches: image.pixels.dim(0))
        let features = tower(
            image.pixels.asType(tower.patchEmbed.proj.weight.dtype), gridTHW: frames
        ).0
        guard features.shape == [indices.count, 5120] else {
            throw VLMError.processing("Invalid Noema features")
        }
        eval(features)
        return .init(features: features, indices: indices, positions: positions)
    }
}

extension ModelContext {
    public mutating func enableNoemaVision(directory: URL) throws {
        guard let decoder = model as? SabiNoemaModel, decoder.imageFeatureWidth == 5120,
            tokenizer.convertTokenToId("<|image_pad|>") == 248056,
            tokenizer.convertTokenToId("<|video_pad|>") == 248057
        else { throw VLMError.processing("Expected Noema 1.5 vision vocabulary") }
        let vision = try NoemaVision(directory: directory)
        model = ProjectedVisionModel(decoder, vision: vision.tower, encode: vision.encode)
        processor = NoemaProcessor(
            text: processor, visual: Qwen3VLProcessor(vision.processor, tokenizer: tokenizer))
    }
}
