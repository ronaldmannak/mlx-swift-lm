// Copyright © 2026 PicoMLX

import CoreImage
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

struct NemoImageProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let text: any UserInputProcessor

    static func grid(_ size: CGSize) throws -> THW {
        guard size.width.isFinite, size.height.isFinite, size.width > 0, size.height > 0 else {
            throw VLMError.processing("Invalid Mistral image dimensions")
        }
        let scale = min(1, 1540 / max(size.width, size.height))
        func edge(_ x: CGFloat) -> Int { min(55, max(1, Int(ceil(x * scale / 28)))) * 28 }
        return THW(1, edge(size.height), edge(size.width))
    }

    static func expand(_ ids: [Int], frames: [THW]) throws -> [Int] {
        var result = [Int]()
        var index = 0
        for id in ids {
            guard id == 10 else {
                result.append(id)
                continue
            }
            guard index < frames.count else { throw VLMError.imageRequired }
            let frame = frames[index]
            guard frame.t == 1, (28 ... 1540).contains(frame.h), (28 ... 1540).contains(frame.w),
                frame.h % 28 == 0, frame.w % 28 == 0
            else {
                throw VLMError.processing("Invalid Mistral frame")
            }
            for _ in 0 ..< frame.h / 28 {
                result += repeatElement(10, count: frame.w / 28)
                result.append(12)
            }
            result[result.count - 1] = 13
            index += 1
        }
        guard index == frames.count else {
            throw VLMError.processing("Mistral image count does not match the prompt")
        }
        return result
    }

    func prepare(input: UserInput) async throws -> LMInput {
        guard input.videos.isEmpty, input.audios.isEmpty else {
            throw VLMError.processing(
                "Mistral 5 accepts images and text, not video or audio")
        }
        guard !input.images.isEmpty else { return try await text.prepare(input: input) }
        let messages = Mistral3MessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        let ids = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        var frames = [THW]()
        var pixels = [MLXArray]()
        for source in input.images {
            var image = MediaProcessing.inSRGBToneCurveSpace(try source.asCIImage())
            image = MediaProcessing.apply(image, processing: input.processing)
            let frame = try Self.grid(image.extent.size)
            image = MediaProcessing.resampleBicubic(
                image, to: CGSize(width: frame.w, height: frame.h))
            image = MediaProcessing.normalize(
                image, mean: (0.48145466, 0.4578275, 0.40821073),
                std: (0.26862954, 0.26130258, 0.27577711))
            frames.append(frame)
            pixels.append(MediaProcessing.asMLXArray(image).transposed(0, 2, 3, 1).reshaped(-1, 3))
        }
        let tokens = try Self.expand(ids, frames: frames)
        return LMInput(
            text: .init(tokens: MLXArray(tokens)),
            image: .init(pixels: concatenated(pixels), frames: frames))
    }
}

private final class NemoMerger: Module {
    @ModuleInfo(key: "merging_layer") var merge = Linear(8192, 2048, bias: false)
}

private final class NemoProjector: Module {
    let norm = RMSNorm(dimensions: 2048, eps: 1e-5)
    @ModuleInfo(key: "patch_merger") var merger = NemoMerger()
    @ModuleInfo(key: "linear_1") var first: Linear
    @ModuleInfo(key: "linear_2") var second: Linear

    init(width: Int) {
        _first.wrappedValue = Linear(2048, width, bias: false)
        _second.wrappedValue = Linear(width, width, bias: false)
    }

    func project(_ features: MLXArray, _ frame: THW) -> MLXArray {
        let rows = frame.h / 28
        let columns = frame.w / 28
        let grid = norm(features).reshaped(rows, 2, columns, 2, 2048)
        let patches = grid.transposed(0, 2, 4, 1, 3).reshaped(-1, 8192)
        return second(geluApproximate(first(merger.merge(patches))))
    }
}

final class NemoVision: Module, BaseLanguageModel {
    @ModuleInfo(key: "vision_tower") private var encoder: PixtralVision.PixtralVisionModelInner
    @ModuleInfo(key: "multi_modal_projector") private var projector: NemoProjector

    private struct Config: Decodable {
        struct Text: Decodable { let hidden_size: Int }
        let text_config: Text
        let vision_config: PixtralVisionConfiguration
        let projector_gelu_tanh_approximate, add_pre_mm_projector_layer_norm: Bool
        let spatial_merge_size, image_token_index, image_break_token_id, image_end_token_id: Int
    }

    init(directory: URL, width: Int) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Config.self, from: data)
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let v = config.vision_config
        guard v.modelType == "pixtral", v.hiddenSize == 2048, v.numHiddenLayers == 30,
            v.numAttentionHeads == 16, v.headDim == 128, v.imageSize == 1540, v.numChannels == 3,
            v.intermediateSize == 6144, v.patchSize == 14, config.spatial_merge_size == 2,
            config.image_token_index == 10, config.image_break_token_id == 12,
            config.image_end_token_id == 13, config.projector_gelu_tanh_approximate,
            config.add_pre_mm_projector_layer_norm, width == config.text_config.hidden_size,
            width == 3072 || width == 5632
        else {
            throw VLMError.processing("Incompatible Mistral 5 vision configuration")
        }
        _encoder.wrappedValue = .init(v)
        _projector.wrappedValue = .init(width: width)
        super.init()
        try loadCheckpointComponent(
            self, from: directory, namespaces: ["vision_tower", "multi_modal_projector"],
            quantization: base.perLayerQuantization)
        train(false)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let key = "vision_tower.patch_conv.weight"
        guard let conv = weights[key], conv.shape == [2048, 3, 14, 14] else { return weights }
        var result = weights
        result[key] = conv.transposed(0, 2, 3, 1)
        return result
    }

    func encode(_ input: LMInput) throws -> TensorParallelImageInput {
        guard let image = input.image, let frames = image.frames, !frames.isEmpty,
            image.pixels.ndim == 2, image.pixels.dim(1) == 3,
            frames.allSatisfy({
                $0.t == 1 && (28 ... 1540).contains($0.h) && (28 ... 1540).contains($0.w)
                    && $0.h % 28 == 0 && $0.w % 28 == 0
            })
        else { throw VLMError.processing("Invalid Mistral image grid") }
        let ids = input.text.tokens.asArray(Int.self)
        let indices = ids.indices.filter { ids[$0] == 10 }
        let total = frames.reduce(0) { $0 + $1.h * $1.w }
        guard image.pixels.dim(0) == total, indices.count == total / (28 * 28) else {
            throw VLMError.processing("Mistral image grid does not match the prompt")
        }
        var start = 0
        let features = frames.map { frame in
            let end = start + frame.h * frame.w
            let x = image.pixels[start ..< end].reshaped(1, frame.h, frame.w, 3)
            start = end
            let output = projector.project(encoder(x).0, frame)
            eval(output)
            return output
        }
        return .init(features: concatenated(features), indices: indices, positions: nil)
    }
}

extension ModelContext {
    /// Attach vision only to a media container. Keep the text checkpoint and its caches intact.
    public mutating func enableNemoVision(directory: URL) throws {
        guard let decoder = model as? NemoChonkModel else {
            throw VLMError.processing("Expected Mistral 5")
        }
        guard tokenizer.convertTokenToId("[IMG]") == 10,
            tokenizer.convertTokenToId("[IMG_BREAK]") == 12,
            tokenizer.convertTokenToId("[IMG_END]") == 13
        else {
            throw VLMError.processing("Incompatible Mistral image token IDs")
        }
        let tower = try NemoVision(directory: directory, width: decoder.imageFeatureWidth)
        model = ProjectedVisionModel(decoder, vision: tower, encode: tower.encode)
        processor = NemoImageProcessor(tokenizer: tokenizer, text: processor)
    }
}
