import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Optional image path for NVIDIA's BF16 Nemotron 3.5 Embed 1B checkpoint.
/// Load once from the same directory as the MLXEmbedders text container.
public final class Nemotron35Vision: Module, BaseLanguageModel {
    @ModuleInfo(key: "vision_tower") private var tower: PixtralVision.PixtralVisionModelInner
    @ModuleInfo(key: "multi_modal_projector") private var projector: Mistral3MultiModalProjector

    public var excludedCheckpointNamespaces: [String] { ["language_model"] }

    private init(_ config: Mistral3VLMConfiguration) {
        _tower.wrappedValue = PixtralVision.PixtralVisionModelInner(config.visionConfig)
        _projector.wrappedValue = Mistral3MultiModalProjector(config)
        super.init()
    }

    public static func load(from directory: URL) async throws -> Nemotron35Vision {
        struct Retrieval: Decodable {
            let is_causal: Bool
            let pooling: String
            let text_config: Text
            struct Text: Decodable { let is_causal: Bool }
        }
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let decoder = JSONDecoder.json5()
        let config = try decoder.decode(Mistral3VLMConfiguration.self, from: data)
        let retrieval = try decoder.decode(Retrieval.self, from: data)
        let vision = config.visionConfig
        guard !retrieval.is_causal, !retrieval.text_config.is_causal, retrieval.pooling == "avg",
            config.modelType == "mistral3", config.textConfig.modelType == "ministral3",
            config.textConfig.hiddenSize == 2048, config.imageTokenIndex == 10,
            config.spatialMergeSize == 2, config.visionFeatureLayer == -1,
            vision.modelType == "pixtral", vision.patchSize == 14, vision.imageSize == 1540,
            vision.numChannels == 3, vision.hiddenSize == 1024, vision.headDim == 64,
            vision.numAttentionHeads == 16, vision.numHiddenLayers == 24
        else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "Expected Nemotron 3.5 Embed 1B"))
        }
        let model = Nemotron35Vision(config)
        try await loadWeights(modelDirectory: directory, model: model)
        return model
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = weights.filter { !$0.key.hasPrefix("language_model.") }
        let key = "vision_tower.patch_conv.weight"
        if let conv = result[key], conv.shape == [1024, 3, 14, 14] {
            result[key] = conv.transposed(0, 2, 3, 1)
        }
        return result
    }

    /// Pixtral rounds up to whole 2-by-2 groups of 14-pixel patches after resizing.
    static func grid(height: Int, width: Int) -> (rows: Int, columns: Int) {
        let scale = max(1, Double(max(height, width)) / 1120)
        func cells(_ length: Int) -> Int {
            max(1, (Int(Double(length) / scale) + 27) / 28)
        }
        return (cells(height), cells(width))
    }

    /// Returns [rows, columns, 2048] for EmbedderModelContext.nemotron35Document.
    public func features(for image: UserInput.Image) throws -> MLXArray {
        let input = try EmbeddingGemma2ImageProcessor.prepared(image.asCIImage())
        let grid = Self.grid(
            height: Int(input.extent.height.rounded()), width: Int(input.extent.width.rounded()))
        let height = grid.rows * 28
        let width = grid.columns * 28
        let pixels = EmbeddingGemma2ImageProcessor.pixels(input, height: height, width: width)
            .transposed(0, 2, 3, 1)
        let mean = MLXArray([Float(0.48145466), 0.4578275, 0.40821073])
        let std = MLXArray([Float(0.26862954), 0.26130258, 0.27577711])
        let hidden = tower((pixels - mean) / std).0
        return projector(hidden, imageSizes: [(height, width)])
            .reshaped(grid.rows, grid.columns, 2048)
    }
}
