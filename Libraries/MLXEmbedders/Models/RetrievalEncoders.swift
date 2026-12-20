import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Bidirectional Ministral3 encoder for Nemotron 3 and 3.5 Embed.
final class NemotronEncoder: Module, EmbeddingModel {
    let model: Mistral3TextModelInner
    let vocabularySize: Int
    var poolingStrategy: Pooling.Strategy? { .mean }

    let multimodal: Bool
    var maxPositionEmbeddings: Int? { multimodal ? 32_768 : nil }
    var excludedCheckpointNamespaces: [String] {
        multimodal ? ["vision_tower", "multi_modal_projector"] : []
    }

    init(data: Data, multimodal: Bool = false) throws {
        struct Config: Decodable {
            let is_causal: Bool
            let vocab_size: Int
            let model_type: String?
        }
        struct Wrapper: Decodable {
            let textConfig: Config?
            let architectures: [String]?
            let isCausal: Bool?
            let pooling: String?
            enum CodingKeys: String, CodingKey {
                case textConfig = "text_config"
                case architectures, pooling
                case isCausal = "is_causal"
            }
        }
        let decoder = JSONDecoder.json5()
        self.multimodal = multimodal
        let wrapper = try decoder.decode(Wrapper.self, from: data)
        if multimodal {
            guard wrapper.architectures == ["Mistral3Model"], wrapper.isCausal == false,
                wrapper.pooling == "avg", wrapper.textConfig?.model_type == "ministral3"
            else {
                throw DecodingError.dataCorrupted(
                    .init(codingPath: [], debugDescription: "Expected Nemotron 3.5 Embed"))
            }
        }
        let config = try wrapper.textConfig ?? decoder.decode(Config.self, from: data)
        let args = try decoder.decode(Mistral3TextConfiguration.self, from: data)
        guard !config.is_causal, args.supportsFullAttentionEncoder else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "Expected bidirectional full attention"))
        }
        vocabularySize = config.vocab_size
        model = Mistral3TextModelInner(args)
        super.init()
    }

    func callAsFunction(
        _ inputs: MLXArray, positionIds: MLXArray?, tokenTypeIds: MLXArray?,
        attentionMask: MLXArray?
    ) -> EmbeddingModelOutput {
        let mask = attentionMask ?? MLXArray.ones(like: inputs)
        let h = model.bidirectionalStates(inputs, mask: mask)
        return EmbeddingModelOutput(hiddenStates: h, pooledOutput: nil)
    }

    private static let textMapping = CheckpointNameMapping([
        .excludePrefix("lm_head"), .replacePrefix("", with: "model"),
    ])
    private static let multimodalMapping = CheckpointNameMapping([
        .excludePrefix("vision_tower"), .excludePrefix("multi_modal_projector"),
        .replacePrefix("language_model", with: "model"),
    ])

    private func backboneName(_ name: String) -> String? {
        if name.hasPrefix("model.") { return name }
        return (multimodal ? Self.multimodalMapping : Self.textMapping).mapName(name)
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try checkpoint.mapNames(backboneName)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = [String: MLXArray]()
        for (key, value) in weights {
            if let name = backboneName(key) { out[name] = value }
        }
        return out
    }
}

/// WeMM-Embedding-Omni dense text path. Use the model's user template and right padding.
final class WeMMEncoder: Module, EmbeddingModel {
    let model: Qwen35TextModelInner
    let vocabularySize: Int
    let marker: Int
    var poolingStrategy: Pooling.Strategy? { Pooling.Strategy.none }

    init(data: Data) throws {
        struct Config: Decodable {
            let text_config: Qwen35TextConfiguration
            let embedding_token_id: Int
            let pooling_type: String
        }
        let config = try JSONDecoder.json5().decode(Config.self, from: data)
        guard config.pooling_type == "LAST", config.text_config.numExperts == 0 else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "Expected dense WeMM with LAST pooling"))
        }
        guard config.embedding_token_id >= 0,
            config.embedding_token_id < config.text_config.vocabularySize
        else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: [], debugDescription: "embedding_token_id outside text vocabulary"))
        }
        marker = config.embedding_token_id
        vocabularySize = config.text_config.vocabularySize
        model = Qwen35TextModelInner(config.text_config)
        super.init()
    }

    func callAsFunction(
        _ inputs: MLXArray, positionIds: MLXArray?, tokenTypeIds: MLXArray?,
        attentionMask: MLXArray?
    ) -> EmbeddingModelOutput {
        let states = model(inputs)
        let markers =
            (inputs .== marker) .&& (attentionMask ?? MLXArray.ones(like: inputs)).asType(.bool)
        let pooled = Pooling(strategy: .last)(
            EmbeddingModelOutput(hiddenStates: states, pooledOutput: nil), mask: markers)
        return EmbeddingModelOutput(
            hiddenStates: nil,
            pooledOutput: pooled.asType(.bfloat16).l2Normalized().asType(.float32))
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let prefix = "model.language_model"
        var text = checkpoint
        if checkpoint.weights.keys.contains(where: { $0.hasPrefix(prefix + ".") }) {
            let mapping = CheckpointNameMapping([.replacePrefix(prefix, with: "model")])
            text = try checkpoint.mapNames { name in
                name.hasPrefix(prefix + ".") ? mapping.mapName(name) : nil
            }
        }
        text.weights = Qwen35TextModel.sanitizeBackbone(text.weights)
        return text
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let prefix = "model.language_model."
        var text = [String: MLXArray]()
        for (key, value) in weights where key.hasPrefix(prefix) {
            text["model." + key.dropFirst(prefix.count)] = value
        }
        return Qwen35TextModel.sanitizeBackbone(text.isEmpty ? weights : text)
    }
}
