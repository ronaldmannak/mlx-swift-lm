import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Bidirectional Ministral3 encoder for Nemotron-3-Embed.
final class NemotronEncoder: Module, EmbeddingModel {
    let model: Mistral3TextModelInner
    let vocabularySize: Int
    var poolingStrategy: Pooling.Strategy? { .mean }

    init(data: Data) throws {
        struct Config: Decodable {
            let is_causal: Bool
            let vocab_size: Int
        }
        struct Wrapper: Decodable {
            let textConfig: Config?
            enum CodingKeys: String, CodingKey {
                case textConfig = "text_config"
            }
        }
        let decoder = JSONDecoder.json5()
        // Read the same configuration as Mistral3TextConfiguration.
        let config =
            try decoder.decode(Wrapper.self, from: data).textConfig
            ?? decoder.decode(Config.self, from: data)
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

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let mapping = CheckpointNameMapping([
            .excludePrefix("lm_head"), .replacePrefix("", with: "model"),
        ])
        return try checkpoint.mapNames { name in
            name.hasPrefix("model.") ? name : mapping.mapName(name)
        }
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = [String: MLXArray]()
        for (key, value) in weights where !key.hasPrefix("lm_head.") {
            out[key.hasPrefix("model.") ? key : "model." + key] = value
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
