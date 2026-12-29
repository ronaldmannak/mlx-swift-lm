import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// A Qwen decision checkpoint supplies its own answer layout.
protocol QwenDecisionFormat: Sendable {
    var maximumScoreLevels: Int { get }
    func readoutRows(vocabulary: Int) -> Int
    func validate(_ tokenizer: any Tokenizer, vocabulary: Int) throws
    func predict(
        _ request: borrowing DecisionRequest, model: QwenDecision, tokenizer: any Tokenizer
    ) throws -> DecisionProbabilities
}

struct QwenDecisionConfig: Decodable {
    let text_config: Qwen35Configuration.TextConfiguration
    var supported: Bool {
        let c = text_config
        return c.modelType == "qwen3_5_text" && c.hiddenSize > 0 && c.hiddenLayers > 0
            && c.attentionHeads > 0 && c.kvHeads > 0 && c.attentionHeads % c.kvHeads == 0
            && c.linearNumKeyHeads > 0 && c.linearNumValueHeads > 0
            && c.linearNumValueHeads % c.linearNumKeyHeads == 0
            && c.fullAttentionInterval > 0 && c.maxPositionEmbeddings > 0
            && c.vocabularySize > 0 && c.numExperts == 0
            && (c.layerTypes == nil || c.layerTypes?.count == c.hiddenLayers)
    }
}

final class QwenDecision: Module, DecisionModel, InputOnlyEmbeddingsProviding,
    AdditionalWeightFilesProviding
{
    let config: Qwen35Configuration.TextConfiguration
    let format: any QwenDecisionFormat
    @ModuleInfo(key: "language_model") var backbone: Qwen35DecisionBackbone
    let head: ValenMixer?
    var inputOnlyEmbeddings: [Embedding] { [backbone.embedding] }
    var excludedCheckpointNamespaces: [String] { ["vision_tower", "model.visual"] }
    var decisionCapabilities: DecisionCapabilities {
        .init(
            questionKinds: [.choice, .bool, .score], media: [],
            maximumScoreLevels: format.maximumScoreLevels)
    }

    init(_ config: Qwen35Configuration.TextConfiguration, format: any QwenDecisionFormat) {
        self.config = config
        self.format = format
        head = format is Valen ? ValenMixer(hidden: config.hiddenSize) : nil
        _backbone.wrappedValue = Qwen35DecisionBackbone(
            config, rows: format.readoutRows(vocabulary: config.vocabularySize))
        super.init()
    }

    func validate(tokenizer: any Tokenizer) throws {
        try format.validate(tokenizer, vocabulary: config.vocabularySize)
    }

    var additionalWeightFiles: [String] {
        if format is Valen { return ["heads.safetensors"] }
        return (format as? Decider)?.flash == true ? ["readout.safetensors"] : []
    }

    // Mammoth keeps the original Hugging Face text keys and convolution layout.
    func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        if format is Valen { return ValenMixer.remap(weights) }
        if let decider = format as? Decider, decider.flash {
            var mapped = weights
            guard let table = mapped.removeValue(forKey: "weight"),
                table.shape == [decider.codes.codes.count, config.hiddenSize]
            else {
                throw DecisionError.unsupportedModel("Invalid Decider Flash readout")
            }
            mapped["language_model.lm_head.weight"] = table
            return mapped
        }
        guard format is BaseLabs, weights["model.language_model.embed_tokens.weight"] != nil else {
            return weights
        }
        return try prepareCheckpoint(.init(weights: weights)).weights
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        guard format is BaseLabs else {
            var result = checkpoint
            result.weights = try sanitize(weights: checkpoint.weights, metadata: checkpoint.metadata)
            return result
        }
        guard checkpoint.weights["model.language_model.embed_tokens.weight"] != nil else {
            return checkpoint
        }
        var result = try checkpoint.mapNames { name in
            if name.hasPrefix("model.language_model.") {
                return "language_model.model." + name.dropFirst("model.language_model.".count)
            }
            if name == "lm_head" || name.hasPrefix("lm_head.") { return "language_model." + name }
            if name == "model.visual" || name.hasPrefix("model.visual.") { return nil }
            return name
        }
        let norms = [
            ".input_layernorm.weight", ".post_attention_layernorm.weight",
            "model.norm.weight", ".q_norm.weight", ".k_norm.weight",
        ]
        let raw = result.weights.contains {
            $0.key.hasSuffix("conv1d.weight") && $0.value.dim(-1) != 1
        }
        guard raw else { return result }
        for (key, value) in result.weights {
            if key.hasSuffix("conv1d.weight"), value.dim(-1) != 1 {
                result.weights[key] = value.movedAxis(source: 2, destination: 1)
            } else if value.ndim == 1 && norms.contains(where: key.hasSuffix) {
                result.weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }
        return result
    }

    func tokens(_ ids: [Int], limit: Int) throws -> MLXArray {
        let maximum = min(limit, config.maxPositionEmbeddings)
        guard ids.count <= maximum else {
            throw DecisionError.inputTooLong(positions: ids.count, maximum: maximum)
        }
        guard !ids.isEmpty, ids.allSatisfy({ (0 ..< config.vocabularySize).contains($0) }) else {
            throw DecisionError.missingToken("Invalid Qwen decision token")
        }
        return MLXArray(ids.map(Int32.init), [1, ids.count])
    }

    func rows(_ ids: [Int32]) throws -> MLXArray {
        guard let table = backbone.readout else {
            throw DecisionError.unsupportedModel("Missing decision readout")
        }
        return table(MLXArray(ids)).asType(.float32)
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        try format.predict(request, model: self, tokenizer: tokenizer)
    }
}
