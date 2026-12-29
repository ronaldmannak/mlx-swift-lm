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

final class QwenDecision: Module, DecisionModel, InputOnlyEmbeddingsProviding {
    let config: Qwen35Configuration.TextConfiguration
    let format: any QwenDecisionFormat
    @ModuleInfo(key: "language_model") var backbone: Qwen35DecisionBackbone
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
        _backbone.wrappedValue = Qwen35DecisionBackbone(
            config, rows: format.readoutRows(vocabulary: config.vocabularySize))
        super.init()
    }

    func validate(tokenizer: any Tokenizer) throws {
        try format.validate(tokenizer, vocabulary: config.vocabularySize)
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
