import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// The text-only MLX conversion keeps the attention policy in config.json.
struct BisonConfiguration: Decodable {
    struct Overrides: Decodable {
        struct Attention: Decodable {
            let full_attention, sliding_attention: String
        }
        let attention: Attention
        let readout: String
        let n_slots, head_dim: Int
    }
    struct Readout: Decodable {
        let readout: String
        let n_slots, head_dim: Int
    }
    let baseten_modeling_overrides: Overrides
    let text_config: Gemma4TextConfiguration

    func supports(_ readout: Readout) -> Bool {
        let policy = baseten_modeling_overrides
        let c = text_config
        return policy.readout == "slot_lm" && policy.n_slots == 256 && policy.head_dim == 256
            && readout.readout == policy.readout && readout.n_slots == policy.n_slots
            && readout.head_dim == policy.head_dim
            && policy.attention.full_attention == "block_bidirectional"
            && policy.attention.sliding_attention == "causal"
            && c.modelType == "gemma4_text" && c.tieWordEmbeddings && c.numKVSharedLayers == 0
            && c.hiddenSizePerLayerInput == 0 && !c.enableMoEBlock && c.attentionKEqV
            && c.slidingWindow > 0 && c.hiddenLayers == c.layerTypes.count
            && c.layerTypes.contains("sliding_attention") && c.layerTypes.contains("full_attention")
            && c.layerTypes.allSatisfy { $0 == "sliding_attention" || $0 == "full_attention" }
            && c.attentionHeads > 0 && c.kvHeads > 0 && c.attentionHeads % c.kvHeads == 0
            && (c.globalKVHeads ?? 0) > 0 && c.attentionHeads % (c.globalKVHeads ?? 1) == 0
            && c.headDim > 0 && c.globalHeadDim > 0 && c.hiddenSize > 0 && c.intermediateSize > 0
            && c.headDim.isMultiple(of: 2) && c.globalHeadDim.isMultiple(of: 2)
            && c.vocabularySize > 0 && c.maxPositionEmbeddings > 0 && c.rmsNormEps > 0
            && (c.finalLogitSoftcapping ?? 0) > 0
    }
}

struct BisonPrompt {
    static let end = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

    static func prefix(_ state: String) -> String {
        "<bos><|turn>system\n" + OneJevPrompt.system + "<turn|>\n<|turn>user\n<state>\n" + state
            + "\n</state>\n\n"
    }

    /// If a token crosses the boundary, let the suffix own it.
    static func split(_ prefix: [Int], prompts: [[Int]]) throws -> (state: [Int], branches: [[Int]])
    {
        var n = prefix.count
        for prompt in prompts {
            n = zip(prefix.prefix(n), prompt).prefix(while: { $0 == $1 }).count
        }
        guard n > 0, prompts.allSatisfy({ $0.count > n }) else {
            throw DecisionError.missingToken("Bison state or question")
        }
        return (Array(prefix.prefix(n)), prompts.map { Array($0.dropFirst(n)) })
    }
}

final class Bison: Module, DecisionModel, InputOnlyEmbeddingsProviding {
    @ModuleInfo(key: "language_model") var backbone: Gemma4DecisionBackbone
    let config: Gemma4TextConfiguration
    var inputOnlyEmbeddings: [Embedding] { [backbone.embedding] }
    private var slotIDs = [Int32]()
    var decisionCapabilities: DecisionCapabilities {
        .init(
            questionKinds: [.choice, .score, .bool], media: [], maximumScoreLevels: slotIDs.count)
    }

    init(_ config: Gemma4TextConfiguration) {
        self.config = config
        _backbone.wrappedValue = Gemma4DecisionBackbone(config)
        super.init()
    }

    func validate(tokenizer: any Tokenizer) throws {
        var ids = [Int32]()
        for label in OneJevPrompt.labels {
            let tokens = tokenizer.encode(text: label, addSpecialTokens: false)
            guard tokens.count == 1, (0 ..< config.vocabularySize).contains(tokens[0]),
                tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false) == label
            else {
                if ids.count < 26 { throw DecisionError.missingToken(label) }
                ids = Array(ids.prefix(26))
                break
            }
            ids.append(Int32(tokens[0]))
        }
        guard Set(ids).count == ids.count else {
            throw DecisionError.missingToken("Duplicate Bison label ID")
        }
        slotIDs = ids
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let state = BisonPrompt.prefix(request.state?.serialized(indent: 2) ?? "")
        let prefix = tokenizer.encode(text: state, addSpecialTokens: false)
        let suffixes = try request.questions.map {
            try OneJevPrompt.suffix($0.question, end: BisonPrompt.end)
        }
        let prompts = try suffixes.map { suffix -> [Int] in
            try Task.checkCancellation()
            guard suffix.count <= slotIDs.count else {
                throw DecisionError.noSingleTokenAlias(optionCount: suffix.count)
            }
            let ids = tokenizer.encode(text: state + suffix.text, addSpecialTokens: false)
            guard ids.count <= config.maxPositionEmbeddings else {
                throw DecisionError.inputTooLong(
                    positions: ids.count, maximum: config.maxPositionEmbeddings)
            }
            guard ids.allSatisfy({ (0 ..< config.vocabularySize).contains($0) }) else {
                throw DecisionError.missingToken("Bison token outside vocabulary")
            }
            return ids
        }
        let blocks = try BisonPrompt.split(prefix, prompts: prompts)
        let cache = backbone.makeCache()
        func tokens(_ ids: [Int]) -> MLXArray {
            MLXArray(ids.map(Int32.init), [1, ids.count])
        }
        _ = try backbone.hidden(tokens(blocks.state), cache: cache)
        eval(cache)
        let slots = backbone.embedding(MLXArray(slotIDs)).asType(.float32)
        var probabilities = [[Double]]()
        for (index, branch) in blocks.branches.enumerated() {
            try Task.checkCancellation()
            let hidden = try backbone.hidden(tokens(branch), cache: cache.map { $0.copy() })
            let count = suffixes[index].count
            var logits = matmul(hidden[0, -1, 0...].asType(.float32), slots[..<count].T)
            if let cap = config.finalLogitSoftcapping {
                logits = cap * tanh(logits / cap)
            }
            probabilities.append(
                OneJevPrompt.probabilities(
                    logits.asArray(Float.self),
                    boolean: request.questions[index].question.kind == .bool))
        }
        return DecisionProbabilities(
            probabilities: probabilities,
            inputTokens: blocks.state.count + blocks.branches.reduce(0) { $0 + $1.count })
    }
}
