import Foundation
import MLX
import MLXLMCommon
import MLXVLM

struct BaseLabs: Decodable, QwenDecisionFormat {
    struct Overrides: Decodable {
        struct Attention: Decodable {
            let full_attention, linear_attention: String
        }
        let attention: Attention
        let readout: String
        let head_dim, n_slots: Int
    }
    let modeling_overrides: Overrides
    let maximumScoreLevels = 10
    enum CodingKeys: String, CodingKey { case modeling_overrides }

    func supports(_ c: Qwen35Configuration.TextConfiguration, readout: BisonConfiguration.Readout)
        -> Bool
    {
        let policy = modeling_overrides
        return policy.attention.full_attention == "block_bidirectional"
            && policy.attention.linear_attention == "causal"
            && policy.readout == "slot_lm" && policy.head_dim == 256 && policy.n_slots == 256
            && readout.readout == policy.readout && readout.head_dim == policy.head_dim
            && readout.n_slots == policy.n_slots
            && !c.tieWordEmbeddings
            && ((c.hiddenSize == 4096 && c.hiddenLayers == 32)
                || (c.hiddenSize == 5120 && c.hiddenLayers == 64))
    }

    func readoutRows(vocabulary: Int) -> Int { vocabulary }

    func labels(_ tokenizer: any Tokenizer, vocabulary: Int) throws -> [Int32] {
        try OneJevPrompt.labels.map { label in
            let ids = tokenizer.encode(text: label, addSpecialTokens: false)
            guard ids.count == 1, (0 ..< vocabulary).contains(ids[0]),
                tokenizer.decode(tokenIds: ids, skipSpecialTokens: false) == label
            else {
                throw DecisionError.missingToken(label)
            }
            return Int32(ids[0])
        }
    }

    func validate(_ tokenizer: any Tokenizer, vocabulary: Int) throws {
        _ = try labels(tokenizer, vocabulary: vocabulary)
    }

    func predict(
        _ request: borrowing DecisionRequest, model: QwenDecision, tokenizer: any Tokenizer
    ) throws -> DecisionProbabilities {
        let state = OneJevPrompt.prefix(request.state?.serialized(indent: 2) ?? "")
        let prefix = tokenizer.encode(text: state, addSpecialTokens: false)
        let suffixes = try request.questions.map { try OneJevPrompt.suffix($0.question) }
        let prompts = try suffixes.map { suffix in
            try Task.checkCancellation()
            let ids = tokenizer.encode(text: state + suffix.text, addSpecialTokens: false)
            let maximum = min(32768, model.config.maxPositionEmbeddings)
            guard ids.count <= maximum else {
                throw DecisionError.inputTooLong(positions: ids.count, maximum: maximum)
            }
            return ids
        }
        let blocks = try BisonPrompt.split(prefix, prompts: prompts)
        let cache = model.backbone.makeCache()
        _ = try model.backbone.hidden(model.tokens(blocks.state, limit: 32768), cache: cache)
        eval(cache)
        let ids = try labels(tokenizer, vocabulary: model.config.vocabularySize)
        let weights = try model.rows(ids)
        var outputs = [[Double]]()
        for (index, branch) in blocks.branches.enumerated() {
            let hidden = try model.backbone.hidden(
                model.tokens(branch, limit: 32768), cache: DecisionBatch.tile(cache, count: 1))
            let logits = (weights[..<suffixes[index].count] * hidden[0, -1].asType(.float32)).sum(
                axis: -1)
            outputs.append(
                OneJevPrompt.probabilities(
                    logits.asArray(Float.self),
                    boolean: request.questions[index].question.kind == .bool))
        }
        return DecisionProbabilities(
            probabilities: outputs,
            inputTokens: blocks.state.count + blocks.branches.reduce(0) { $0 + $1.count })
    }
}
