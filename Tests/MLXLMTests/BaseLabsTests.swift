import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXDecisions
@testable import MLXVLM

struct BaseLabsTests {
    let metadata = """
        {"modeling_overrides":{"attention":{"full_attention":"block_bidirectional","linear_attention":"causal"},
         "readout":"slot_lm","n_slots":256,"head_dim":256}}
        """
    @Test func elephantRequiresTheMatchingLayout() throws {
        let layout = try JSONDecoder().decode(BaseLabs.self, from: Data(metadata.utf8))
        var c = try Qwen35ContinuationTests.makeModel().config.textConfiguration
        let head = BisonConfiguration.Readout(readout: "slot_lm", n_slots: 256, head_dim: 256)
        #expect(!layout.supports(c, readout: head))
        c.hiddenSize = 4096
        c.hiddenLayers = 32
        #expect(layout.supports(c, readout: head))
        c.tieWordEmbeddings = true
        #expect(!layout.supports(c, readout: head))
    }

    @Test func blockAttentionIsIndependentAcrossQuestions() async throws {
        let layout = try JSONDecoder().decode(BaseLabs.self, from: Data(metadata.utf8))
        let c = try Qwen35ContinuationTests.makeModel().config.textConfiguration
        let model = QwenDecision(c, format: layout)
        let t = OneJevTests.SlotTokenizer()
        try model.validate(tokenizer: t)
        let left = try model.backbone.hidden(MLXArray([Int32(1), 2, 3], [1, 3]))
        let right = try model.backbone.hidden(MLXArray([Int32(1), 2, 4], [1, 3]))
        #expect(abs(left[0, 0] - right[0, 0]).max().item(Float.self) > 0.00001)
        let container = DecisionModelContainer(model: model, tokenizer: t).decisionContainer(
            modelID: "tiny")
        let first = try await container.predict(state: "invoice", questions: ["a": .bool("Paid?")])
        let both = try await container.predict(
            state: "invoice",
            questions: ["b": .choice("Team?", options: ["sales", "support"]), "a": .bool("Paid?")])
        #expect(both.answers.last == first.answers.first)
        #expect(both.inputTokens > first.inputTokens)
    }

    @Test func mammothConvertsRawKeysAndNormsOnce() throws {
        let layout = try JSONDecoder().decode(BaseLabs.self, from: Data(metadata.utf8))
        var c = try Qwen35ContinuationTests.makeModel().config.textConfiguration
        let model = QwenDecision(c, format: layout)
        c.hiddenSize = 5120
        c.hiddenLayers = 64
        #expect(layout.supports(c, readout: .init(readout: "slot_lm", n_slots: 256, head_dim: 256)))
        let weights = try model.sanitize(weights: [
            "model.language_model.embed_tokens.weight": .zeros([10, 4]),
            "lm_head.weight": .ones([10, 4]),
            "model.language_model.layers.0.linear_attn.conv1d.weight": .zeros([8, 1, 4]),
            "model.language_model.norm.weight": .zeros([4]),
            "model.visual.pos_embed.weight": .zeros([4, 4]),
        ])
        #expect(weights.count == 4)
        #expect(weights["language_model.lm_head.weight"]?.shape == [10, 4])
        #expect(
            weights["language_model.model.layers.0.linear_attn.conv1d.weight"]?.shape == [8, 4, 1])
        let second = try model.sanitize(weights: weights)
        let norm = try #require(second["language_model.model.norm.weight"])
        #expect(norm.asArray(Float.self) == [1, 1, 1, 1])
    }
}
