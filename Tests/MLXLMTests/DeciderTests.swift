import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXDecisions
@testable import MLXVLM

struct DeciderTests {
    let joint = Decider.Joint(
        version: 4, readout_offset: 0, template: "joint-chunked-readout-v1",
        marker: "<|fim_suffix|>", separator: "<|fim_middle|>")
    let codes = CodedDecision(
        codes: Array(OneJevPrompt.labels.prefix(255)), token_ids: Array(0 ..< 255), temperature: 2,
        attention_mode: "noncausal_full_attention", pooling: "last", format_version: 2,
        base_model: "Qwen/Qwen3.8-27B", prompt_format: nil)

    @Test func separatorsOptionsAndTemperature() throws {
        #expect(codes.supported && joint.supported)
        let model = Decider(codes: codes, joint: joint)
        let t = OneJevTests.SlotTokenizer()
        let (prompt, count) = try model.question(
            .init(name: "a", question: .bool("Paid?")), tokenizer: t)
        #expect(count == 2)
        #expect(prompt == "Question:\nPaid?\nOptions:\nA: No / false\nB: Yes / true")
        let p = codes.probabilities(MLXArray([Float(2), 0]))
        #expect(abs(p[0] - 0.73105858) < 1e-6)
        #expect(throws: DecisionError.self) { try model.validate(t, vocabulary: 512) }
    }

    @Test func separateQuestionsRepeatState() async throws {
        let c = try Qwen35ContinuationTests.makeModel().config.textConfiguration
        let model = QwenDecision(c, format: Decider(codes: codes, joint: joint))
        let container = DecisionModelContainer(model: model, tokenizer: OneJevTests.SlotTokenizer())
            .decisionContainer(modelID: "tiny")
        let a = try await container.predict(state: "invoice", questions: ["a": .bool("Paid?")])
        let b = try await container.predict(
            state: "invoice", questions: ["a": .bool("Paid?"), "b": .bool("Paid?")])
        #expect(b.inputTokens == 2 * a.inputTokens)
        #expect(b.answers.last?.probabilities == a.answers.first?.probabilities)
    }

    @Test func flashReadsEveryMarkerWithItsOwnOptionCount() throws {
        let flash = Decider(
            codes: .init(
                codes: codes.codes, token_ids: codes.token_ids, temperature: 1,
                attention_mode: codes.attention_mode, pooling: "last", format_version: 2,
                base_model: "Qwen/Qwen3.5-4B", prompt_format: nil), joint: joint)
        let tokenizer = VocabTokenizer(
            vocabulary: [], specialTokens: ["<|fim_suffix|>": 20, "<|fim_middle|>": 21])
        let request = DecisionRequest(
            state: "x",
            questions: [
                "a": .bool("Paid?"), "b": .score("Rate", levels: ["low", "medium", "high"]),
            ])
        let batch = try flash.packed(request, state: "x", tokenizer: tokenizer)
        #expect(batch.counts == [2, 3])
        #expect(batch.markers.count == 2)
        #expect(batch.markers[0] < batch.markers[1])
        let c = try Qwen35ContinuationTests.makeModel(tied: true).config.textConfiguration
        let model = QwenDecision(c, format: flash)
        #expect(model.additionalWeightFiles == ["readout.safetensors"])
        #expect(throws: DecisionError.self) { try model.sanitize(weights: [:]) }
        let mapped = try model.sanitize(weights: ["weight": .ones([255, c.hiddenSize])])
        #expect(mapped["language_model.lm_head.weight"]?.shape == [255, c.hiddenSize])
    }
}
