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
}
