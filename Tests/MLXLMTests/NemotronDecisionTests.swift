import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXDecisions

struct NemotronDecisionTests {
    private let modelJSON = """
        {"model_type":"ministral3","architectures":["NemotronForDecision"],
        "mask_token_id":100,"state_end_token_id":101,"tie_word_embeddings":false,
        "head_dim":8,"num_attention_heads":2,"num_key_value_heads":1,"hidden_size":16,
        "intermediate_size":32,"num_hidden_layers":2,"vocab_size":1200,"rms_norm_eps":1e-5,
        "max_position_embeddings":4096,"rope_parameters":{"rope_type":"yarn","factor":16,
        "rope_theta":5000000,"original_max_position_embeddings":128,"beta_fast":32,
        "beta_slow":1,"llama_4_scaling_beta":0.1,"mscale":1,"mscale_all_dim":1}}
        """
    private let metadata = """
        {"decision_attention_layout":"state_sees_own_question","readout_token_id":100,
        "state_end_token_id":101,"noul_options":["false","true"],"max_questions":12,
        "max_input_tokens":4096,"max_candidates_per_read":1024,"labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]},
        "temperature":{"choice":1.0,"score":1.0,"noul":1.0}}
        """

    @Test func requiresNoncausalDecisionArchitectureAndSidecar() throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(component: "config.json")
        try Data(modelJSON.utf8).write(to: url)
        let factory = DecisionModelFactory.shared
        #expect(try !factory.supports(directory))
        let formatURL = directory.appending(component: "decision.json")
        try Data(metadata.utf8).write(to: formatURL)
        #expect(try factory.supports(directory))
        let chat = modelJSON.replacingOccurrences(
            of: "NemotronForDecision", with: "Ministral3ForCausalLM")
        try Data(chat.utf8).write(to: url)
        #expect(try !factory.supports(directory))
        try Data(modelJSON.utf8).write(to: url)
        let shared = metadata.replacingOccurrences(
            of: "state_sees_own_question", with: "state_sees_all_questions")
        try Data(shared.utf8).write(to: formatURL)
        #expect(try !factory.supports(directory))
    }

    @Test func optionOrderAndMask() throws {
        let format = try JSONDecoder().decode(
            NemotronDecisionFormat.self, from: Data(metadata.utf8))
        let q = try format.question(
            .init(name: "selected", question: .bool("OK?", whenTrue: "Yes", whenFalse: "No")))
        #expect(
            q.text
                == #", "question": "OK?", "options": [{"code": "A", "label": "false", "meaning": "No"}, {"code": "B", "label": "true", "meaning": "Yes"}]}"#
                + NemotronDecisionFormat.end)
        #expect(q.codes == ["A", "B"])
        let score = try format.question(
            .init(name: "n", question: .score("Rate", levels: ["bad", "good"])))
        #expect(score.text.contains(#""label": "1", "meaning": "good""#))
        #expect(throws: DecisionError.optionsDoNotFit(name: "many")) {
            try format.question(
                .init(name: "many", question: .choice("", options: ["a", "b", "c"])))
        }
    }

    @Test func firstTokenSeesTheQuestion() throws {
        let config = try JSONDecoder().decode(
            NemotronDecisionConfiguration.self, from: Data(modelJSON.utf8))
        let format = try JSONDecoder().decode(
            NemotronDecisionFormat.self, from: Data(metadata.utf8))
        let model = try NemotronDecision(config, format: format)
        let result = try model.hidden(MLXArray([Int32(1), 2, 3, 1, 2, 4], [2, 3]))
        #expect(result.shape == [2, 3, 16])
        let delta = abs(result[0, 0] - result[1, 0]).max().item(Float.self)
        #expect(delta.isFinite && delta > 0.00001)
    }

    @Test func independentQuestionsAndReservedTokens() async throws {
        let config = try JSONDecoder().decode(
            NemotronDecisionConfiguration.self, from: Data(modelJSON.utf8))
        let format = try JSONDecoder().decode(
            NemotronDecisionFormat.self, from: Data(metadata.utf8))
        let tokenizer = VocabTokenizer(
            vocabulary: [],
            specialTokens: [
                "<|im_start|>": 10, "<|im_end|>": 11, "<think>": 12, "</think>": 13,
                "<SPECIAL_100>": 100, "<SPECIAL_101>": 101,
            ])
        let model = try NemotronDecision(config, format: format)
        try model.validate(tokenizer: tokenizer)
        let container = DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: "tiny")
        let paid = DecisionQuestion.bool("Paid?")
        let team = DecisionQuestion.choice("Team?", options: ["billing", "sales"])
        let a = try await container.predict(state: "invoice", questions: ["a": paid])
        let b = try await container.predict(state: "invoice", questions: ["b": team])
        let both = try await container.predict(state: "invoice", questions: ["a": paid, "b": team])
        #expect(both.inputTokens == a.inputTokens + b.inputTokens)
        #expect(both.answers == a.answers + b.answers)
        await #expect(throws: DecisionError.self) {
            try await container.predict(state: "<SPECIAL_101>", questions: ["a": paid])
        }
        await #expect(throws: DecisionError.self) {
            try await container.predict(state: "invoice", questions: ["a": .bool("<SPECIAL_100>")])
        }
    }
}
