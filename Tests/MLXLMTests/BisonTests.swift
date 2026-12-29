import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

@testable import MLXDecisions

struct BisonTests {
    private let metadata = #"{"readout":"slot_lm","n_slots":256,"head_dim":256}"#
    private let config = """
        {"model_type":"gemma4","baseten_modeling_overrides":{
            "attention":{"full_attention":"block_bidirectional","sliding_attention":"causal"},
            "readout":"slot_lm","head_dim":256,"n_slots":256},
        "text_config":{"model_type":"gemma4_text","hidden_size":32,"num_hidden_layers":2,
            "intermediate_size":64,"num_attention_heads":2,"num_global_key_value_heads":1,
            "num_key_value_heads":1,"num_kv_shared_layers":0,"hidden_size_per_layer_input":0,
            "global_head_dim":16,"head_dim":16,"sliding_window":8,"attention_k_eq_v":true,
            "tie_word_embeddings":true,"layer_types":["sliding_attention","full_attention"],
            "vocab_size":512,"final_logit_softcapping":30}}
        """

    @Test func requiresBisonAttentionAndReadout() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appending(component: "config.json")
        let readout = dir.appending(component: "readout.json")
        try Data(config.utf8).write(to: url)
        let factory = DecisionModelFactory.shared
        #expect(try !factory.supports(dir))
        try Data(metadata.utf8).write(to: readout)
        #expect(try factory.supports(dir))
        let causal = config.replacingOccurrences(of: "block_bidirectional", with: "causal")
        try Data(causal.utf8).write(to: url)
        #expect(try !factory.supports(dir))
        try Data(config.utf8).write(to: url)
        try Data(metadata.replacingOccurrences(of: "slot_lm", with: "other").utf8).write(
            to: readout)
        #expect(try !factory.supports(dir))
    }

    @Test func promptRespectsTokenBoundaries() throws {
        let prefix = BisonPrompt.prefix("x")
        #expect(prefix.hasPrefix("<bos><|turn>system\nApply the question"))
        #expect(prefix.hasSuffix("<turn|>\n<|turn>user\n<state>\nx\n</state>\n\n"))
        let suffix = try OneJevPrompt.suffix(.bool("Paid?"), end: BisonPrompt.end)
        #expect(suffix.text.hasSuffix("A, B.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"))
        let split = try BisonPrompt.split([1, 2, 3], prompts: [[1, 2, 3, 4], [1, 2, 5]])
        #expect(split.state == [1, 2])
        #expect(split.branches == [[3, 4], [5]])
    }

    @Test func blockAttentionAndBranchIsolation() throws {
        let c = try JSONDecoder().decode(BisonConfiguration.self, from: Data(config.utf8))
        let model = Bison(c.text_config)
        let base = model.backbone
        let ids = MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 10])
        let cache = base.makeCache()
        let first = try base.hidden(ids, cache: cache)
        let changed = try base.hidden(
            MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8, 9, 11], [1, 10]), cache: base.makeCache())
        #expect(abs(first[0, 0] - changed[0, 0]).max().item(Float.self) > 0.00001)
        eval(cache)
        let offsets = cache.map(\.offset)
        func branch(_ last: Int32) throws -> [Float] {
            try base.hidden(MLXArray([Int32(20), last], [1, 2]), cache: cache.map { $0.copy() })
                .asArray(Float.self)
        }
        let a = try branch(12)
        let b = try branch(13)
        #expect(a != b)
        #expect(try a == branch(12))
        #expect(cache.map(\.offset) == offsets)
    }

    @Test func sharedPrefixMatchesSeparateRequestsAcrossSlidingWindow() async throws {
        let c = try JSONDecoder().decode(BisonConfiguration.self, from: Data(config.utf8))
        let tokenizer = OneJevTests.SlotTokenizer()
        let model = Bison(c.text_config)
        try model.validate(tokenizer: tokenizer)
        let container = DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: "tiny")
        let paid = DecisionQuestion.bool("Paid?")
        let team = DecisionQuestion.choice("Team?", options: ["billing", "sales", "support"])
        let a = try await container.predict(state: "invoice", questions: ["a": paid])
        let b = try await container.predict(state: "invoice", questions: ["b": team])
        let both = try await container.predict(state: "invoice", questions: ["a": paid, "b": team])
        let shared = BisonPrompt.prefix("invoice").utf8.count
        #expect(shared > c.text_config.slidingWindow)
        #expect(both.inputTokens == a.inputTokens + b.inputTokens - shared)
        #expect(both.answers == a.answers + b.answers)
    }
}
