import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXDecisions
@testable import MLXVLM

struct ValenTests {
    @Test func emptyOptionDescriptionReadsLabel() throws {
        let model = Valen(limit: 2048)
        let tokenizer = OneJevTests.SlotTokenizer()
        func ids(_ description: String?) throws -> [Int] {
            let request = DecisionRequest(
                state: "invoice",
                questions: [
                    "team": .choice(
                        "Where?",
                        options: [
                            DecisionOption("billing", description: description), "sales",
                        ])
                ])
            return try model.prompt(request, tokenizer: tokenizer).ids
        }
        let expected = try ids(nil)
        #expect(try ids("") == expected)
        #expect(try ids("accounts") != expected)
    }

    @Test func emptyInstructionsUseQuestionName() throws {
        let model = Valen(limit: 2048)
        let tokenizer = OneJevTests.SlotTokenizer()
        func prompt(_ text: String) throws -> Valen.Prompt {
            let request = DecisionRequest(
                state: "invoice",
                questions: [
                    "team": .choice(text, options: ["billing", "sales"])
                ])
            return try model.prompt(request, tokenizer: tokenizer)
        }
        let bare = try prompt("")
        #expect(!bare.roles[0].instruction.isEmpty)
        #expect(try prompt("team").ids == bare.ids)
    }

    @Test func prefixAndSharedSuffixVisibility() {
        let p = Valen.Prompt(ids: [1, 2, 3, 4], segments: [-1, 0, 1, 1])
        #expect(
            p.mask().asType(.int32).asArray(Int32.self) == [
                1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            ])
    }

    @Test func mixerUsesOneRowPerCandidate() async throws {
        let format = Valen(limit: 2048)
        let c = try Qwen35ContinuationTests.makeModel().config.textConfiguration
        let model = QwenDecision(c, format: format)
        let t = OneJevTests.SlotTokenizer()
        let request = DecisionRequest(
            state: "invoice",
            questions: [
                "a": .bool("Paid?"), "b": .score("Rate", levels: ["low", "medium", "high"]),
            ])
        let p = try format.prompt(request, tokenizer: t)
        #expect(p.roles.map { $0.candidates.count } == [2, 3])
        #expect(p.roles[1].decision > p.roles[0].decision)
        #expect(p.roles[0].instruction.count == 5)
        let result = try format.predict(request, model: model, tokenizer: t)
        #expect(result.probabilities.map(\.count) == [2, 3])
        for distribution in result.probabilities {
            #expect(abs(distribution.reduce(0, +) - 1) < 1e-6)
        }
    }
}

@Suite(.enabled(if: ProcessInfo.processInfo.environment["VALEN_MODEL_DIR"] != nil))
struct ValenParityTests {
    @Test func trainedMixer() throws {
        let path = try #require(ProcessInfo.processInfo.environment["VALEN_MODEL_DIR"])
        let dir = URL(filePath: path)
        #expect(try DecisionModelFactory.shared.supports(dir))
        let tensors = try loadArrays(url: dir.appending(component: "heads.safetensors"))
        let weights = ValenMixer.remap(tensors).map {
            (String($0.key.dropFirst("head.".count)), $0.value)
        }
        let head = ValenMixer(hidden: 5120)
        try head.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let features = sin(MLXArray(0 ..< (3 * 4 * 5120)).asType(.float32) * 0.01).reshaped(
            3, 4, 5120)
        let actual = head(features).asArray(Float.self)
        // Independent MLX calculation with the published text head.
        let expected: [Float] = [-0.6686779, 0.8769258, 0.8473529]
        #expect(actual.count == expected.count)
        for (a, b) in zip(actual, expected) { #expect(abs(a - b) < 0.001) }
    }
}
