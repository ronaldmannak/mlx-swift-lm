import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXDecisions

struct ClefTests {
    @Test func sortedFieldsKeepCallerOrder() throws {
        let request = DecisionRequest(
            state: .json(["z": 1, "a": "hello"]),
            questions: ["p": .bool("Paid?"), "t": .choice("Team?", options: ["z", "a", "b"])])
        let tokenizer = OneJevTests.SlotTokenizer()
        let prompt = try ClefPrompt(request, tokenizer: tokenizer, limit: 4096)
        #expect(prompt.fields[0].originalIndices == [1, 0])
        #expect(prompt.fields[1].originalIndices == [1, 2, 0])
        #expect(prompt.fields[1].question.count == 5)
        #expect(ClefPrompt.compact(["z": 1, "a": "hello"]) == #"{"a":"hello","z":1}"#)
        #expect(throws: DecisionError.self) {
            try ClefPrompt(request, tokenizer: tokenizer, limit: 8)
        }
    }

    @Test func byteRanksMergeInPriorityOrder() {
        let ranks = [Data([1]): 0, Data([2]): 1, Data([3]): 2, Data([2, 3]): 3, Data([1, 2]): 4]
        #expect(ClefTokenizer.merge(Data([1, 2, 3]), ranks: ranks) == [0, 3])
    }

    static func logits(_ model: ClefJointHead, hiddenSize: Int) throws -> [[Float]] {
        let x = (MLXArray(0 ..< (12 * hiddenSize)).asType(.float32) * 0.01).reshaped(12, hiddenSize)
        let fields: [ClefPrompt.Field] = [
            .init(
                kind: 0, question: 0 ..< 2, options: [2 ..< 3, 3 ..< 5], originalIndices: [1, 0]),
            .init(
                kind: 1, question: 5 ..< 7, options: [7 ..< 8, 8 ..< 9, 9 ..< 11],
                originalIndices: [0, 1, 2]),
        ]
        return try model(hidden: sin(x), fields: fields, lexical: { cos(x[$0]) }).map {
            $0.asArray(Float.self)
        }
    }

    @Test func jointHeadSupportsDifferentNumbersOfOptions() throws {
        let model = ClefJointHead(
            .init(
                hidden_size: 16, width: 16, heads: 2, layers: 1, routing_layers: 1, feedforward: 32)
        )
        let rows = try Self.logits(model, hiddenSize: 16)
        #expect(rows.map(\.count) == [2, 3])
        let finite = rows.flatMap { $0 }.allSatisfy { $0.isFinite }
        #expect(finite)
    }
}

@Suite(.enabled(if: ProcessInfo.processInfo.environment["CLEF_MODEL_DIR"] != nil))
struct ClefParityTests {
    @Test func trainedSchemaHeadAndVocabulary() throws {
        let directory = URL(
            filePath: try #require(ProcessInfo.processInfo.environment["CLEF_MODEL_DIR"]))
        #expect(try DecisionModelFactory.shared.supports(directory))
        let tokenizer = try ClefTokenizer(directory: directory)
        let text = "<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        #expect(
            ids == [
                248045, 74455, 198, 248068, 271, 248069, 271, 25310, 3118, 7295, 34651, 41402,
                23451, 50, 25,
            ])
        #expect(tokenizer.decode(tokenIds: ids, skipSpecialTokens: false) == text)
        let config = try JSONDecoder().decode(
            ClefConfiguration.self,
            from: Data(contentsOf: directory.appending(component: "joint_head_config.json")))
        let head = ClefJointHead(config)
        let tensors = try loadArrays(url: directory.appending(component: "joint_head.safetensors"))
        let weights = tensors.map { (ClefJointHead.key($0.key), $0.value.asType(.float32)) }
        try head.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let rows = try ClefTests.logits(head, hiddenSize: 2048)
        let expected: [Float] = [1.100822, 2.630845, -7.259007, -9.981434, 5.593050]
        let actual = rows.flatMap { $0 }
        #expect(actual.count == expected.count)
        for (a, b) in zip(actual, expected) { #expect(abs(a - b) < 0.01) }
    }
}
