import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXLLM

final class DeepseekV41ProcessorTests: XCTestCase {
    private struct ChatTokenizer: Tokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            (addSpecialTokens ? [999] : []) + text.utf8.map(Int.init)
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            if let value = additionalContext?["template"] as? Int {
                return [value]
            }
            throw TokenizerError.missingChatTemplate
        }
    }

    private func tokens(_ input: UserInput) throws -> [Int] {
        try DeepseekV41Processor(
            tokenizer: ChatTokenizer(), messageGenerator: DefaultMessageGenerator()
        )
        .prepare(input: input).text.tokens.asArray(Int.self)
    }

    // DeepSeek's encode_messages(..., thinking_mode="chat").
    func testPlainTextAndTextBlocksRenderOneUserTurn() throws {
        let expected = "<｜begin▁of▁sentence｜><｜User｜>A\n\nB<｜Assistant｜></think>"
        let blocks = [["type": "text", "text": "A"], ["type": "text", "text": "B"]]
        let messages = UserInput(messages: [["role": "user", "content": blocks]])
        XCTAssertEqual(try tokens(messages), expected.utf8.map(Int.init))
        XCTAssertEqual(try tokens(UserInput(prompt: "A\n\nB")), expected.utf8.map(Int.init))
    }

    func testMissingTemplateRendersChat() throws {
        let expected =
            "<｜begin▁of▁sentence｜><｜System｜>Answer briefly."
            + "<｜User｜>A<｜Assistant｜></think>B<｜end▁of▁sentence｜>"
            + "<｜User｜>C\n\nD<｜Assistant｜></think>"
        let input = UserInput(chat: [
            .system("Answer briefly."), .user("A"), .assistant("B"), .user("C"), .user("D"),
        ])
        XCTAssertEqual(try tokens(input), expected.utf8.map(Int.init))
    }

    func testMidConversationSystemMessageStartsTurn() throws {
        let expected =
            "<｜begin▁of▁sentence｜><｜User｜>A<｜Assistant｜></think>B"
            + "<｜end▁of▁sentence｜><｜System｜>Continue.<｜Assistant｜></think>"
        let input = UserInput(chat: [.user("A"), .assistant("B"), .system("Continue.")])
        XCTAssertEqual(try tokens(input), expected.utf8.map(Int.init))
    }

    func testTemplateTakesPrecedence() throws {
        let input = UserInput(prompt: "A", additionalContext: ["template": 42])
        XCTAssertEqual(try tokens(input), [42])
    }

    func testUnsupportedInputsDoNotSilentlyLoseContent() {
        XCTAssertThrowsError(try tokens(UserInput(prompt: "A", tools: [["name": "lookup"]])))
        XCTAssertThrowsError(try tokens(UserInput(chat: [.tool("Result", id: "call-1")])))
        XCTAssertThrowsError(try tokens(UserInput(prompt: "A", images: [.array(MLXArray([1]))])))
        XCTAssertThrowsError(try tokens(UserInput(prompt: "<｜deepseek_image｜>")))
        XCTAssertThrowsError(
            try tokens(
                UserInput(messages: [
                    ["role": "user", "content": [["type": "image"]]]
                ])))
    }
}
