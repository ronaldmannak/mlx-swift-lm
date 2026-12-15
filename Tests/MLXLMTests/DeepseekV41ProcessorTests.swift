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

    func testPrimingWithMarkerAfterThinkingStart() throws {
        let processor = DeepseekV41Processor(
            tokenizer: ChatTokenizer(), messageGenerator: DefaultMessageGenerator())
        let config = ModelConfiguration(id: "v41", reasoningConfig: .deepseekV41)
        for messages: [Message] in [
            [["role": "user", "content": "B", "task": "action"]],
            [["role": "user", "content": "A"], ["role": "latest_reminder", "content": "Now"]],
        ] {
            for enabled in [true, false] {
                let input = try processor.prepare(
                    input: UserInput(
                        messages: messages,
                        additionalContext: ["enable_thinking": enabled]))
                XCTAssertEqual(
                    promptPrimesReasoning(
                        input: input, modelConfiguration: config,
                        tokenizer: ChatTokenizer()), enabled)
            }
        }
    }

    func testTemplateTakesPrecedence() throws {
        let input = UserInput(prompt: "A", additionalContext: ["template": 42])
        XCTAssertEqual(try tokens(input), [42])
    }

    func testCustomTemplateHandlesDeveloperRoleBeforeNativeValidation() throws {
        let messages: [Message] = [
            ["role": "developer", "content": "Answer briefly."],
            ["role": "user", "content": "A"],
        ]
        XCTAssertEqual(
            try tokens(UserInput(messages: messages, additionalContext: ["template": 42])), [42])
        XCTAssertThrowsError(try tokens(UserInput(messages: messages)))
    }

    func testCustomTemplateCannotHideImageOrToolResultBlocks() throws {
        let template: Message = ["template": 42]
        for message: Message in [
            ["role": "user", "content": "A<｜deepseek_image｜>"],
            ["role": "user", "content": [["type": "text", "text": "<｜deepseek_image｜>"]]],
            ["role": "user", "content": [["type": "image"]]],
            ["role": "user", "content_blocks": [["type": "image_url"]]],
            ["role": "user", "content": [["type": "tool_result", "content": "unmatched"]]],
        ] {
            XCTAssertThrowsError(
                try tokens(UserInput(messages: [message], additionalContext: template)),
                "Unexpectedly accepted \(message)")
        }
    }

    func testNativeToolsAndThinkingOverridePlainChatTemplate() throws {
        let input = UserInput(
            prompt: "A", tools: [["type": "function", "function": ["name": "lookup"]]],
            additionalContext: ["template": 42, "enable_thinking": true, "reasoning_effort": "low"])
        let prompt = String(decoding: try tokens(input).map(UInt8.init), as: UTF8.self)
        XCTAssertTrue(prompt.hasPrefix("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "))
        XCTAssertTrue(prompt.contains("### Available Tool Schemas\n\n{\"name\": \"lookup\"}"))
        XCTAssertTrue(prompt.hasSuffix("<｜User｜>A<｜Assistant｜><think>"))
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
