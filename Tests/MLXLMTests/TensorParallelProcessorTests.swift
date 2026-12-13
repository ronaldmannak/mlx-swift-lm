// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import Testing

@Suite struct TensorParallelProcessorTests {
    private struct TextTokenizer: Tokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            guard additionalContext != nil else { throw TokenizerError.missingChatTemplate }
            #expect(messages.first?["content"] as? String == "Looking it up")
            #expect(messages.first?["reasoning_content"] as? String == "Recorded reasoning")
            #expect(messages.last?["tool_call_id"] as? String == "call-1")
            #expect(tools?.first?["name"] as? String == "lookup")
            #expect(additionalContext?["enable_thinking"] as? Bool == false)
            return [1, 2]
        }
    }

    private struct ImageProcessor: UserInputProcessor {
        func prepare(input: UserInput) throws -> LMInput {
            #expect(input.images.count == 1)
            return LMInput(tokens: MLXArray([3, 4]))
        }
    }

    @Test("A vision host uses the text template and delegates only attached media")
    func textAndImageRouting() async throws {
        let host = LLMUserInputProcessor(
            tokenizer: TextTokenizer(), messageGenerator: DefaultMessageGenerator(),
            mediaProcessor: ImageProcessor())
        var assistant = Chat.Message.assistant("Looking it up")
        assistant.reasoning = "Recorded reasoning"
        let input = UserInput(
            chat: [assistant, .tool("Result", id: "call-1")], tools: [["name": "lookup"]],
            additionalContext: ["enable_thinking": false])
        let text = try await host.prepare(input: input)
        #expect(text.text.tokens.asArray(Int.self) == [1, 2])

        let image = UserInput(chat: [.user("Describe", images: [.array(MLXArray([1]))])])
        let media = try await host.prepare(input: image)
        #expect(media.text.tokens.asArray(Int.self) == [3, 4])

        let plain = try await host.prepare(input: UserInput(chat: [.user("A"), .assistant("B")]))
        #expect(plain.text.tokens.asArray(Int.self) == "A\n\nB".utf8.map(Int.init))
    }
}
