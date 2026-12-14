// Text-only mode of DeepSeek-V4.1-Flash's encode_messages(..., thinking_mode="chat").

import MLX
import MLXLMCommon

struct DeepseekV41Processor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let messageGenerator: any MessageGenerator

    func prepare(input: UserInput) throws -> LMInput {
        guard input.images.isEmpty, input.videos.isEmpty, input.audios.isEmpty else {
            throw DeepseekV41Error("The text decoder does not accept media")
        }
        let messages = messageGenerator.generate(from: input)
        do {
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext)
            return LMInput(tokens: MLXArray(tokens))
        } catch TokenizerError.missingChatTemplate {
            if let tools = input.tools, !tools.isEmpty {
                throw DeepseekV41Error("Tool use requires a chat template")
            }
            let prompt = try chatPrompt(messages)
            return LMInput(
                tokens: MLXArray(tokenizer.encode(text: prompt, addSpecialTokens: false)))
        }
    }

    private func chatPrompt(_ messages: [Message]) throws -> String {
        var prompt = "<｜begin▁of▁sentence｜>"
        for (index, message) in messages.enumerated() {
            guard let role = message["role"] as? String else {
                throw DeepseekV41Error("Missing message role")
            }
            if role == "tool" || message["tool_calls"] != nil || message["tools"] != nil {
                throw DeepseekV41Error("Tool messages require a chat template")
            }
            let content = try text(message["content_blocks"] ?? message["content"])
            guard !content.contains("<｜deepseek_image｜>") else {
                throw DeepseekV41Error("The text decoder does not accept image placeholders")
            }

            switch role {
            case "system":
                prompt += "<｜System｜>" + content
            case "user":
                // Adjacent user messages form a single turn.
                let continuation = index > 0 && messages[index - 1]["role"] as? String == "user"
                prompt += (continuation ? "\n\n" : "<｜User｜>") + content
            case "assistant":
                prompt += content + "<｜end▁of▁sentence｜>"
            default:
                throw DeepseekV41Error("Unsupported message role \(role)")
            }
            if role == "user" || (role == "system" && index > 0),
                index + 1 == messages.count || messages[index + 1]["role"] as? String == "assistant"
            {
                prompt += "<｜Assistant｜></think>"
            }
        }
        return prompt
    }

    private func text(_ content: (any Sendable)?) throws -> String {
        if let string = content as? String { return string }
        guard let blocks = content as? [Message] else {
            throw DeepseekV41Error("Expected text message content")
        }
        return try blocks.map { block in
            guard block["type"] as? String == "text", let text = block["text"] as? String else {
                throw DeepseekV41Error("Only text content blocks are supported")
            }
            return text
        }.joined(separator: "\n\n")
    }
}
