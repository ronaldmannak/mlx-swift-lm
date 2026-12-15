import MLX
import MLXLMCommon

extension DeepseekV41Model {
    public var toolCallFormat: ToolCallFormat? { .dsmlV41 }
    public var reasoningConfig: ReasoningConfig? { .deepseekV41 }
}

package struct DeepseekV41Processor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let messageGenerator: any MessageGenerator

    package init(tokenizer: any Tokenizer, messageGenerator: any MessageGenerator) {
        self.tokenizer = tokenizer
        self.messageGenerator = messageGenerator
    }

    package func prepare(input: UserInput) throws -> LMInput {
        guard input.images.isEmpty, input.videos.isEmpty, input.audios.isEmpty else {
            throw DeepseekV41Error("The text decoder does not accept media")
        }
        let messages = messageGenerator.generate(from: input)
        let (tokens, primed) = try encode(input: input, messages: messages, allowImages: false)
        var result = LMInput(tokens: MLXArray(tokens))
        result.reasoningPrimed = primed
        return result
    }

    package func encode(input: UserInput, messages: [Message], allowImages: Bool) throws -> (
        [Int], Bool?
    ) {
        // Retain custom tokenizer templates for plain chat. Native DSML, image
        // placement and reasoning controls must agree with the response decoder.
        let controls = [
            "enable_thinking", "thinking_mode", "reasoning_effort", "drop_thinking",
            "preserve_thinking", "response_format",
        ]
        let native =
            allowImages || input.tools?.isEmpty == false
            || controls.contains { input.additionalContext?[$0] != nil }
            || messages.contains { message in
                message["role"] as? String == "tool" || message["tools"] != nil
                    || message["tool_calls"] != nil || message["reasoning_content"] != nil
                    || message["response_format"] != nil || message["task"] != nil
                    || message["wo_eos"] != nil || message["role"] as? String == "latest_reminder"
                    || Self.requiresNativeContent(message)
            }
        if !native {
            do {
                return (
                    try tokenizer.applyChatTemplate(
                        messages: messages, tools: input.tools,
                        additionalContext: input.additionalContext), nil
                )
            } catch TokenizerError.missingChatTemplate {
                // Upstream checkpoints ship encoding.py in place of a Jinja template.
            }
        }
        let prompt = try DeepseekV41Chat.prompt(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext,
            allowImages: allowImages)
        return (tokenizer.encode(text: prompt.text, addSpecialTokens: false), prompt.primed)
    }

    private static func requiresNativeContent(_ message: Message) -> Bool {
        let content = message["content_blocks"] ?? message["content"]
        if let text = content as? String { return text.contains(DeepseekV41Chat.image) }
        guard let blocks = content as? [Message] else { return false }
        return blocks.contains { block in
            switch block["type"] as? String {
            case "image", "image_url", "tool_result": true
            case "text": (block["text"] as? String)?.contains(DeepseekV41Chat.image) == true
            default: false
            }
        }
    }
}
