// Reference: deepseek-ai/DeepSeek-V4.1-Flash, encoding/encoding.py.

import Foundation

extension ReasoningConfig {
    /// The prompt opens the thinking span. The assistant must close it
    /// before emitting any DSML, so a call inside the span stays inert.
    public static let deepseekV41 = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>",
        promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: false),
        isSpecialToken: true)
}

/// The V4.1 wire format is shared by the text and vision processors.
package enum DeepseekV41Chat {
    private typealias DSML = DeepseekV41ToolCallParser
    package static let image = "<｜deepseek_image｜>"

    private struct Invalid: LocalizedError {
        let errorDescription: String?
        init(_ reason: String) { errorDescription = "DeepSeek-V4.1: " + reason }
    }

    private struct Part {
        let text: String
        var resultID: String?
    }

    private struct Turn {
        let role: String
        let message: Message
        var parts: [Part]
        var calls: [Message]
        var tools: [ToolSpec]
        var content: String { parts.map(\.text).joined(separator: "\n\n") }
    }

    /// Encode a complete transcript, including BOS and the assistant's
    /// generation header. The caller must disable tokenizer-added special tokens.
    package static func render(
        messages: [Message], tools: [ToolSpec]? = nil, additionalContext: Message? = nil,
        allowImages: Bool = false
    ) throws -> String {
        try prompt(
            messages: messages, tools: tools, additionalContext: additionalContext,
            allowImages: allowImages
        ).text
    }

    package static func prompt(
        messages: [Message], tools: [ToolSpec]?, additionalContext: Message?, allowImages: Bool
    ) throws -> (text: String, primed: Bool) {
        var primed = false
        let context = additionalContext ?? [:]
        for key in ["enable_thinking", "drop_thinking", "preserve_thinking"] {
            guard let value = context[key] else { continue }
            guard case .bool = JSONValue.from(value) else {
                throw Invalid("\(key) must be a boolean")
            }
        }
        let effort = try reasoningEffort(context)
        var messages = messages
        if tools?.isEmpty == false || context["response_format"] != nil {
            if messages.first?["role"] as? String != "system" {
                messages.insert(["role": "system", "content": ""], at: 0)
            }
            if let tools, !tools.isEmpty { messages[0]["tools"] = tools }
            if let schema = context["response_format"] { messages[0]["response_format"] = schema }
        }
        let turns = try merge(messages, allowImages: allowImages)
        // A result continues the current reasoning turn. Only a real user
        // message or a mid-conversation system message starts a new one.
        let lastUser =
            turns.indices.last {
                let turn = turns[$0]
                if turn.role == "system" { return $0 > 0 }
                return turn.role == "user" && turn.parts.contains { $0.resultID == nil }
            } ?? -1
        let drop =
            (context["drop_thinking"] as? Bool ?? true)
            && !(context["preserve_thinking"] as? Bool ?? false)
            && !turns.contains { !$0.tools.isEmpty }
        var prompt = "<｜begin▁of▁sentence｜>"
        if let effort, !turns.isEmpty {
            prompt += "<｜System｜>Reasoning Effort: \(effort) "
            prompt += "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        }
        for (index, turn) in turns.enumerated() {
            let thinking = effort != nil && (!drop || index >= lastUser)
            if turn.role != "latest_reminder" { primed = false }
            switch turn.role {
            case "system":
                if index > 0 || effort == nil { prompt += "<｜System｜>" }
                prompt += turn.content
                if !turn.tools.isEmpty { prompt += try "\n\n" + instructions(turn.tools) }
                if let schema = turn.message["response_format"] {
                    prompt +=
                        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                    prompt += try json(schema)
                }
            case "user":
                prompt += "<｜User｜>" + turn.content
            case "assistant":
                let previous = turns[..<index].last { $0.role != "latest_reminder" }
                let task = previous?.message["task"] as? String
                if thinking, task == nil || task == "action" {
                    prompt += (turn.message["reasoning_content"] as? String ?? "") + "</think>"
                }
                prompt += turn.content
                if !turn.calls.isEmpty {
                    let calls = try turn.calls.map(invocation).joined(separator: "\n")
                    if !turn.content.hasSuffix("\n\n") { prompt += "\n\n" }
                    prompt += "\(DSML.open)\n\(calls)\n\(DSML.close)"
                }
                if turn.message["wo_eos"] as? Bool != true { prompt += "<｜end▁of▁sentence｜>" }
            case "latest_reminder":
                prompt += "<｜latest_reminder｜>" + turn.content
            default:
                throw Invalid("Unsupported role \(turn.role)")
            }
            guard
                index + 1 == turns.count
                    || ["assistant", "latest_reminder"].contains(turns[index + 1].role)
            else { continue }
            if let task = turn.message["task"] {
                guard let task = task as? String,
                    ["action", "query", "authority", "domain", "title", "read_url"].contains(task)
                else { throw Invalid("Unknown task") }
                if task == "action" {
                    primed = thinking
                    prompt += "<｜Assistant｜>" + (thinking ? "<think>" : "</think>")
                }
                prompt += "<｜\(task)｜>"
            } else if turn.role == "user" || (turn.role == "system" && index > 0) {
                primed = thinking
                prompt += "<｜Assistant｜>" + (thinking ? "<think>" : "</think>")
            }
        }
        guard allowImages || !prompt.contains(image) else {
            throw Invalid("The text decoder does not accept image placeholders")
        }
        return (prompt, primed)
    }

    private static func reasoningEffort(_ context: Message) throws -> Int? {
        var enabled = context["enable_thinking"] as? Bool
        if let mode = context["thinking_mode"] {
            guard let mode = mode as? String, ["thinking", "chat"].contains(mode) else {
                throw Invalid("thinking_mode must be thinking or chat")
            }
            enabled = mode == "thinking"
        }
        guard let value = context["reasoning_effort"] else { return enabled == true ? 75 : nil }
        let budget: Int
        switch JSONValue.from(value) {
        case .int(let n) where (1 ... 100).contains(n): budget = n
        case .string("low"): budget = 50
        case .string("high"): budget = 75
        case .string("max"): budget = 100
        default:
            throw Invalid("reasoning_effort must be low, high, max or an integer from 1 to 100")
        }
        return enabled == false ? nil : budget
    }

    private static func merge(_ messages: [Message], allowImages: Bool) throws -> [Turn] {
        var turns = [Turn]()
        for message in messages {
            guard let role = message["role"] as? String else {
                throw Invalid("Missing message role")
            }
            var parts = try content(
                message["content_blocks"] ?? message["content"], allowImages: allowImages)
            if role == "tool" {
                let body = parts.map(\.text).joined(separator: "\n\n")
                parts = [
                    Part(
                        text: "<tool_result>\(body)</tool_result>",
                        resultID: message["tool_call_id"] as? String ?? "")
                ]
            }
            let calls = message["tool_calls"] as? [Message] ?? []
            let tools = message["tools"] as? [ToolSpec] ?? []
            guard message["tool_calls"] == nil || message["tool_calls"] is [Message],
                message["tools"] == nil || message["tools"] is [ToolSpec],
                calls.isEmpty || role == "assistant", tools.isEmpty || role == "system"
            else {
                throw Invalid(
                    "Tool definitions belong to system messages and calls to assistant messages")
            }
            if role == "user" || role == "tool", turns.last?.role == "user",
                turns.last?.message["task"] == nil, message["task"] == nil
            {
                turns[turns.count - 1].parts.append(contentsOf: parts)
                continue
            }
            turns.append(
                Turn(
                    role: role == "tool" ? "user" : role, message: message, parts: parts,
                    calls: calls, tools: tools))
        }
        for i in turns.indices where turns[i].role == "user" {
            let parts = turns[i].parts
            let indices = parts.indices.filter { parts[$0].resultID != nil }
            guard !indices.isEmpty else { continue }
            guard i > 0, !turns[i - 1].calls.isEmpty else {
                throw Invalid("Tool result without a preceding assistant call")
            }
            let calls = turns[i - 1].calls
            var order = [String: Int]()
            for (index, call) in calls.enumerated() {
                let function = call["function"] as? Message
                if let id = (call["id"] ?? function?["id"]) as? String { order[id] = index }
            }
            let sorted = indices.sorted {
                (order[parts[$0].resultID ?? ""] ?? 0) < (order[parts[$1].resultID ?? ""] ?? 0)
            }
            var sources = Array(parts.indices)
            for (slot, source) in zip(indices, sorted) { sources[slot] = source }
            // VLM pixels arrive separately and retain their source order. Never
            // pair a reordered placeholder with another result's image.
            if allowImages, indices != sorted {
                let images = sources.filter { parts[$0].text.contains(image) }
                guard images == images.sorted() else {
                    throw Invalid("Supply image-bearing tool results in the original call order")
                }
            }
            turns[i].parts = sources.map { parts[$0] }
        }
        return turns
    }

    private static func content(_ value: (any Sendable)?, allowImages: Bool) throws -> [Part] {
        guard let value, !(value is NSNull) else { return [] }
        if let text = value as? String { return [Part(text: text)] }
        guard let blocks = value as? [Message] else { throw Invalid("Invalid message content") }
        return try blocks.map { block in
            switch block["type"] as? String {
            case "text":
                guard let text = block["text"] as? String else {
                    throw Invalid("Missing block text")
                }
                return Part(text: text)
            case "image", "image_url":
                guard allowImages else { throw Invalid("The text decoder does not accept images") }
                return Part(text: image)
            case "tool_result":
                let body = try content(block["content"], allowImages: allowImages).map(\.text)
                    .joined(separator: "\n\n")
                return Part(
                    text: "<tool_result>\(body)</tool_result>",
                    resultID: block["tool_use_id"] as? String ?? "")
            default:
                throw Invalid("Unsupported content block")
            }
        }
    }

    /// The application-facing name retains the namespace, so two tools with
    /// the same bare name cannot authorize one another.
    static func qualifiedTool(_ tool: ToolSpec) throws -> ToolSpec {
        guard var function = tool["function"] as? Message, var name = function["name"] as? String
        else {
            throw Invalid("Expected a function with a name")
        }
        let nested = function.removeValue(forKey: "namespace")
        if let namespace = tool["namespace"] ?? nested {
            let details = namespace as? Message
            guard let prefix = (details?["name"] ?? namespace) as? String,
                !prefix.isEmpty, !prefix.contains("::")
            else { throw Invalid("Invalid tool namespace") }
            if !name.contains("::") { name = prefix + "::" + name }
            guard name.hasPrefix(prefix + "::") else {
                throw Invalid("Conflicting tool namespaces")
            }
            if let description = details?["description"] as? String, !description.isEmpty {
                function["description"] =
                    description + "\n" + (function["description"] as? String ?? "")
            }
        }
        guard DSML.validName(name, qualified: true) else { throw Invalid("Invalid tool name") }
        function["name"] = name
        return ["type": "function", "function": function]
    }

    private static func invocation(_ call: Message) throws -> String {
        let qualified = try qualifiedTool(call)
        guard let function = qualified["function"] as? Message,
            let name = function["name"] as? String
        else { throw Invalid("Invalid function") }
        var arguments = function["arguments"] ?? Message()
        // OpenAI histories sometimes encode the arguments object twice.
        for _ in 0 ..< 2 {
            guard let raw = arguments as? String else { break }
            let parsed = try JSONSerialization.jsonObject(
                with: Data(raw.utf8), options: .fragmentsAllowed)
            arguments = asSendable(parsed)
        }
        guard let values = arguments as? Message else {
            throw Invalid("Expected a tool arguments object")
        }
        let parameters = try values.keys.sorted().map { key in
            guard DSML.validName(key), let value = values[key] else {
                throw Invalid("Invalid parameter name")
            }
            let string = ((value as? JSONValue)?.sendableValue ?? value) as? String
            let body = try string ?? json(value)
            guard !body.contains(DSML.endParameter) else {
                throw Invalid("Parameter contains its own closing delimiter")
            }
            return
                "<｜DSML｜ parameter name=\"\(key)\" string=\"\(string != nil)\">\(body)\(DSML.endParameter)"
        }
        return "<｜DSML｜ invoke name=\"\(name)\">\n" + parameters.joined(separator: "\n")
            + "\n</｜DSML｜ invoke>"
    }

    // Keep a stable schema order across renders, with Python's default JSON separators.
    private static func json(_ raw: any Sendable) throws -> String {
        let value = (raw as? JSONValue)?.sendableValue ?? raw
        if let object = value as? Message {
            let priority = ["name", "description", "parameters", "type", "properties", "required"]
            let keys = object.keys.sorted().sorted {
                (priority.firstIndex(of: $0) ?? priority.count)
                    < (priority.firstIndex(of: $1) ?? priority.count)
            }
            let entries = try keys.map { key in try json(key) + ": " + json(object[key]!) }
            return "{" + entries.joined(separator: ", ") + "}"
        }
        if let list = value as? [any Sendable] {
            return try "[" + list.map(json).joined(separator: ", ") + "]"
        }
        let data = try JSONSerialization.data(
            withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes])
        return String(decoding: data, as: UTF8.self)
    }

    private static func instructions(_ tools: [ToolSpec]) throws -> String {
        let schemas = try tools.map { tool in
            try json(qualifiedTool(tool)["function"]!)
        }.joined(separator: "\n")
        return """
            ## Tools

            You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

            <｜DSML｜ calls>
            <｜DSML｜ invoke name="$TOOL_NAME">
            <｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
            ...
            </｜DSML｜ invoke>
            <｜DSML｜ invoke name="$TOOL_NAME2">
            ...
            </｜DSML｜ invoke>
            </｜DSML｜ calls>

            String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

            If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

            Otherwise, output directly after </think> with tool calls or final response.

            ### Available Tool Schemas

            \(schemas)

            You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.

            """
    }
}
