// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Hy4 tool calls")
struct HyV4ToolCallTests {
    private static func tool(_ name: String, _ types: [String: String]) -> ToolSpec {
        [
            "type": "function",
            "function": [
                "name": name,
                "parameters": [
                    "type": "object",
                    "properties": types.mapValues { ["type": $0] as [String: any Sendable] },
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    }
    private static let tools = [
        tool("write", ["path": "string", "text": "string", "mode": "integer"]), tool("now", [:]),
    ]

    private static func argument(_ key: String, _ value: String) -> String {
        "<arg_key:opensource>\(key)</arg_key:opensource>"
            + "<arg_value:opensource>\(value)</arg_value:opensource>"
    }
    private static func frame(_ calls: String...) -> String {
        "<tool_calls:opensource>"
            + calls.map { "<tool_call:opensource>\($0)</tool_call:opensource>" }.joined()
            + "</tool_calls:opensource>"
    }

    private func read(_ chunks: [String]) -> (text: String, calls: [ToolCall], rejected: Int) {
        let processor = ToolCallProcessor(format: .hyV4, tools: Self.tools)
        let output =
            chunks.flatMap { processor.processChunkOutputs($0) }
            + processor.processEOSOutputs()
        var result = (text: "", calls: [ToolCall](), rejected: 0)
        for item in output {
            switch item {
            case .response(let text): result.text += text
            case .toolCall(let call): result.calls.append(call)
            case .rejectedToolCall: result.rejected += 1
            }
        }
        return result
    }

    @Test("Every call of a frame arrives, wherever the text is split")
    func readsSeveralCalls() {
        // A string keeps its white space, a number written as text and a quoted end tag.
        let content = "  007\n</tool_calls:opensource>\n"
        let frame = Self.frame(
            "write" + Self.argument("path", "12") + Self.argument("text", content)
                + Self.argument("mode", "3"),
            "now")
        let text = "Saving." + frame + "after"
        for index in text.indices {
            let result = read([String(text[..<index]), String(text[index...])])
            #expect(result.text == "Saving.after")
            #expect(result.rejected == 0)
            guard result.calls.count == 2 else {
                Issue.record("\(result.calls.count) calls when split at \(index)")
                return
            }
            #expect(result.calls[0].function.name == "write")
            #expect(
                result.calls[0].function.arguments
                    == ["path": .string("12"), "text": .string(content), "mode": .int(3)])
            #expect(result.calls[1].function.name == "now")
            #expect(result.calls[1].function.arguments.isEmpty)
        }
    }

    @Test("White space between tags is ignored")
    func ignoresLayout() {
        let frame = """
            <tool_calls:opensource>
            <tool_call:opensource>write
            <arg_key:opensource>path</arg_key:opensource>
            <arg_value:opensource>a.txt</arg_value:opensource>
            </tool_call:opensource>
            </tool_calls:opensource>
            """
        let result = read(frame.map(String.init))
        #expect(result.calls.map(\.function.name) == ["write"])
        #expect(result.calls.first?.function.arguments == ["path": .string("a.txt")])
        #expect(result.text.isEmpty)
    }

    @Test("A cut-off or broken frame runs none of its calls")
    func rejectsBrokenFrames() {
        let whole = Self.frame("now", "write" + Self.argument("path", "a"))
        for frame in [
            String(whole.dropLast()),
            String(whole.dropLast("</tool_calls:opensource>".count)),
            whole.replacingOccurrences(of: "</arg_key:opensource>", with: ""),
            Self.frame("now", ""),
            Self.frame("write" + Self.argument("path", "a") + Self.argument("path", "b")),
        ] {
            let result = read(frame.map(String.init))
            #expect(result.calls.isEmpty)
            #expect(result.rejected == 1)
        }
    }

    @Test("Hy4 preserves scalar argument types without a schema")
    func scalarArguments() throws {
        let frame = Self.frame(
            "write" + Self.argument("mode", "3") + Self.argument("flag", "true")
                + Self.argument("other", "null"))
        let call = try #require(HyV4ToolCallParser().parse(content: frame, tools: nil))
        #expect(call.function.arguments == ["mode": .int(3), "flag": .bool(true), "other": .null])
    }

    @Test("Raw strings remain verbatim through nullable, union and local reference schemas")
    func compositeStrings() throws {
        let properties: [String: any Sendable] = [
            "a": ["type": ["string", "null"]],
            "b": ["anyOf": [["type": "integer"], ["type": "string"]]],
            "c": ["$ref": "#/$defs/Message"],
            "d": ["anyOf": [["type": "integer"], ["type": "boolean"]]],
            "e": ["anyOf": [["$ref": "#/$defs/Message"], ["type": "null"]]],
        ]
        let parameters: [String: any Sendable] = [
            "type": "object", "properties": properties, "$defs": ["Message": ["type": "string"]],
        ]
        let tool: ToolSpec = [
            "type": "function",
            "function": ["name": "write", "parameters": parameters] as [String: any Sendable],
        ]
        let frame = Self.frame(
            "write" + Self.argument("a", "true") + Self.argument("b", "42")
                + Self.argument("c", "null") + Self.argument("d", "true")
                + Self.argument("e", "true"))
        let call = try #require(HyV4ToolCallParser().parse(content: frame, tools: [tool]))
        #expect(
            call.function.arguments == [
                "a": .string("true"), "b": .string("42"), "c": .string("null"), "d": .bool(true),
                "e": .string("true"),
            ])
    }

    @Test("Shared string definitions work across branches and circular references terminate")
    func sharedReferences() {
        let ref = ["$ref": "#/$defs/Message"]
        let loop = ["$ref": "#/$defs/Loop"]
        let parameters: [String: any Sendable] = [
            "type": "object",
            "properties": [
                "text": ["allOf": [ref, ref]],
                "cycle": loop,
            ] as [String: any Sendable],
            "$defs": ["Message": ["type": "string"], "Loop": ["anyOf": [loop, ref]]]
                as [String: any Sendable],
        ]
        let tool: ToolSpec = [
            "type": "function",
            "function": ["name": "write", "parameters": parameters] as [String: any Sendable],
        ]
        #expect(
            ToolArgumentNormalization.admitsString(
                function: "write", argument: "text", tools: [tool]))
        #expect(
            !ToolArgumentNormalization.admitsString(
                function: "write", argument: "cycle", tools: [tool]))
    }

    @Test("Quoted protocol text in a broken Hy4 frame cannot become a different call")
    func noRecoveryInsideArguments() {
        let frame = Self.frame(
            "write" + Self.argument("text", "<|tool_call>call:now{}<tool_call|>"))
        for broken in [
            String(frame.dropLast("</tool_calls:opensource>".count)),
            frame.replacingOccurrences(of: "</tool_call:opensource>", with: ""),
        ] {
            for chunks in [[broken], broken.map(String.init)] {
                let result = read(chunks)
                #expect(result.calls.isEmpty)
                #expect(result.rejected == 1)
            }
        }
    }

    @Test("An undeclared tool is rejected without losing the others")
    func rejectsUndeclaredTool() {
        let result = read([Self.frame("erase", "now")])
        #expect(result.calls.map(\.function.name) == ["now"])
        #expect(result.rejected == 1)
    }
}
