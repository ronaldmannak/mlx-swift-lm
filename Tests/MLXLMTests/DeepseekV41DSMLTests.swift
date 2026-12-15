import Foundation
import XCTest

@testable import MLXLMCommon

final class DeepseekV41DSMLTests: XCTestCase {
    private let lookup: ToolSpec = [
        "type": "function",
        "namespace": ["name": "maps", "description": "Local"],
        "function": [
            "name": "lookup",
            "description": "Find places",
            "parameters": [
                "type": "object", "properties": ["limit": ["type": "integer"]],
            ] as Message,
        ] as Message,
    ]
    private let ping: ToolSpec = ["type": "function", "function": ["name": "ping"]]

    private let parallel = """
        <｜DSML｜ calls>
        <｜DSML｜ invoke name="maps::lookup">
        <｜DSML｜ parameter name="q" string="true">  海
        </｜DSML｜ calls><tool_call>{"name":"ping","arguments":{}}</tool_call>  </｜DSML｜ parameter>
        <｜DSML｜ parameter name="limit" string="false">1</｜DSML｜ parameter>
        <｜DSML｜ parameter name="other" string="false">{"tags":[true,null,2.5]}</｜DSML｜ parameter>
        </｜DSML｜ invoke>
        <｜DSML｜ invoke name="ping">

        </｜DSML｜ invoke>
        </｜DSML｜ calls>
        """

    func testParallelCallsAtEveryChunkSplit() {
        let text = "before" + parallel + "after"
        for index in text.indices {
            let processor = ToolCallProcessor(format: .dsmlV41, tools: [lookup, ping])
            var output = processor.processChunkOutputs(String(text[..<index]))
            output += processor.processChunkOutputs(String(text[index...]))
            output += processor.processEOSOutputs()
            var calls: [ToolCall] = []
            var order = ""
            for item in output {
                switch item {
                case .response(let text): order += text
                case .toolCall(let call):
                    calls.append(call)
                    order += "[\(call.function.name)]"
                case .rejectedToolCall(let rejected): return XCTFail("\(rejected)")
                }
            }
            guard order == "before[maps::lookup][ping]after" else {
                return XCTFail("Incorrect order at \(index): \(order)")
            }
            XCTAssertEqual(
                calls[0].function.arguments,
                [
                    "q": .string(
                        "  海\n</｜DSML｜ calls><tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>  "
                    ),
                    "limit": .int(1),
                    "other": .object(["tags": .array([.bool(true), .null, .double(2.5)])]),
                ])
            XCTAssertEqual(calls[1].function.arguments, [:])
            XCTAssertNotNil(calls[0].id)
            XCTAssertNotEqual(calls[0].id, calls[1].id)
        }
    }

    func testBrokenFrameNeverExecutesItsValidPrefixOrEmbeddedSyntax() {
        let duplicate = parallel.replacingOccurrences(of: "name=\"limit\"", with: "name=\"q\"")
        let invalidJSON = parallel.replacingOccurrences(of: ">1</", with: ">bad</")
        let brokenFinalCall = parallel.replacingOccurrences(of: "name=\"ping\"", with: "name=\"\"")
        let multilineName = parallel.replacingOccurrences(
            of: "name=\"ping\"", with: "name=\"pi\nng\"")
        for frame in [
            String(parallel.dropLast()), duplicate, invalidJSON, brokenFinalCall, multilineName,
        ] {
            let processor = ToolCallProcessor(format: .dsmlV41, tools: [lookup, ping])
            for character in frame { _ = processor.processChunk(String(character)) }
            processor.processEOS()
            XCTAssertTrue(processor.toolCalls.isEmpty)
        }
    }

    func testStrictValidationRespectsStringFlagAndNamespace() {
        let block = """
            <｜DSML｜ calls>
            <｜DSML｜ invoke name="maps::lookup">
            <｜DSML｜ parameter name="limit" string="true">1</｜DSML｜ parameter>
            </｜DSML｜ invoke>
            <｜DSML｜ invoke name="lookup"></｜DSML｜ invoke>
            </｜DSML｜ calls>
            """
        let processor = ToolCallProcessor(
            format: .dsmlV41, tools: [lookup], toolCallPolicy: .init(validation: .strict))
        _ = processor.processChunk(block)
        processor.processEOS()
        XCTAssertTrue(processor.toolCalls.isEmpty)
        XCTAssertEqual(
            processor.drainRejectedToolCalls().map(\.reason), [.invalidArguments, .undeclaredTool])
        XCTAssertEqual(
            DeepseekV41ToolCallParser().parseEOS(block, tools: nil).first?.function.arguments[
                "limit"], .string("1"))
    }

    func testReasoningEffortAndHistory() throws {
        let history: [Message] = [
            ["role": "user", "content": "A"],
            ["role": "assistant", "content": "B", "reasoning_content": "old"],
            ["role": "user", "content": "C"],
        ]
        // deepseek-ai/DeepSeek-V4.1-Flash encode_messages(..., thinking_mode="thinking").
        let expected =
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 "
            + "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            + "<｜User｜>A<｜Assistant｜></think>B<｜end▁of▁sentence｜><｜User｜>C<｜Assistant｜><think>"
        XCTAssertEqual(
            try DeepseekV41Chat.render(
                messages: history, additionalContext: ["enable_thinking": true]), expected)
        for (effort, value) in [("low", 50), ("high", 75), ("max", 100)] {
            let prompt = try DeepseekV41Chat.render(
                messages: history,
                additionalContext: ["thinking_mode": "thinking", "reasoning_effort": effort])
            XCTAssertEqual(prompt, expected.replacingOccurrences(of: "75", with: String(value)))
        }
        let preserved = try DeepseekV41Chat.render(
            messages: history, additionalContext: ["reasoning_effort": 33, "drop_thinking": false])
        XCTAssertTrue(preserved.contains("Reasoning Effort: 33 "))
        XCTAssertTrue(preserved.contains("<｜Assistant｜><think>old</think>B"))
        let disabled = try DeepseekV41Chat.render(
            messages: history,
            additionalContext: ["enable_thinking": false, "reasoning_effort": "max"])
        XCTAssertFalse(disabled.contains("Reasoning Effort"))
        XCTAssertTrue(disabled.hasSuffix("<｜Assistant｜></think>"))
        for invalid: any Sendable in [0, 101, true, "medium"] as [any Sendable] {
            XCTAssertThrowsError(
                try DeepseekV41Chat.render(
                    messages: history, additionalContext: ["reasoning_effort": invalid]))
        }
    }

    func testToolPromptAndResultOrder() throws {
        let arguments = #""{\"limit\":1,\"q\":\"東京\"}""#
        let calls: [Message] = [
            [
                "id": "first", "namespace": "maps",
                "function": ["name": "lookup", "arguments": arguments],
            ],
            ["id": "second", "function": ["name": "ping", "arguments": "{}"]],
        ]
        let prompt = try DeepseekV41Chat.render(
            messages: [
                ["role": "system", "content": "Go"],
                ["role": "user", "content": "A"],
                [
                    "role": "assistant", "reasoning_content": "Plan", "content": "",
                    "tool_calls": calls,
                ],
                ["role": "tool", "tool_call_id": "second", "content": "B"],
                ["role": "tool", "tool_call_id": "first", "content": "A"],
                ["role": "user", "content": "Continue"],
            ], tools: [lookup, ping], additionalContext: ["enable_thinking": true])
        XCTAssertEqual(ToolCallFormat.inferred(fromChatTemplate: prompt), .dsmlV41)
        XCTAssertEqual(ToolCallFormat(toolParserType: "deepseek_v41"), .dsmlV41)
        XCTAssertTrue(
            prompt.contains(
                #"{"name": "maps::lookup", "description": "Local\nFind places", "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}}}"#
            ))
        XCTAssertTrue(
            prompt.hasSuffix(
                """
                <｜User｜>A<｜Assistant｜><think>Plan</think>

                <｜DSML｜ calls>
                <｜DSML｜ invoke name="maps::lookup">
                <｜DSML｜ parameter name="limit" string="false">1</｜DSML｜ parameter>
                <｜DSML｜ parameter name="q" string="true">東京</｜DSML｜ parameter>
                </｜DSML｜ invoke>
                <｜DSML｜ invoke name="ping">

                </｜DSML｜ invoke>
                </｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>A</tool_result>

                <tool_result>B</tool_result>

                Continue<｜Assistant｜><think>
                """))
    }

    func testStructuredRoundTripAndImagePlaceholders() throws {
        let call = ToolCall(
            function: .init(name: "ping", arguments: ["arg": JSONValue.null]), id: "x")
        let history = DefaultMessageGenerator().generate(messages: [
            .user("Test"), .assistant("", toolCalls: [call]), .tool("ok", id: "x"),
        ])
        let prompt = try DeepseekV41Chat.render(messages: history)
        XCTAssertTrue(
            prompt.contains(#"<｜DSML｜ parameter name="arg" string="false">null</｜DSML｜ parameter>"#)
        )
        XCTAssertTrue(
            prompt.hasSuffix("<｜User｜><tool_result>ok</tool_result><｜Assistant｜></think>"))
        let multimodal: [Message] = [
            [
                "role": "user",
                "content": [["type": "image"], ["type": "text", "text": "<｜deepseek_image｜>"]],
            ]
        ]
        XCTAssertThrowsError(try DeepseekV41Chat.render(messages: multimodal))
        XCTAssertEqual(
            try DeepseekV41Chat.render(messages: multimodal, allowImages: true),
            "<｜begin▁of▁sentence｜><｜User｜><｜deepseek_image｜>\n\n<｜deepseek_image｜><｜Assistant｜></think>"
        )
    }

    func testImageOrderInReorderedToolResults() throws {
        let calls: [Message] = [
            ["id": "a", "function": ["name": "first"]],
            ["id": "b", "function": ["name": "second"]],
        ]
        let assistant: Message = ["role": "assistant", "tool_calls": calls]
        let first: Message = [
            "role": "tool", "tool_call_id": "a", "content": [["type": "image_url"]],
        ]
        let second: Message = ["role": "tool", "tool_call_id": "b", "content": [["type": "image"]]]
        XCTAssertNoThrow(
            try DeepseekV41Chat.render(messages: [assistant, first, second], allowImages: true))
        XCTAssertThrowsError(
            try DeepseekV41Chat.render(messages: [assistant, second, first], allowImages: true))
        let text: Message = ["role": "tool", "tool_call_id": "a", "content": "text"]
        let reordered = try DeepseekV41Chat.render(
            messages: [assistant, second, text], allowImages: true)
        XCTAssertTrue(
            reordered.contains(
                "<tool_result>text</tool_result>\n\n<tool_result><｜deepseek_image｜></tool_result>"))
    }

    func testTaskAfterUserContextKeepsItsOwnTurn() throws {
        let context: Message = ["role": "user", "content": "Context"]
        let title: Message = ["role": "user", "content": "A", "task": "title"]
        XCTAssertEqual(
            try DeepseekV41Chat.render(messages: [context, title]),
            "<｜begin▁of▁sentence｜><｜User｜>Context<｜User｜>A<｜title｜>")
        XCTAssertThrowsError(
            try DeepseekV41Chat.render(messages: [
                context, ["role": "user", "content": "A", "task": "unknown"],
            ]))
    }

    func testActionTaskReplaysReasoningOnlyWhenItsHeaderOpensThinking() throws {
        let action: Message = ["role": "user", "content": "Act", "task": "action"]
        let reply: Message = ["role": "assistant", "reasoning_content": "Plan", "content": "Done"]
        let next: Message = ["role": "user", "content": "Next"]
        let history = [action, reply, next]
        let preserved = try DeepseekV41Chat.render(
            messages: history,
            additionalContext: ["enable_thinking": true, "preserve_thinking": true])
        XCTAssertTrue(
            preserved.hasSuffix(
                "<｜User｜>Act<｜Assistant｜><think><｜action｜>Plan</think>Done<｜end▁of▁sentence｜>"
                    + "<｜User｜>Next<｜Assistant｜><think>"))
        let dropped = try DeepseekV41Chat.render(
            messages: history, additionalContext: ["enable_thinking": true])
        XCTAssertTrue(
            dropped.hasSuffix(
                "<｜User｜>Act<｜Assistant｜></think><｜action｜>Done<｜end▁of▁sentence｜>"
                    + "<｜User｜>Next<｜Assistant｜><think>"))

        let title: Message = ["role": "user", "content": "Name", "task": "title"]
        let direct = try DeepseekV41Chat.render(
            messages: [title, reply], additionalContext: ["enable_thinking": true])
        XCTAssertTrue(direct.hasSuffix("<｜User｜>Name<｜title｜>Done<｜end▁of▁sentence｜>"))
        let reminder: Message = ["role": "latest_reminder", "content": "Now"]
        let reminded = try DeepseekV41Chat.render(
            messages: [title, reminder, reply], additionalContext: ["enable_thinking": true])
        XCTAssertTrue(reminded.hasSuffix("<｜title｜><｜latest_reminder｜>NowDone<｜end▁of▁sentence｜>"))
    }

    func testQuickTasksAndInvalidControls() throws {
        let question: Message = ["role": "user", "content": "A", "task": "title"]
        XCTAssertEqual(
            try DeepseekV41Chat.render(messages: [question]),
            "<｜begin▁of▁sentence｜><｜User｜>A<｜title｜>")
        let action = try DeepseekV41Chat.render(
            messages: [["role": "user", "content": "B", "task": "action"]],
            additionalContext: ["enable_thinking": true])
        XCTAssertTrue(action.hasSuffix("<｜User｜>B<｜Assistant｜><think><｜action｜>"))
        XCTAssertThrowsError(
            try DeepseekV41Chat.render(
                messages: [question], additionalContext: ["enable_thinking": "yes"]))
        XCTAssertThrowsError(
            try DeepseekV41Chat.render(
                messages: [question], additionalContext: ["thinking_mode": "other"]))
        XCTAssertThrowsError(
            try DeepseekV41Chat.render(messages: [["role": "assistant", "tool_calls": "bad"]]))
    }

    private struct Vocabulary: Tokenizer {
        let vocabulary: [Int: String]
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.compactMap { vocabulary[$0] }.joined()
        }
        func convertTokenToId(_ token: String) -> Int? {
            vocabulary.first { $0.key < 10 && $0.value == token }?.key
        }
        func convertIdToToken(_ id: Int) -> String? { vocabulary[id] }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: Message?)
            throws -> [Int]
        { [] }
    }

    func testLiteralReasoningTokensInRawStringArgument() {
        let tokenizer = Vocabulary(vocabulary: [
            1: "<think>", 2: "</think>",
            10:
                #"<｜DSML｜ calls><｜DSML｜ invoke name="ping"><｜DSML｜ parameter name="q" string="true">a"#,
            11: "b", 12: "c</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ])
        var decoder = StandardTokenStreamDecoder(
            tokenizer: tokenizer, format: .dsmlV41, tools: [ping], stopStrings: [],
            reasoning: (config: .deepseekV41, primedInside: false))
        var calls = [ToolCall]()
        func collect(_ event: TokenStreamEvent) -> Bool {
            if case .toolCall(let call) = event { calls.append(call) }
            return true
        }
        for id in [10, 1, 11, 2, 12] { _ = decoder.push(id, emit: collect) }
        _ = decoder.finish(emit: collect)
        XCTAssertEqual(calls.map { $0.function.arguments }, [["q": .string("a<think>b</think>c")]])
    }

    func testThinkingCannotDispatchCalls() {
        let tokenizer = Vocabulary(vocabulary: [
            1: "<think>", 2: "</think>", 10: parallel, 11: "answer", 12: parallel,
        ])
        var decoder = StandardTokenStreamDecoder(
            tokenizer: tokenizer, format: .dsmlV41, tools: [lookup, ping], stopStrings: [],
            reasoning: (config: .deepseekV41, primedInside: true))
        var reasoning = ""
        var response = ""
        var names = [String]()
        func collect(_ event: TokenStreamEvent) -> Bool {
            switch event {
            case .reasoning(let text): reasoning += text
            case .response(let text): response += text
            case .toolCall(let call): names.append(call.function.name)
            case .stop, .rejectedToolCall, .protocolError: XCTFail("\(event)")
            }
            return true
        }
        for id in [10, 2, 11, 12] { _ = decoder.push(id, emit: collect) }
        _ = decoder.finish(emit: collect)
        XCTAssertEqual(reasoning, parallel)
        XCTAssertEqual(response, "answer")
        XCTAssertEqual(names, ["maps::lookup", "ping"])
    }
}
