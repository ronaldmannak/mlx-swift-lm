import MLXLMCommon
import Testing

struct XMLFunctionJSONTests {
    private static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": [
                "name": "calculate",
                "parameters": [
                    "type": "object",
                    "properties": ["expression": ["type": "string"]],
                    "required": ["expression"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    ]
    private static let frame =
        #"<tool_call><function=calculate>{"expression": "347 * 23"}</function></tool_call>"#

    @Test("MiMo Distill sends JSON arguments inside the XML function")
    func calculator() throws {
        let parser = XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")
        let call = try #require(parser.parse(content: Self.frame, tools: Self.tools))
        #expect(call.function.name == "calculate")
        #expect(call.function.arguments == ["expression": .string("347 * 23")])
    }

    @Test("A complete JSON function dispatches once at every stream split")
    func streaming() throws {
        let frame =
            #"<tool_call> <function=calculate> {"expression":"} \"雪 </function></tool_call>"} </function> </tool_call>"#
        for split in frame.indices {
            let processor = ToolCallProcessor(format: .xmlFunction, tools: Self.tools)
            let prefix = processor.processChunk(String(frame[..<split])) ?? ""
            #expect(prefix.isEmpty)
            #expect(processor.toolCalls.isEmpty)
            let text = processor.processChunk(String(frame[split...]) + "done")
            #expect(text == "done")
            let call = try #require(processor.toolCalls.first)
            #expect(
                call.function.arguments["expression"] == .string(#"} "雪 </function></tool_call>"#))
            processor.processEOS()
            #expect(processor.toolCalls.count == 1)
            #expect(processor.rejectedToolCalls.isEmpty)
        }
    }

    @Test("A JSON argument object needs both wrappers, and cannot mix with XML parameters")
    func malformed() {
        let parser = XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")
        for body in [
            #"{"expression":"347 * 23",}"#, #"{"expression":}"#, "[]", "{}{}",
            "{}<parameter=expression>1</parameter>", "<parameter=expression>1</parameter>{}",
            "{} trailing", #"{"expression":"unfinished}"#,
        ] {
            let frame = "<tool_call><function=calculate>\(body)</function></tool_call>"
            #expect(parser.parse(content: frame, tools: Self.tools) == nil)
            let processor = ToolCallProcessor(format: .xmlFunction, tools: Self.tools)
            _ = processor.processChunk(frame)
            processor.processEOS()
            #expect(processor.toolCalls.isEmpty)
        }
        for partial in [
            String(Self.frame.dropLast(1)), String(Self.frame.dropFirst("<tool_call>".count)),
            #"<tool_call><function=calculate>{"expression":"1"}</tool_call>"#,
        ] {
            #expect(parser.parse(content: partial, tools: Self.tools) == nil)
            let processor = ToolCallProcessor(format: .xmlFunction, tools: Self.tools)
            _ = processor.processChunk(partial)
            processor.processEOS()
            #expect(processor.toolCalls.isEmpty)
        }
        #expect(parser.parse(content: Self.frame + "text", tools: Self.tools) == nil)
    }

    @Test("JSON in a function is native only to the XML function dialect")
    func otherDialects() {
        for format in [ToolCallFormat.qwen35, .json] {
            let processor = ToolCallProcessor(format: format, tools: Self.tools)
            _ = processor.processChunk(Self.frame)
            processor.processEOS()
            #expect(processor.toolCalls.isEmpty)
        }
    }

    @Test("JSON function arguments pass through tool authorization and schema validation")
    func authorization() {
        let processor = ToolCallProcessor(
            format: .xmlFunction, tools: Self.tools, toolCallPolicy: .init(validation: .strict))
        _ = processor.processChunk("<tool_call><function=other>{}</function></tool_call>")
        _ = processor.processChunk("<tool_call><function=calculate>{}</function></tool_call>")
        processor.processEOS()
        #expect(processor.toolCalls.isEmpty)
        #expect(processor.rejectedToolCalls.map(\.reason) == [.undeclaredTool, .invalidArguments])
    }
}
