import Foundation

/// A DeepSeek-V4.1 DSML frame can contain several calls. Commit them only
/// after the complete frame has parsed, even when the first call is valid.
public struct DeepseekV41ToolCallParser: ToolCallParser {
    static let open = "<｜DSML｜ calls>"
    static let close = "</｜DSML｜ calls>"
    private static let invoke = "<｜DSML｜ invoke name=\""
    private static let endInvoke = "</｜DSML｜ invoke>"
    private static let parameter = "<｜DSML｜ parameter name=\""
    static let endParameter = "</｜DSML｜ parameter>"

    public let startTag: String? = Self.open
    public let endTag: String? = Self.close

    public init() {}

    public func parse(content: String, tools: [ToolSpec]?) -> ToolCall? {
        let calls = parseEOS(content, tools: tools)
        return calls.count == 1 ? calls[0] : nil
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [ToolSpec]?) -> [ToolCall] {
        var input = toolCallBuffer[...].trimmingWhitespace()
        guard consume(Self.open, from: &input) else { return [] }
        var calls = [ToolCall]()
        while consume(Self.invoke, from: &input, skipSpace: false) {
            guard let name = readName(from: &input), Self.validName(name, qualified: true),
                consume(">", from: &input)
            else { return [] }
            var arguments = [String: JSONValue]()
            while consume(Self.parameter, from: &input, skipSpace: false) {
                guard let key = readName(from: &input), Self.validName(key),
                    arguments[key] == nil
                else { return [] }
                let string = consume(" string=\"true\">", from: &input, skipSpace: false)
                guard string || consume(" string=\"false\">", from: &input, skipSpace: false),
                    let end = input.range(of: Self.endParameter)
                else { return [] }
                let value = input[..<end.lowerBound]
                if string {
                    arguments[key] = .string(String(value))
                } else {
                    guard
                        let decoded = try? JSONDecoder().decode(
                            JSONValue.self, from: Data(value.utf8))
                    else { return [] }
                    arguments[key] = decoded
                }
                input = input[end.upperBound...].drop(while: \.isWhitespace)
            }
            guard consume(Self.endInvoke, from: &input) else { return [] }
            calls.append(ToolCall(function: .init(name: name, arguments: arguments)))
        }
        guard consume(Self.close, from: &input), input.isEmpty else { return [] }
        return calls
    }

    private static let invalidNameCharacters = CharacterSet.controlCharacters
        .union(.newlines).union(CharacterSet(charactersIn: "\"<>"))

    static func validName(_ name: String, qualified: Bool = false) -> Bool {
        guard !name.isEmpty, name.rangeOfCharacter(from: invalidNameCharacters) == nil else {
            return false
        }
        let parts = qualified ? name.components(separatedBy: "::") : [name]
        return parts.count <= 2
            && parts.allSatisfy { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
    }

    private func readName(from input: inout Substring) -> String? {
        guard let quote = input.firstIndex(of: "\"") else { return nil }
        let name = String(input[..<quote])
        input = input[input.index(after: quote)...]
        return name
    }

    private func consume(_ marker: String, from input: inout Substring, skipSpace: Bool = true)
        -> Bool
    {
        guard input.hasPrefix(marker) else { return false }
        input = input.dropFirst(marker.count)
        if skipSpace { input = input.drop(while: \.isWhitespace) }
        return true
    }

    /// A raw string argument can contain the outer close, even followed by
    /// another dialect's marker. Both streaming scanners must skip its payload.
    static func frameEnd(in text: String) -> String.Index? {
        var rest = text[...]
        while let tag = rest.firstIndex(of: "<") {
            let tail = rest[tag...]
            if tail.hasPrefix(close) { return text.index(tag, offsetBy: close.count) }
            if tail.hasPrefix("<｜DSML｜ parameter") {
                guard let end = tail.range(of: endParameter) else { return nil }
                rest = tail[end.upperBound...]
            } else {
                rest = text[text.index(after: tag)...]
            }
        }
        return nil
    }
}
