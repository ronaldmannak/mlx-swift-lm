// Copyright © 2026 Apple Inc.

import Foundation

/// Parser for Tencent Hy4: one frame holds every call of a turn.
///
/// ```
/// <tool_calls:opensource><tool_call:opensource>func<arg_key:opensource>k</arg_key:opensource>
/// <arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>
/// ```
///
/// The template writes strings verbatim and other values as JSON. The calls of a frame are
/// returned together or not at all, so a cut-off frame never runs its first calls alone.
public struct HyV4ToolCallParser: ToolCallParser {
    static let open = "<tool_calls:opensource>"
    static let close = "</tool_calls:opensource>"
    private static let call = "<tool_call:opensource>"
    private static let endCall = "</tool_call:opensource>"
    private static let key = "<arg_key:opensource>"
    private static let endKey = "</arg_key:opensource>"
    private static let value = "<arg_value:opensource>"
    private static let endValue = "</arg_value:opensource>"

    public let startTag: String? = Self.open
    public let endTag: String? = Self.close

    public init() {}

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        let calls = parseEOS(content, tools: tools)
        return calls.count == 1 ? calls[0] : nil
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        var input = toolCallBuffer.trimmingCharacters(in: .whitespacesAndNewlines)[...]
        guard consume(Self.open, from: &input) else { return [] }
        var calls = [ToolCall]()
        while consume(Self.call, from: &input) {
            // The name runs up to the first argument, or to the end of a call without any.
            guard let nameEnd = input.firstIndex(of: "<") else { return [] }
            let name = input[..<nameEnd].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return [] }
            input = input[nameEnd...]

            var arguments = [String: any Sendable]()
            while consume(Self.key, from: &input) {
                guard let rawKey = read(upTo: Self.endKey, from: &input),
                    consume(Self.value, from: &input, skipSpace: false),
                    let text = read(upTo: Self.endValue, from: &input)
                else { return [] }
                let key = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !key.isEmpty, arguments[key] == nil else { return [] }
                if ToolArgumentNormalization.admitsString(
                    function: name, argument: key, tools: tools)
                {
                    arguments[key] = text
                } else if let value = try? JSONSerialization.jsonObject(
                    with: Data(text.utf8), options: .fragmentsAllowed)
                {
                    arguments[key] = asSendable(value)
                } else {
                    arguments[key] = text
                }
            }
            guard consume(Self.endCall, from: &input) else { return [] }
            calls.append(ToolCall(function: .init(name: name, arguments: arguments)))
        }
        guard consume(Self.close, from: &input), input.isEmpty else { return [] }
        return calls
    }

    /// The end of the frame, skipping argument values: they are raw text that can quote it.
    static func frameEnd(in text: String) -> String.Index? {
        var rest = text[...]
        while let tag = rest.firstIndex(of: "<") {
            let tail = rest[tag...]
            if tail.hasPrefix(close) { return text.index(tag, offsetBy: close.count) }
            if tail.hasPrefix(value) {
                guard let end = tail.range(of: endValue) else { return nil }
                rest = tail[end.upperBound...]
            } else {
                rest = text[text.index(after: tag)...]
            }
        }
        return nil
    }

    private func consume(_ marker: String, from input: inout Substring, skipSpace: Bool = true)
        -> Bool
    {
        guard input.hasPrefix(marker) else { return false }
        input = input.dropFirst(marker.count)
        if skipSpace { input = input.drop(while: \.isWhitespace) }
        return true
    }

    /// The text before `marker`. Leaves the input after the marker and any white space.
    private func read(upTo marker: String, from input: inout Substring) -> String? {
        guard let end = input.range(of: marker) else { return nil }
        let text = String(input[..<end.lowerBound])
        input = input[end.upperBound...].drop(while: \.isWhitespace)
        return text
    }
}
