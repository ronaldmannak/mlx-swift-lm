// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for XML function format: <function=name><parameter=key>value</parameter></function>
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/qwen3_coder.py
///
/// MiMo Distill can instead emit a single JSON object inside the function.
/// This variant requires both wrapper tags.
///
/// The parameter form is validated with the shared `QwenXMLPayloadScanner`, the same
/// grammar used by ``Qwen35ToolCallParser`` and by cross-dialect recovery. A
/// payload becomes a call only when it is canonical in full:
///
/// - the function close is the *structural* close rather than the first textual
///   `</function>`, so a parameter value may contain that literal verbatim;
/// - every `<parameter=` must close with `</parameter>`;
/// - nothing but whitespace may follow the payload inside its frame.
///
/// A malformed payload yields `nil` instead of a partially populated call. This
/// matters most at end of stream, where a truncated frame must be rejected
/// rather than executed with silently missing arguments — structural validity
/// must never depend on whether the caller's schema declares `required`.
public struct XMLFunctionParser: ToolCallParser, Sendable {
    public let startTag: String?
    public let endTag: String?

    public init(startTag: String, endTag: String) {
        self.startTag = startTag
        self.endTag = endTag
    }

    /// MiMo Distill encloses a JSON arguments object in both XML wrappers.
    /// Read the object structurally so a quoted close tag cannot end the frame.
    static func jsonFrame(in text: String) -> (
        name: String, arguments: Substring, end: String.Index
    )? {
        guard text.hasPrefix(ToolCallFrameScanner.startTag) else { return nil }
        let body = text.dropFirst(ToolCallFrameScanner.startTag.count).drop(while: \.isWhitespace)
        guard body.hasPrefix(QwenXMLPayloadScanner.functionOpen) else { return nil }
        let function = body.dropFirst(QwenXMLPayloadScanner.functionOpen.count)
        guard let nameEnd = function.firstIndex(of: ">") else { return nil }
        let name = function[..<nameEnd]
        guard !name.isEmpty, !name.contains(where: \.isWhitespace), !name.contains("<") else {
            return nil
        }
        let value = function[function.index(after: nameEnd)...].drop(while: \.isWhitespace)
        guard value.first == "{" else { return nil }
        var scanner = JSONPrefixScanner()
        guard case .complete(let count) = scanner.scan(value) else { return nil }
        let end = value.utf8.index(value.startIndex, offsetBy: count)
        let close = value[end...].drop(while: \.isWhitespace)
        guard close.hasPrefix(QwenXMLPayloadScanner.functionClose) else { return nil }
        let tail = close.dropFirst(QwenXMLPayloadScanner.functionClose.count).drop(
            while: \.isWhitespace)
        guard tail.hasPrefix(ToolCallFrameScanner.endTag) else { return nil }
        return (
            String(name), value[..<end],
            tail.dropFirst(ToolCallFrameScanner.endTag.count).startIndex
        )
    }

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        if startTag == ToolCallFrameScanner.startTag, endTag == ToolCallFrameScanner.endTag,
            let frame = Self.jsonFrame(in: content)
        {
            guard content[frame.end...].allSatisfy(\.isWhitespace),
                let arguments = try? JSONDecoder().decode(
                    [String: JSONValue].self, from: Data(frame.arguments.utf8))
            else { return nil }
            return ToolCall(function: .init(name: frame.name, arguments: arguments))
        }

        guard
            let payload = QwenXMLPayloadScanner.framedPayload(
                in: content, startTag: startTag, endTag: endTag),
            payload.hasPrefix(QwenXMLPayloadScanner.functionOpen)
        else { return nil }

        return QwenXMLPayloadScanner.parseCanonical(payload[...], tools: tools)
    }
}
