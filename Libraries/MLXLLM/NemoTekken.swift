// Copyright © 2026 PicoMLX

import Foundation
import MLXLMCommon

/// Tokenizer for native NemoChonk snapshots that ship only Tekken v15.
struct NemoTekken: Tokenizer {
    private struct File: Decodable {
        struct Entry: Decodable {
            let rank: Int
            let token_bytes: Data
        }
        struct Special: Decodable {
            let rank: Int
            let token_str: String
        }
        struct Config: Decodable {
            let pattern: String
            let version: String
            let default_num_special_tokens: Int
            let default_vocab_size: Int
        }
        let config: Config
        let vocab: [Entry]
        let special_tokens: [Special]
    }

    private let pattern: NSRegularExpression
    private let ranks: [Data: Int]
    private let controls: [String: Int]
    private let pieces: [Data]
    let bosToken: String? = "<s>"
    let eosToken: String? = "</s>"
    let unknownToken: String? = "<unk>"

    init(data: Data) throws {
        let file = try JSONDecoder().decode(File.self, from: data)
        let invalid = ModelFactoryError.invalidConfiguration(
            "Invalid NemoChonk Tekken v15 vocabulary")
        let offset = file.special_tokens.count
        guard file.config.version == "v15", file.config.default_num_special_tokens == offset,
            file.config.default_vocab_size == offset + file.vocab.count, file.vocab.count >= 256,
            file.config.pattern
                == #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        else { throw invalid }
        pattern = try NSRegularExpression(pattern: file.config.pattern)
        var lookup = [Data: Int]()
        var special = [String: Int]()
        var bytes = [Data]()
        for (id, item) in file.special_tokens.enumerated() {
            guard item.rank == id, special.updateValue(id, forKey: item.token_str) == nil
            else { throw invalid }
            bytes.append(Data(item.token_str.utf8))
        }
        guard special["<s>"] == 1, special["</s>"] == 2 else { throw invalid }
        for (rank, item) in file.vocab.enumerated() {
            guard item.rank == rank, !item.token_bytes.isEmpty,
                rank >= 256 || item.token_bytes == Data([UInt8(rank)]),
                lookup.updateValue(offset + rank, forKey: item.token_bytes) == nil
            else { throw invalid }
            bytes.append(item.token_bytes)
        }
        ranks = lookup
        pieces = bytes
        controls = special
    }

    // Control tokens enter only through the template. User text always goes through BPE.
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let source = text as NSString
        var result = [Int]()
        for match in pattern.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            let bytes = Data(source.substring(with: match.range).utf8)
            if let id = ranks[bytes] {
                result.append(id)
                continue
            }
            result.append(contentsOf: merge(bytes))
        }
        return result
    }

    // Adjacent merges change only the two neighboring pairs. Order candidates by
    // rank, keeping the leftmost occurrence first when the same pair repeats.
    private func merge(_ bytes: Data) -> [Int] {
        let count = bytes.count
        guard count > 0 else { return [] }
        var next = Array(1 ... count)
        var previous = Array(-1 ..< count)
        var candidates = [(rank: Int, start: Int, end: Int)]()
        func before(_ i: Int, _ j: Int) -> Bool {
            (candidates[i].rank, candidates[i].start) < (candidates[j].rank, candidates[j].start)
        }
        func add(_ i: Int) {
            guard i >= 0, next[i] < count else { return }
            let end = next[next[i]]
            guard let rank = ranks[bytes[i ..< end]] else { return }
            var child = candidates.count
            candidates.append((rank, i, end))
            while child > 0 {
                let parent = (child - 1) / 2
                if !before(child, parent) { break }
                candidates.swapAt(child, parent)
                child = parent
            }
        }
        for i in 0 ..< count { add(i) }
        while let pair = candidates.first {
            candidates.swapAt(0, candidates.count - 1)
            candidates.removeLast()
            var root = 0
            while root * 2 + 1 < candidates.count {
                var child = root * 2 + 1
                if child + 1 < candidates.count, before(child + 1, child) { child += 1 }
                if !before(child, root) { break }
                candidates.swapAt(child, root)
                root = child
            }
            let i = pair.start
            guard next[i] < count, next[next[i]] == pair.end else { continue }
            next[next[i]] = count
            next[i] = pair.end
            previous[pair.end] = i
            add(previous[i])
            add(i)
        }
        var ids = [Int]()
        var i = 0
        while i < count {
            ids.append(ranks[bytes[i ..< next[i]]]!)
            i = next[i]
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var bytes = Data()
        for i in tokenIds
        where pieces.indices.contains(i) && (!skipSpecialTokens || i >= controls.count) {
            bytes.append(pieces[i])
        }
        return String(decoding: bytes, as: UTF8.self)
    }
    // Expose byte-level BPE pieces to grammar and bias clients. A piece may
    // contain only part of a UTF-8 sequence, even when the decoded text is valid.
    private static let alphabet: [Unicode.Scalar] = {
        var next = 256
        return (0 ... 255).map { byte in
            switch byte {
            case 33 ... 126, 161 ... 172, 174 ... 255: return Unicode.Scalar(byte)!
            default:
                defer { next += 1 }
                return Unicode.Scalar(next)!
            }
        }
    }()
    private static let bytes = Dictionary(
        uniqueKeysWithValues: alphabet.enumerated().map { ($0.element, UInt8($0.offset)) })

    func convertTokenToId(_ token: String) -> Int? {
        if let id = controls[token] { return id }
        var data = Data()
        for scalar in token.unicodeScalars {
            guard let byte = Self.bytes[scalar] else { return nil }
            data.append(byte)
        }
        return ranks[data]
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard pieces.indices.contains(id) else { return nil }
        if id < controls.count { return String(decoding: pieces[id], as: UTF8.self) }
        var text = String.UnicodeScalarView()
        for byte in pieces[id] { text.append(Self.alphabet[Int(byte)]) }
        return String(text)
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let invalid = ModelFactoryError.invalidConfiguration("Expected NemoChonk messages")
        var result = [Int]()
        func mark(_ name: String) throws {
            guard let id = controls[name] else { throw invalid }
            result.append(id)
        }
        func append(_ text: String) { result += encode(text: text, addSpecialTokens: false) }
        func json(_ value: Any) throws -> String {
            let data = try JSONSerialization.data(
                withJSONObject: value,
                options: [.sortedKeys, .withoutEscapingSlashes, .fragmentsAllowed])
            return String(decoding: data, as: UTF8.self)
        }
        func content(_ message: [String: any Sendable]) throws {
            if let text = message["content"] as? String {
                append(text)
            } else if let chunks = message["content"] as? [[String: any Sendable]] {
                for chunk in chunks {
                    if let kind = chunk["type"] as? String, kind == "image" || kind == "image_url" {
                        guard message["role"] as? String == "user" else { throw invalid }
                        try mark("[IMG]")
                        continue
                    }
                    guard chunk["type"] as? String == "text", let text = chunk["text"] as? String
                    else { throw invalid }
                    append(text)
                }
            } else if message["content"] != nil && !(message["content"] is NSNull) {
                throw invalid
            }
        }
        try mark("<s>")
        var first = true
        for (index, message) in messages.enumerated() {
            switch message["role"] as? String {
            case "system":
                try mark("[SYSTEM_PROMPT]")
                try content(message)
                try mark("[/SYSTEM_PROMPT]")
            case "user":
                if first {
                    if let tools, !tools.isEmpty {
                        try mark("[AVAILABLE_TOOLS]")
                        append(try json(tools))
                        try mark("[/AVAILABLE_TOOLS]")
                    }
                    var effort =
                        additionalContext?["reasoning_effort"] as? String
                        ?? (additionalContext?["enable_thinking"] as? Bool == false
                            ? "low" : "high")
                    if ["none", "minimal"].contains(effort) { effort = "low" }
                    guard ["low", "high", "max"].contains(effort) else { throw invalid }
                    try mark("[MODEL_SETTINGS]")
                    append("{\"reasoning_effort\": \"\(effort)\"}")
                    try mark("[/MODEL_SETTINGS]")
                    first = false
                }
                try mark("[INST]")
                try content(message)
                try mark("[/INST]")
            case "assistant":
                if let reasoning = message["reasoning_content"] as? String, !reasoning.isEmpty {
                    try mark("[THINK]")
                    append(reasoning)
                    try mark("[/THINK]")
                }
                try content(message)
                if let calls = message["tool_calls"] as? [[String: any Sendable]] {
                    for call in calls {
                        guard let fn = call["function"] as? [String: any Sendable],
                            let name = fn["name"] as? String, let args = fn["arguments"]
                        else { throw invalid }
                        try mark("[TOOL_CALLS]")
                        append(name)
                        try mark("[ARGS]")
                        append(try (args as? String ?? json(args)))
                    }
                }
                if index + 1 != messages.count
                    || additionalContext?["continue_final_message"] as? Bool != true
                {
                    try mark("</s>")
                }
            case "tool":
                try mark("[TOOL_RESULTS]")
                try content(message)
                try mark("[/TOOL_RESULTS]")
            default: throw invalid
            }
        }
        return result
    }
}
