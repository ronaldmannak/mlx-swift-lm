import Foundation
import MLXLMCommon

/// Clef ships byte ranks in tiktoken.model instead of tokenizer.json.
/// This tokenizer is private to the decision factory. It never renders a chat.
struct ClefTokenizer: Tokenizer {
    static let ranksFile = "tiktoken.model"
    private let ranks: [Data: Int]
    private let pieces: [Data]
    private let special: [String: Int]
    private let pattern: NSRegularExpression
    private let controls: NSRegularExpression

    init(directory: URL) throws {
        struct Config: Decodable {
            struct Token: Decodable { let content: String }
            let tokenizer_class: String
            let added_tokens_decoder: [String: Token]
        }
        let config = try JSONDecoder().decode(
            Config.self,
            from: Data(contentsOf: directory.appending(component: "tokenizer_config.json")))
        let file = try String(
            contentsOf: directory.appending(component: Self.ranksFile), encoding: .utf8)
        var pieces = [Data]()
        var ranks = [Data: Int]()
        for line in file.split(whereSeparator: \.isNewline) {
            let fields = line.split(separator: " ")
            guard fields.count == 2, let bytes = Data(base64Encoded: String(fields[0])),
                !bytes.isEmpty,
                Int(fields[1]) == pieces.count, ranks[bytes] == nil
            else {
                throw DecisionError.unsupportedModel("Invalid Clef byte ranks")
            }
            ranks[bytes] = pieces.count
            pieces.append(bytes)
        }
        guard pieces.count == 248044, config.tokenizer_class == "Qwen4Tokenizer",
            (0 ... 255).allSatisfy({ ranks[Data([UInt8($0)])] != nil })
        else {
            throw DecisionError.unsupportedModel("Incomplete Clef vocabulary")
        }
        self.ranks = ranks
        var special = [String: Int]()
        for id in 248044 ..< 248320 {
            let token =
                config.added_tokens_decoder[String(id)]?.content ?? "<|reserved_token_\(id)|>"
            guard !token.isEmpty, special[token] == nil else {
                throw DecisionError.missingToken(token)
            }
            special[token] = id
            pieces.append(Data(token.utf8))
        }
        self.pieces = pieces
        self.special = special
        self.controls = try NSRegularExpression(
            pattern: special.keys.sorted { $0.count > $1.count }.map(
                NSRegularExpression.escapedPattern(for:)
            ).joined(separator: "|"))
        self.pattern = try NSRegularExpression(
            pattern:
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        )
    }

    static func merge(_ bytes: Data, ranks: [Data: Int]) -> [Int] {
        if let id = ranks[bytes] { return [id] }
        var parts = bytes.map { Data([$0]) }
        while parts.count > 1 {
            var best = Int.max
            var index = 0
            for i in 1 ..< parts.count {
                if let rank = ranks[parts[i - 1] + parts[i]], rank < best {
                    best = rank
                    index = i
                }
            }
            guard best < Int.max else { break }
            parts[index - 1].append(parts[index])
            parts.remove(at: index)
        }
        return parts.compactMap { ranks[$0] }
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let str = text as NSString
        var result = [Int]()
        func ordinary(_ start: Int, _ end: Int) {
            guard end > start else { return }
            let s = str.substring(with: NSRange(location: start, length: end - start))
            for piece in pattern.matches(in: s, range: NSRange(location: 0, length: s.utf16.count))
            {
                let bytes = Data((s as NSString).substring(with: piece.range).utf8)
                result += Self.merge(bytes, ranks: ranks)
            }
        }
        var position = 0
        for match in controls.matches(in: text, range: NSRange(location: 0, length: str.length)) {
            ordinary(position, match.range.location)
            if let id = special[str.substring(with: match.range)] { result.append(id) }
            position = NSMaxRange(match.range)
        }
        ordinary(position, str.length)
        return result
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var bytes = Data()
        for id in tokenIds where pieces.indices.contains(id) && (!skipSpecialTokens || id < 248044)
        {
            bytes.append(pieces[id])
        }
        return String(decoding: bytes, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { special[token] ?? ranks[Data(token.utf8)] }
    func convertIdToToken(_ id: Int) -> String? {
        pieces.indices.contains(id) ? String(data: pieces[id], encoding: .utf8) : nil
    }
    var bosToken: String? { nil }
    var eosToken: String? { "<|im_end|>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw DecisionError.unsupportedModel("Clef supports decision requests only")
    }
}
