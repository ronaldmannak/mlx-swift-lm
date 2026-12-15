// Follows mlx-vlm/models/deepseek_v41/engram.py's build_compressed_token_map.
import CryptoKit
import Foundation

enum DeepseekV41EngramTokenMap {
    static func load(directory: URL, allowTokenizer: Bool) throws -> [Int] {
        let url = directory.appendingPathComponent("engram_token_map.json")
        if !allowTokenizer || FileManager.default.fileExists(atPath: url.path) {
            return try JSONDecoder().decode([Int].self, from: Data(contentsOf: url))
        }

        // oMLX checkpoints omit the sidecar. Verify the exact released lookup, since
        // one extra normalization collision shifts every subsequent hash bucket.
        let data = try Data(contentsOf: directory.appendingPathComponent("tokenizer.json"))
        let ids = try compressedIDs(from: data, count: 129_280)
        // SHA-256 of the reference engram_token_map.json entries as little-endian UInt32.
        let digest = ids.map { UInt32($0).littleEndian }.withUnsafeBytes {
            SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
        }
        guard digest == "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481" else {
            throw DeepseekV41Error(
                "Engram: Unexpected token mapping. Supply engram_token_map.json.")
        }
        return ids
    }

    private struct Tokenizer: Decodable {
        struct Model: Decodable { let vocab: [String: Int] }
        struct Decoder: Decodable { let type: String }
        struct AddedToken: Decodable {
            let id: Int
            let content: String
        }
        let model: Model
        let decoder: Decoder
        let addedTokens: [AddedToken]
        enum CodingKeys: String, CodingKey {
            case model, decoder
            case addedTokens = "added_tokens"
        }
    }

    static func compressedIDs(from data: Data, count: Int) throws -> [Int] {
        let tokenizer = try JSONDecoder().decode(Tokenizer.self, from: data)
        guard tokenizer.decoder.type == "ByteLevel" else {
            throw DeepseekV41Error("Engram: Expected a ByteLevel tokenizer")
        }
        var tokens = Array(repeating: "", count: count)
        func insert(_ token: String, id: Int) throws {
            guard tokens.indices.contains(id), !token.isEmpty,
                tokens[id].isEmpty || tokens[id] == token
            else { throw DeepseekV41Error("Engram: Invalid token at ID \(id)") }
            tokens[id] = token
        }
        for (token, id) in tokenizer.model.vocab { try insert(token, id: id) }
        for added in tokenizer.addedTokens { try insert(added.content, id: added.id) }

        // Swift String equates canonically equivalent combining sequences. The
        // reference compares exact bytes when stripping all marks yields nothing.
        var seen = [Data: Int]()
        return try tokens.map { token in
            guard !token.isEmpty else { throw DeepseekV41Error("Engram: Incomplete vocabulary") }
            let key = normalizedKey(token)
            if let id = seen[key] { return id }
            let id = seen.count
            seen[key] = id
            return id
        }
    }

    // ByteLevel encodes nonprintable bytes as consecutive scalars starting at U+0100.
    private static let byteValues: [Unicode.Scalar: UInt8] = {
        var result = [Unicode.Scalar: UInt8]()
        var next = 256
        for byte in 0 ... 255 {
            switch byte {
            case 33 ... 126, 161 ... 172, 174 ... 255:
                result[Unicode.Scalar(byte)!] = UInt8(byte)
            default:
                result[Unicode.Scalar(next)!] = UInt8(byte)
                next += 1
            }
        }
        return result
    }()

    private static func normalizedKey(_ token: String) -> Data {
        let bytes = token.unicodeScalars.compactMap { byteValues[$0] }
        let text: String
        if bytes.count == token.unicodeScalars.count {
            text = String(decoding: bytes, as: UTF8.self)
            if text.unicodeScalars.contains("\u{fffd}") { return Data(token.utf8) }
        } else {
            text = token  // Added special token.
        }

        var value = ""
        for scalar in text.decomposedStringWithCompatibilityMapping.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .nonspacingMark, .spacingMark, .enclosingMark: continue
            default: break
            }
            switch scalar {
            case " ", "\t", "\r", "\n":
                if value.unicodeScalars.last != " " { value.append(" ") }
            default:
                value.unicodeScalars.append(scalar)
            }
        }
        if value == " " { return Data([32]) }
        let normalized = value.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\u{e000}", with: " ")
        return Data((normalized.isEmpty ? text : normalized).utf8)
    }
}
