import Foundation

/// Compatibility path for the tokenizer loader macro with swift-transformers 1.4.
/// Only the GLiNER decision checkpoint needs its DeBERTa Unigram vocabulary repaired.
public func _glinerTokenizerFiles(in directory: URL) throws -> (
    config: [NSString: Any], data: [NSString: Any]
)? {
    func dictionary(_ file: String) throws -> [NSString: Any]? {
        let data = try Data(contentsOf: directory.appendingPathComponent(file))
        return try JSONSerialization.jsonObject(with: data) as? [NSString: Any]
    }

    guard let model = try? dictionary("config.json"), model["model_type"] as? String == "gliner2",
        model["architecture"] as? String == "boundary",
        var settings = try dictionary("tokenizer_config.json"),
        settings["tokenizer_class"] as? String == "DebertaV2Tokenizer",
        var tokenizer = try dictionary("tokenizer.json"),
        var unigram = tokenizer["model"] as? [NSString: Any],
        unigram["type"] as? String == "Unigram",
        var vocab = unigram["vocab"] as? [[Any]],
        let unknown = unigram["unk_id"] as? Int, vocab.indices.contains(unknown),
        let added = tokenizer["added_tokens"] as? [[NSString: Any]]
    else { return nil }

    // Unigram looks up added tokens in the base table. Keep the published IDs and
    // reject duplicate byte sequences before the tokenizer builds a unique-key map.
    var pieces = Set<Data>()
    for entry in vocab {
        guard let piece = entry.first as? String, pieces.insert(Data(piece.utf8)).inserted
        else { return nil }
    }
    for token in added {
        guard let id = token["id"] as? Int, let piece = token["content"] as? String
        else { return nil }
        if vocab.indices.contains(id), let existing = vocab[id].first as? String,
            existing.utf8.elementsEqual(piece.utf8)
        {
            continue
        }
        guard id == vocab.count, pieces.insert(Data(piece.utf8)).inserted else { return nil }
        vocab.append([piece, 0])
    }
    settings["tokenizer_class"] = "XLMRobertaTokenizer"
    unigram["vocab"] = vocab
    tokenizer["model"] = unigram
    return (settings, tokenizer)
}
