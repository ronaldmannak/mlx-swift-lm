import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct ClefTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        try ClefTokenizer(directory: directory)
    }
}

struct ClefPrompt {
    struct Field {
        let kind: Int32
        let question: Range<Int>
        let options: [Range<Int>]
        let originalIndices: [Int]
    }
    var ids = [Int]()
    var fields = [Field]()

    // Clef uses compact JSON with sorted keys for the state and option metadata.
    static func compact(_ value: DecisionJSON) -> String {
        switch value {
        case .array(let xs): return "[" + xs.map(compact).joined(separator: ",") + "]"
        case .object(let members):
            let pairs = members.sorted { $0.key.utf8.lexicographicallyPrecedes($1.key.utf8) }
            return "{"
                + pairs.map { PythonJSON.quoted($0.key) + ":" + compact($0.value) }.joined(
                    separator: ",") + "}"
        default: return PythonJSON.dumps(value)
        }
    }

    init(_ request: borrowing DecisionRequest, tokenizer: any Tokenizer, limit: Int) throws {
        var tokens = [Int]()
        @discardableResult func append(_ text: String) -> Range<Int> {
            let start = tokens.count
            tokens += tokenizer.encode(text: text, addSpecialTokens: false)
            return start ..< tokens.count
        }
        append(
            "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n"
        )
        switch request.state {
        case .text(let state): append(state)
        case .json(let value): append(Self.compact(value))
        case nil: throw DecisionError.missingState
        }
        append("\n\nSCHEMA FIELDS:\n")
        for (i, named) in request.questions.enumerated() {
            try Task.checkCancellation()
            let q = named.question
            let kind: Int32
            let entries: [(key: String, description: String?, index: Int)]
            switch q.criteria {
            case .bool(let yes, let no):
                kind = 0
                entries = [
                    ("true", yes ?? "The proposition is true or the answer is yes.", 1),
                    ("false", no ?? "The proposition is false or the answer is no.", 0),
                ]
            case .choice(let items):
                kind = 1
                entries = items.enumerated().map {
                    ($0.element.label, $0.element.description, $0.offset)
                }
                .sorted { $0.0.utf8.lexicographicallyPrecedes($1.0.utf8) }
            case .score(let levels):
                kind = 2
                entries = levels.enumerated().map { (String($0.offset), $0.element, $0.offset) }
            }
            let type = ["noul", "choice", "score"][Int(kind)]
            append("\nFIELD \(i+1)\nID: \(named.name)\nTYPE: \(type)\nINSTRUCTION: ")
            let question = append(q.instructions.isEmpty ? named.name : q.instructions)
            guard !question.isEmpty else { throw DecisionError.missingToken("Clef instruction") }
            append("\nALLOWED OPTIONS:\n")
            var options = [Range<Int>]()
            for (j, entry) in entries.enumerated() {
                append("OPTION \(j+1): ")
                var text = "{"
                if let description = entry.description {
                    text += "\"description\":" + PythonJSON.quoted(description) + ","
                }
                let span = append(text + "\"option_id\":" + PythonJSON.quoted(entry.key) + "}")
                guard !span.isEmpty else { throw DecisionError.missingToken("Clef option") }
                options.append(span)
                append("\n")
            }
            append("END FIELD\n")
            fields.append(
                Field(
                    kind: kind, question: question, options: options,
                    originalIndices: entries.map(\.index)))
        }
        append(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")
        guard tokens.count <= limit else {
            throw DecisionError.inputTooLong(positions: tokens.count, maximum: limit)
        }
        ids = tokens
    }
}

struct ClefConfiguration: Decodable {
    static func load(from resolved: ResolvedModelConfiguration) -> Self? {
        let model = resolved.modelDirectory
        let tokenizer = resolved.tokenizerDirectory
        guard
            let data = try? Data(contentsOf: model.appending(component: "joint_head_config.json")),
            let head = try? JSONDecoder().decode(Self.self, from: data), head.supported,
            FileManager.default.fileExists(
                atPath: model.appending(component: "joint_head.safetensors").path),
            [ClefTokenizer.ranksFile, "tokenizer_config.json"].allSatisfy({
                FileManager.default.fileExists(atPath: tokenizer.appending(component: $0).path)
            })
        else { return nil }
        return head
    }

    let hidden_size, width, heads, layers, routing_layers, feedforward: Int
    var supported: Bool {
        hidden_size == 2048 && width == 1024 && heads == 16 && layers == 4 && routing_layers == 2
            && feedforward == 4096
    }
}

final class Clef: Module, DecisionModel, AdditionalWeightFilesProviding {
    let model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") var output: Embedding
    let joint: ClefJointHead
    let vocabulary: Int
    var additionalWeightFiles: [String] { ["joint_head.safetensors"] }
    var excludedCheckpointNamespaces: [String] { ["vision_tower", "mtp", "model.mtp"] }
    var decisionCapabilities: DecisionCapabilities {
        .init(questionKinds: [.bool, .choice, .score], media: [], maximumScoreLevels: nil)
    }

    init(_ config: Qwen4ExpConfiguration, head: ClefConfiguration) throws {
        try config.validateModelConfiguration()
        guard head.supported, config.text.hiddenSize == head.hidden_size,
            !config.text.tieWordEmbeddings
        else {
            throw DecisionError.unsupportedModel("Incompatible Clef backbone")
        }
        vocabulary = config.text.vocabularySize
        model = Qwen4ExpModelInner(config.text)
        _output.wrappedValue = Embedding(
            embeddingCount: config.text.vocabularySize, dimensions: config.text.hiddenSize)
        joint = ClefJointHead(head)
        super.init()
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var ckpt = try model.prepareCheckpoint(checkpoint, vision: false)
        var weights = [String: MLXArray]()
        for (name, value) in ckpt.weights {
            if name.hasPrefix("model.") || name.hasPrefix("lm_head.") {
                weights[name] = value
            } else {
                weights["joint." + ClefJointHead.key(name)] = value.asType(.float32)
            }
        }
        ckpt.weights = weights
        return ckpt
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let prompt = try ClefPrompt(request, tokenizer: tokenizer, limit: 16384)
        guard prompt.ids.allSatisfy({ (0 ..< vocabulary).contains($0) }) else {
            throw DecisionError.missingToken("Invalid Clef token ID")
        }
        let ids = MLXArray(prompt.ids.map(Int32.init))
        try Task.checkCancellation()
        let h = model(ids[.newAxis, 0...], cache: nil)[0]
        let logits = try joint(hidden: h, fields: prompt.fields, lexical: { self.output(ids[$0]) })
        let results = zip(prompt.fields, logits).map { field, row in
            let ordered = OneJevPrompt.probabilities(row.asArray(Float.self), boolean: false)
            var output = ordered
            for (offset, index) in field.originalIndices.enumerated() {
                output[index] = ordered[offset]
            }
            return output
        }
        return DecisionProbabilities(probabilities: results, inputTokens: prompt.ids.count)
    }
}
