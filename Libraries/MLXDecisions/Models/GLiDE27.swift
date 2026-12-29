import Foundation
import MLX
import MLXLMCommon
import MLXVLM

struct GLiDE27: QwenDecisionFormat {
    struct Loop: Decodable {
        let strategy, conv: String
        let blocks: [[Int]]
        let gamma: Float
        let passes, n_gate, n_lora: Int
        var supported: Bool {
            strategy == "euler" && conv == "A" && gamma == 1 && passes == 2
                && n_gate == 0 && n_lora == 0 && blocks == [[24, 35], [36, 47]]
        }
    }
    struct Metadata: Decodable { let midloop: Loop }
    let codes: CodedDecision
    let blocks: [ClosedRange<Int>]

    static func load(directory: URL, config: Qwen35Configuration.TextConfiguration) -> GLiDE27? {
        guard config.hiddenLayers == 64, !config.tieWordEmbeddings,
            let data = try? Data(
                contentsOf: directory.appending(component: "decision_config.json")),
            let codes = try? JSONDecoder().decode(CodedDecision.self, from: data), codes.supported,
            codes.format_version == 1, codes.prompt_format == "glide-v1",
            let m = try? JSONDecoder().decode(Metadata.self, from: data), m.midloop.supported
        else { return nil }
        return GLiDE27(codes: codes, blocks: m.midloop.blocks.map { $0[0] ... $0[1] })
    }

    var maximumScoreLevels: Int { codes.codes.count }
    func readoutRows(vocabulary: Int) -> Int { codes.codes.count }
    func validate(_ tokenizer: any Tokenizer, vocabulary: Int) throws {
        try codes.validate(tokenizer, vocabulary: vocabulary)
    }

    func prompt(_ named: DecisionRequest.NamedQuestion, state: String) throws -> (String, Int) {
        var entries: [(String, String)]
        let q = named.question
        switch q.criteria {
        case .choice(let options):
            entries = options.map { item in
                (item.label, item.description.flatMap { $0.isEmpty ? nil : $0 } ?? item.label)
            }
        case .score(let levels):
            entries = levels.enumerated().map { (String($0.offset), $0.element) }
        case .bool(let yes, let no):
            entries = [
                ("true", yes.flatMap { $0.isEmpty ? nil : $0 } ?? "Yes"),
                ("false", no.flatMap { $0.isEmpty ? nil : $0 } ?? "No"),
            ]
        }
        guard entries.count <= codes.codes.count else {
            throw DecisionError.optionsDoNotFit(name: named.name)
        }
        let options = zip(codes.codes, entries).map { code, pair in
            "(\(code)) " + pair.0 + (pair.0 == pair.1 ? "" : ": " + pair.1)
        }
        let body =
            "<|im_start|>user\nContext:\n" + state + "\n\nQuestion: " + q.instructions
            + "\n\nOptions:\n" + options.joined(separator: "\n")
        let tail =
            "\n\nThink it through briefly, then answer with the option letter only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: ("
        return (body + tail, entries.count)
    }

    func predict(
        _ request: borrowing DecisionRequest, model: QwenDecision, tokenizer: any Tokenizer
    ) throws -> DecisionProbabilities {
        let state = request.state?.serialized(indent: nil) ?? ""
        var count = 0
        var probabilities = [[Double]]()
        for named in request.questions {
            let (text, n) = try prompt(named, state: state)
            let ids = tokenizer.encode(text: text, addSpecialTokens: false)
            let h = try model.backbone.recurrentReadout(
                model.tokens(ids, limit: 40000), blocks: blocks)
            let logits = (try model.rows((0 ..< n).map(Int32.init)) * h).sum(axis: -1)
            probabilities.append(codes.probabilities(logits, reverse: named.question.kind == .bool))
            count += ids.count
        }
        return DecisionProbabilities(probabilities: probabilities, inputTokens: count)
    }
}
