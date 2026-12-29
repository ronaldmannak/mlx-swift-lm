import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// The text path uses the mixer. Image boxes use a separate grounding head.
final class ValenMixer: Module {
    final class Block: Module {
        let tokenNorm = LayerNorm(dimensions: 256)
        let channelNorm = LayerNorm(dimensions: 256)
        let tokenIn = Linear(4, 16)
        let tokenOut = Linear(16, 4)
        let channelIn = Linear(256, 1024)
        let channelOut = Linear(1024, 256)

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let tokens = tokenNorm(x).transposed(0, 2, 1)
            let y = x + tokenOut(gelu(tokenIn(tokens))).transposed(0, 2, 1)
            return y + channelOut(gelu(channelIn(channelNorm(y))))
        }
    }

    let inputNorm: LayerNorm
    let projection: Linear
    let roles = MLXArray.zeros([1, 4, 256])
    let blocks = [Block(), Block()]
    let outputNorm = LayerNorm(dimensions: 256)
    let output = Linear(256, 1)

    init(hidden: Int) {
        inputNorm = LayerNorm(dimensions: hidden)
        projection = Linear(hidden, 256)
        super.init()
    }

    func callAsFunction(_ features: MLXArray) -> MLXArray {
        var x = projection(inputNorm(features.asType(.float32))) + roles
        for block in blocks { x = block(x) }
        return output(outputNorm(x[0..., 2, 0...]))[0..., 0]
    }

    static func remap(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let names = [
            "input_norm": "inputNorm", "token_norm": "tokenNorm", "channel_norm": "channelNorm",
            "token_mlp.0": "tokenIn", "token_mlp.2": "tokenOut", "channel_mlp.0": "channelIn",
            "channel_mlp.2": "channelOut", "output.0": "outputNorm", "output.1": "output",
        ]
        var result = [String: MLXArray]()
        for (key, value) in weights where !key.hasPrefix("grounding.") {
            if key.hasPrefix("head.") {
                let name = names.reduce(key) {
                    $0.replacingOccurrences(of: "." + $1.key + ".", with: "." + $1.value + ".")
                }
                result[name] = value.asType(.float32)
            } else {
                result[key] = value
            }
        }
        return result
    }
}

struct Valen: QwenDecisionFormat {
    struct Marker: Decodable {
        struct Layout: Decodable {
            struct Head: Decodable {
                let head_type: String
                let head_width, head_layers, head_token_hidden_dim, head_channel_hidden_dim: Int
            }
            let qwen_execution, full_attention_mask: String
            let head: Head
            let max_length: Int
        }
        let format_id, runtime: String
        let valen: Layout
        var supported: Bool {
            let h = valen.head
            return runtime == "valen_mlx" && format_id == "valen-decision-1.5-mixer-grounding-v1"
                && valen.qwen_execution == "shared_state"
                && valen.full_attention_mask == "bbox_blocks"
                && valen.max_length > 0 && h.head_type == "mixer" && h.head_layers == 2
                && h.head_width == 256 && h.head_token_hidden_dim == 16
                && h.head_channel_hidden_dim == 1024
        }
    }

    let limit: Int
    var maximumScoreLevels: Int { 255 }
    func readoutRows(vocabulary: Int) -> Int { 0 }
    func validate(_ tokenizer: any Tokenizer, vocabulary: Int) throws {
        for token in ["<|im_start|>", "<|im_end|>"] {
            guard tokenizer.encode(text: token, addSpecialTokens: false).count == 1 else {
                throw DecisionError.missingToken(token)
            }
        }
    }

    static func load(directory: URL, config: Qwen35Configuration.TextConfiguration) -> Valen? {
        guard
            let data = try? Data(
                contentsOf: directory.appending(component: "decision_config.json")),
            let marker = try? JSONDecoder().decode(Marker.self, from: data), marker.supported,
            FileManager.default.fileExists(
                atPath: directory.appending(component: "heads.safetensors").path)
        else { return nil }
        return Valen(limit: marker.valen.max_length)
    }

    struct Roles {
        let instruction: Range<Int>
        let candidates: [Range<Int>]
        var decision: Int = -1
    }

    struct Prompt {
        var ids = [Int]()
        var segments = [Int32]()
        var roles = [Roles]()
        var prefix = 0

        func mask() -> MLXArray {
            let keys = MLXArray(segments).reshaped(1, -1)
            let queries = keys.T
            return (keys .== -1) | ((queries .>= 0) & ((keys .== 0) | (keys .== queries)))
        }
    }

    func prompt(_ request: borrowing DecisionRequest, tokenizer: any Tokenizer) throws -> Prompt {
        var p = Prompt()
        func encode(_ text: String) -> [Int] {
            tokenizer.encode(text: text, addSpecialTokens: false)
        }
        func safe(_ text: String) throws -> String {
            guard
                !encode(text).contains(where: {
                    $0 >= 248044 && $0 < 248092
                        && (tokenizer.convertIdToToken($0)?.hasPrefix("<") == true)
                })
            else {
                throw DecisionError.unsupportedModel("Reserved control token in Valen input")
            }
            return text
        }
        @discardableResult func append(_ text: String, _ segment: Int32) -> [Int] {
            let ids = encode(text)
            p.ids += ids
            p.segments += Array(repeating: segment, count: ids.count)
            return ids
        }
        // Assign a token that straddles a role boundary to the role itself.
        func span(_ head: String, _ value: String, _ tail: String = "") throws -> Range<Int> {
            let offset = p.ids.count
            let ids = append(head + (try safe(value)) + tail, 1)
            let left = zip(ids, encode(head)).prefix(while: { $0 == $1 }).count
            let right = zip(ids.reversed(), encode(tail).reversed()).prefix(while: { $0 == $1 })
                .count
            guard left + right < ids.count else {
                throw DecisionError.missingToken("Empty Valen role")
            }
            return (offset + left) ..< (p.ids.count - right)
        }
        let state = try safe(request.state?.serialized(indent: nil) ?? "")
        append(
            "<|im_start|>user\n" + state.trimmingCharacters(in: .whitespacesAndNewlines)
                + "<|im_end|>\n", -1)
        p.prefix = p.ids.count
        append("<|im_start|>user\n", 0)
        for (i, named) in request.questions.enumerated() {
            var instruction =
                named.question.instructions.isEmpty ? named.name : named.question.instructions
            let kind: String
            let pairs: [(String, String)]
            switch named.question.criteria {
            case .bool(let yes, let no):
                kind = "noul"
                if yes != nil || no != nil {
                    instruction +=
                        "\nTrue criterion: " + (yes ?? "True") + "\nFalse criterion: "
                        + (no ?? "False")
                }
                pairs = [("true", "True / 是：满足问题中的条件。"), ("false", "False / 否：不满足问题中的条件。")]
            case .choice(let choices):
                kind = "choice"
                pairs = choices.map { option in
                    (
                        option.label,
                        option.description.flatMap { $0.isEmpty ? nil : $0 } ?? option.label
                    )
                }
            case .score(let levels):
                kind = "score"
                pairs = levels.map { ("", $0) }
            }
            guard pairs.count <= maximumScoreLevels else {
                throw DecisionError.optionsDoNotFit(name: named.name)
            }
            let task = try span(
                "Question \(i+1)\nTask: \(kind)\nQuestion: ", instruction, "\nCandidates:\n")
            var candidates = [Range<Int>]()
            for (key, description) in pairs {
                let head = key.isEmpty ? "" : (try safe(key)) + ": "
                candidates.append(try span(head, description))
                append("\n", 1)
            }
            p.roles.append(Roles(instruction: task, candidates: candidates))
        }
        append("<|im_end|>\n<|im_start|>assistant\n", 0)
        for i in p.roles.indices {
            append("Question \(i+1) Decision:", 1)
            p.roles[i].decision = p.ids.count - 1
            append("\n", 1)
        }
        return p
    }

    func predict(
        _ request: borrowing DecisionRequest, model: QwenDecision, tokenizer: any Tokenizer
    ) throws -> DecisionProbabilities {
        guard let head = model.head else {
            throw DecisionError.unsupportedModel("Valen requires the mixer head")
        }
        let p = try prompt(request, tokenizer: tokenizer)
        let ids = try model.tokens(p.ids, limit: limit)
        let h = try model.backbone.hidden(ids, mask: p.mask())[0]
        func pool(_ span: Range<Int>) -> MLXArray { h[span].asType(.float32).mean(axis: 0) }
        let context = pool(0 ..< p.prefix)
        var probabilities = [[Double]]()
        for (index, roles) in p.roles.enumerated() {
            try Task.checkCancellation()
            let task = pool(roles.instruction)
            let decision = h[roles.decision].asType(.float32)
            let features = roles.candidates.map { stacked([context, task, pool($0), decision]) }
            let logits = head(stacked(features))
            probabilities.append(
                OneJevPrompt.probabilities(
                    logits.asArray(Float.self),
                    boolean: request.questions[index].question.kind == .bool))
        }
        return DecisionProbabilities(probabilities: probabilities, inputTokens: p.ids.count)
    }
}
