import Foundation
import MLX
import MLXNN

/// Joint text head. First route evidence to options, then refine the field
/// representations together before scoring each field's options.
final class ClefJointHead: Module {
    final class Attention: Module {
        let heads, width: Int
        let in_proj_weight, in_proj_bias: MLXArray
        let out_proj: Linear
        init(_ c: ClefConfiguration) {
            heads = c.heads
            width = c.width
            in_proj_weight = .zeros([3 * c.width, c.width])
            in_proj_bias = .zeros([3 * c.width])
            out_proj = Linear(c.width, c.width)
        }
        func callAsFunction(_ queries: MLXArray, _ memory: MLXArray) -> MLXArray {
            let size = width / heads
            func project(_ x: MLXArray, _ index: Int) -> MLXArray {
                let range = (index * width) ..< ((index + 1) * width)
                let y = matmul(x, in_proj_weight[range].T) + in_proj_bias[range]
                return y.reshaped(1, -1, heads, size).transposed(0, 2, 1, 3)
            }
            let attention = MLXFast.scaledDotProductAttention(
                queries: project(queries, 0), keys: project(memory, 1), values: project(memory, 2),
                scale: 1 / sqrt(Float(size)), mask: .none)
            return out_proj(attention.transposed(0, 2, 1, 3).reshaped(-1, width))
        }
    }

    final class Evidence: Module {
        let query_norm, memory_norm, feedforward_norm: LayerNorm
        let attention: Attention
        let fc1, fc2: Linear
        init(_ c: ClefConfiguration) {
            query_norm = LayerNorm(dimensions: c.width)
            memory_norm = LayerNorm(dimensions: c.width)
            feedforward_norm = LayerNorm(dimensions: c.width)
            attention = Attention(c)
            fc1 = Linear(c.width, c.feedforward)
            fc2 = Linear(c.feedforward, c.width)
        }
        func callAsFunction(_ x: MLXArray, _ memory: MLXArray) -> MLXArray {
            let h = x + attention(query_norm(x), memory_norm(memory))
            return h + fc2(gelu(fc1(feedforward_norm(h))))
        }
    }

    final class Decoder: Module {
        let self_attn, multihead_attn: Attention
        let norm1, norm2, norm3: LayerNorm
        let linear1, linear2: Linear
        init(_ c: ClefConfiguration) {
            self_attn = Attention(c)
            multihead_attn = Attention(c)
            norm1 = LayerNorm(dimensions: c.width)
            norm2 = LayerNorm(dimensions: c.width)
            norm3 = LayerNorm(dimensions: c.width)
            linear1 = Linear(c.width, c.feedforward)
            linear2 = Linear(c.feedforward, c.width)
        }
        func callAsFunction(_ x: MLXArray, _ memory: MLXArray) -> MLXArray {
            let h = norm1(x)
            let a = x + self_attn(h, h)
            let b = a + multihead_attn(norm2(a), memory)
            return b + linear2(gelu(linear1(norm3(b))))
        }
    }

    let hidden_norm, field_norm, option_norm, option_summary_norm: LayerNorm
    let memory_projection, question_projection, global_projection: Linear
    let option_question_projection, option_context_projection, option_lexical_projection: Linear
    let type_embedding: Embedding
    let evidence_layers: [Evidence]
    let layers: [Decoder]
    let scorer1, scorer2: Linear
    let joint_logit_scale = MLXArray(Float(0))
    let prior_logit_scale = MLXArray(Float(0))
    let residual_gate = MLXArray(Float(0))

    init(_ c: ClefConfiguration) {
        func projection() -> Linear { Linear(c.hidden_size, c.width, bias: false) }
        hidden_norm = LayerNorm(dimensions: c.hidden_size)
        field_norm = LayerNorm(dimensions: c.width)
        option_norm = LayerNorm(dimensions: c.width)
        option_summary_norm = LayerNorm(dimensions: c.width)
        memory_projection = projection()
        question_projection = projection()
        global_projection = projection()
        option_question_projection = projection()
        option_context_projection = projection()
        option_lexical_projection = projection()
        type_embedding = Embedding(embeddingCount: 3, dimensions: c.width)
        evidence_layers = (0 ..< c.routing_layers).map { _ in Evidence(c) }
        layers = (0 ..< c.layers).map { _ in Decoder(c) }
        scorer1 = Linear(4 * c.width, c.width)
        scorer2 = Linear(c.width, 1)
    }

    static func key(_ name: String) -> String {
        name.replacingOccurrences(of: ".feedforward.0.", with: ".fc1.")
            .replacingOccurrences(of: ".feedforward.3.", with: ".fc2.")
            .replacingOccurrences(of: "residual_scorer.0.", with: "scorer1.")
            .replacingOccurrences(of: "residual_scorer.3.", with: "scorer2.")
    }

    func callAsFunction(
        hidden: MLXArray, fields: [ClefPrompt.Field], lexical: (Range<Int>) -> MLXArray
    ) throws -> [MLXArray] {
        let h = hidden_norm(hidden.asType(.float32))
        let memory = memory_projection(h)
        let global = h[-1]
        let questions = stacked(fields.map { h[$0.question].mean(axis: 0) })
        var embeddings = [MLXArray]()
        var queries = [MLXArray]()
        for (i, f) in fields.enumerated() {
            try Task.checkCancellation()
            let context = stacked(f.options.map { h[$0].mean(axis: 0) })
            let words = stacked(f.options.map { lexical($0).asType(.float32).mean(axis: 0) })
            embeddings.append(words)
            let options = option_context_projection(context) + option_lexical_projection(words)
            queries.append(options + option_question_projection(questions[i]))
        }
        var routed = concatenated(queries, axis: 0)
        for layer in evidence_layers { routed = layer(routed, memory) }
        let base = question_projection(questions)
        var offset = 0
        var groups = [MLXArray]()
        var summaries = [MLXArray]()
        for (i, f) in fields.enumerated() {
            let rows = routed[offset ..< (offset + f.options.count)]
            offset += f.options.count
            groups.append(rows)
            let scores = (rows * base[i]).sum(axis: -1) / sqrt(Float(rows.dim(-1)))
            summaries.append((softmax(scores, axis: 0)[0..., .newAxis] * rows).sum(axis: 0))
        }
        var vectors = base + option_summary_norm(stacked(summaries))
        vectors = vectors + global_projection(global) + type_embedding(MLXArray(fields.map(\.kind)))
        for layer in layers { vectors = layer(vectors, memory) }
        vectors = field_norm(vectors)
        let priorScale = exp(minimum(prior_logit_scale, log(Float(100))))
        let jointScale = exp(minimum(joint_logit_scale, log(Float(100))))
        let gate = sigmoid(residual_gate)
        func length(_ x: MLXArray) -> MLXArray { sqrt((x * x).sum(axis: -1, keepDims: true)) }
        func normalized(_ x: MLXArray) -> MLXArray { x / maximum(length(x), Float(1e-12)) }
        return try fields.indices.map { i in
            try Task.checkCancellation()
            let anchor = normalized(questions[i] + global)
            let prior = priorScale * (normalized(embeddings[i]) * anchor).sum(axis: -1)
            let options = option_norm(groups[i])
            let field = broadcast(vectors[i], to: options.shape)
            let denominator = maximum(length(field) * length(options), Float(1e-8))
            let cosine = (field * options).sum(axis: -1) / denominator.reshaped(-1)
            let features = concatenated(
                [field, options, field * options, abs(field - options)], axis: -1)
            let residual = scorer2(gelu(scorer1(features)))[0..., 0]
            return prior + gate * (jointScale * cosine + residual)
        }
    }
}
