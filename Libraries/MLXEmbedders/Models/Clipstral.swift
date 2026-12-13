// Text path of Mistral Multimodal Embed. Reference: Neywa-Labs/mlx-vlm, mistral_contrastive.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct ClipstralConfig: Decodable {
    let text_dim, text_head_dim, text_intermediate_size, text_num_attention_heads: Int
    let text_num_hidden_layers, text_vocab_size, projection_dim, eos_token_id: Int
    let text_norm_eps, text_rope_theta: Float
}

private final class Attention: Module {
    let heads: Int
    let width: Int
    let rotary: RoPE
    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "o_proj") var output: Linear

    init(_ c: ClipstralConfig) {
        heads = c.text_num_attention_heads
        width = c.text_head_dim
        rotary = RoPE(dimensions: width, traditional: true, base: c.text_rope_theta)
        let size = heads * width
        _query.wrappedValue = Linear(c.text_dim, size, bias: false)
        _key.wrappedValue = Linear(c.text_dim, size, bias: false)
        _value.wrappedValue = Linear(c.text_dim, size, bias: false)
        _output.wrappedValue = Linear(size, c.text_dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        func split(_ projection: Linear) -> MLXArray {
            projection(x).reshaped(b, n, heads, width).transposed(0, 2, 1, 3)
        }
        let h = MLXFast.scaledDotProductAttention(
            queries: rotary(split(query)),
            keys: rotary(split(key)), values: split(value), scale: 1 / sqrt(Float(width)),
            mask: .causal)
        return output(h.transposed(0, 2, 1, 3).reshaped(b, n, -1))
    }
}

private final class FeedForward: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    init(_ c: ClipstralConfig) {
        _gate.wrappedValue = Linear(c.text_dim, c.text_intermediate_size, bias: false)
        _up.wrappedValue = Linear(c.text_dim, c.text_intermediate_size, bias: false)
        _down.wrappedValue = Linear(c.text_intermediate_size, c.text_dim, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

private final class Block: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: Attention
    let mlp: FeedForward
    init(_ c: ClipstralConfig) {
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.text_dim, eps: c.text_norm_eps)
        _postNorm.wrappedValue = RMSNorm(dimensions: c.text_dim, eps: c.text_norm_eps)
        _attention.wrappedValue = Attention(c)
        mlp = FeedForward(c)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attention(inputNorm(x))
        return h + mlp(postNorm(h))
    }
}

/// Only the text tower is retained. Tokenize with BOS/EOS and right padding.
final class ClipstralTextEncoder: Module, EmbeddingModel {
    let vocabularySize: Int
    let eos: Int
    var poolingStrategy: Pooling.Strategy? { Pooling.Strategy.none }
    @ModuleInfo(key: "embed_tokens") var embedding: Embedding
    private let layers: [Block]
    let norm: RMSNorm
    @ModuleInfo(key: "text_projection") var projection: Linear

    init(_ c: ClipstralConfig) {
        vocabularySize = c.text_vocab_size
        eos = c.eos_token_id
        _embedding.wrappedValue = Embedding(embeddingCount: vocabularySize, dimensions: c.text_dim)
        layers = (0 ..< c.text_num_hidden_layers).map { _ in Block(c) }
        norm = RMSNorm(dimensions: c.text_dim, eps: c.text_norm_eps)
        _projection.wrappedValue = Linear(c.text_dim, c.projection_dim, bias: false)
        super.init()
    }

    func callAsFunction(
        _ inputs: MLXArray, positionIds: MLXArray?, tokenTypeIds: MLXArray?,
        attentionMask: MLXArray?
    ) -> EmbeddingModelOutput {
        // Right padding cannot influence earlier causal states.
        let valid = (attentionMask ?? MLXArray.ones(like: inputs)).asType(.bool)
        let ends = ((inputs .== eos) .&& valid).asType(.int32)
        let first = argMax(ends, axis: 1).expandedDimensions(axes: [1, 2])
        var h = embedding(inputs)
        for layer in layers { h = layer(h) }
        let pooled = MLX.takeAlong(norm(h), first, axis: 1).squeezed(axis: 1)
        let projected = projection(pooled).asType(.float32).l2Normalized()
        return EmbeddingModelOutput(
            hiddenStates: nil, pooledOutput: projected * MLX.max(ends, axis: 1, keepDims: true))
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let wrapped = checkpoint.weights.keys.contains { $0.hasPrefix("text_model.") }
        let mapping = CheckpointNameMapping([.replacePrefix("text_model", with: "")])
        return try checkpoint.mapNames { name in
            if wrapped { return name.hasPrefix("text_model.") ? mapping.mapName(name) : nil }
            return name
        }
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // A checkpoint saved from this tower already uses unprefixed keys.
        if !weights.keys.contains(where: { $0.hasPrefix("text_model.") }) {
            return weights.filter { key, _ in
                key.hasPrefix("embed_tokens.") || key.hasPrefix("layers.")
                    || key.hasPrefix("norm.") || key.hasPrefix("text_projection.")
            }
        }
        var text = [String: MLXArray]()
        for (key, value) in weights where key.hasPrefix("text_model.") {
            text[String(key.dropFirst("text_model.".count))] = value
        }
        return text
    }
}
