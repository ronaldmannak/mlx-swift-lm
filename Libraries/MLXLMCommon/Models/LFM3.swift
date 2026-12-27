//
//  LFM3.swift
//  mlx-swift-lm
//

// Port of https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/modeling_lfm3.py
//
// LFM3 is LFM2 with sliding-window attention as a third layer type, a sigmoid
// gate per attention head, partial RoPE on full-attention layers, and an
// optional RMSNorm on each block output ("sandwich norm").
//
// The configuration and backbone live here so that MLXLLM's `LFM3Model` and a future
// MLXVLM wrapper share one implementation.

import Foundation
import MLX
import MLXNN

public struct LFM3Configuration: Codable, Sendable {
    public enum LayerType: String, Codable, Sendable {
        case conv
        case fullAttention = "full_attention"
        case slidingAttention = "sliding_attention"
    }

    package struct RopeParameters: Codable, Sendable {
        package let ropeType: String
        package let ropeTheta: Float
        package let partialRotaryFactor: Float
        package let factor: Float

        enum CodingKeys: String, CodingKey {
            case ropeType = "rope_type"
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
            case factor
        }

        init(ropeTheta: Float, partialRotaryFactor: Float = 1.0) {
            self.ropeType = "default"
            self.ropeTheta = ropeTheta
            self.partialRotaryFactor = partialRotaryFactor
            self.factor = 1.0
        }

        package init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.ropeType =
                try container.decodeIfPresent(String.self, forKey: .ropeType) ?? "default"
            self.ropeTheta = try container.decode(Float.self, forKey: .ropeTheta)
            self.partialRotaryFactor =
                try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 1.0
            // Neither the reference nor transformers reads factor for "default".
            self.factor =
                ropeType == "proportional"
                ? try container.decodeIfPresent(Float.self, forKey: .factor) ?? 1.0 : 1.0
        }
    }

    package let modelType: String
    public let vocabularySize: Int
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    package let maxPositionEmbeddings: Int?
    package let normEps: Float
    package let convBias: Bool
    package let convLCache: Int
    public let layerTypes: [LayerType]
    public let slidingWindow: Int
    package let useSandwichNorm: Bool
    public let tieWordEmbeddings: Bool
    package let ropeParameters: [String: RopeParameters]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case normEps = "norm_eps"
        case convBias = "conv_bias"
        case convLCache = "conv_L_cache"
        case layerTypes = "layer_types"
        case slidingWindow = "sliding_window"
        case useSandwichNorm = "use_sandwich_norm"
        case tieWordEmbeddings = "tie_word_embeddings"
        case ropeParameters = "rope_parameters"
    }

    /// The reference reads the LFM2 spelling `tie_embedding` before `tie_word_embeddings`.
    private enum AltCodingKeys: String, CodingKey {
        case tieEmbedding = "tie_embedding"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3"
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 128_000
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        self.attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        self.kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        for (key, value) in [
            (CodingKeys.hiddenSize, hiddenSize), (.attentionHeads, attentionHeads),
            (.kvHeads, kvHeads),
        ] where value <= 0 {
            throw ModelFactoryError.invalidConfiguration("\(key.rawValue) must be positive")
        }
        guard attentionHeads % kvHeads == 0 else {
            throw ModelFactoryError.invalidConfiguration(
                "num_attention_heads must be divisible by num_key_value_heads")
        }
        self.headDim =
            try container.decodeIfPresent(Int.self, forKey: .headDim)
            ?? hiddenSize / attentionHeads
        self.intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        self.maxPositionEmbeddings = try container.decodeIfPresent(
            Int.self, forKey: .maxPositionEmbeddings)
        self.normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        self.convBias = try container.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
        self.convLCache = try container.decodeIfPresent(Int.self, forKey: .convLCache) ?? 7
        self.slidingWindow =
            try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 256
        self.useSandwichNorm =
            try container.decodeIfPresent(Bool.self, forKey: .useSandwichNorm) ?? true
        let alt = try decoder.container(keyedBy: AltCodingKeys.self)
        self.tieWordEmbeddings =
            try alt.decodeIfPresent(Bool.self, forKey: .tieEmbedding)
            ?? container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true

        for (key, value) in [
            (CodingKeys.vocabularySize, vocabularySize), (.hiddenLayers, hiddenLayers),
            (.intermediateSize, intermediateSize), (.convLCache, convLCache),
            (.slidingWindow, slidingWindow),
        ] where value <= 0 {
            throw ModelFactoryError.invalidConfiguration("\(key.rawValue) must be positive")
        }
        guard headDim > 0, headDim % 2 == 0 else {
            throw ModelFactoryError.invalidConfiguration("LFM3 head_dim must be positive and even")
        }
        guard normEps.isFinite, normEps > 0 else {
            throw ModelFactoryError.invalidConfiguration("norm_eps must be finite and positive")
        }
        if let maxPositionEmbeddings, maxPositionEmbeddings <= 0 {
            throw ModelFactoryError.invalidConfiguration("max_position_embeddings must be positive")
        }

        // Same default pattern as the reference: full attention every fourth layer from
        // the third, sliding attention in between, short convolutions elsewhere.
        let hiddenLayers = self.hiddenLayers
        self.layerTypes =
            try container.decodeIfPresent([LayerType].self, forKey: .layerTypes)
            ?? (0 ..< hiddenLayers).map { i in
                i % 4 == 2 ? .fullAttention : (i % 4 == 0 && i > 0 ? .slidingAttention : .conv)
            }
        guard layerTypes.count == hiddenLayers else {
            throw ModelFactoryError.invalidConfiguration(
                "layer_types has \(layerTypes.count) entries but num_hidden_layers is \(hiddenLayers)"
            )
        }

        self.ropeParameters =
            try container.decodeIfPresent([String: RopeParameters].self, forKey: .ropeParameters)
            ?? [
                LayerType.fullAttention.rawValue: .init(
                    ropeTheta: 1_000_000, partialRotaryFactor: 0.5),
                LayerType.slidingAttention.rawValue: .init(ropeTheta: 10_000),
            ]
        for layerType in Set(layerTypes) where layerType != .conv {
            guard let rope = ropeParameters[layerType.rawValue] else {
                throw ModelFactoryError.invalidConfiguration(
                    "rope_parameters has no entry for \(layerType.rawValue)")
            }
            // Other RoPE types are not ported; running them as default would be wrong.
            guard rope.ropeType == "default" || rope.ropeType == "proportional" else {
                throw ModelFactoryError.invalidConfiguration(
                    "Unsupported LFM3 rope_type '\(rope.ropeType)'")
            }
            guard rope.ropeTheta.isFinite, rope.ropeTheta > 0,
                rope.partialRotaryFactor.isFinite, (0 ... 1).contains(rope.partialRotaryFactor),
                rope.factor.isFinite, rope.factor > 0
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "LFM3 requires finite positive rope_theta and factor, and partial_rotary_factor in [0, 1]"
                )
            }
        }
    }
}

/// The fused Metal kernel uses fast sine and cosine. At large positions their angle
/// reduction loses precision even for the unscaled first frequency.
package final class LFM3RoPE: ProportionalRoPE {
    private let _steps: MLXArray
    private let full: RoPE?
    private let fusedLimit: Int

    package init(
        headDim: Int, base: Float, partial: Float = 1, factor: Float = 1,
        interleaved: Bool = false
    ) {
        // Keep the fast kernel for short contexts with frequencies at most one.
        fusedLimit = base >= 1 && factor >= 1 ? 8192 : 0
        let count = Int(partial * Float(headDim)) / 2
        _steps = MLXArray(
            (0 ..< headDim / 2).map { j in
                j < count ? pow(base, -Float(2 * j) / Float(headDim)) / factor : 0
            })
        full =
            partial == 1 && factor == 1
            ? RoPE(dimensions: headDim, traditional: interleaved, base: base) : nil
        super.init(
            dims: headDim, traditional: interleaved, base: base,
            scalingConfig: [
                "partial_rotary_factor": .float(partial), "factor": .float(factor),
            ])
    }

    private func fused(_ x: MLXArray, offset: Int) -> MLXArray {
        if let full { return full(x, offset: offset) }
        return super.callAsFunction(x, offset: offset)
    }

    private func fused(_ x: MLXArray, offset: MLXArray) -> MLXArray {
        if let full { return full(x, offset: offset) }
        return super.callAsFunction(x, offset: offset)
    }

    /// Queries and keys with different head counts share the same angles. Never read a
    /// device offset back to the host to select a kernel.
    package func rotation(length: Int, offset: RoPEOffset?, upperBound: Int? = nil)
        -> (MLXArray) -> MLXArray
    {
        guard rotatedDims > 0 else { return { $0 } }
        let start: MLXArray
        switch offset ?? .scalar(0) {
        case .scalar(let position):
            if position >= 0, position <= fusedLimit - length {
                return { self.fused($0, offset: position) }
            }
            start = MLXArray(Float(position))
        case .batch(let positions):
            if let upperBound, upperBound <= fusedLimit - length {
                return { self.fused($0, offset: positions) }
            }
            start = positions
        }
        let positions =
            start.asType(.float32).reshaped(-1, 1) + MLXArray.arange(length, dtype: .float32)
        let angles = positions.reshaped(-1, 1, length, 1) * _steps
        let c = cos(angles)
        let s = sin(angles)
        return { [traditional] x in
            let input = x.asType(.float32)
            if traditional {
                let pairs = input.reshaped(Array(x.shape.dropLast()) + [-1, 2])
                let a = pairs[.ellipsis, 0]
                let b = pairs[.ellipsis, 1]
                return stacked([a * c - b * s, a * s + b * c], axis: -1)
                    .reshaped(x.shape).asType(x.dtype)
            }
            let halves = split(input, parts: 2, axis: -1)
            let a = halves[0]
            let b = halves[1]
            return concatenated([a * c - b * s, a * s + b * c], axis: -1).asType(x.dtype)
        }
    }

    public override func callAsFunction(_ x: MLXArray, offset: Int = 0) -> MLXArray {
        rotation(length: x.dim(-2), offset: .scalar(offset))(x)
    }

    public override func callAsFunction(_ x: MLXArray, offset: MLXArray) -> MLXArray {
        rotation(length: x.dim(-2), offset: .batch(offset))(x)
    }
}

class LFM3Attention: Module {
    var attentionHeads: Int
    var kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: LFM3RoPE

    init(_ args: LFM3Configuration, layerType: LFM3Configuration.LayerType) {
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.headDim = args.headDim
        self.scale = pow(Float(headDim), -0.5)

        let dim = args.hiddenSize
        _qProj.wrappedValue = Linear(dim, attentionHeads * headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(attentionHeads * headDim, dim, bias: false)
        _gateProj.wrappedValue = Linear(dim, attentionHeads, bias: false)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)

        // A partial rotation uses the first frequencies in each half of the full head.
        let rope = args.ropeParameters[layerType.rawValue]!
        self.rope = LFM3RoPE(
            headDim: headDim, base: rope.ropeTheta,
            partial: rope.partialRotaryFactor, factor: rope.factor)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = qNorm(qProj(x).reshaped(B, L, attentionHeads, -1)).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        let rotate = rope.rotation(length: L, offset: cache?.ropeOffset)
        queries = rotate(queries)
        keys = rotate(keys)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        return gated(output, input: x)
    }

    /// Gate each head of `[B, heads, L, headDim]` attention output, then project it.
    func gated(_ output: MLXArray, input x: MLXArray) -> MLXArray {
        // One sigmoid gate per head, computed from the block input.
        let gate = sigmoid(gateProj(x)).expandedDimensions(axis: -1)
        return oProj(
            (output.transposed(0, 2, 1, 3) * gate).reshaped(x.dim(0), x.dim(1), -1))
    }
}

class LFM3ShortConv: Module {
    let hiddenSize: Int
    let lCache: Int

    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: LFM3Configuration) {
        self.hiddenSize = args.hiddenSize
        self.lCache = args.convLCache

        _conv.wrappedValue = Conv1d(
            inputChannels: hiddenSize,
            outputChannels: hiddenSize,
            kernelSize: lCache,
            groups: hiddenSize,
            bias: args.convBias
        )
        _inProj.wrappedValue = Linear(hiddenSize, 3 * hiddenSize, bias: args.convBias)
        _outProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: args.convBias)
    }

    func callAsFunction(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let BCx = inProj(x).split(parts: 3, axis: -1)
        let (B, C) = (BCx[0], BCx[1])
        var Bx = B * BCx[2]
        if let mask = cache?.makeMask(N: x.dim(1)) {
            Bx = which(mask[.ellipsis, .newAxis], Bx, 0)
        }

        // The cache holds the last `lCache - 1` inputs, so the conv needs no padding.
        let state =
            cache?[0] ?? MLXArray.zeros([Bx.dim(0), lCache - 1, hiddenSize], dtype: Bx.dtype)
        Bx = concatenated([state, Bx], axis: -2)
        if let cache {
            let next: MLXArray
            if let lengths = cache.currentLengths {
                let ends = clip(lengths, min: 0, max: x.dim(1))
                let positions = (ends[0..., .newAxis] + MLXArray(0 ..< lCache - 1))[
                    .ellipsis, .newAxis]
                next = contiguous(takeAlong(Bx, positions, axis: 1))
            } else {
                next = contiguous(Bx[0..., (Bx.dim(1) - (lCache - 1))..., 0...])
            }
            if let rewindable = cache as? ConvolutionStatesCache {
                precondition(rewindable.stateLength == lCache - 1)
                rewindable.commit(states: [next], windows: [Bx], count: x.dim(1))
            } else {
                cache[0] = next
                cache.advance(x.dim(1))
            }
        }

        return outProj(C * conv(Bx))
    }
}

class LFM3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    @ModuleInfo(key: "w3") var w3: Linear

    init(dim: Int, hiddenDim: Int) {
        _w1.wrappedValue = Linear(dim, hiddenDim, bias: false)
        _w2.wrappedValue = Linear(hiddenDim, dim, bias: false)
        _w3.wrappedValue = Linear(dim, hiddenDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(silu(w1(x)) * w3(x))
    }
}

package class LFM3DecoderLayer: Module {
    let layerType: LFM3Configuration.LayerType

    @ModuleInfo(key: "self_attn") var attention: LFM3Attention?
    @ModuleInfo(key: "conv") var conv: LFM3ShortConv?
    @ModuleInfo(key: "feed_forward") var feedForward: LFM3MLP
    @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
    @ModuleInfo(key: "post_operator_norm") var postOperatorNorm: RMSNorm?
    @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: RMSNorm?

    init(_ args: LFM3Configuration, layerIdx: Int) {
        self.layerType = args.layerTypes[layerIdx]

        if layerType == .conv {
            _conv.wrappedValue = LFM3ShortConv(args)
        } else {
            _attention.wrappedValue = LFM3Attention(args, layerType: layerType)
        }

        _feedForward.wrappedValue = LFM3MLP(dim: args.hiddenSize, hiddenDim: args.intermediateSize)
        _operatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        _ffnNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        if args.useSandwichNorm {
            _postOperatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
            _postFFNNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let mixed: MLXArray
        if let attention {
            precondition(!(cache is ArraysCache), "LFM3 attention requires an attention cache")
            mixed = attention(operatorNorm(x), mask: mask, cache: cache)
        } else {
            precondition(
                cache == nil || cache is MambaCache || cache is ConvolutionStatesCache,
                "LFM3 convolution requires a convolution cache")
            mixed = conv!(operatorNorm(x), cache: cache as? ArraysCache)
        }
        return addSublayers(x, mixed: mixed)
    }

    /// Add the attention or convolution output `mixed` to `x`, then the MLP's output.
    func addSublayers(_ x: MLXArray, mixed: MLXArray) -> MLXArray {
        var r = mixed
        if let postOperatorNorm {
            r = postOperatorNorm(r)
        }
        let h = x + r

        var f = feedForward(ffnNorm(h))
        if let postFFNNorm {
            f = postFFNNorm(f)
        }
        return h + f
    }
}

/// Attention masks for one backbone pass, one per attention layer type.
///
/// A `nil` entry uses the default: causal for full attention, and causal within the
/// sliding window for sliding attention, both sized by the first cache of that type.
/// For no mask, write `MLXFast.ScaledDotProductAttentionMaskMode.none`: a bare `.none` is `nil`.
/// An `.array` mask must match the keys the cache returns. A sliding cache drops keys outside
/// the window, so build that mask with `makeAttentionMask(n:cache:windowSize:returnArray:)`.
package struct LFM3AttentionMasks {
    package var fullAttention: MLXFast.ScaledDotProductAttentionMaskMode?
    package var slidingAttention: MLXFast.ScaledDotProductAttentionMaskMode?

    package init(
        fullAttention: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        slidingAttention: MLXFast.ScaledDotProductAttentionMaskMode? = nil
    ) {
        self.fullAttention = fullAttention
        self.slidingAttention = slidingAttention
    }
}

/// The LFM3 text backbone: token embedding, decoder layers, and the final norm.
///
/// The caller owns the caches, one per layer from `newCache(parameters:)`. Positions come
/// from the caches, so a sequence can be fed in chunks of token ids or embeddings.
public class LFM3ModelInner: Module {
    let args: LFM3Configuration
    let firstFullAttentionIdx: Int?
    let firstSlidingAttentionIdx: Int?

    package let layers: [LFM3DecoderLayer]

    @ModuleInfo(key: "embed_tokens") package var embedTokens: Embedding
    @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

    package var hiddenSize: Int { args.hiddenSize }

    package init(_ args: LFM3Configuration) {
        self.args = args
        self.firstFullAttentionIdx = args.layerTypes.firstIndex(of: .fullAttention)
        self.firstSlidingAttentionIdx = args.layerTypes.firstIndex(of: .slidingAttention)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        self.layers = (0 ..< args.hiddenLayers).map { i in
            LFM3DecoderLayer(args, layerIdx: i)
        }

        _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
    }

    /// Token embeddings `[B, L, hidden]` for token ids `[B, L]`.
    package func embed(_ inputs: MLXArray) -> MLXArray {
        embedTokens(inputs)
    }

    /// Final normed hidden states `[B, L, hidden]` for token ids `[B, L]`.
    package func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]? = nil, masks: LFM3AttentionMasks = .init()
    ) -> MLXArray {
        callAsFunction(embeddings: embed(inputs), cache: cache, masks: masks)
    }

    /// Final normed hidden states `[B, L, hidden]` for input embeddings `[B, L, hidden]`.
    package func callAsFunction(
        embeddings: MLXArray, cache: [KVCache]? = nil, masks: LFM3AttentionMasks = .init(),
        onLayer: (Int, MLXArray) -> Void = { _, _ in }
    ) -> MLXArray {
        precondition(
            cache == nil || cache?.count == layers.count, "LFM3 requires one cache per layer")
        precondition(
            embeddings.ndim == 3 && embeddings.dim(-1) == hiddenSize && embeddings.dim(1) > 0,
            "LFM3 expects nonempty embeddings shaped [batch, sequence, hidden_size]")
        var h = embeddings
        let n = h.dim(1)

        let fullMask =
            masks.fullAttention
            ?? firstFullAttentionIdx.map { makeAttentionMask(n: n, cache: cache?[$0]) }
        let slidingMask =
            masks.slidingAttention
            ?? firstSlidingAttentionIdx.map {
                makeAttentionMask(n: n, cache: cache?[$0], windowSize: args.slidingWindow)
            }

        for (i, layer) in layers.enumerated() {
            let mask: MLXFast.ScaledDotProductAttentionMaskMode =
                switch layer.layerType {
                case .fullAttention: fullMask!
                case .slidingAttention: slidingMask!
                case .conv: .none
                }
            h = layer(h, mask: mask, cache: cache?[i])
            onLayer(i, h)
        }

        return embeddingNorm(h)
    }

    /// Vocabulary logits for final hidden states, through `lmHead` when the checkpoint has
    /// one and the tied token embedding otherwise.
    package func projectLogits(_ hiddenStates: MLXArray, lmHead: Linear? = nil) -> MLXArray {
        lmHead?(hiddenStates) ?? embedTokens.asLinear(hiddenStates)
    }

    /// One cache per layer: a conv state for conv layers, a rotating cache bounded by the
    /// sliding window for sliding attention, and a full or `maxKVSize` cache otherwise.
    package func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try args.layerTypes.map { layerType in
            switch layerType {
            case .conv:
                MambaCache()
            case .fullAttention, .slidingAttention:
                try makeHybridAttentionKVCache(
                    parameters: parameters,
                    slidingWindow: args.slidingWindow,
                    usesSlidingWindow: layerType == .slidingAttention, start: .deferred)
            }
        }
    }
}

extension LFM3ModelInner {
    // LFM3-VL keeps the released BF16 weights. Its 4-bit checkpoint uses one
    // 8-bit tied embedding and 4-bit linears, all in groups of 32.
    private func validateVisionPrecision() throws {
        let invalid = ModelFactoryError.invalidConfiguration(
            "LFM3-VL sharding requires BF16, affine 8-bit groups of 64, or 4-bit groups of 32 with an 8-bit embedding"
        )
        let table = embedTokens as? QuantizedEmbedding
        var packed = Set<String>()
        if let table {
            guard table.mode == .affine, table.bits == 8,
                table.groupSize == 32 || table.groupSize == 64
            else { throw invalid }
            packed.insert("embed_tokens.weight")
            for (path, module) in namedModules() where module is Linear {
                guard let q = module as? QuantizedLinear, q.mode == .affine,
                    q.groupSize == table.groupSize, q.bits == (table.groupSize == 32 ? 4 : 8)
                else { throw invalid }
                packed.insert(path + ".weight")
            }
        }
        for (path, tensor) in parameters().flattened() {
            guard tensor.dtype == (packed.contains(path) ? .uint32 : .bfloat16) else {
                throw invalid
            }
        }
    }

    /// Validate every split before replacing the first projection.
    package func validateSharding(size: Int, forVision: Bool = false) throws {
        guard size == 1 || size == 2, args.modelType == "lfm3", args.tieWordEmbeddings else {
            throw ModelFactoryError.invalidConfiguration(
                "LFM3 sharding requires a tied text model on at most two ranks")
        }
        try requireDivisible(
            [
                "attention heads": args.attentionHeads,
                "key-value heads": args.kvHeads,
                "MLP width": args.intermediateSize,
            ], by: size)
        if forVision {
            try validateVisionPrecision()
        } else {
            for case let q as any Quantized in modules() {
                guard q.mode == .affine, q.groupSize == 64, q.bits == 4 || q.bits == 8 else {
                    throw ModelFactoryError.invalidConfiguration(
                        "LFM3 sharding supports affine 4-bit and 8-bit groups of 64")
                }
            }
        }
        func checkInput(_ projection: Linear) throws {
            if let q = projection as? QuantizedLinear,
                !(q.shape.1 / size).isMultiple(of: q.groupSize)
            {
                throw ShardingError.quantizationGroup(
                    inputDimensions: q.shape.1, groupSize: q.groupSize, across: size)
            }
        }
        for layer in layers {
            try checkInput(layer.feedForward.w2)
            if let attention = layer.attention { try checkInput(attention.oProj) }
        }
    }

    package func shardText(group: MLXDistributed.Group, forVision: Bool = false) throws {
        let size = try group.size
        try validateSharding(size: size, forVision: forVision)
        for layer in layers {
            if let attention = layer.attention {
                // Each gate follows its query head. The output sum precedes sandwich normalization.
                try attention.shardLinears(
                    allToSharded: ["q_proj", "k_proj", "v_proj", "gate_proj"],
                    shardedToAll: ["o_proj"], group: group)
                attention.attentionHeads /= size
                attention.kvHeads /= size
            }
            try layer.feedForward.shardLinears(
                allToSharded: ["w1", "w3"], shardedToAll: ["w2"], group: group)
        }
    }

    package static func validate(tokenizer: any Tokenizer) throws {
        guard tokenizer.convertTokenToId("<|startoftext|>") == 124894,
            tokenizer.convertTokenToId(".reduce") == 96744
        else { return }
        // Probe vocabulary entries affected by ignore_merges and code-point splitting.
        for (text, pieces) in [
            (".reduce", [".reduce"]), ("line.\r\nThis", ["line", ".čĊ", "This"]),
        ] {
            let expected = pieces.compactMap { tokenizer.convertTokenToId($0) }
            guard expected.count == pieces.count,
                !expected.contains(where: { $0 == tokenizer.unknownTokenId })
            else { continue }
            guard tokenizer.encode(text: text, addSpecialTokens: false) == expected else {
                throw LFM3TokenizerError.incompatible
            }
        }
    }
}

private enum LFM3TokenizerError: LocalizedError {
    case incompatible

    var errorDescription: String? {
        "LFM3 requires a tokenizer that honors BPE ignore_merges and splits regexes by code point. "
            + "Use a tokenizer containing swift-transformers fixes #397 and #398, or a compatible TokenizerLoader."
    }
}
