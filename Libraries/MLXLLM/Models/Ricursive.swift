// Ricursive (Ripple-65B), ported from `modeling_ricursive.py` in ricursiveAI/Ripple-65B-Preview.
// A Gemma 3 block with gated attention, a value residual, clamped SwiGLU and sliding-only RoPE.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct RicursiveConfiguration: Codable, Sendable {
    public var modelType: String
    public var vocabularySize: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var hiddenLayers: Int
    public var attentionHeads: Int
    public var kvHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var slidingWindow: Int
    public var layerTypes: [String]
    public var useGatedAttention: Bool
    public var gateFullPrecision: Bool
    public var useValueResidual: Bool
    public var ffnClampThreshold: Float?
    public var embedScale: Float?
    public var hiddenAct: String
    public var tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case slidingWindow = "sliding_window"
        case layerTypes = "layer_types"
        case useGatedAttention = "use_gated_attention"
        case gateFullPrecision = "gate_full_precision"
        case useValueResidual = "use_valres"
        case ffnClampThreshold = "ffn_clamp_threshold"
        case embedScale = "embed_scale"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decode(String.self, forKey: .modelType)
        vocabularySize = try c.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 100_352
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 3072
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 24576
        let layers = try c.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 50
        guard layers > 0 else {
            throw DecodingError.dataCorruptedError(
                forKey: .hiddenLayers, in: c,
                debugDescription: "num_hidden_layers must be positive")
        }
        hiddenLayers = layers
        attentionHeads = try c.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 48
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 8
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 1024
        // The reference default: every fifth layer is full attention.
        layerTypes =
            try c.decodeIfPresent([String].self, forKey: .layerTypes)
            ?? (0 ..< layers).map { $0 % 5 == 4 ? "full_attention" : "sliding_attention" }
        useGatedAttention = try c.decodeIfPresent(Bool.self, forKey: .useGatedAttention) ?? true
        gateFullPrecision = try c.decodeIfPresent(Bool.self, forKey: .gateFullPrecision) ?? true
        useValueResidual = try c.decodeIfPresent(Bool.self, forKey: .useValueResidual) ?? false
        ffnClampThreshold = try c.decodeIfPresent(Float.self, forKey: .ffnClampThreshold)
        embedScale = try c.decodeIfPresent(Float.self, forKey: .embedScale)
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
    }

    func isSliding(layer: Int) -> Bool { layerTypes[layer] == "sliding_attention" }
}

extension RicursiveConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        func fail(_ message: String) -> Error {
            ModelFactoryError.invalidConfiguration(message)
        }
        guard layerTypes.count == hiddenLayers else {
            throw fail("layer_types needs one entry per layer")
        }
        guard layerTypes.allSatisfy({ $0 == "sliding_attention" || $0 == "full_attention" }) else {
            throw fail("unsupported Ricursive layer_types")
        }
        guard kvHeads > 0, attentionHeads % kvHeads == 0 else {
            throw fail("num_attention_heads must be a multiple of num_key_value_heads")
        }
        guard headDim % 2 == 0 else { throw fail("head_dim must be even for RoPE") }
        guard slidingWindow > 0 else { throw fail("sliding_window must be positive") }
        guard hiddenAct == "silu" else { throw fail("Ricursive only uses hidden_act silu") }
        guard !tieWordEmbeddings else { throw fail("Ricursive has a separate lm_head") }
    }
}

/// `1 / theta^(i / dimensions)`: power in double, rounded to float32, inverted in float32. Equals
/// torch's values bit for bit at Ripple's theta and head size; MLX's float32 `pow` was an ulp off.
func ricursiveInverseFrequencies(theta: Float, dimensions: Int) -> MLXArray {
    MLXArray(
        stride(from: 0, to: dimensions, by: 2).map { i -> Float in
            1 / Float(Foundation.pow(Double(theta), Double(Float(i) / Float(dimensions))))
        })
}

/// `lerp(residual, x, sigmoid(lambda))`, using `torch.lerp`'s low-weight formula for every weight;
/// near weight 1 it differs from `torch.lerp` on a few elements per million. `start` is the
/// residual (already in the model precision) widened to float32 once per forward pass.
func ricursiveValueInput(_ x: MLXArray, start: MLXArray, lambda: MLXArray) -> MLXArray {
    // Round the sigmoid to lambda's dtype, then blend in float32, as torch does.
    let blend = sigmoid(lambda[0].asType(.float32)).asType(lambda.dtype).asType(x.dtype)
        .asType(.float32)
    return compiledValueBlend(x, start, blend)
}

private let compiledValueBlend: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { x, start, blend in
    (start + blend * (x.asType(.float32) - start)).asType(x.dtype)
}

/// float32 cos and sin of the RoPE angles for `length` positions from `offset`, shared by every
/// sliding layer of one forward pass; bfloat16 positions are inexact past 256.
func ricursiveRoPETables(offset: RoPEOffset, length: Int, inverseFrequencies: MLXArray) -> (
    cosine: MLXArray, sine: MLXArray
) {
    let positions: MLXArray
    switch offset {
    case .scalar(let start):
        positions = MLXArray(Int32(start) ..< Int32(start + length))
    case .batch(let starts):
        // [B, 1, T] broadcasts across both query and KV heads.
        positions = starts.reshaped(-1, 1, 1) + MLXArray(Int32(0) ..< Int32(length))
    }
    let frequencies = positions.asType(.float32)[.ellipsis, .newAxis] * inverseFrequencies
    let angles = concatenated([frequencies, frequencies], axis: -1)
    return (cos(angles), sin(angles))
}

/// RoPE in float32 on `[B, heads, T, headDim]`. cos and sin are rounded to the model precision
/// and widened again, as in the reference.
func ricursiveRoPE(_ x: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let rotated = concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    return compiledRoPE(x, rotated, cosine, sine)
}

// Slices and concatenation depend on the shape, so they stay outside the shapeless compile.
private let compiledRoPE: @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { x, rotated, cosine, sine in
        let c = cosine.asType(x.dtype).asType(.float32)
        let s = sine.asType(x.dtype).asType(.float32)
        return (x.asType(.float32) * c + rotated.asType(.float32) * s).asType(x.dtype)
    }

/// `output * sigmoid(gate)`, with the sigmoid taken in float32 when `fullPrecision` is set
/// and rounded to the output's precision, as the reference does.
func ricursiveGate(_ output: MLXArray, gate: MLXArray, fullPrecision: Bool) -> MLXArray {
    output * sigmoid(fullPrecision ? gate.asType(.float32) : gate).asType(output.dtype)
}

/// `h * scale`. PyTorch multiplies a reduced-precision tensor by a Python float in float32
/// and rounds the product once, so the scale is not rounded to the model precision first.
func ricursiveEmbedScale(_ h: MLXArray, scale: Float) -> MLXArray {
    (h.asType(.float32) * scale).asType(h.dtype)
}

/// Values every layer of one forward pass shares: the widened value residual and the RoPE tables.
private struct RicursiveForwardState {
    var valueResidualStart: MLXArray?
    var rope: (cosine: MLXArray, sine: MLXArray)?
    var pairedRows = false

    func project(_ layer: Linear, _ x: MLXArray) -> MLXArray {
        pairedRows ? dflash2Projection(layer, x) : layer(x)
    }
}

private final class RicursiveAttention: Module {
    var nHeads: Int
    var nKVHeads: Int
    let headDim: Int
    let scale: Float
    let isSliding: Bool
    let gateFullPrecision: Bool

    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear
    @ModuleInfo(key: "g_proj") var gateProj: Linear?
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
    @ParameterInfo(key: "value_res_lambda") var valueResidualLambda: MLXArray?

    init(_ config: RicursiveConfiguration, layer: Int) {
        let dim = config.hiddenSize
        nHeads = config.attentionHeads
        nKVHeads = config.kvHeads
        headDim = config.headDim
        scale = pow(Float(config.headDim), -0.5)
        isSliding = config.isSliding(layer: layer)
        gateFullPrecision = config.gateFullPrecision
        _queryProj.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
        _keyProj.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        _valueProj.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        _outputProj.wrappedValue = Linear(nHeads * headDim, dim, bias: false)
        _gateProj.wrappedValue =
            config.useGatedAttention ? Linear(dim, nHeads * headDim, bias: false) : nil
        _queryNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        _keyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        _valueResidualLambda.wrappedValue = config.useValueResidual ? MLXArray.zeros([1]) : nil
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        shared: RicursiveForwardState
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var valueInput = x
        if let start = shared.valueResidualStart, let lambda = valueResidualLambda {
            valueInput = ricursiveValueInput(x, start: start, lambda: lambda)
        }

        var queries = queryNorm(shared.project(queryProj, x).reshaped(B, L, nHeads, headDim))
        var keys = keyNorm(shared.project(keyProj, x).reshaped(B, L, nKVHeads, headDim))
        let values = shared.project(valueProj, valueInput).reshaped(B, L, nKVHeads, headDim)
            .transposed(0, 2, 1, 3)

        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)

        if isSliding, let rope = shared.rope {
            queries = ricursiveRoPE(queries, cosine: rope.cosine, sine: rope.sine)
            keys = ricursiveRoPE(keys, cosine: rope.cosine, sine: rope.sine)
        }

        let attention: MLXArray
        if shared.pairedRows {
            // A masked pair changes SDPA reductions. Append and attend to each exact prefix.
            let rows = (0 ..< L).map { i in
                let row = i ..< (i + 1)
                return attentionWithCacheUpdate(
                    queries: queries[.ellipsis, row, 0...].contiguous(),
                    keys: keys[.ellipsis, row, 0...].contiguous(),
                    values: values[.ellipsis, row, 0...].contiguous(),
                    cache: cache, scale: scale, mask: .none)
            }
            attention = concatenated(rows, axis: 2)
        } else {
            attention = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask
            )
        }
        var output = attention.transposed(0, 2, 1, 3).reshaped(B, L, -1)

        if let gateProj {
            output = ricursiveGate(
                output, gate: shared.project(gateProj, x), fullPrecision: gateFullPrecision)
        }
        return shared.project(outputProj, output)
    }
}

private let compiledSwiglu: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    silu(gate) * up
}

private let compiledClampedSwiglu: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { gate, up, limit in
        silu(minimum(gate, limit)) * clip(up, min: -limit, max: limit)
    }

private final class RicursiveMLP: Module {
    let clampThreshold: Float?

    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: RicursiveConfiguration) {
        // The reference treats a zero threshold as no clamp.
        clampThreshold = (config.ffnClampThreshold ?? 0) != 0 ? config.ffnClampThreshold : nil
        _gateProj.wrappedValue = Linear(
            config.hiddenSize, config.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(
            config.intermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, shared: RicursiveForwardState) -> MLXArray {
        let gate = shared.project(gateProj, x)
        let up = shared.project(upProj, x)
        // Activation dtype; float32 matches PyTorch's rounding but costs ~2.5% decode.
        guard let clampThreshold else {
            return shared.project(downProj, compiledSwiglu(gate, up))
        }
        return shared.project(
            downProj,
            compiledClampedSwiglu(gate, up, MLXArray(clampThreshold).asType(gate.dtype)))
    }
}

private final class RicursiveBlock: Module {
    let isSliding: Bool

    @ModuleInfo(key: "self_attn") var selfAttention: RicursiveAttention
    @ModuleInfo var mlp: RicursiveMLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardNorm: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardNorm: RMSNorm

    init(_ config: RicursiveConfiguration, layer: Int) {
        isSliding = config.isSliding(layer: layer)
        let (dim, eps) = (config.hiddenSize, config.rmsNormEps)
        _selfAttention.wrappedValue = RicursiveAttention(config, layer: layer)
        _mlp.wrappedValue = RicursiveMLP(config)
        _inputNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        _preFeedforwardNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        _postFeedforwardNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        shared: RicursiveForwardState
    ) -> MLXArray {
        let attended = selfAttention(inputNorm(x), mask: mask, cache: cache, shared: shared)
        let h = x + postAttentionNorm(attended)
        return h + postFeedforwardNorm(mlp(preFeedforwardNorm(h), shared: shared))
    }
}

private final class RicursiveBackbone: Module {
    let config: RicursiveConfiguration
    let firstSliding: Int?
    let firstFull: Int?
    // Leading underscore keeps this out of the module's parameters.
    private let _inverseFrequencies: MLXArray

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [RicursiveBlock]
    @ModuleInfo var norm: RMSNorm

    init(_ config: RicursiveConfiguration) {
        self.config = config
        firstSliding = config.layerTypes.firstIndex(of: "sliding_attention")
        firstFull = config.layerTypes.firstIndex(of: "full_attention")
        _inverseFrequencies = ricursiveInverseFrequencies(
            theta: config.ropeTheta, dimensions: config.headDim)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map {
            RicursiveBlock(config, layer: $0)
        }
        _norm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, captureLayers: []).hidden
    }

    func forward(
        _ inputs: MLXArray, cache: [KVCache]?, captureLayers: [Int], pairedRows: Bool = false
    ) -> (hidden: MLXArray, captured: [MLXArray]) {
        var h = embedTokens(inputs)
        if let embedScale = config.embedScale {
            h = ricursiveEmbedScale(h, scale: embedScale)
        }
        var shared = RicursiveForwardState(pairedRows: pairedRows)
        if config.useValueResidual {
            shared.valueResidualStart = h.asType(.float32)
        }
        // Every sliding cache holds the same positions, so the first one gives the offset.
        if let firstSliding {
            shared.rope = ricursiveRoPETables(
                offset: cache?[firstSliding].ropeOffset ?? .scalar(0),
                length: h.dim(1),
                inverseFrequencies: _inverseFrequencies)
        }

        // Masks depend only on the attention kind, so build one per kind.
        let slidingMask =
            pairedRows
            ? nil
            : firstSliding.map {
                createAttentionMask(h: h, cache: cache?[$0], windowSize: config.slidingWindow)
            }
        let fullMask =
            pairedRows
            ? nil
            : firstFull.map {
                createAttentionMask(h: h, cache: cache?[$0])
            }

        var captured = [Int: MLXArray]()
        for (i, layer) in layers.enumerated() {
            let mask = (layer.isSliding ? slidingMask : fullMask) ?? .none
            h = layer(h, mask: mask, cache: cache?[i], shared: shared)
            if captureLayers.contains(i) { captured[i] = h }
        }
        return (norm(h), captureLayers.map { captured[$0]! })
    }
}

public final class RicursiveModel: Module, LLMModel, InputOnlyEmbeddingsProviding {
    public let vocabularySize: Int
    public var inputOnlyEmbeddings: [Embedding] { [model.embedTokens] }
    public let configuration: RicursiveConfiguration
    public private(set) var isSharded = false

    @ModuleInfo fileprivate var model: RicursiveBackbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ configuration: RicursiveConfiguration) {
        self.configuration = configuration
        vocabularySize = configuration.vocabularySize
        _model.wrappedValue = RicursiveBackbone(configuration)
        _lmHead.wrappedValue = Linear(
            configuration.hiddenSize, configuration.vocabularySize, bias: false)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectLogits(hiddenStates(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = hiddenStates(input.tokens, cache: cache)
        return .init(
            logits: projectLogits(quantizedVocabularyProjectionInput(hidden, projection: lmHead)))
    }

    public var loraLayers: [Module] { model.layers }

    /// Sliding layers keep a rotating window; full layers keep the whole context.
    public func newCache(parameters: GenerateParameters? = nil) throws -> [KVCache] {
        try (0 ..< configuration.hiddenLayers).map { layer in
            if configuration.isSliding(layer: layer) {
                return try makeSlidingWindowKVCache(
                    parameters: parameters, window: configuration.slidingWindow)
            }
            let cache = try makeAttentionKVCache(parameters: parameters, start: .deferred)
            if let simple = cache as? StandardKVCache {
                simple.step = 1024
            }
            return cache
        }
    }
}

extension RicursiveModel: TensorParallelModel, KVCacheDimensionProvider {
    public var kvHeads: [Int] { model.layers.map { $0.selfAttention.nKVHeads } }
    public var kvCacheStart: KVCacheStart { .deferred }

    /// Check every packed input boundary before replacing the first projection.
    func validateSharding(size: Int) throws {
        guard !isSharded else { throw TensorParallelError.alreadySharded }
        try validateShardable(self)
        let args = configuration
        try args.validateModelConfiguration()
        guard (1 ... 2).contains(size), args.modelType == "ricursive",
            args.attentionHeads > 0, args.headDim > 0, args.intermediateSize > 0
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Ripple sharding requires a Ricursive text model on one or two ranks")
        }
        try requireDivisible(
            [
                "attention heads": args.attentionHeads,
                "key-value heads": args.kvHeads,
                "MLP width": args.intermediateSize,
            ], by: size)
        for case let q as any Quantized in modules() {
            guard q.mode == .affine, [32, 64, 128].contains(q.groupSize), q.bits == 4 || q.bits == 8
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Ripple sharding supports affine 4-bit and 8-bit weights in groups of 32, 64 or 128"
                )
            }
        }
        for layer in model.layers {
            for case let q as QuantizedLinear in [
                layer.selfAttention.outputProj, layer.mlp.downProj,
            ]
            where !(q.shape.1 / size).isMultiple(of: q.groupSize) {
                throw ShardingError.quantizationGroup(
                    inputDimensions: q.shape.1, groupSize: q.groupSize, across: size)
            }
        }
    }

    /// Each attention gate follows its query head. Sum both output projections
    /// before the block applies its post-attention and post-MLP norms.
    public func shard(group: MLXDistributed.Group) throws {
        let size = try group.size
        try validateSharding(size: size)
        for layer in model.layers {
            let attention = layer.selfAttention
            var projections = ["q_proj", "k_proj", "v_proj"]
            if attention.gateProj != nil { projections.append("g_proj") }
            try attention.shardLinears(
                allToSharded: projections, shardedToAll: ["o_proj"], group: group)
            attention.nHeads /= size
            attention.nKVHeads /= size
            try layer.mlp.shardLinears(
                allToSharded: ["gate_proj", "up_proj"], shardedToAll: ["down_proj"], group: group)
        }
        isSharded = true
    }
}

extension RicursiveModel: HiddenStateLanguageModel, BatchDecodableModel {
    package func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(inputs, cache: cache)
    }

    package func projectLogits(_ hiddenStates: MLXArray) -> MLXArray {
        lmHead(hiddenStates)
    }
}

extension RicursiveConfiguration {
    var supportsRippleDFlash: Bool {
        modelType == "ricursive" && hiddenLayers == 80 && hiddenSize == 5120
            && intermediateSize == 40960 && vocabularySize == 100352
            && attentionHeads == 80 && kvHeads == 8 && headDim == 128
            && rmsNormEps == 1e-6 && ropeTheta == 10000 && slidingWindow == 1024
            && hiddenAct == "silu" && !tieWordEmbeddings && useValueResidual
            && useGatedAttention && gateFullPrecision && ffnClampThreshold == 20
            && embedScale == Float(71.55417527999327)
            && layerTypes == (0 ..< 80).map { $0 % 5 == 4 ? "full_attention" : "sliding_attention" }
    }

    func supportsRippleDFlashCache(_ cache: [KVCache]) -> Bool {
        guard supportsRippleDFlash, cache.count == hiddenLayers else { return false }
        // Each layer writes independently. A trimmed cache can still hold incompatible buffers.
        var seen = Set<ObjectIdentifier>()
        for layer in cache {
            guard let entry = layer as? KVCacheSimple, type(of: entry) == KVCacheSimple.self,
                entry.offset == 0, entry.innerState().isEmpty,
                (1 ... slidingWindow).contains(entry.step),
                seen.insert(ObjectIdentifier(entry)).inserted
            else { return false }
        }
        return true
    }

    func validateRippleDFlash(
        _ draft: DFlash2Configuration, input: LMInput, prefilledPrefixTokens: Int,
        parameters: GenerateParameters, blockSize: Int
    ) throws {
        guard supportsRippleDFlash, draft.isRipple else {
            throw DFlash2SpeculationError.unsupportedTarget
        }
        guard blockSize == draft.dflash.blockSize else {
            throw DFlash2SpeculationError.unsupportedBlockSize(
                requested: blockSize, maximum: draft.dflash.blockSize)
        }
        // Reserve two lookahead blocks. No row in either pass may see beyond the SWA window.
        guard input.text.tokens.ndim == 1, input.text.tokens.size > 0,
            input.text.mask == nil, prefilledPrefixTokens == 0,
            parameters.temperature == 0, let limit = parameters.maxTokens, limit > 0,
            limit <= slidingWindow - 2 * blockSize - input.text.tokens.size
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Ripple DFlash2 requires cold, greedy text and at most 992 prompt + output tokens")
        }
    }
}

extension RicursiveModel: DFlash2TargetModel, RestrictedDFlash2Target, OrderedDFlash2Target,
    DFlash2NextTokenTarget
{
    public var dflash2Geometry: DFlash2Geometry {
        DFlash2Geometry(
            layerCount: configuration.hiddenLayers, hiddenSize: configuration.hiddenSize,
            vocabularySize: vocabularySize)
    }

    public var dflash2Embedding: Embedding { model.embedTokens }
    public var dflash2Head: Linear? { lmHead }

    /// Plain scratch rows for a bounded Ripple DFlash2 turn. Ordinary decoding keeps rotating KV.
    public func rippleDFlashCache() throws -> [KVCache] {
        guard configuration.supportsRippleDFlash else {
            throw DFlash2SpeculationError.unsupportedTarget
        }
        try validateShardable(self)
        return (0 ..< configuration.hiddenLayers).map { _ in KVCacheSimple() }
    }

    public func dflash2SupportsCache(_ cache: [KVCache]) -> Bool {
        guard configuration.supportsRippleDFlashCache(cache) else { return false }
        do {
            try validateShardable(self)
            return true
        } catch {
            return false
        }
    }

    package func validateDFlash2(
        drafter: any DFlash2DrafterModel, input: LMInput, prefilledPrefixTokens: Int,
        parameters: GenerateParameters, blockSize: Int
    ) throws {
        guard let draft = drafter as? DFlash2DraftModel else {
            throw DFlash2SpeculationError.unsupportedTarget
        }
        try configuration.validateRippleDFlash(
            draft.config, input: input, prefilledPrefixTokens: prefilledPrefixTokens,
            parameters: parameters, blockSize: blockSize)
    }

    public func dflash2Prefill(
        _ tokens: MLXArray, cache: [KVCache], captureLayers: [Int]
    ) -> (logits: MLXArray, hidden: [MLXArray]) {
        let output = model.forward(tokens, cache: cache, captureLayers: captureLayers)
        return (lmHead(output.hidden), output.captured)
    }

    package func dflash2NextTokenPrefill(
        _ tokens: MLXArray, cache: [KVCache], captureLayers: [Int]
    ) -> (logits: MLXArray, hidden: [MLXArray]) {
        let output = model.forward(tokens, cache: cache, captureLayers: captureLayers)
        let rows = quantizedVocabularyProjectionInput(output.hidden, projection: lmHead)
        return (lmHead(rows), output.captured)
    }

    public func dflash2Verify(
        _ request: DFlash2VerifyRequest, cache: [KVCache]
    ) -> DFlash2VerifyResult {
        verifyInOrder(request, cache: cache, stopAtRejection: false)
    }

    package func verifyInOrder(
        _ request: DFlash2VerifyRequest, cache: [KVCache], stopAtRejection: Bool
    ) -> DFlash2VerifyResult {
        // Only the accepted prefix is visible. The upper bound can still include
        // rejected rows, and a masked block can change the ordinary greedy winner.
        let position = request.position.item(Int.self)
        let layers = cache.compactMap { $0 as? KVCacheSimple }
        precondition(layers.count == cache.count)
        let offsets = layers.map(\.offset)
        for layer in layers { layer.commitRows(count: position) }
        defer {
            for (layer, offset) in zip(layers, offsets) { layer.commitRows(count: offset) }
        }

        // Ripple's admission bound keeps all writes inside the sliding window.
        // Leave the rows in the scratch buffers for the iterator to commit.
        var acceptance = stopAtRejection ? OrderedDFlash2Acceptance() : nil
        var logits = [MLXArray]()
        var taps = request.captureLayers.map { _ in [MLXArray]() }
        let count = request.tokens.dim(1)
        let pair =
            request.pairedRows && stopAtRejection && !isSharded
            && request.tokens.dim(0) == 1 && count > 1
            && position <= configuration.slidingWindow - count
            && layers.allSatisfy { type(of: $0) == KVCacheSimple.self }
            && Device.defaultDevice().deviceType == .gpu
        for i in stride(from: 0, to: count, by: pair ? 2 : 1) {
            let paired = pair && i + 1 < count
            let end = i + (paired ? 2 : 1)
            let output = model.forward(
                request.tokens[0..., i ..< end], cache: cache,
                captureLayers: request.captureLayers, pairedRows: paired)
            let prediction =
                paired ? dflash2Projection(lmHead, output.hidden) : lmHead(output.hidden)
            let done = acceptance?.advance(prediction, request: request) == false
            // The second row can remain in scratch, but never expose a rejected tap to the draft.
            let trim = paired && acceptance?.tokens.count == i + 1
            logits.append(trim ? prediction[0..., ..<1] : prediction)
            for layer in taps.indices {
                let tap = output.captured[layer]
                taps[layer].append(trim ? tap[0..., ..<1] : tap)
            }
            if done { break }
        }
        var result = DFlash2VerifyResult(
            logits: concatenated(logits, axis: 1),
            hidden: taps.map { concatenated($0, axis: 1) }, recurrentCaptures: [])
        result.orderedAcceptance = acceptance
        return result
    }
}
