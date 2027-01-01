// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/muse_glimmer
//
// Muse-Glimmer pairs a 52-layer dense text transformer with a 50-layer
// native-resolution ViT. Several pieces are non-standard; each is called out at
// its definition, but the ones most likely to bite a future reader are:
//
//   - `CenteredRMSNorm` scales by `1 + weight` (the checkpoint stores a scale
//     centered at zero), and the block norms alternate between two eps values.
//   - Full-attention layers get *no* positional encoding (`layer_rope_theta` is
//     0 for them), while sliding layers use theta 500000.
//   - Attention output is gated: `output * sigmoid(gate_proj(x))`.
//   - Queries are multiplied by `qk_scale_factor` (3.87) in fp32 before RoPE, *in
//     addition to* the usual `1/sqrt(head_dim)` softmax scale, as in Python MLX-VLM.
//   - The ViT does window attention by permuting tokens into contiguous windows
//     and running chunked SDPA — no banded mask is ever materialized.

// MARK: - Configuration

public struct MuseGlimmerTextConfiguration: Codable, Sendable {
    public let modelType: String
    public let vocabularySize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let hiddenLayers: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDimensions: Int
    public let maxPositionEmbeddings: Int
    public let rmsNormEps: Float
    public let postNormEps: Float
    public let attentionBias: Bool
    public let slidingWindow: Int
    public let qkScaleFactor: Float
    public let outputMultiplier: Float
    public let finalLogitSoftcapping: Float
    public let tieWordEmbeddings: Bool

    /// Per-layer attention kind: `sliding_attention` or `full_attention`.
    public let layerTypes: [String]

    /// Per-layer RoPE base. A value of `0` means the layer is NoPE — see
    /// `MuseGlimmerTextAttention`.
    public let layerRopeTheta: [Float]

    /// Fallback theta used only to construct the (unused) RoPE on NoPE layers.
    public var ropeTheta: Float { ropeParameters?["rope_theta"]?.asFloat() ?? 500_000.0 }

    public let ropeParameters: [String: StringOrNumber]?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDimensions = "head_dim"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case postNormEps = "post_norm_eps"
        case attentionBias = "attention_bias"
        case slidingWindow = "sliding_window"
        case qkScaleFactor = "qk_scale_factor"
        case outputMultiplier = "output_multiplier"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case tieWordEmbeddings = "tie_word_embeddings"
        case layerTypes = "layer_types"
        case layerRopeTheta = "layer_rope_theta"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "muse_glimmer_text"
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 202048
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 6656
        self.intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 19968
        let hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 52
        self.hiddenLayers = hiddenLayers
        self.attentionHeads =
            try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 32
        self.kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 2
        self.headDimensions =
            try container.decodeIfPresent(Int.self, forKey: .headDimensions) ?? 128
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        self.postNormEps = try container.decodeIfPresent(Float.self, forKey: .postNormEps) ?? 1e-8
        self.attentionBias =
            try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        self.slidingWindow =
            try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 2048
        self.qkScaleFactor =
            try container.decodeIfPresent(Float.self, forKey: .qkScaleFactor) ?? 3.87
        self.outputMultiplier =
            try container.decodeIfPresent(Float.self, forKey: .outputMultiplier)
            ?? 0.196_116_135_138_184_04
        self.finalLogitSoftcapping =
            try container.decodeIfPresent(Float.self, forKey: .finalLogitSoftcapping) ?? 20.0
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false

        self.ropeParameters =
            try container.decodeIfPresent(
                [String: StringOrNumber].self, forKey: .ropeParameters)

        // Mirrors `TextConfig.__post_init__`: full attention every 4th layer
        // counting back from the last, so the final layer is always full.
        if let decoded = try container.decodeIfPresent([String].self, forKey: .layerTypes) {
            self.layerTypes = decoded
        } else {
            self.layerTypes = (0 ..< hiddenLayers).map { index in
                (hiddenLayers - 1 - index) % 4 == 0 ? "full_attention" : "sliding_attention"
            }
        }

        // Full-attention layers are NoPE: theta 0. Sliding layers use the base theta.
        if let decoded = try container.decodeIfPresent([Float].self, forKey: .layerRopeTheta) {
            self.layerRopeTheta = decoded
        } else {
            let baseTheta = self.ropeParameters?["rope_theta"]?.asFloat() ?? 500_000.0
            self.layerRopeTheta = self.layerTypes.map {
                $0 == "full_attention" ? 0 : baseTheta
            }
        }
    }
}

public struct MuseGlimmerVisionConfiguration: Codable, Sendable {
    public let modelType: String
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let attentionHeads: Int
    public let hiddenLayers: Int
    public let patchSize: Int
    public let patchTemporal: Int
    public let mergeSize: Int
    /// Vision tokens that the tower averages into one for video. Images are not averaged.
    public let videoCompressionRatio: Int
    public let positionEmbeddingHeight: Int
    public let positionEmbeddingWidth: Int
    public let layerNormEps: Float
    public var ropeTheta: Float { ropeParameters?["rope_theta"]?.asFloat() ?? 10_000.0 }

    public let ropeParameters: [String: StringOrNumber]?

    /// Per-layer attention kind: `window_attention` or `full_attention`.
    public let layerTypes: [String]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case hiddenLayers = "num_hidden_layers"
        case patchSize = "patch_size"
        case patchTemporal = "patch_temporal"
        case mergeSize = "merge_size"
        case videoCompressionRatio = "video_compression_ratio"
        case positionEmbeddingHeight = "pos_emb_height"
        case positionEmbeddingWidth = "pos_emb_width"
        case layerNormEps = "layer_norm_eps"
        case layerTypes = "layer_types"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "muse_glimmer_vision"
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1536
        self.intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 8960
        self.attentionHeads =
            try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 16
        let hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 50
        self.hiddenLayers = hiddenLayers
        self.patchSize = try container.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        self.patchTemporal = try container.decodeIfPresent(Int.self, forKey: .patchTemporal) ?? 2
        self.mergeSize = try container.decodeIfPresent(Int.self, forKey: .mergeSize) ?? 2
        self.videoCompressionRatio =
            try container.decodeIfPresent(Int.self, forKey: .videoCompressionRatio) ?? 1
        self.positionEmbeddingHeight =
            try container.decodeIfPresent(Int.self, forKey: .positionEmbeddingHeight) ?? 32
        self.positionEmbeddingWidth =
            try container.decodeIfPresent(Int.self, forKey: .positionEmbeddingWidth) ?? 32
        self.layerNormEps =
            try container.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-5

        self.ropeParameters =
            try container.decodeIfPresent(
                [String: StringOrNumber].self, forKey: .ropeParameters)

        // Mirrors `VisionConfig.__post_init__`: full attention every 4th layer
        // counting forward, plus the last layer.
        if let decoded = try container.decodeIfPresent([String].self, forKey: .layerTypes) {
            self.layerTypes = decoded
        } else {
            self.layerTypes = (0 ..< hiddenLayers).map { index in
                (index + 1) % 4 == 0 || index == hiddenLayers - 1
                    ? "full_attention" : "window_attention"
            }
        }
    }
}

public struct MuseGlimmerConfiguration: Codable, Sendable {
    public let textConfiguration: MuseGlimmerTextConfiguration
    public let visionConfiguration: MuseGlimmerVisionConfiguration
    public let modelType: String
    public let imageTokenId: Int
    public let videoTokenId: Int
    public let outHiddenSize: Int
    public let projectorHiddenSize: Int

    public var vocabularySize: Int { textConfiguration.vocabularySize }

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case modelType = "model_type"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case outHiddenSize = "out_hidden_size"
        case projectorHiddenSize = "projector_hidden_size"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.textConfiguration = try container.decode(
            MuseGlimmerTextConfiguration.self, forKey: .textConfiguration)
        self.visionConfiguration = try container.decode(
            MuseGlimmerVisionConfiguration.self, forKey: .visionConfiguration)
        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "muse_glimmer"
        self.imageTokenId =
            try container.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 200092
        self.videoTokenId =
            try container.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 200091
        self.outHiddenSize =
            try container.decodeIfPresent(Int.self, forKey: .outHiddenSize) ?? 6144
        self.projectorHiddenSize =
            try container.decodeIfPresent(Int.self, forKey: .projectorHiddenSize) ?? 4096
    }
}

// MARK: - Compiled fusions

// Muse-Glimmer's block norms run 4× per layer × 52 layers per decoded token; eagerly each
// `MuseCenteredRMSNorm` is ~7 tiny kernel launches and dispatch dominates decode time.
// `compile` collapses the elementwise regions while running the *same operations in the same
// order and dtypes* as the eager reference, so outputs are bit-for-bit identical (verified on
// the eager path and by greedy tokens on the 30B checkpoint). As in `Gemma4Text.swift`.

/// Exact fusion of the `MuseCenteredRMSNorm` body. `eps` arrives as a scalar
/// fp32 array so the two eps values in play (`rms_norm_eps` for the pre-norms,
/// `post_norm_eps` for the post-norms) share one compiled function.
private let _centeredRMSNorm: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { x, weight, eps in
        let dtype = x.dtype
        let f = x.asType(.float32)
        let variance = mean(f * f, axis: -1, keepDims: true)
        var out = f * rsqrt(variance + eps)
        out = out * (1.0 + weight.asType(.float32))
        return out.asType(dtype)
    }

/// `residual + centeredRMSNorm(x)` — the post-attention / post-MLP pattern in
/// `MuseGlimmerDecoderLayer`. Args: `[residual, x, weight, eps]`.
private let _addCenteredRMSNorm: @Sendable ([MLXArray]) -> [MLXArray] =
    compile(shapeless: true) { args in
        let (residual, x, weight, eps) = (args[0], args[1], args[2], args[3])
        let dtype = x.dtype
        let f = x.asType(.float32)
        let variance = mean(f * f, axis: -1, keepDims: true)
        var out = f * rsqrt(variance + eps)
        out = out * (1.0 + weight.asType(.float32))
        return [residual + out.asType(dtype)]
    }

/// `output * sigmoid(gate)` — the attention output gate.
private let _sigmoidGate: @Sendable (MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { output, gate in
        output * sigmoid(gate)
    }

/// Hides a constant `MLXArray` from `Module` parameter reflection. The block
/// norms keep their `eps` as a prebuilt scalar array for the compiled calls;
/// storing it as a bare `MLXArray` property would make weight verification
/// expect a matching checkpoint key.
private final class ConstantBox {
    let value: MLXArray
    init(_ value: MLXArray) { self.value = value }
}

// MARK: - Norms

/// RMS norm with no learnable scale — `mx.fast.rms_norm(x, None, eps)`.
///
/// Holds no `MLXArray`, so it contributes no parameters. That matters: the
/// checkpoint has no weights for `embed_norm`, `qk_norm` or
/// `perception_emb_norm`, and weight loading verifies the module tree against
/// the checkpoint keys exactly.
private class MuseRMSNormNoScale: Module, UnaryLayer {
    let eps: Float

    init(eps: Float) {
        self.eps = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: MLXArray.mlxNone, eps: eps)
    }
}

/// RMS norm whose checkpoint scale is centered at zero, so the effective scale is
/// `1 + weight`.
///
/// Not `MLXNN.RMSNorm` (which uses `weight` directly) and not mean-subtracting despite the
/// name. Neither folding `1 + weight` in bf16 nor `MLXFast.rmsNorm(x, weight: 1 + w_f32,
/// eps:)` is equivalent: the first drifts enough to change decode choices, the second by
/// 1 bf16 ulp on ~every call (measured). The forward therefore runs the exact reference
/// arithmetic through `_centeredRMSNorm` / `_addCenteredRMSNorm`, which only fuse kernels.
private class MuseCenteredRMSNorm: Module, UnaryLayer {
    @ModuleInfo var weight: MLXArray
    let eps: Float
    private let epsArray: ConstantBox

    init(dimensions: Int, eps: Float) {
        self._weight.wrappedValue = MLXArray.zeros([dimensions])
        self.eps = eps
        self.epsArray = ConstantBox(MLXArray(eps))
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        _centeredRMSNorm(x, weight, epsArray.value)
    }

    /// `residual + self(x)` as one compiled graph.
    func addedTo(_ residual: MLXArray, _ x: MLXArray) -> MLXArray {
        _addCenteredRMSNorm([residual, x, weight, epsArray.value])[0]
    }
}

// MARK: - Text tower

/// Give each decode row a one-row matrix dimension without duplicating weights.
final class MuseRowLinear: QuantizedLinear {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.ndim == 3, x.dim(0) > 1, x.dim(1) == 1 else {
            return super.callAsFunction(x)
        }
        let result = quantizedMM(
            x, weight.expandedDimensions(axis: 0),
            scales: scales.expandedDimensions(axis: 0), biases: biases?.expandedDimensions(axis: 0),
            groupSize: groupSize, bits: bits, mode: mode)
        return bias.map { result + $0 } ?? result
    }
}

/// How a pass rounds the rows of its projections.
private enum MuseRows {
    /// MLX's choice, which depends on the number of rows.
    case any
    case prefill(window: Bool, fusedNorm: Bool)
    /// Score draft tokens with the projections and key order of one-token decode.
    case verifying
    case tree(MuseTreePass)
}

/// Read-only against the live caches. Only the selected path is appended by the iterator.
private final class MuseTreePass {
    let depths: MLXArray
    let visibility: MLXArray
    let fullVisibility: MLXArray
    let positions: MLXArray
    let full: MLXFast.ScaledDotProductAttentionMaskMode
    let sliding: MLXFast.ScaledDotProductAttentionMaskMode
    var writes = [(MLXArray, MLXArray)]()

    init(_ layout: SampledTreeLayout, offset: Int, window: Int) {
        depths = layout.positions
        positions = depths + Int32(offset)
        fullVisibility = layout.nodeMask(window: nil)
        visibility = layout.primary < window ? fullVisibility : layout.nodeMask(window: window)
        full = .array(layout.mask(prefix: offset, window: nil))
        sliding = .array(layout.mask(prefix: min(offset, window - 1), window: window))
    }
}

extension MuseGlimmer: SampledTreeTarget {
    package func supportsTree(cache: [KVCache]) -> Bool {
        let text = config.textConfiguration
        guard cache.count == text.layerTypes.count, let offset = cache.first?.offset else {
            return false
        }
        return zip(cache, text.layerTypes).allSatisfy { cache, kind in
            guard cache.offset == offset else { return false }
            if kind == "sliding_attention" {
                guard type(of: cache) == RotatingKVCache.self, let ring = cache as? RotatingKVCache
                else {
                    return false
                }
                return ring.maxSize == text.slidingWindow && ring.preservedPrefixTokens == 0
            }
            return type(of: cache) == KVCacheSimple.self
        }
    }

    package func scoreTree(
        _ tokens: MLXArray, layout: SampledTreeLayout, cache: [KVCache],
        layers: [Int]
    ) -> (output: LMOutput, writes: [(MLXArray, MLXArray)]) {
        let pass = MuseTreePass(
            layout, offset: cache[0].offset,
            window: config.textConfiguration.slidingWindow)
        let output = languageModel(tokens, cache: cache, targetLayers: layers, rows: .tree(pass))
        return (output, pass.writes)
    }
}

private func project(_ layer: Linear, _ x: MLXArray, rows: MuseRows) -> MLXArray {
    switch rows {
    case .any, .tree, .prefill: layer(x)
    case .verifying: MuseSharedRows.projectBlock(layer, x)
    }
}

private class MuseGlimmerTextMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: MuseGlimmerTextConfiguration) {
        self._gateProj.wrappedValue = Linear(
            config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(
            config.intermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { self(x, rows: .any) }

    func callAsFunction(_ x: MLXArray, rows: MuseRows) -> MLXArray {
        // Compiled `silu(gate) * up` — identical arithmetic, one kernel.
        let hidden = swiGLU(
            project(gateProj, x, rows: rows), project(upProj, x, rows: rows))
        return project(downProj, hidden, rows: rows)
    }
}

private class MuseGlimmerTextAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear

    /// Gates the attention output. Distinct from `mlp.gate_proj` — same
    /// checkpoint key name, different module.
    @ModuleInfo(key: "gate_proj") var gateProj: Linear

    @ModuleInfo(key: "qk_norm") var qkNorm: MuseRMSNormNoScale
    @ModuleInfo var rope: RoPELayer

    var heads: Int
    var kvHeads: Int
    let headDimensions: Int

    /// The ordinary softmax scale. `qkScaleFactor` below is applied *on top* of
    /// this, not instead of it.
    let scale: Float
    let qkScaleFactor: Float

    /// False on full-attention layers, whose `layer_rope_theta` is 0 (NoPE).
    let useRope: Bool
    let isSliding: Bool
    let slidingWindow: Int

    init(_ config: MuseGlimmerTextConfiguration, layerIndex: Int) {
        slidingWindow = config.slidingWindow
        self.heads = config.attentionHeads
        self.kvHeads = config.kvHeads
        self.headDimensions = config.headDimensions
        self.scale = pow(Float(config.headDimensions), -0.5)
        self.qkScaleFactor = config.qkScaleFactor

        let theta = config.layerRopeTheta[layerIndex]
        self.useRope = theta != 0
        self.isSliding = config.layerTypes[layerIndex] == "sliding_attention"

        let dim = config.hiddenSize
        let queryDim = config.attentionHeads * config.headDimensions
        let kvDim = config.kvHeads * config.headDimensions

        self._queryProj.wrappedValue = Linear(dim, queryDim, bias: config.attentionBias)
        self._keyProj.wrappedValue = Linear(dim, kvDim, bias: config.attentionBias)
        self._valueProj.wrappedValue = Linear(dim, kvDim, bias: config.attentionBias)
        self._gateProj.wrappedValue = Linear(dim, queryDim, bias: false)
        self._outputProj.wrappedValue = Linear(queryDim, dim, bias: config.attentionBias)
        self._qkNorm.wrappedValue = MuseRMSNormNoScale(eps: config.rmsNormEps)

        let effectiveTheta = self.useRope ? theta : config.ropeTheta
        self._rope.wrappedValue = initializeRope(
            dims: config.headDimensions,
            base: effectiveTheta,
            traditional: false,
            scalingConfig: [
                "rope_type": .string("default"),
                "rope_theta": .float(effectiveTheta),
            ],
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        rows: MuseRows
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))

        var queries = project(queryProj, x, rows: rows)
            .reshaped(batch, length, heads, headDimensions)
        var keys = project(keyProj, x, rows: rows)
            .reshaped(batch, length, kvHeads, headDimensions)
        var values = project(valueProj, x, rows: rows)
            .reshaped(batch, length, kvHeads, headDimensions)

        // Scale queries in fp32 before RoPE, as Python MLX-VLM does. Folding the factor into
        // the SDPA scale is the same expression but rounds differently in bf16.
        queries = qkNorm(queries)
        queries = (queries.asType(.float32) * qkScaleFactor)
            .asType(queries.dtype).transposed(0, 2, 1, 3)
        keys = qkNorm(keys).transposed(0, 2, 1, 3)
        values = values.transposed(0, 2, 1, 3)

        if useRope, case .tree(let tree) = rows {
            // Give siblings equal positions by treating nodes as independent one-token rows.
            func rotate(_ x: MLXArray) -> MLXArray {
                applyRotaryPosition(rope, to: x.swappedAxes(0, 2), offset: .batch(tree.positions))
                    .swappedAxes(0, 2)
            }
            queries = rotate(queries)
            keys = rotate(keys)
        } else if useRope {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        var output: MLXArray
        if case .prefill(true, _) = rows, isSliding, let ring = cache as? RotatingKVCache {
            let (k, v) = ring.update(keys: keys, values: values)
            output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: k, values: v,
                scale: scale, windowSize: k.dim(2) > slidingWindow ? slidingWindow : -1,
                mask: .causal)
        } else if let cache, MuseDecodeOptions.verification.contains(.groupedAttention),
            let result = verifyGrouped(queries, keys, values, cache: cache, rows: rows)
        {
            output = result
        } else if case .tree(let tree) = rows, let cache {
            tree.writes.append((keys, values))
            let history: (MLXArray, MLXArray)?
            if let ring = cache as? RotatingKVCache {
                history = ring.logicalView(tail: slidingWindow - 1)
            } else {
                history = cache.currentKeyValues()
            }
            if let history {
                keys = concatenated([history.0, keys], axis: 2)
                values = concatenated([history.1, values], axis: 2)
            }
            if MuseDecodeOptions.useSpans, MuseSpanAttention.supported(queries) {
                output = MuseSpanAttention.apply(
                    queries, keys, values, scale: scale, depths: tree.depths,
                    visible: isSliding ? tree.visibility : tree.fullVisibility,
                    window: isSliding ? slidingWindow : nil)
            } else {
                output = MLXFast.scaledDotProductAttention(
                    queries: queries, keys: keys, values: values, scale: scale, mask: mask)
            }
        } else if isSliding, MuseDecodeOptions.useSpans, let cache,
            cache.offset + length > slidingWindow, MuseSpanAttention.supported(queries)
        {
            let (k, v) = cache.update(keys: keys, values: values)
            let positions = MLXArray.arange(length, dtype: .int32)
            let visible = greaterEqual(positions.reshaped(-1, 1), positions)
            output = MuseSpanAttention.apply(
                queries, k, v, scale: scale, depths: positions,
                visible: visible, window: slidingWindow)
        } else if isSliding, length == 1, let batch = cache as? BatchRotatingKVCache,
            let padding = batch.decodePadding(windowSize: slidingWindow)
        {
            // Start the reduction at each row's first real key, as in solo decode.
            let (k, v) = batch.update(keys: keys, values: values)
            output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: k, values: v, scale: scale, leftPadding: padding)
        } else if case .verifying = rows, isSliding, slidingWindow == 2048,
            length == 4 || length == 8,
            let stage = cache as? any MuseStagedHistory, stage.stagedCount == 0,
            stage.live.maxSize == slidingWindow, queries.shape == [1, 32, length, 128],
            queries.dtype == .float16, let (k, v) = MuseExactHistory.rows(stage.live, keys, values)
        {
            // Give each query its own native slot order and keep the unaccepted writes staged.
            output = MLXFast.scaledDotProductAttention(
                queries: queries.swappedAxes(0, 2), keys: k, values: v, scale: scale, mask: .none
            ).swappedAxes(0, 2)
            stage.stageOnly(keys: keys, values: values)
        } else if case .verifying = rows, let cache = cache as? any RowOrderedKVCache,
            cache.canOrderRows
        {
            output = attendRows(
                queries: queries, rows: cache.updateRows(keys: keys, values: values))
        } else {
            output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask
            )
        }
        output = output.transposed(0, 2, 1, 3).reshaped(batch, length, -1)

        // Gate is computed from the layer input, not the attention output.
        output = _sigmoidGate(output, project(gateProj, x, rows: rows))
        return project(outputProj, output, rows: rows)
    }

    /// Read the committed prefix independently of the proposed rows. Only
    /// settlement is allowed to advance the live ring or append selected nodes.
    private func verifyGrouped(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
        cache: KVCache, rows: MuseRows
    ) -> MLXArray? {
        let width = q.dim(2)
        let window = isSliding ? slidingWindow : nil
        let prefix = min(cache.offset, (window ?? Int.max) - 1)
        guard prefix > 0, MuseSpanAttention.supported(q) else { return nil }
        let depths: MLXArray
        let mask: MLXArray
        let live: KVCache
        let stage: (any MuseStagedHistory)?
        if case .tree(let tree) = rows {
            depths = tree.depths
            mask = isSliding ? tree.visibility : tree.fullVisibility
            live = cache
            stage = nil
        } else {
            // Keep native causal SDPA for unmasked chains.
            guard isSliding, cache.offset + width > slidingWindow, width <= slidingWindow,
                let ring = cache as? any MuseStagedHistory, ring.stagedCount == 0
            else { return nil }
            stage = ring
            live = ring.live
            depths = MLXArray.arange(width, dtype: .int32)
            mask = greaterEqual(depths.reshaped(-1, 1), depths)
        }
        let history: (MLXArray, MLXArray)
        var start = 0
        if MuseDecodeOptions.verification.contains(.directHistory) {
            if let ring = live as? RotatingKVCache, isSliding,
                let tail = ring.attentionTail(prefix)
            {
                history = (tail.0, tail.1)
                start = tail.2
            } else if !isSliding, live is KVCacheSimple, let view = live.currentKeyValues() {
                history = view
            } else {
                return nil
            }
        } else {
            let prior: (MLXArray, MLXArray)?
            if let ring = live as? RotatingKVCache {
                prior = ring.logicalView(tail: prefix)
            } else {
                prior = live.currentKeyValues()
            }
            guard let prior, prior.0.dim(2) == prefix else { return nil }
            history = (concatenated([prior.0, k], axis: 2), concatenated([prior.1, v], axis: 2))
        }
        guard
            let result = MuseSpanAttention.groupedOutput(
                q, k, v, history: history,
                prefix: prefix, origin: start, scale: scale, depths: depths, visible: mask,
                window: window)
        else { return nil }
        if case .tree(let tree) = rows { tree.writes.append((k, v)) }
        stage?.stageOnly(keys: k, values: v)
        return result
    }

    /// Attends with the kernel that one-token decode uses. MLX leaves it above 32 grouped
    /// queries, and can switch to another from 1,024 keys.
    private func attendRows(queries: MLXArray, rows: [(MLXArray, MLXArray)]) -> MLXArray {
        var outputs = [MLXArray]()
        var row = 0
        while row < rows.count {
            var (end, kv) = (row + 1, rows[row])
            if end < rows.count, 2 * heads <= 32 * kvHeads, rows[end].0.dim(2) < 1024,
                rows[end].0.dim(2) == kv.0.dim(2) + 1
            {
                (end, kv) = (end + 1, rows[end])
            }
            outputs.append(
                MLXFast.scaledDotProductAttention(
                    queries: queries[0..., 0..., row ..< end, 0...], keys: kv.0, values: kv.1,
                    scale: scale, mask: end - row > 1 ? .causal : .none))
            row = end
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }
}

/// One threadgroup per row. Keep the rounded residual in registers while computing
/// the second centered norm. Width 6656 is exactly four half4 vectors per thread.
enum MusePrefillNorm {
    static let kernel = MLXFast.metalKernel(
        name: "muse_prompt_norm",
        inputNames: ["src", "skip", "gain", "other", "eps", "epsNext"],
        outputNames: ["out", "nextOut"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint group = simdgroup_index_in_threadgroup;
            const uint start = threadgroup_position_in_grid.x * 6656;
            const uint tid = thread_position_in_threadgroup.x;
            threadgroup float partial[13];
            float4 a[4];
            float sum = 0;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                int i = start + 4*(tid+416*j);
                a[j] = float4(src[i],src[i+1],src[i+2],src[i+3]);
                sum += dot(a[j],a[j]);
            }
            #pragma clang loop unroll(full)
            for (int pass = 0; pass < (Pair ? 2 : 1); pass++) {
                float total = simd_sum(sum);
                if (lane == 0) partial[group] = total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float value = lane < 13 ? partial[lane] : 0;
                float inv = metal::precise::rsqrt(simd_sum(value)/6656.0f + (pass ? epsNext : eps));
                if (Pair) threadgroup_barrier(mem_flags::mem_threadgroup);
                sum = 0;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    int base = 4*(tid+416*j);
                    #pragma clang loop unroll(full)
                    for (int c=0;c<4;++c) {
                        int col = base + c;
                        int idx = start + col;
                        float g = pass ? float(other[col]) : float(gain[col]);
                        half h = half((a[j][c]*inv)*(1.0f+g));
                        if (pass) {
                            nextOut[idx] = h;
                        } else {
                            if (Add) h = h + skip[idx];
                            out[idx] = h;
                            a[j][c] = float(h);
                        }
                    }
                    if (Pair && pass == 0) sum += dot(a[j],a[j]);
                }
            }
            """)
    fileprivate static func apply(
        _ x: MLXArray, _ layer: MuseCenteredRMSNorm,
        adding: MLXArray? = nil, next: MuseCenteredRMSNorm? = nil
    ) -> [MLXArray] {
        let other = next ?? layer
        return kernel(
            [x, adding ?? x, layer.weight, other.weight, MLXArray(layer.eps), MLXArray(other.eps)],
            template: [("Pair", next != nil), ("Add", adding != nil)],
            grid: (416 * (x.size / 6656), 1, 1), threadGroup: (416, 1, 1),
            outputShapes: [x.shape, next == nil ? [1] : x.shape],
            outputDTypes: [.float16, .float16])
    }
}

private class MuseGlimmerDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: MuseGlimmerTextAttention
    @ModuleInfo var mlp: MuseGlimmerTextMLP

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: MuseCenteredRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: MuseCenteredRMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm: MuseCenteredRMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: MuseCenteredRMSNorm

    let isSliding: Bool

    init(_ config: MuseGlimmerTextConfiguration, layerIndex: Int) {
        self._selfAttention.wrappedValue = MuseGlimmerTextAttention(
            config, layerIndex: layerIndex)
        self._mlp.wrappedValue = MuseGlimmerTextMLP(config)

        // Note the two different eps values: the "pre" norms use rms_norm_eps
        // and the "post" norms use the much smaller post_norm_eps.
        self._inputLayerNorm.wrappedValue = MuseCenteredRMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = MuseCenteredRMSNorm(
            dimensions: config.hiddenSize, eps: config.postNormEps)
        self._preFeedforwardLayerNorm.wrappedValue = MuseCenteredRMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = MuseCenteredRMSNorm(
            dimensions: config.hiddenSize, eps: config.postNormEps)

        self.isSliding = config.layerTypes[layerIndex] == "sliding_attention"
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        rows: MuseRows
    ) -> MLXArray {
        if case .prefill(_, true) = rows {
            let normalized = MusePrefillNorm.apply(x, inputLayerNorm)[0]
            let attended = selfAttention(normalized, mask: mask, cache: cache, rows: rows)
            let pair = MusePrefillNorm.apply(
                attended, postAttentionLayerNorm, adding: x, next: preFeedforwardLayerNorm)
            return MusePrefillNorm.apply(
                mlp(pair[1], rows: rows), postFeedforwardLayerNorm, adding: pair[0])[0]
        }
        var h = postAttentionLayerNorm.addedTo(
            x, selfAttention(inputLayerNorm(x), mask: mask, cache: cache, rows: rows))
        h = postFeedforwardLayerNorm.addedTo(
            h, mlp(preFeedforwardLayerNorm(h), rows: rows))
        return h
    }
}

private class MuseGlimmerTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    /// Applied to the token embeddings before layer 0. Parameterless.
    @ModuleInfo(key: "embed_norm") var embedNorm: MuseRMSNormNoScale

    @ModuleInfo var layers: [MuseGlimmerDecoderLayer]

    /// The final norm is a plain `RMSNorm` (scale used directly), unlike the
    /// centered norms inside the blocks.
    @ModuleInfo var norm: RMSNorm

    let config: MuseGlimmerTextConfiguration
    private let fullAttentionIndex: Int
    private let slidingAttentionIndex: Int?

    init(_ config: MuseGlimmerTextConfiguration) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        self._embedNorm.wrappedValue = MuseRMSNormNoScale(eps: config.rmsNormEps)
        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map {
            MuseGlimmerDecoderLayer(config, layerIndex: $0)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)

        self.fullAttentionIndex = config.layerTypes.firstIndex(of: "full_attention") ?? 0
        self.slidingAttentionIndex = config.layerTypes.firstIndex(of: "sliding_attention")
        super.init()
    }

    /// Token embeddings in the text model's float16. The table keeps its stored type so that it
    /// can stay file-backed, and an mxfp4 table always embeds as bfloat16.
    func embed(_ tokens: MLXArray) -> MLXArray {
        let embeddings = embedTokens(tokens)
        return embeddings.dtype == .bfloat16 ? embeddings.asType(.float16) : embeddings
    }

    func callAsFunction(
        _ inputs: MLXArray?,
        cache: [KVCache?]? = nil,
        inputEmbedding: MLXArray? = nil,
        targetLayers: [Int] = [],
        rows: MuseRows = .any
    ) -> (MLXArray, MLXArray?) {
        var h: MLXArray
        if let inputEmbedding {
            h = inputEmbedding
        } else {
            h = embedNorm(embed(inputs!))
        }

        let layerCache = cache ?? Array(repeating: nil, count: layers.count)

        // Two masks only: one for the full-attention layers and one for the
        // sliding layers, each derived from the first cache of its own kind so
        // the offsets are right.
        let fullMask: MLXFast.ScaledDotProductAttentionMaskMode
        var slidingMask = MLXFast.ScaledDotProductAttentionMaskMode.none
        if case .tree(let pass) = rows {
            fullMask = pass.full
            slidingMask = pass.sliding
        } else {
            fullMask = createAttentionMask(h: h, cache: layerCache[fullAttentionIndex])
            if case .prefill(true, _) = rows {
                slidingMask = .causal
            } else if let slidingAttentionIndex {
                slidingMask = createAttentionMask(
                    h: h, cache: layerCache[slidingAttentionIndex],
                    windowSize: config.slidingWindow)
            }
        }

        // DFlash-2 reads post-block residuals, before the final normalization.
        var taps = [MLXArray]()
        for (i, layer) in layers.enumerated() {
            h = layer(
                h, mask: layer.isSliding ? slidingMask : fullMask, cache: layerCache[i],
                rows: rows)
            // Start the GPU while Swift builds the last 20 layers of a four-row verification.
            if i == 31, case .verifying = rows, layers.count == 52,
                h.shape == [1, 4, 6656], Device.defaultDevice().deviceType == .gpu
            {
                asyncEval(h)
            }
            if targetLayers.contains(i) { taps.append(h) }
        }
        return (norm(h), taps.isEmpty ? nil : concatenated(taps, axis: -1))
    }
}

private class MuseGlimmerLanguageModel: Module, KVCacheDimensionProvider {
    @ModuleInfo var model: MuseGlimmerTextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    let config: MuseGlimmerTextConfiguration
    var kvHeads: [Int]
    var kvCacheStart: KVCacheStart { .deferred }

    init(_ config: MuseGlimmerTextConfiguration) {
        self.config = config
        self._model.wrappedValue = MuseGlimmerTextModel(config)
        self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        self.kvHeads = Array(repeating: config.kvHeads, count: config.hiddenLayers)
        super.init()
    }

    /// Sliding layers get a rotating cache bounded by the architecture window;
    /// full layers honor the requested capacity and are otherwise unbounded.
    func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try config.layerTypes.map { layerType in
            try makeHybridAttentionKVCache(
                parameters: parameters,
                slidingWindow: config.slidingWindow,
                usesSlidingWindow: layerType == "sliding_attention", start: .deferred)
        }
    }

    func callAsFunction(
        _ inputs: MLXArray? = nil,
        cache: [KVCache]? = nil,
        inputEmbedding: MLXArray? = nil,
        targetLayers: [Int] = [],
        rows: MuseRows = .any
    ) -> LMOutput {
        let optionalCache = cache?.map { $0 as KVCache? }
        let (out, taps) = model(
            inputs, cache: optionalCache, inputEmbedding: inputEmbedding,
            targetLayers: targetLayers, rows: rows)

        var logits = project(lmHead, out, rows: rows) * config.outputMultiplier
        let cap = config.finalLogitSoftcapping
        if cap > 0 {
            logits = tanh(logits / cap) * cap
        }
        guard let taps else { return LMOutput(logits: logits) }
        var state = LMOutput.State()
        state[mtpLastHiddenStatesKey] = taps
        state[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: state)
    }
}

// MARK: - Vision helpers

/// Cumulative per-frame sequence boundaries, matching `vision._cu_seqlens`.
func museCuSeqlens(_ grid: [THW]) -> [Int] {
    var result = [0]
    for frame in grid {
        for _ in 0 ..< frame.t {
            result.append(result[result.count - 1] + frame.h * frame.w)
        }
    }
    return result
}

/// Permutation that makes each attention window contiguous, plus the window
/// boundaries on the permuted sequence. Port of `vision._window_index`.
///
/// Returns `nil` for the permutation when it is the identity, which happens for
/// any grid within a single window (images up to 448×448) — the reference keeps
/// that fast path and so do we.
func museWindowIndex(_ grid: [THW], windowSize: Int) -> (MLXArray?, [Int]) {
    var indices = [Int32]()
    var cumulative = [0]
    var offset = 0

    for frame in grid {
        let (t, h, w) = (frame.t, frame.h, frame.w)
        // Python's `%` on a negative left operand returns a non-negative result;
        // Swift's does not, hence the explicit form.
        let padH = (windowSize - h % windowSize) % windowSize
        let padW = (windowSize - w % windowSize) % windowSize
        let nH = (h + padH) / windowSize
        let nW = (w + padW) / windowSize

        // Walk the padded (t, nH, windowSize, nW, windowSize) layout in the
        // transposed (t, nH, nW, windowSize, windowSize) order, skipping the
        // padding sentinels. That is exactly what the reference's pad/reshape/
        // transpose/filter pipeline produces.
        for time in 0 ..< t {
            for blockH in 0 ..< nH {
                for blockW in 0 ..< nW {
                    var length = 0
                    for row in 0 ..< windowSize {
                        let y = blockH * windowSize + row
                        if y >= h { continue }
                        for column in 0 ..< windowSize {
                            let x = blockW * windowSize + column
                            if x >= w { continue }
                            indices.append(
                                Int32(offset + time * h * w + y * w + x))
                            length += 1
                        }
                    }
                    cumulative.append(cumulative[cumulative.count - 1] + length)
                }
            }
        }
        offset += t * h * w
    }

    // Drop zero-length windows (repeated cumulative values).
    var boundaries = [cumulative[0]]
    for value in cumulative.dropFirst() where value != boundaries[boundaries.count - 1] {
        boundaries.append(value)
    }

    let isIdentity = indices.enumerated().allSatisfy { Int32($0.offset) == $0.element }
    return (isIdentity ? nil : MLXArray(indices), boundaries)
}

/// One-indexed `(width, height)` position pairs in raster order, tiled over the
/// temporal axis. Port of `vision._position_ids`.
///
/// The one-indexing and the width-before-height ordering both matter: the rotary
/// helper reads column 0 as width and column 1 as height.
func musePositionIds(_ grid: [THW]) -> MLXArray {
    var values = [Int32]()
    for frame in grid {
        var frameValues = [Int32]()
        for row in 0 ..< frame.h {
            for column in 0 ..< frame.w {
                frameValues.append(Int32(column + 1))
                frameValues.append(Int32(row + 1))
            }
        }
        for _ in 0 ..< frame.t {
            values.append(contentsOf: frameValues)
        }
    }
    let total = grid.reduce(0) { $0 + $1.product }
    return MLXArray(values, [total, 2])
}

/// SDPA that keeps the fused kernel reachable. Port of `base.ensure_fused_sdpa`.
///
/// The ViT's head dimension is 96, which is not one of the fused kernel's
/// supported sizes, so pad to 128 and slice back. Zero-padding q/k contributes
/// nothing to any dot product and the padded v channels are discarded, so this
/// is exact rather than approximate.
func museFusedSDPA(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float) -> MLXArray {
    let d = q.dim(-1)
    guard let target = [64, 80, 128].first(where: { d <= $0 }), target != d else {
        return MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .none)
    }
    let widths =
        Array(repeating: IntOrPair(0), count: q.ndim - 1) + [IntOrPair((0, target - d))]
    let output = MLXFast.scaledDotProductAttention(
        queries: padded(q, widths: widths),
        keys: padded(k, widths: widths),
        values: padded(v, widths: widths),
        scale: scale,
        mask: .none
    )
    return output[.ellipsis, ..<d]
}

// MARK: - Vision tower

/// Bilinearly resamples the learned `side` × `side` position table onto the
/// actual patch grid, as a gather of four corners with explicit weights.
///
/// Ported literally from `PatchEmbedder._position_embeddings`, including the
/// half-pixel convention and the validity masks, which *zero* an out-of-range
/// corner's contribution rather than clamping it. A CoreImage resize or a
/// generic interpolation helper would not reproduce either.
///
/// `lookup` performs the table gather, so the caller can hand in an `Embedding`
/// module (the model) or index a raw array (the tests).
func museInterpolatedPositionEmbeddings(
    grid: [THW], side: Int, lookup: (MLXArray) -> MLXArray
) -> MLXArray {
    let total = grid.reduce(0) { $0 + $1.product }
    var indices = [Int32](repeating: 0, count: 4 * total)
    var weights = [Float](repeating: 0, count: 4 * total)

    /// Corner index, fractional offset and in-range flags for one axis.
    func axis(_ count: Int) -> ([Int], [Int], [Float], [Bool], [Bool]) {
        var low = [Int](repeating: 0, count: count)
        var high = [Int](repeating: 0, count: count)
        var delta = [Float](repeating: 0, count: count)
        var validLow = [Bool](repeating: false, count: count)
        var validHigh = [Bool](repeating: false, count: count)
        for i in 0 ..< count {
            let g = (Float(i) + 0.5) * (Float(side) / Float(count)) - 0.5
            let floored = Int(g.rounded(.down))
            delta[i] = g - Float(floored)
            validLow[i] = floored >= 0 && floored < side
            validHigh[i] = floored + 1 >= 0 && floored + 1 < side
            low[i] = min(max(floored, 0), side - 1)
            high[i] = min(max(floored + 1, 0), side - 1)
        }
        return (low, high, delta, validLow, validHigh)
    }

    var cursor = 0
    for frame in grid {
        let (t, h, w) = (frame.t, frame.h, frame.w)
        let (h0, h1, dh, validH0, validH1) = axis(h)
        let (w0, w1, dw, validW0, validW1) = axis(w)
        let frameCount = h * w

        for i in 0 ..< h {
            for j in 0 ..< w {
                let local = i * w + j
                let corners = [
                    (h0[i], w0[j], (1 - dh[i]) * (1 - dw[j]), validH0[i] && validW0[j]),
                    (h0[i], w1[j], (1 - dh[i]) * dw[j], validH0[i] && validW1[j]),
                    (h1[i], w0[j], dh[i] * (1 - dw[j]), validH1[i] && validW0[j]),
                    (h1[i], w1[j], dh[i] * dw[j], validH1[i] && validW1[j]),
                ]
                for (corner, entry) in corners.enumerated() {
                    let (y, x, weight, valid) = entry
                    // Tiled across the temporal axis, matching np.tile.
                    for time in 0 ..< t {
                        let position = cursor + time * frameCount + local
                        indices[corner * total + position] = Int32(y * side + x)
                        weights[corner * total + position] = valid ? weight : 0
                    }
                }
            }
        }
        cursor += t * frameCount
    }

    let table = lookup(MLXArray(indices, [4, total]))
    let weightArray = MLXArray(weights, [4, total])
    return (table * expandedDimensions(weightArray, axis: -1)).sum(axis: 0)
}

/// 2×2 patch merge. The channel axis is moved *before* the two merge axes, so
/// each output `dim * merge * merge` vector is channel-major: all four spatial
/// values for channel 0, then channel 1, and so on.
///
/// The naive `(merge, merge, dim)` ordering is a different permutation of the
/// same numbers and would yield plausible-looking garbage, so this is asserted
/// against the reference on a ramp in the tests.
func musePixelShuffle(_ hiddenStates: MLXArray, grid: [THW], mergeSize merge: Int) -> MLXArray {
    let dim = hiddenStates.dim(-1)
    var outputs = [MLXArray]()
    var offset = 0
    for frame in grid {
        let (t, h, w) = (frame.t, frame.h, frame.w)
        let count = t * h * w
        var chunk = hiddenStates[offset ..< (offset + count)]
        chunk = chunk.reshaped(t, h / merge, merge, w / merge, merge, dim)
        chunk = chunk.transposed(0, 1, 3, 5, 2, 4)
        outputs.append(chunk.reshaped(-1, dim * merge * merge))
        offset += count
    }
    return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
}

/// Splits a `[1, C, H, W]` image into flattened patch vectors.
///
/// Two details differ from ``QwenVL/patchify(images:mergeSize:patchSize:temporalPatchSize:)``
/// and both are load-bearing: tokens come out in plain raster order (the vision
/// tower does its own 2×2 merge grouping later), and each token's values are laid
/// out `(temporal, channels, patchH, patchW)` rather than channels-first.
func museGlimmerPatchify(
    _ pixels: MLXArray, gridH: Int, gridW: Int, patchSize: Int, temporalPatchSize: Int
) -> MLXArray {
    let channels = pixels.dim(-3)
    var patches = pixels.reshaped(channels, gridH, patchSize, gridW, patchSize)
    patches = patches.transposed(1, 3, 0, 2, 4)
    patches = patches.expandedDimensions(axis: 2)
    // A size-1 axis, so tiling is `np.repeat` along that axis.
    patches = tiled(patches, repetitions: [1, 1, temporalPatchSize, 1, 1, 1])
    return patches.reshaped(
        gridH * gridW, temporalPatchSize * channels * patchSize * patchSize)
}

/// Splits `[1, C, H, W]` video frames of one size into flattened patch vectors.
///
/// Unlike an image, which repeats its only frame, each token holds consecutive frames in its
/// temporal slots. The last frame is repeated to fill the final group.
func museGlimmerPatchify(
    frames: [MLXArray], gridH: Int, gridW: Int, patchSize: Int, temporalPatchSize: Int
) -> MLXArray {
    var frames = frames
    while let last = frames.last, frames.count % temporalPatchSize != 0 { frames.append(last) }
    let groups = frames.count / temporalPatchSize
    let pixels = concatenated(frames, axis: 0)
    let channels = pixels.dim(1)
    return
        pixels
        .reshaped([groups, temporalPatchSize, channels, gridH, patchSize, gridW, patchSize])
        .transposed(0, 3, 5, 1, 2, 4, 6)
        .reshaped(groups * gridH * gridW, temporalPatchSize * channels * patchSize * patchSize)
}

/// Side of the square block of patches that video averages into one, or `nil` if the ratio is not
/// a square number.
func museVideoPoolSide(_ compressionRatio: Int) -> Int? {
    let side = Int(Double(max(0, compressionRatio)).squareRoot().rounded())
    return side > 0 && side * side == compressionRatio ? side : nil
}

/// Averages each `side` × `side` block of patches within a frame.
func museAveragePool(_ hiddenStates: MLXArray, grid: [THW], side: Int) -> (MLXArray, [THW]) {
    guard side > 1 else { return (hiddenStates, grid) }
    let dim = hiddenStates.dim(-1)
    var outputs = [MLXArray]()
    var offset = 0
    for frame in grid {
        let (t, h, w) = (frame.t, frame.h / side, frame.w / side)
        outputs.append(
            hiddenStates[offset ..< (offset + frame.product)]
                .reshaped([t, h, side, w, side, dim])
                .mean(axes: [2, 4])
                .reshaped(t * h * w, dim))
        offset += frame.product
    }
    return (concatenated(outputs, axis: 0), grid.map { THW($0.t, $0.h / side, $0.w / side) })
}

private class MuseGlimmerPatchEmbedder: Module {
    /// A `Linear`, not a convolution — the processor pre-patchifies, so this
    /// consumes flattened `temporal * channels * patch * patch` vectors.
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "position_embedding_table") var positionEmbeddingTable: Embedding

    let side: Int

    init(_ config: MuseGlimmerVisionConfiguration) {
        let patchDim = config.patchTemporal * 3 * config.patchSize * config.patchSize
        self._patchEmbedding.wrappedValue = Linear(patchDim, config.hiddenSize, bias: false)
        self._positionEmbeddingTable.wrappedValue = Embedding(
            embeddingCount: config.positionEmbeddingHeight * config.positionEmbeddingWidth,
            dimensions: config.hiddenSize)
        self.side = config.positionEmbeddingHeight
        super.init()
    }

    func callAsFunction(_ pixelValues: MLXArray, grid: [THW]) -> MLXArray {
        let embeddings = patchEmbedding(pixelValues)
        let positions = museInterpolatedPositionEmbeddings(grid: grid, side: side) {
            positionEmbeddingTable($0)
        }.asType(embeddings.dtype)
        return embeddings + positions
    }
}

private class MuseGlimmerVisionAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "proj") var outputProj: Linear

    let heads: Int
    let headDimensions: Int
    let scale: Float

    init(_ config: MuseGlimmerVisionConfiguration) {
        self.heads = config.attentionHeads
        self.headDimensions = config.hiddenSize / config.attentionHeads
        self.scale = pow(Float(self.headDimensions), -0.5)

        self._queryProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._keyProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._valueProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._outputProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        splitPoints: [Int],
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let length = hiddenStates.dim(0)
        var q = queryProj(hiddenStates).reshaped(1, length, heads, -1)
        var k = keyProj(hiddenStates).reshaped(1, length, heads, -1)
        let v = valueProj(hiddenStates).reshaped(1, length, heads, -1)

        // 2D rope: cos/sin are already full head-width, so this is a plain
        // rotate-half application (no tiling, unlike Qwen 2.5-VL).
        let cosExpanded = expandedDimensions(expandedDimensions(cos, axis: 0), axis: 2)
        let sinExpanded = expandedDimensions(expandedDimensions(sin, axis: 0), axis: 2)
        let qDtype = q.dtype
        let kDtype = k.dtype
        q =
            (q.asType(.float32) * cosExpanded
            + QwenVL.rotateHalf(q).asType(.float32) * sinExpanded).asType(qDtype)
        k =
            (k.asType(.float32) * cosExpanded
            + QwenVL.rotateHalf(k).asType(.float32) * sinExpanded).asType(kDtype)

        let queries = q.transposed(0, 2, 1, 3)
        let keys = k.transposed(0, 2, 1, 3)
        let values = v.transposed(0, 2, 1, 3)

        var output: MLXArray
        if splitPoints.isEmpty {
            output = museFusedSDPA(queries, keys, values, scale: scale)
        } else {
            // Windowed (or per-frame) attention as independent chunks along the
            // sequence axis. No mask is built: the permutation already made each
            // window contiguous.
            let qs = split(queries, indices: splitPoints, axis: 2)
            let ks = split(keys, indices: splitPoints, axis: 2)
            let vs = split(values, indices: splitPoints, axis: 2)
            output = concatenated(
                (0 ..< qs.count).map { museFusedSDPA(qs[$0], ks[$0], vs[$0], scale: scale) },
                axis: 2)
        }

        output = output.transposed(0, 2, 1, 3).reshaped(length, -1)
        return outputProj(output)
    }
}

private class MuseGlimmerVisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: MuseGlimmerVisionConfiguration) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Exact (erf-based) gelu, matching nn.gelu in the reference.
        fc2(geluExact(fc1(x)))
    }
}

/// Exact erf-based GELU, matching `nn.gelu`. `MLXNN.gelu` is already exact; this
/// alias exists to make the choice explicit against `geluApproximate`.
private func geluExact(_ x: MLXArray) -> MLXArray { MLXNN.gelu(x) }

private class MuseGlimmerVisionBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "attn") var attention: MuseGlimmerVisionAttention
    @ModuleInfo var mlp: MuseGlimmerVisionMLP

    init(_ config: MuseGlimmerVisionConfiguration) {
        self._norm1.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._norm2.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._attention.wrappedValue = MuseGlimmerVisionAttention(config)
        self._mlp.wrappedValue = MuseGlimmerVisionMLP(config)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, splitPoints: [Int], cos: MLXArray, sin: MLXArray
    ) -> MLXArray {
        var h = x + attention(norm1(x), splitPoints: splitPoints, cos: cos, sin: sin)
        h = h + mlp(norm2(h))
        return h
    }
}

private class MuseGlimmerVisionModel: Module {
    @ModuleInfo(key: "patch_embedder") var patchEmbedder: MuseGlimmerPatchEmbedder
    @ModuleInfo(key: "ln_pre") var lnPre: LayerNorm
    @ModuleInfo var layers: [MuseGlimmerVisionBlock]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm

    let config: MuseGlimmerVisionConfiguration
    private let ropeSpatialDim: Int

    init(_ config: MuseGlimmerVisionConfiguration) {
        self.config = config
        self._patchEmbedder.wrappedValue = MuseGlimmerPatchEmbedder(config)
        self._lnPre.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { _ in
            MuseGlimmerVisionBlock(config)
        }
        self._lnPost.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps)
        self.ropeSpatialDim = (config.hiddenSize / config.attentionHeads) / 2
        super.init()
    }

    /// 2D rope frequencies. `freqs` is `[w, h, w, h]` over quarter-width blocks,
    /// which is what makes a plain rotate-half pair width with width and height
    /// with height.
    private func rotary(_ positionIds: MLXArray) -> (MLXArray, MLXArray) {
        let exponent =
            MLXArray(stride(from: 0, to: ropeSpatialDim, by: 2)).asType(.float32)
            / Float(ropeSpatialDim)
        let inverseFreq = 1.0 / pow(MLXArray(config.ropeTheta), exponent)

        let width = positionIds[0..., 0].asType(.float32)
        let height = positionIds[0..., 1].asType(.float32)
        let freqW = expandedDimensions(width, axis: -1) * expandedDimensions(inverseFreq, axis: 0)
        let freqH = expandedDimensions(height, axis: -1) * expandedDimensions(inverseFreq, axis: 0)
        let freqs = concatenated([freqW, freqH, freqW, freqH], axis: -1)
        return (cos(freqs), sin(freqs))
    }

    func callAsFunction(_ pixelValues: MLXArray, grid: [THW], poolSide: Int = 1) -> MLXArray {
        let fullBoundaries = museCuSeqlens(grid)
        let fullSplitPoints = Array(fullBoundaries.dropFirst().dropLast())

        // The window side reuses `pos_emb_height` (32). That looks accidental in
        // the reference, but every published checkpoint was trained with it, so
        // it is reproduced rather than "fixed".
        let windowSide = config.positionEmbeddingHeight
        let (windowIndex, windowBoundaries) = museWindowIndex(grid, windowSize: windowSide)
        let windowSplitPoints = Array(windowBoundaries.dropFirst().dropLast())

        var hiddenStates = lnPre(patchEmbedder(pixelValues, grid: grid))
        var positions = musePositionIds(grid)
        if let windowIndex {
            hiddenStates = hiddenStates[windowIndex]
            positions = positions[windowIndex]
        }
        let (cosValues, sinValues) = rotary(positions)

        for (index, block) in layers.enumerated() {
            let splitPoints =
                config.layerTypes[index] == "full_attention"
                ? fullSplitPoints : windowSplitPoints
            hiddenStates = block(
                hiddenStates, splitPoints: splitPoints, cos: cosValues, sin: sinValues)
        }

        if let windowIndex {
            hiddenStates = hiddenStates[argSort(windowIndex, axis: 0)]
        }
        hiddenStates = lnPost(hiddenStates)
        let (pooled, pooledGrid) = museAveragePool(hiddenStates, grid: grid, side: poolSide)
        return musePixelShuffle(pooled, grid: pooledGrid, mergeSize: config.mergeSize)
    }
}

// MARK: - Vision → text bridge

private class MuseGlimmerVisionAdapter: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: MuseGlimmerConfiguration) {
        // Both biasless, unlike the vision tower's projections.
        self._fc1.wrappedValue = Linear(
            config.outHiddenSize, config.projectorHiddenSize, bias: false)
        self._fc2.wrappedValue = Linear(
            config.projectorHiddenSize, config.projectorHiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // gelu after *both* layers.
        geluExact(fc2(geluExact(fc1(x))))
    }
}

// MARK: - Model

/// The vision stack, with the parameter paths it has in ``MuseGlimmer``.
private final class MuseGlimmerVision: Module {
    @ModuleInfo(key: "vision_tower") var tower: MuseGlimmerVisionModel
    @ModuleInfo(key: "vision_adapter") var adapter: MuseGlimmerVisionAdapter
    @ModuleInfo(key: "vision_projection") var projection: Linear

    init(_ config: MuseGlimmerConfiguration) {
        _tower.wrappedValue = MuseGlimmerVisionModel(config.visionConfiguration)
        _adapter.wrappedValue = MuseGlimmerVisionAdapter(config)
        _projection.wrappedValue = Linear(
            config.projectorHiddenSize, config.textConfiguration.hiddenSize, bias: false)
        super.init()
    }
}

public class MuseGlimmer: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "language_model") private var languageModel: MuseGlimmerLanguageModel
    @ModuleInfo(key: "vision_tower") private var visionTower: MuseGlimmerVisionModel?
    @ModuleInfo(key: "vision_adapter") private var visionAdapter: MuseGlimmerVisionAdapter?
    @ModuleInfo(key: "vision_projection") private var visionProjection: Linear?

    /// Parameterless, so it carries no checkpoint weights.
    @ModuleInfo(key: "perception_emb_norm") private var perceptionEmbNorm: MuseRMSNormNoScale

    public let config: MuseGlimmerConfiguration

    /// Loads the vision stack on the first image when the factory loads the model without it.
    private let onDemandVision: OnDemandComponent<MuseGlimmerVision>

    public var vocabularySize: Int { config.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var kvCacheStart: KVCacheStart { .deferred }
    public var toolCallFormat: ToolCallFormat? { .atem }
    public var reasoningConfig: ReasoningConfig? { OnyxReasoningProtocol.glimmer }

    private let languageOnly: Bool

    public var excludedCheckpointNamespaces: [String] {
        guard languageOnly else { return [] }
        return ["vision_tower", "vision_adapter", "vision_projection"].flatMap {
            [$0, "model." + $0]
        }
    }

    public convenience init(_ config: MuseGlimmerConfiguration) {
        self.init(config, languageOnly: false)
    }

    /// A cluster member consumes rows projected by the host and never needs the encoder.
    public init(_ config: MuseGlimmerConfiguration, languageOnly: Bool) {
        self.languageOnly = languageOnly
        self.config = config
        self._languageModel.wrappedValue = MuseGlimmerLanguageModel(config.textConfiguration)
        let vision = languageOnly ? nil : MuseGlimmerVision(config)
        self._visionTower.wrappedValue = vision?.tower
        self._visionAdapter.wrappedValue = vision?.adapter
        self._visionProjection.wrappedValue = vision?.projection
        self.onDemandVision = OnDemandComponent(.vision) { MuseGlimmerVision(config) }
        self._perceptionEmbNorm.wrappedValue = MuseRMSNormNoScale(
            eps: config.textConfiguration.rmsNormEps)
        super.init()
    }

    /// Prefer single-row arithmetic for concurrent 4-bit text decode. Call once after loading
    /// a local model, before sharing it. This can reduce throughput. Attention, prefill and
    /// speculative blocks are unchanged, so this is not a guarantee of deterministic output.
    @discardableResult
    public func enableRowStableDecode() -> Int {
        var replacements = [(String, Module)]()
        for (path, module) in languageModel.leafModules().flattened() {
            guard let linear = module as? QuantizedLinear, type(of: linear) == QuantizedLinear.self,
                linear.mode == .affine, linear.bits == 4, linear.globalScale == nil
            else { continue }
            let replacement = MuseRowLinear(
                weight: linear.weight, bias: linear.bias, scales: linear.scales,
                biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits)
            replacement.train(linear.training)
            replacements.append((path, replacement))
        }
        if !replacements.isEmpty {
            languageModel.update(modules: ModuleChildren.unflattened(replacements))
        }
        return replacements.count
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    /// The model's own vision modules after a full load, otherwise the ones loaded on first use.
    private func vision() throws -> (MuseGlimmerVisionModel, MuseGlimmerVisionAdapter, Linear) {
        if let visionTower, let visionAdapter, let visionProjection {
            return (visionTower, visionAdapter, visionProjection)
        }
        let vision = try onDemandVision.load()
        return (vision.tower, vision.adapter, vision.projection)
    }

    private func encodeImage(_ pixelValues: MLXArray, grid: [THW]) throws -> MLXArray {
        let (tower, adapter, projection) = try vision()
        let dtype = tower.patchEmbedder.patchEmbedding.weight.dtype
        var features = tower(pixelValues.asType(dtype), grid: grid)
        features = adapter(features)
        features = projection(features)
        return perceptionEmbNorm(features)
    }

    /// Encodes video one temporal group at a time. The tower never attends across groups, so this
    /// gives the same features as one pass and bounds memory for long clips.
    private func encodeVideo(_ pixelValues: MLXArray, grid: [THW]) throws -> MLXArray {
        let ratio = config.visionConfiguration.videoCompressionRatio
        let block = config.visionConfiguration.mergeSize * (museVideoPoolSide(ratio) ?? 0)
        guard let poolSide = museVideoPoolSide(ratio), !grid.isEmpty,
            grid.allSatisfy({ $0.h % block == 0 && $0.w % block == 0 }),
            grid.reduce(0, { $0 + $1.product }) == pixelValues.dim(0)
        else {
            throw VLMError.processing("The video does not fit Muse Glimmer's patch grid")
        }
        let (tower, adapter, projection) = try vision()
        let dtype = tower.patchEmbedder.patchEmbedding.weight.dtype
        var features = [MLXArray]()
        var offset = 0
        for frame in grid {
            let group = THW(1, frame.h, frame.w)
            for _ in 0 ..< frame.t {
                try Task.checkCancellation()
                let pixels = pixelValues[offset ..< (offset + group.product)].asType(dtype)
                let encoded = perceptionEmbNorm(
                    projection(adapter(tower(pixels, grid: [group], poolSide: poolSide))))
                eval(encoded)
                features.append(encoded)
                offset += group.product
            }
        }
        return concatenated(features, axis: 0)
    }

    /// Token embeddings with any image and video features spliced in, always shaped
    /// `[1, length, hidden]`.
    ///
    /// The rank is part of the contract: ``prepare(_:cache:state:prefill:)``
    /// chunks along axis 1, so a 2-D result would silently chunk along the hidden
    /// dimension instead of the sequence.
    private func inputEmbeddings(
        inputIds: MLXArray, pixelValues: MLXArray?, grid: [THW], imageFeatures: MLXArray?,
        video: LMInput.ProcessedVideo?
    ) throws -> MLXArray {
        let ids = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        let textModel = languageModel.model
        var embeddings = textModel.embedNorm(textModel.embed(ids))
        if embeddings.ndim == 2 {
            embeddings = embeddings.expandedDimensions(axis: 0)
        }

        if let pixelValues {
            let image = try projectedImage(
                ids: ids, pixels: pixelValues, grid: grid, dtype: embeddings.dtype,
                encoded: imageFeatures)
            image.insert(into: embeddings)
        }
        if let video {
            try projectedVideo(ids: ids, video: video, dtype: embeddings.dtype)
                .insert(into: embeddings)
        }
        return embeddings
    }

    private func projectedImage(
        ids: MLXArray, pixels: MLXArray, grid: [THW], dtype: DType, encoded: MLXArray? = nil
    ) throws
        -> TensorParallelImageInput
    {
        // Image features are already normalized by `perception_emb_norm`; they
        // deliberately do not go through `embed_norm`.
        let imageFeatures = try (encoded ?? encodeImage(pixels, grid: grid)).asType(dtype)
        return try placed(imageFeatures, ids: ids, tokenId: config.imageTokenId, kind: "Image")
    }

    private func projectedVideo(ids: MLXArray, video: LMInput.ProcessedVideo, dtype: DType) throws
        -> TensorParallelImageInput
    {
        let features = try encodeVideo(video.pixels, grid: video.frames ?? []).asType(dtype)
        return try placed(features, ids: ids, tokenId: config.videoTokenId, kind: "Video")
    }

    /// Pairs each feature with its placeholder token.
    private func placed(_ features: MLXArray, ids: MLXArray, tokenId: Int, kind: String) throws
        -> TensorParallelImageInput
    {
        let positions = ids.asArray(Int.self).enumerated().filter { $0.element == tokenId }
            .map(\.offset)

        // Mirrors the reference's guard. This is the earliest signal that the
        // processor's token expansion and the vision grid disagree.
        guard positions.count == features.dim(0) else {
            throw VLMError.processing(
                "\(kind) features and tokens do not match: tokens=\(positions.count), "
                    + "features=\(features.dim(0))")
        }

        return TensorParallelImageInput(features: features, indices: positions, positions: nil)
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        try prepare(input, cache: cache, state: state, prefill: prefill, imageFeatures: nil)
    }

    private func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters, imageFeatures: MLXArray?
    ) throws -> PrepareResult {
        let convertedCache = cache.compactMap { $0 as KVCache }

        var tokens = input.text.tokens
        if tokens.ndim == 1 { tokens = tokens.expandedDimensions(axis: 0) }

        let embeddings = try inputEmbeddings(
            inputIds: tokens,
            pixelValues: input.image?.pixels,
            grid: input.image?.frames ?? [], imageFeatures: imageFeatures, video: input.video
        )

        // Chunked prefill is not optional here: a full-resolution image can add
        // thousands of tokens on top of the prompt, and a single pass through 52
        // layers at hidden 6656 will exhaust memory.
        //
        // No mask is passed — the text model derives both the sliding and the
        // full mask from the per-layer caches, which a single `.causal` mode
        // could not express.
        let totalPositions = embeddings.dim(1)
        let layers = draftLayers(state)
        let start = max(0, totalPositions - config.textConfiguration.slidingWindow + 1)
        var features = [MLXArray]()
        let text = config.textConfiguration
        let soloText =
            (prefill.museWindowAttention || prefill.museFusedNorm)
            && embeddings.dtype == .float16 && tokens.ndim == 2 && tokens.dim(0) == 1
            && input.text.mask == nil
            && input.image == nil && input.video == nil && input.audio == nil
            && imageFeatures == nil && Device.defaultDevice().deviceType == .gpu
        // Only plain, chronological windows have exactly the native causal geometry.
        let native =
            prefill.museWindowAttention && soloText && text.slidingWindow > 0
            && text.headDimensions == 128
            && convertedCache.count == text.layerTypes.count
            && zip(convertedCache, text.layerTypes).allSatisfy { cache, kind in
                guard kind == "sliding_attention" else { return true }
                guard let ring = cache as? RotatingKVCache else { return false }
                return ring.preservedPrefixTokens == 0 && ring.maxSize == text.slidingWindow
            }
        let fused = prefill.museFusedNorm && soloText && text.hiddenSize == 6656
        func forward(_ range: Range<Int>) -> LMOutput {
            let rows: MuseRows =
                (native || fused) && range.count > 1
                ? .prefill(window: native, fusedNorm: fused) : .any
            let output = languageModel(
                nil, cache: convertedCache, inputEmbedding: embeddings[0..., range, 0...],
                targetLayers: range.upperBound > start ? layers : [], rows: rows)
            if let taps = output.state?[mtpLastHiddenStatesKey] {
                let suffix = taps[0..., max(0, start - range.lowerBound)..., 0...]
                features.append(suffix)
                asyncEval(suffix)
            }
            return output
        }
        let processed = try prefill.forEachChunk(total: totalPositions) { range in
            _ = forward(range)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let result = forward(processed ..< totalPositions)
        prefill.progress?(totalPositions, totalPositions)
        guard var emitted = result.state else { return .logits(result) }
        emitted[mtpLastHiddenStatesKey] = concatenated(features, axis: 1)
        return .logits(LMOutput(logits: result.logits, state: emitted))
    }

    private func draftLayers(_ state: LMOutput.State?) -> [Int] {
        state?[mtpEmitFlagKey] == true ? state?[mtpTargetLayerIdsKey] ?? [] : []
    }

    func draftEmbedding(_ tokens: MLXArray) -> MLXArray { languageModel.model.embed(tokens) }
    func draftLogits(_ hidden: MLXArray) -> MLXArray { languageModel.lmHead(hidden) }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        languageModel(
            input.tokens, cache: cache, targetLayers: draftLayers(state),
            rows: rows(for: input.tokens, state: state))
    }

    private func rows(for tokens: MLXArray, state: LMOutput.State?) -> MuseRows {
        // A plain step between draft blocks also needs the logical ring order.
        // Ordinary and batched decode carry no previous draft state.
        guard draftsExactly, RepeatableDecode.isOn, tokens.dim(0) == 1,
            (1 ... MuseSharedRows.maximumBlockSize).contains(tokens.dim(-1)),
            state?[mtpEmitFlagKey] == true, state?[mtpLastHiddenStatesKey] != nil
        else { return .any }
        return .verifying
    }

    /// Whether greedy requests get the same text with DFlash-2 blocks of up to 16 tokens as
    /// without drafts. See ``enableExactDrafting()``.
    public private(set) var draftsExactly = false

    /// Makes verification use the arithmetic of ordinary greedy decode. Call before the first
    /// request when a drafter is available.
    ///
    /// - Returns: `false`, with no change, unless the chip has tensor units and the weights are
    ///   4-bit.
    @discardableResult
    public func enableExactDrafting() -> Bool {
        draftsExactly =
            MuseSharedRows.supportsBlocks
            && languageModel.leafModules().flattened().allSatisfy { _, module in
                guard let layer = module as? Linear else { return true }
                return MuseSharedRows.repeatsBlocks(layer)
            }
        return draftsExactly
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        self(.init(tokens: inputs), cache: cache, state: nil).logits
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try checkpoint.mapNames(Self.checkpointName)
        checkpoint = checkpoint.convertingPackedQ4()
        // The text model computes in float16. In bfloat16, scoring a token alone or in a block
        // rounds differently, so greedy DFlash output differs from ordinary output.
        for (key, value) in checkpoint.weights {
            if !key.hasPrefix("language_model.") {
                if value.dtype == .float16 { checkpoint.weights[key] = value.asType(.bfloat16) }
            } else if value.dtype == .bfloat16,
                !key.hasPrefix("language_model.model.embed_tokens.")
            {
                checkpoint.weights[key] = value.asType(.float16)
            }
        }
        return checkpoint
    }

    // OptiQ stores the decoder under model.* and indexes a separate vision file.
    // Apply the same mapping to per-projection precision overrides.
    private static func checkpointName(_ key: String) -> String? {
        if key.contains("rotary_emb.inv_freq") { return nil }
        if key.hasPrefix("model.language_model.") {
            return "language_model.model." + key.dropFirst("model.language_model.".count)
        }
        if key.hasPrefix("lm_head.") || key == "lm_head" || key.hasPrefix("model.layers.")
            || key.hasPrefix("model.embed_tokens") || key.hasPrefix("model.norm")
        {
            return "language_model." + key
        }
        return key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray](minimumCapacity: weights.count)
        for (key, value) in weights {
            if let name = Self.checkpointName(key) { result[name] = value }
        }
        return result
    }
}

extension MuseGlimmer: TensorParallelImageEncoder {
    public func shard(group: MLXDistributed.Group) throws {
        try validateShardable(self)
        let text = config.textConfiguration
        let size = try group.size
        try requireDivisible(
            [
                "attention heads": text.attentionHeads, "KV heads": text.kvHeads,
                "intermediate size": text.intermediateSize,
            ], by: size)
        for layer in languageModel.model.layers {
            let attention = layer.selfAttention
            // Each rank gates its own query heads before the summed output projection.
            try attention.shardLinears(
                allToSharded: ["q_proj", "k_proj", "v_proj", "gate_proj"],
                shardedToAll: ["o_proj"], group: group)
            attention.heads /= size
            attention.kvHeads /= size
            try layer.mlp.shardLinears(
                allToSharded: ["gate_proj", "up_proj"],
                shardedToAll: ["down_proj"], group: group)
        }
        languageModel.kvHeads = languageModel.kvHeads.map { $0 / size }
    }

    public var imageFeatureWidth: Int { config.textConfiguration.hiddenSize }
    public var imagePositionWidth: Int { 0 }
    public var imagePlaceholderID: Int { config.imageTokenId }
    public var videoPlaceholderID: Int? { config.videoTokenId }

    /// ESTIMATE, not measured: replace with the encoder's peak on the longest clips.
    private static let visionBlocksInFlight = 2

    /// The tower takes all images in one pass, and video one temporal group at a time.
    public func encodingBytes(images: [THW], video: [THW]) -> Int {
        let vision = config.visionConfiguration
        return visionPassBytes(
            patches: max(
                images.reduce(0) { $0 + $1.product }, video.map { $0.h * $0.w }.max() ?? 0),
            hidden: vision.hiddenSize, intermediate: vision.intermediateSize,
            blocksInFlight: Self.visionBlocksInFlight)
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        guard input.image != nil || input.video != nil, input.audio == nil else {
            throw VLMError.processing("Expected a Muse prompt with images or video")
        }
        let ids = input.text.tokens
        let dtype = draftEmbedding(ids.reshaped(-1)[..<1]).dtype
        var media = [TensorParallelImageInput]()
        if let image = input.image {
            guard let grid = image.frames else {
                throw VLMError.processing("Expected a patch grid for the Muse images")
            }
            media.append(
                try projectedImage(ids: ids, pixels: image.pixels, grid: grid, dtype: dtype))
        }
        if let video = input.video {
            media.append(try projectedVideo(ids: ids, video: video, dtype: dtype))
        }
        return .merging(media, positions: nil)
    }

    public func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
    {
        let embeddings = languageModel.model.embedNorm(draftEmbedding(tokens))
        input.insert(into: embeddings)
        return languageModel(nil, cache: cache, inputEmbedding: embeddings).logits
    }
}

extension MuseGlimmer: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension MuseGlimmer: InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { [languageModel.model.embedTokens] }
}

extension MuseGlimmer: ModelComponentsProviding {
    // The bf16 vision stack is ~3.7 GB. With it, the 4-bit model exceeds the wired limit of a
    // 24 GB Mac.
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        [.vision: .modules("vision_tower", "vision_adapter", "vision_projection")]
    }

    public var onDemandComponents: [AnyOnDemandComponent] { [onDemandVision] }
}

// MARK: - Processor

public struct MuseGlimmerProcessorConfiguration: Codable, Sendable {
    public struct ImageProcessor: Codable, Sendable {
        public let patchSize: Int
        public let temporalPatchSize: Int
        public let mergeSize: Int
        public let maxImageTokens: Int
        public let imageMean: [CGFloat]
        public let imageStd: [CGFloat]

        enum CodingKeys: String, CodingKey {
            case patchSize = "patch_size"
            case temporalPatchSize = "temporal_patch_size"
            case mergeSize = "merge_size"
            case maxImageTokens = "max_image_tokens"
            case imageMean = "image_mean"
            case imageStd = "image_std"
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.patchSize = try container.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
            self.temporalPatchSize =
                try container.decodeIfPresent(Int.self, forKey: .temporalPatchSize) ?? 2
            self.mergeSize = try container.decodeIfPresent(Int.self, forKey: .mergeSize) ?? 2
            self.maxImageTokens =
                try container.decodeIfPresent(Int.self, forKey: .maxImageTokens) ?? 4096
            self.imageMean =
                try container.decodeIfPresent([CGFloat].self, forKey: .imageMean) ?? [
                    0.5, 0.5, 0.5,
                ]
            self.imageStd =
                try container.decodeIfPresent([CGFloat].self, forKey: .imageStd) ?? [0.5, 0.5, 0.5]
        }

        /// Builds a configuration in code, chiefly so a caller can lower
        /// ``maxImageTokens`` from the checkpoint's 4096. See the note in
        /// ``MuseGlimmerProcessor/preprocess(image:processing:)`` on why that
        /// budget dominates time-to-first-token.
        public init(
            patchSize: Int = 14,
            temporalPatchSize: Int = 2,
            mergeSize: Int = 2,
            maxImageTokens: Int = 4096,
            imageMean: [CGFloat] = [0.5, 0.5, 0.5],
            imageStd: [CGFloat] = [0.5, 0.5, 0.5]
        ) {
            self.patchSize = patchSize
            self.temporalPatchSize = temporalPatchSize
            self.mergeSize = mergeSize
            self.maxImageTokens = maxImageTokens
            self.imageMean = imageMean
            self.imageStd = imageStd
        }

        public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
            (imageMean[0], imageMean[1], imageMean[2])
        }
        public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
            (imageStd[0], imageStd[1], imageStd[2])
        }
    }

    public struct VideoProcessor: Codable, Sendable {
        public let fps: Double
        /// The most frames taken from one clip.
        public let numFrames: Int
        /// The most tokens for one temporal group of frames.
        public let maxVideoFrameTokens: Int
        public let videoCompressionRatio: Int
        public let imageMean: [CGFloat]
        public let imageStd: [CGFloat]

        enum CodingKeys: String, CodingKey {
            case fps
            case numFrames = "num_frames"
            case maxVideoFrameTokens = "max_video_frame_tokens"
            case videoCompressionRatio = "video_compression_ratio"
            case imageMean = "image_mean"
            case imageStd = "image_std"
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.fps = try container.decodeIfPresent(Double.self, forKey: .fps) ?? 2
            self.numFrames = try container.decodeIfPresent(Int.self, forKey: .numFrames) ?? 96
            self.maxVideoFrameTokens =
                try container.decodeIfPresent(Int.self, forKey: .maxVideoFrameTokens) ?? 144
            self.videoCompressionRatio =
                try container.decodeIfPresent(Int.self, forKey: .videoCompressionRatio) ?? 1
            self.imageMean =
                try container.decodeIfPresent([CGFloat].self, forKey: .imageMean) ?? [
                    0.5, 0.5, 0.5,
                ]
            self.imageStd =
                try container.decodeIfPresent([CGFloat].self, forKey: .imageStd) ?? [0.5, 0.5, 0.5]
        }

        /// The defaults are Muse Glimmer 1.5's.
        public init(
            fps: Double = 2, numFrames: Int = 600, maxVideoFrameTokens: Int = 256,
            videoCompressionRatio: Int = 4,
            imageMean: [CGFloat] = [0.5, 0.5, 0.5], imageStd: [CGFloat] = [0.5, 0.5, 0.5]
        ) {
            self.fps = fps
            self.numFrames = numFrames
            self.maxVideoFrameTokens = maxVideoFrameTokens
            self.videoCompressionRatio = videoCompressionRatio
            self.imageMean = imageMean
            self.imageStd = imageStd
        }
    }

    /// `processor_config.json` nests the image-processor fields under
    /// `image_processor` with `processor_class` at the root.
    public let imageProcessor: ImageProcessor

    /// `nil` for a checkpoint that takes no video, such as Muse Glimmer 1.0 or a conversion that
    /// kept only the image processor.
    public let videoProcessor: VideoProcessor?

    enum CodingKeys: String, CodingKey {
        case imageProcessor = "image_processor"
        case videoProcessor = "video_processor"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.imageProcessor =
            try container.decodeIfPresent(ImageProcessor.self, forKey: .imageProcessor)
            ?? ImageProcessor()
        self.videoProcessor = try container.decodeIfPresent(
            VideoProcessor.self, forKey: .videoProcessor)
    }

    public init(
        imageProcessor: ImageProcessor = ImageProcessor(), videoProcessor: VideoProcessor? = nil
    ) {
        self.imageProcessor = imageProcessor
        self.videoProcessor = videoProcessor
    }
}

/// Picks the patch grid whose aspect ratio best matches the source, under the
/// token budget. Port of `processing_muse_glimmer.smart_resize`.
///
/// `factor` is `patch_size * merge_size` (28), so the grid is measured in *merged*
/// tokens and `maxTokens` bounds the post-merge sequence length.
///
/// The reference selects with `min()` over a Python `set`, whose iteration order
/// makes ties non-deterministic. Candidates are sorted here so the choice is
/// stable; ties are rare but would otherwise change the token count run to run.
func museSmartResize(height: Int, width: Int, factor: Int, maxTokens: Int) -> (Int, Int) {
    var idealH = Float(height) / Float(factor)
    var idealW = Float(width) / Float(factor)
    let ratio = idealH > 0 ? idealW / idealH : 1.0

    if idealH * idealW > Float(maxTokens) {
        idealH = (Float(maxTokens) / ratio).squareRoot()
        idealW = idealH * ratio
    }

    let hOptions = Set([Int(idealH.rounded(.down)), Int(idealH.rounded(.up))])
    let wOptions = Set([Int(idealW.rounded(.down)), Int(idealW.rounded(.up))])
    var candidates = [(Int, Int)]()
    for h in hOptions.sorted() {
        for w in wOptions.sorted() where h >= 1 && w >= 1 && h * w <= maxTokens {
            candidates.append((h, w))
        }
    }
    if candidates.isEmpty {
        candidates = [
            (
                max(1, Int(idealH.rounded(.toNearestOrEven))),
                max(1, Int(idealW.rounded(.toNearestOrEven)))
            )
        ]
    }

    let sourceRatio = Float(height) / Float(width)
    let best = candidates.min { lhs, rhs in
        abs(Float(lhs.0) / Float(lhs.1) - sourceRatio)
            < abs(Float(rhs.0) / Float(rhs.1) - sourceRatio)
    }!
    return (best.0 * factor, best.1 * factor)
}

public struct MuseGlimmerProcessor: UserInputProcessor {
    private let config: MuseGlimmerProcessorConfiguration
    private let tokenizer: any Tokenizer

    /// Resolved lazily from the tokenizer where possible; the literals are the
    /// published ids and act as a fallback.
    private static let defaultImageTokenId = 200092
    private static let defaultImageStartTokenId = 200080
    private static let defaultImageEndTokenId = 200081
    private static let defaultVideoTokenId = 200091
    private static let defaultVideoStartTokenId = 200082
    private static let defaultVideoEndTokenId = 200083
    private static let defaultVideoSeparatorTokenId = 200087

    public init(_ config: MuseGlimmerProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    /// Resizes, normalizes and patchifies one image.
    ///
    /// The patch layout is `(temporal, channels, patchH, patchW)` inside each
    /// token and the tokens themselves are in plain raster order — both differ
    /// from `QwenVL.patchify`, and both matter because the vision tower does its
    /// own 2×2 merge grouping downstream.
    public func preprocess(image: CIImage, processing: UserInput.Processing?) throws -> (
        MLXArray, THW
    ) {
        let imageConfig = config.imageProcessor
        let processing = processing ?? UserInput.Processing()
        let size = targetSize(
            image, factor: imageConfig.patchSize * imageConfig.mergeSize,
            tokenLimit: imageConfig.maxImageTokens, processing: processing)
        let pixels = MediaProcessing.asMLXArray(
            normalizedImage(
                image, size: size, mean: imageConfig.imageMeanTuple,
                std: imageConfig.imageStdTuple, processing: processing))
        let gridH = pixels.dim(2) / imageConfig.patchSize
        let gridW = pixels.dim(3) / imageConfig.patchSize
        let patches = museGlimmerPatchify(
            pixels, gridH: gridH, gridW: gridW, patchSize: imageConfig.patchSize,
            temporalPatchSize: imageConfig.temporalPatchSize)

        return (patches, THW(1, gridH, gridW))
    }

    /// The grid-aligned size for a source image, under the token budget.
    private func targetSize(
        _ image: CIImage, factor: Int, tokenLimit: Int, processing: UserInput.Processing
    ) -> CGSize {
        // The token budget dominates latency, because each merged token becomes a
        // prompt token that has to be prefilled through the full text stack — an
        // image at the default 4096 can cost tens of seconds before the first
        // output token. `maxPixels` is the documented per-call hook for exactly
        // this, and one merged token covers `factor * factor` pixels, so the two
        // budgets convert directly.
        var maxTokens = tokenLimit
        if let maxPixels = processing.maxPixels {
            maxTokens = min(maxTokens, max(1, maxPixels / (factor * factor)))
        }

        // A caller-supplied `resize` bounds the source rather than replacing the
        // target: an off-grid size would break patch/merge alignment and the token
        // count, but silently ignoring the request would leave a caller no way to
        // trade resolution for latency.
        var sourceHeight = Int(image.extent.height.rounded())
        var sourceWidth = Int(image.extent.width.rounded())
        if let resize = processing.resize, resize.width > 0, resize.height > 0 {
            sourceHeight = min(sourceHeight, Int(resize.height.rounded()))
            sourceWidth = min(sourceWidth, Int(resize.width.rounded()))
        }

        let (targetHeight, targetWidth) = museSmartResize(
            height: sourceHeight,
            width: sourceWidth,
            factor: factor,
            maxTokens: maxTokens
        )
        return CGSize(width: targetWidth, height: targetHeight)
    }

    private func normalizedImage(
        _ image: CIImage, size targetSize: CGSize, mean: (CGFloat, CGFloat, CGFloat),
        std: (CGFloat, CGFloat, CGFloat), processing: UserInput.Processing
    ) -> CIImage {
        var userProcessing = processing

        // Hand `MediaProcessing.apply` the grid-aligned size, so any resize it
        // performs matches what the patchifier below assumes.
        userProcessing.resize = targetSize

        let processed = MediaProcessing.apply(image, processing: userProcessing)
        let srgb = MediaProcessing.inSRGBToneCurveSpace(processed)
        // The reference resamples with PIL's LANCZOS.
        let resized = MediaProcessing.resampleLanczos(srgb, to: targetSize)
        return MediaProcessing.normalize(resized, mean: mean, std: std)
    }

    /// Samples, resizes and patchifies one clip. Returns the start time of each temporal group.
    private func preprocess(
        video: UserInput.Video,
        config videoConfig: MuseGlimmerProcessorConfiguration.VideoProcessor,
        processing: UserInput.Processing
    ) async throws -> (MLXArray, THW, [Double]) {
        // The patch sizes belong to the tower, so the image processor's values apply here too.
        let (patchSize, temporal) = (
            config.imageProcessor.patchSize, config.imageProcessor.temporalPatchSize
        )
        guard let poolSide = museVideoPoolSide(videoConfig.videoCompressionRatio),
            videoConfig.fps > 0, videoConfig.numFrames > 0,
            processing.video.targetFramesPerSecond.map({ $0.isFinite && $0 > 0 }) ?? true
        else { throw VLMError.processing("Invalid Muse Glimmer video sampling") }

        let mean = videoConfig.imageMean
        let std = videoConfig.imageStd
        var size: CGSize?
        let (patches, grid, timestamps) = try await MediaProcessing.asPatchedSequence(
            video, processing: processing.video,
            targetFPS: { duration in
                // Whole groups of frames, as in the reference.
                let seconds = max(duration.seconds, 0.001)
                let groups = max(1, Int(seconds * videoConfig.fps) / temporal)
                return Double(groups * temporal) / seconds
            },
            maxFrames: videoConfig.numFrames, temporalPatchSize: temporal,
            frameProcessing: { frame, _ in
                let image = try frame.image.asCIImage()
                // Every frame of a clip uses the first frame's grid.
                let factor = patchSize * config.imageProcessor.mergeSize * poolSide
                let target =
                    size
                    ?? targetSize(
                        image, factor: factor, tokenLimit: videoConfig.maxVideoFrameTokens,
                        processing: processing)
                size = target
                return VideoFrame(
                    image: .ciImage(
                        normalizedImage(
                            image, size: target, mean: (mean[0], mean[1], mean[2]),
                            std: (std[0], std[1], std[2]), processing: processing)),
                    timeStamp: frame.timeStamp)
            },
            patchify: { frames in
                let (gridH, gridW) = (frames[0].dim(2) / patchSize, frames[0].dim(3) / patchSize)
                let patches = museGlimmerPatchify(
                    frames: frames, gridH: gridH, gridW: gridW, patchSize: patchSize,
                    temporalPatchSize: temporal)
                return (patches, THW(1, gridH, gridW))
            })
        let times = stride(from: 0, to: timestamps.count, by: temporal).map {
            timestamps[$0].seconds
        }
        return (patches, grid, times)
    }

    private func tokenId(_ token: String, default fallback: Int) -> Int {
        tokenizer.convertTokenToId(token) ?? fallback
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        // Reject video for a checkpoint without a video processor, so that a rendered
        // `<|video|>` placeholder cannot reach the model without features.
        guard input.videos.isEmpty || config.videoProcessor != nil else {
            throw VLMError.processing("This Muse Glimmer model does not support video")
        }

        let messages = Qwen2VLMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)

        guard !input.images.isEmpty || !input.videos.isEmpty else {
            // No attention mask: a batch of one has nothing to pad, the language model never
            // reads `LMInput.text.mask` (its layer masks come from the KV caches), and a
            // non-nil mask makes `ChatSession` treat the turn as non-resumable, vetoing
            // prompt-cache reuse and re-prefilling the conversation on every agentic turn.
            let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
            return LMInput(text: .init(tokens: promptArray))
        }

        let processed = try input.images.map {
            try preprocess(image: $0.asCIImage(), processing: input.processing)
        }
        let frames = processed.map { $0.1 }
        var videos = [(MLXArray, THW, [Double])]()
        if let videoConfig = config.videoProcessor {
            for video in input.videos {
                videos.append(
                    try await preprocess(
                        video: video, config: videoConfig, processing: input.processing))
            }
        }

        // The template emits one `<|patch|>` per image; expand each into
        // `<|image_start|>`, one `<|patch|>` per merged token, `<|image_end|>`.
        let imageTokenId = tokenId("<|patch|>", default: Self.defaultImageTokenId)
        let imageStartTokenId = tokenId(
            "<|image_start|>", default: Self.defaultImageStartTokenId)
        let imageEndTokenId = tokenId("<|image_end|>", default: Self.defaultImageEndTokenId)
        let mergeLength = config.imageProcessor.mergeSize * config.imageProcessor.mergeSize

        let videoTokenId = tokenId("<|video|>", default: Self.defaultVideoTokenId)

        var expanded = [Int]()
        var imageIndex = 0
        var videoIndex = 0
        for token in promptTokens {
            if token == videoTokenId, !videos.isEmpty {
                guard videoIndex < videos.count else {
                    throw VLMError.processing(
                        "More video placeholders in the prompt than videos supplied")
                }
                let (_, grid, times) = videos[videoIndex]
                expanded += videoTokens(grid: grid, times: times, videoTokenId: videoTokenId)
                videoIndex += 1
                continue
            }
            guard token == imageTokenId else {
                expanded.append(token)
                continue
            }
            guard imageIndex < frames.count else {
                throw VLMError.processing(
                    "More image placeholders in the prompt than images supplied")
            }
            let count = frames[imageIndex].product / mergeLength
            expanded.append(imageStartTokenId)
            expanded.append(contentsOf: Array(repeating: imageTokenId, count: count))
            expanded.append(imageEndTokenId)
            imageIndex += 1
        }
        guard imageIndex == frames.count else {
            throw VLMError.processing(
                "Prompt has \(imageIndex) image placeholders but \(frames.count) images were "
                    + "supplied")
        }
        guard videoIndex == videos.count else {
            throw VLMError.processing(
                "Prompt has \(videoIndex) video placeholders but \(videos.count) videos were "
                    + "supplied")
        }
        promptTokens = expanded

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        let videoPixels =
            videos.isEmpty ? nil : try await MediaProcessing.joinedClips(videos.map { $0.0 })
        return LMInput(
            text: .init(tokens: promptArray),
            image: processed.isEmpty
                ? nil : .init(pixels: concatenated(processed.map { $0.0 }), frames: frames),
            video: videoPixels.map { .init(pixels: $0, frames: videos.map { $0.1 }) })
    }

    /// `<|vid_start|>`, then a time label and the tokens of each group, with a separator between
    /// groups and `<|vid_end|>` after the last.
    private func videoTokens(grid: THW, times: [Double], videoTokenId: Int) -> [Int] {
        let side =
            config.videoProcessor.flatMap { museVideoPoolSide($0.videoCompressionRatio) } ?? 1
        let block = config.imageProcessor.mergeSize * side
        let count = (grid.h / block) * (grid.w / block)
        let separator = tokenId(
            "<|vid_frame_separator|>", default: Self.defaultVideoSeparatorTokenId)
        var tokens = [tokenId("<|vid_start|>", default: Self.defaultVideoStartTokenId)]
        for (index, time) in times.enumerated() {
            if index > 0 { tokens.append(separator) }
            let label = String(
                format: "Time: %.1fs", locale: Locale(identifier: "en_US_POSIX"), time)
            tokens += tokenizer.encode(text: label, addSpecialTokens: false)
            tokens += Array(repeating: videoTokenId, count: count)
        }
        tokens.append(tokenId("<|vid_end|>", default: Self.defaultVideoEndTokenId))
        return tokens
    }
}

extension MuseGlimmer: PreparedInputSplitting {

    /// Keep the images whose placeholders fall in the suffix. The vision tower attends
    /// within one image at a time, in windows and in its full-attention layers, so
    /// dropping cached images leaves the rest unchanged. Positions come from the cache
    /// offset, so the suffix continues where the cache ends.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: config.visionConfiguration.mergeSize)
    }
}

extension MuseGlimmer: GroupedImageEncoder {
    package func prepare(
        _ input: LMInput, cache: [KVCache], prefill: PrefillParameters,
        imageFeatures: MLXArray
    ) throws -> PrepareResult {
        try prepare(input, cache: cache, state: nil, prefill: prefill, imageFeatures: imageFeatures)
    }

    package func groupedImageFeatures(_ inputs: [LMInput]) throws -> [Int: MLXArray] {
        let vision = config.visionConfiguration
        let merge = vision.mergeSize
        let columns = vision.patchTemporal * 3 * vision.patchSize * vision.patchSize
        var pixels = [MLXArray]()
        var grid = [THW]()
        var slices = [Int: Range<Int>]()
        // Cap the combined activation footprint. Other images are still
        // admitted in the same step, using their own tower pass.
        let limit = 4096
        var count = 0
        for (index, input) in inputs.enumerated() {
            guard pixels.count < 8, merge > 0, input.video == nil, input.audio == nil,
                let image = input.image, let frames = image.frames, !frames.isEmpty,
                image.pixels.ndim == 2, image.pixels.dim(1) == columns,
                image.pixels.dim(0) <= limit - count, frames.count <= limit,
                frames.allSatisfy({
                    $0.t == 1 && (1 ... limit).contains($0.h)
                        && (1 ... limit).contains($0.w) && $0.h % merge == 0 && $0.w % merge == 0
                }),
                frames.reduce(0, { $0 + $1.h * $1.w }) == image.pixels.dim(0)
            else { continue }
            pixels.append(image.pixels)
            grid.append(contentsOf: frames)
            let start = count / (merge * merge)
            count += image.pixels.dim(0)
            slices[index] = start ..< count / (merge * merge)
        }
        guard pixels.count > 1 else { return [:] }
        // The existing multi-image tower restarts RoPE and both full and
        // window attention at each frame. Pixel shuffle preserves frame order.
        let (tower, adapter, projection) = try self.vision()
        let dtype = tower.patchEmbedder.patchEmbedding.weight.dtype
        let features = tower(concatenated(pixels).asType(dtype), grid: grid)
        eval(features)
        // Preserve each row's projection shape. In particular a one-token
        // image uses a matrix-vector kernel when encoded independently.
        return slices.mapValues { perceptionEmbNorm(projection(adapter(features[$0]))) }
    }
}
