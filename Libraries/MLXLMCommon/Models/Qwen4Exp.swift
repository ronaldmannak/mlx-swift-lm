// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/models/qwen4_exp.py
// The (t, h, w) positions of image prompts follow ml-explore/mlx-lm#2141 (9e1accb7).
//
// Qwen3.8-Flash-Next and Qwen4 MoE: qwen3_next with QSA sparse attention,
// hyper-connections and an n-gram embedding (PLE).
//
// The configuration and backbone live here so that MLXLLM's `Qwen4ExpModel` and
// MLXVLM's `Qwen4MoE` share one implementation.

import Foundation
import MLX
import MLXNN

// MARK: - Configuration

public struct Qwen4ExpConfiguration: Codable, Sendable {
    package var modelType: String
    package var text: Qwen4ExpTextConfiguration
    private let configuredImageTokenId: Int?
    package var imageTokenId: Int { configuredImageTokenId ?? 248_056 }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case text = "text_config"
        case configuredImageTokenId = "image_token_id"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        configuredImageTokenId = try container.decodeIfPresent(
            Int.self, forKey: .configuredImageTokenId)
        // transformers saves a text-only model (`qwen4_moe_text`) without `text_config`.
        self.text =
            try container.decodeIfPresent(Qwen4ExpTextConfiguration.self, forKey: .text)
            ?? Qwen4ExpTextConfiguration(from: decoder)
    }
}

package struct Qwen4ExpTextConfiguration: Codable, Sendable {
    package var hiddenSize: Int
    package var hiddenLayers: Int
    package var attentionHeads: Int
    package var kvHeads: Int
    package var headDim: Int
    package var vocabularySize: Int
    package var rmsNormEps: Float
    package var ropeParameters: [String: StringOrNumber]
    package var eosTokenIds: StringOrNumber
    package var numExperts: Int
    package var numExpertsPerTok: Int
    package var moeIntermediateSize: Int
    package var sharedExpertIntermediateSize: Int
    package var linearNumKeyHeads: Int
    package var linearNumValueHeads: Int
    package var linearKeyHeadDim: Int
    package var linearValueHeadDim: Int
    package var linearConvKernelDim: Int
    package var hcCount: Int
    package var hcLowrank: Int
    package var indexerHeads: Int
    package var indexerKVHeads: Int
    package var indexerHeadDim: Int
    package var indexerBudget: Int
    package var indexerCompressRatio: Int
    package var ngramSize: Int
    package var headsPerNgram: Int
    package var ngramVocabSizeBase: Int
    package var pleEmbedDim: Int
    package var pleLayerIds: [Int]
    // config.json has no `seed`, which the n-gram hash uses.
    package var pleConvKernelSize: Int
    package var seed: Int
    package var layerTypes: [String]
    package var fullAttentionInterval: Int
    package var outputGateType: String
    package var hiddenAct: String
    package var tieWordEmbeddings: Bool

    // Derived from `rope_parameters` and `eos_token_id`.
    package var ropeTheta: Float = 0
    package var partialRotaryFactor: Float = 1
    // The rotary frequencies of the h and w axes in image prompts; t takes the rest.
    package var mropeSection: [Int] = [11, 11, 10]
    package var eosTokenId: Int = 0

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case eosTokenIds = "eos_token_id"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case pleEmbedDim = "ple_embed_dim"
        case pleLayerIds = "ple_layer_ids"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case seed
        case layerTypes = "layer_types"
        case fullAttentionInterval = "full_attention_interval"
        case outputGateType = "output_gate_type"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    package init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeParameters = try c.decode([String: StringOrNumber].self, forKey: .ropeParameters)
        eosTokenIds = try c.decode(StringOrNumber.self, forKey: .eosTokenIds)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decode(
            Int.self, forKey: .sharedExpertIntermediateSize)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        hcCount = try c.decode(Int.self, forKey: .hcCount)
        hcLowrank = try c.decode(Int.self, forKey: .hcLowrank)
        indexerHeads = try c.decode(Int.self, forKey: .indexerHeads)
        indexerKVHeads = try c.decode(Int.self, forKey: .indexerKVHeads)
        indexerHeadDim = try c.decode(Int.self, forKey: .indexerHeadDim)
        indexerBudget = try c.decode(Int.self, forKey: .indexerBudget)
        indexerCompressRatio = try c.decode(Int.self, forKey: .indexerCompressRatio)
        ngramSize = try c.decode(Int.self, forKey: .ngramSize)
        headsPerNgram = try c.decode(Int.self, forKey: .headsPerNgram)
        ngramVocabSizeBase = try c.decode(Int.self, forKey: .ngramVocabSizeBase)
        pleEmbedDim = try c.decode(Int.self, forKey: .pleEmbedDim)
        pleLayerIds = try c.decode([Int].self, forKey: .pleLayerIds)
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        fullAttentionInterval =
            try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? hiddenAct
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false

        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
        if layerTypes.isEmpty {
            let interval = fullAttentionInterval
            layerTypes = (0 ..< hiddenLayers).map {
                ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
            }
        }
        // transformers saves the QSA layers as "indexed_attention".
        layerTypes = layerTypes.map { $0 == "indexed_attention" ? "full_attention" : $0 }

        guard let theta = ropeParameters["rope_theta"]?.asFloat() else {
            throw DecodingError.dataCorruptedError(
                forKey: .ropeParameters, in: c,
                debugDescription: "rope_parameters needs a numeric rope_theta")
        }
        ropeTheta = theta
        partialRotaryFactor = ropeParameters["partial_rotary_factor"]?.asFloat() ?? 1
        if case .ints(let sections) = ropeParameters["mrope_section"] {
            mropeSection = sections
        }

        switch eosTokenIds {
        case .int(let id):
            eosTokenId = id
        case .ints(let ids) where !ids.isEmpty:
            eosTokenId = ids[0]
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .eosTokenIds, in: c,
                debugDescription: "eos_token_id must be an integer or a nonempty integer list")
        }
    }
}

extension Qwen4ExpConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        let args = text
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("qwen4_exp: \(message)")
        }
        guard args.layerTypes.count == args.hiddenLayers else {
            throw invalid(
                "layer_types has \(args.layerTypes.count) entries for \(args.hiddenLayers) layers")
        }
        let kinds = Set(args.layerTypes)
        guard kinds == ["linear_attention", "full_attention"] else {
            throw invalid(
                "layer_types must mix linear_attention and full_attention layers, got \(kinds.sorted())"
            )
        }
        // The PLE state lives in the linear-attention layer cache.
        for id in args.pleLayerIds {
            guard (1 ... args.hiddenLayers).contains(id),
                args.layerTypes[id - 1] == "linear_attention"
            else {
                throw invalid("ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
            }
        }
        guard args.indexerKVHeads == 1 else {
            throw invalid("indexer_kv_heads must be 1, got \(args.indexerKVHeads)")
        }
        guard args.indexerCompressRatio > 0, args.indexerBudget >= args.indexerCompressRatio else {
            throw invalid("indexer_budget must hold at least one indexer_compress_ratio block")
        }
        guard args.ngramSize >= 2, args.headsPerNgram > 0 else {
            throw invalid("ngram_size must be at least 2 and heads_per_ngram positive")
        }
        let ngramHeads = (args.ngramSize - 1) * args.headsPerNgram
        guard args.pleEmbedDim % ngramHeads == 0 else {
            throw invalid("ple_embed_dim must divide into \(ngramHeads) n-gram heads")
        }
        guard args.mropeSection.count == 3 else {
            throw invalid("rope_parameters.mrope_section must have 3 entries")
        }
    }
}

// MARK: - Norms

/// RMSNorm, optionally per `groupSize` slice; `weight` holds the folded `1 + w`.
private final class Qwen4ExpRMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    let groupSize: Int?

    init(dimensions: Int, groupSize: Int? = nil, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.groupSize = groupSize
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let groupSize else {
            return MLXFast.rmsNorm(x, weight: weight, eps: eps)
        }
        let shape = x.shape
        let grouped = x.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: eps).reshaped(shape) * weight
    }
}

/// Gated RMSNorm; the checkpoint stores `weight` as is.
private final class Qwen4ExpRMSNormGated: Module {
    let weight: MLXArray
    let eps: Float
    let sigmoidGate: Bool

    init(dimensions: Int, activation: String, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.sigmoidGate = activation == "sigmoid"
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let out = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        return (sigmoidGate ? sigmoidGated : siluGated)(out, gate)
    }
}

private let sigmoidGated = compile(shapeless: true) { (out: MLXArray, gate: MLXArray) in
    (out * sigmoid(gate.asType(.float32))).asType(out.dtype)
}

private let siluGated = compile(shapeless: true) { (out: MLXArray, gate: MLXArray) in
    (out * silu(gate.asType(.float32))).asType(out.dtype)
}

// MARK: - Rotary positions

/// RoPE at (t, h, w) positions, the axes interleaved (MRoPE).
package final class Qwen4ExpMRoPE {
    let dimensions: Int
    // The position axis of each frequency.
    let axis: MLXArray
    let inverseFrequencies: MLXArray

    package init(dimensions: Int, base: Float, sections: [Int]) {
        self.dimensions = dimensions
        var axis = [Int32](repeating: 0, count: dimensions / 2)
        for a in 1 ... 2 {
            for i in stride(from: a, to: Swift.min(3 * sections[a], dimensions / 2), by: 3) {
                axis[i] = Int32(a)
            }
        }
        self.axis = MLXArray(axis)
        let exponents = MLXArray(stride(from: 0, to: dimensions, by: 2)).asType(.float32)
        inverseFrequencies = 1 / pow(MLXArray(base), exponents / Float(dimensions))
    }

    /// `x` is `[B, H, S, D]`, `positions` `[B, S, 3]`.
    package func callAsFunction(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let angles = take(positions, axis, axis: -1).asType(.float32) * inverseFrequencies
        let cosine = expandedDimensions(cos(angles), axis: 1).asType(x.dtype)
        let sine = expandedDimensions(sin(angles), axis: 1).asType(x.dtype)
        let half = dimensions / 2
        let x1 = x[.ellipsis, ..<half]
        let x2 = x[.ellipsis, half ..< dimensions]
        return concatenated(
            [x1 * cosine - x2 * sine, x2 * cosine + x1 * sine, x[.ellipsis, dimensions...]],
            axis: -1)
    }
}

/// The positions the attention layers rotate the new tokens to.
private enum Qwen4ExpRotary {
    /// Text only so far: the cache offset.
    case cacheOffset
    /// The MTP head reads the next token, starting at position one.
    case mtp
    /// Text after an image: 1D RoPE at the cache offset plus each row's shift `[B]`.
    case shifted(MLXArray, positions: MLXArray)
    /// An image prompt: `[B, S, 3]` (t, h, w) positions.
    case positions(MLXArray)

    /// The (t, h, w) positions `[B, S, 3]` the indexer keeps, `nil` for text only.
    var positions: MLXArray? {
        switch self {
        case .cacheOffset, .mtp: nil
        case .shifted(_, let positions), .positions(let positions): positions
        }
    }
}

private final class Qwen4ExpRotaryEmbedding {
    let rope: RoPE
    let mrope: Qwen4ExpMRoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        let dimensions = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: dimensions, base: args.ropeTheta)
        mrope = Qwen4ExpMRoPE(
            dimensions: dimensions, base: args.ropeTheta, sections: args.mropeSection)
    }

    func callAsFunction(_ x: MLXArray, _ rotary: Qwen4ExpRotary, offset: RoPEOffset?) -> MLXArray {
        switch rotary {
        case .cacheOffset: applyRotaryPosition(rope, to: x, offset: offset)
        case .mtp:
            switch offset {
            case .batch(let offsets): rope(x, offset: offsets + 1)
            case .scalar(let offset): rope(x, offset: offset + 1)
            case nil: rope(x, offset: 1)
            }
        case .shifted(let shift, _):
            switch offset {
            case .batch(let offsets): rope(x, offset: offsets + shift)
            case .scalar(let offset): rope(x, offset: MLXArray(Int32(offset)) + shift)
            case nil: rope(x, offset: shift)
            }
        case .positions(let positions): mrope(x, positions: positions)
        }
    }
}

// MARK: - Fused projections

/// Several quantized projections of one input as one matmul.
///
/// The source modules become views of the fused storage, so the checkpoint topology and the
/// memory stay the same. A replaced source module, such as a LoRA adapter, turns the fusion
/// off until the model is prepared again; owners call ``invalidate()`` when their weights
/// are updated in place.
final class Qwen4ExpFusedProjection {
    private var fused: QuantizedLinear?
    private var views: [QuantizedLinear] = []
    private var sizes: [Int] = []

    /// Fuse `linears` and install the views with `install`.
    func prepare(_ linears: [Linear], install: ([Linear]) throws -> Void) throws {
        if isReady(linears) { return }
        invalidate()
        guard let projection = fuseQuantizedLinearProjections(linears) else { return }
        try install(projection.sourceViews)
        views = projection.sourceViews
        sizes = views.map { $0.weight.dim(0) }
        fused = projection.fused
    }

    func invalidate() {
        fused = nil
        views = []
    }

    /// Whether the fusion is prepared and `linears` are still its views.
    func isReady(_ linears: [Linear]) -> Bool {
        fused != nil && linears.count == views.count
            && zip(linears, views).allSatisfy { $0 === $1 }
    }

    /// The fused module, for the state of a compiled trace.
    var modules: [Module] { fused.map { [$0] } ?? [] }

    /// The outputs of `linears` for `x`, or `nil` when the fusion does not apply.
    ///
    /// Only for fewer than 6 rows, as in decoding: mlx then runs every projection through
    /// the same matrix-vector kernel, so the outputs match the separate projections bit for
    /// bit. Its matrix kernels pick their tiling by output size, which changes the rounding.
    func callAsFunction(_ x: MLXArray, _ linears: [Linear]) -> [MLXArray]? {
        guard let fused, x.size / x.dim(-1) < 6, isReady(linears) else { return nil }
        return split(fused(x))
    }

    /// Reuse the prepared input weights only when every view uses the same Q4 reduction.
    func verify(_ x: MLXArray, _ linears: [Linear]) -> [MLXArray] {
        if Qwen4Verification.chatQ4, let fused, isReady(linears),
            sizes.allSatisfy({ $0 > 0 && $0.isMultiple(of: 8) }),
            let projected = sharedVerificationProjection(fused, x, bits: 4)
        {
            return split(projected)
        }
        return linears.map { qwen4Projection($0, x, decodeOrder: true) }
    }

    private func split(_ projected: MLXArray) -> [MLXArray] {
        var start = 0
        return sizes.map { size in
            defer { start += size }
            return projected[.ellipsis, start ..< (start + size)]
        }
    }
}

// MARK: - QSA sparse attention

/// The raw indexer keys of one attention layer, and the pooled keys of their complete blocks.
///
/// Cache policy skips it: KV quantization and capacity would break the block indices,
/// and the Python model never quantizes these layers' caches. The pooled blocks are not
/// saved: they are rebuilt from the raw keys. After an image, the cache also keeps the
/// (t, h, w) position of every token, which the blocks rotate to and text continues from.
final class Qwen4ExpIndexerKeyCache: BaseKVCache, GrowingAuxiliaryKVCache {
    var estimatedGrowth: (bytesPerToken: Int, fixedBytes: Int) { (bytesPerToken, 0) }

    override class var serializedClassName: String? { "MLXLLM.Qwen4ExpIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(Qwen4ExpIndexerKeyCache.self)
    }()

    static func register() {
        _ = registration
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard metaState == [""], state.count <= 2,
            state.count < 2 || state[1].ndim == 3 && state[1].dim(1) == state[0].dim(1)
        else {
            throw CorruptState()
        }
        let cache = Qwen4ExpIndexerKeyCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Corrupt prompt cache: Qwen4ExpIndexerKeyCache holds keys and optional positions."
        }
    }

    // Frozen handles are never subscript-assigned. Mutable arrays start at the split.
    private var prefixKeys: MLXArray?
    private var prefixPooled: MLXArray?
    private final class BankIdentity {
        let sourceType: DType
        init(_ sourceType: DType) { self.sourceType = sourceType }
    }
    private var bankIdentity: BankIdentity?

    // Only a widened BF16 bank can be read as BF16 without rounding again.
    fileprivate var hasWidenedBF16Prefix: Bool {
        bankIdentity?.sourceType == .bfloat16 && prefixPooled?.dtype == .float32 && !hasPositions
    }

    /// Views can be trimmed independently. Match both origin and visible extent.
    fileprivate func commonBank(
        with rows: [Qwen4ExpIndexerKeyCache], ratio: Int
    ) -> MLXArray? {
        guard let bankIdentity, let bank = prefixPooled, bank.dtype == .float32,
            rows.allSatisfy({
                $0.bankIdentity === bankIdentity && $0.pooledRatio == ratio
                    && $0.sharedBlocks == bank.dim(1) && !$0.hasPositions
            })
        else { return nil }
        return bank
    }

    // Slices hold on to the original allocation, even when shortened by trim.
    private var prefixKeyBytes = 0
    private var prefixPooledBytes = 0
    var sharedStorageBytes: Int {
        (prefixKeys == nil ? 0 : prefixKeyBytes) + (prefixPooled == nil ? 0 : prefixPooledBytes)
    }
    // A copied row exposes only its used positions, but a view still holds
    // the original storage until the next write replaces that buffer.
    private var keyBytes = 0
    private var pooledBytes = 0
    private var keys: MLXArray? {
        didSet { keyBytes = keys?.nbytes ?? 0 }
    }
    var keyLayout: MLXArray? { prefixKeys ?? keys }
    var sharedPrefixLength: Int { prefixKeys?.dim(1) ?? 0 }
    var privateStorageBytes: Int { keyBytes + pooledBytes }
    private var sharedBlocks: Int { prefixPooled?.dim(1) ?? 0 }
    // `[B, T, 3]` int32 (t, h, w) positions, from the first image on.
    private var positions: MLXArray?
    private var pooled: MLXArray? {
        didSet { pooledBytes = pooled?.nbytes ?? 0 }
    }
    private var pooledCount = 0
    private var pooledRatio = 1
    private let step = 256

    override init() {
        Self.register()
        super.init()
    }

    /// The probe can be shorter than a block. Account for the pooled history as well.
    var bytesPerToken: Int {
        guard let keys = keyLayout else { return 0 }
        let raw = keys.dim(2) * keys.dtype.size
        // Allow for promotion of the pooled bank to the shared scorer's float32 dtype.
        let block = Swift.max(raw, keys.dim(2) * DType.float32.size)
        return raw + (block + pooledRatio - 1) / pooledRatio + (hasPositions ? 12 : 0)
    }

    /// Snapshot an exact text boundary. Separate MLXArray handles protect both writers.
    func sharedPrefixCopy(widenPooled: Bool = true) -> Qwen4ExpIndexerKeyCache? {
        guard prefixKeys == nil, !hasPositions, offset > 0, let keys,
            keys.ndim == 3, keys.dim(0) == 1, offset <= keys.dim(1)
        else { return nil }
        let row = Qwen4ExpIndexerKeyCache()
        row.prefixKeys = keys[0..., ..<offset, 0...]
        row.prefixKeyBytes = keyBytes
        row.offset = offset
        row.pooledRatio = pooledRatio
        if let pooled, pooledCount > 0 {
            let blocks = pooled[0..., ..<pooledCount, 0...]
            // Share the FP32 operand used by decode. Cached NAX can recover the original BF16 values.
            if widenPooled, blocks.dtype == .float16 || blocks.dtype == .bfloat16 {
                let cast = blocks.asType(.float32)
                row.prefixPooled = cast
                row.prefixPooledBytes = cast.nbytes
            } else {
                row.prefixPooled = blocks
                row.prefixPooledBytes = pooledBytes
            }
            row.bankIdentity = BankIdentity(blocks.dtype)
            row.pooledCount = pooledCount
        }
        return row
    }

    /// Whether the cache keeps token positions: an image has been seen.
    var hasPositions: Bool { positions != nil && offset > 0 }

    /// The (t, h, w) position `[B, 3]` of the last token.
    var lastPosition: MLXArray? {
        guard let positions, offset > 0 else { return nil }
        return positions[0..., offset - 1, 0...]
    }

    /// `buffer` with room for `new` after its first `used` rows.
    private func reserve(
        _ buffer: MLXArray?, used: Int, for new: MLXArray, ratio: Int = 1
    ) -> MLXArray {
        if let buffer, used + new.dim(1) <= buffer.dim(1) {
            return buffer
        }
        // Reserve at most one token step of slack, even in the pooled buffer.
        let step = Swift.max(1, self.step / ratio)
        let steps = (step + new.dim(1) - 1) / step
        let grown = MLXArray.zeros([new.dim(0), steps * step, new.dim(2)], dtype: new.dtype)
        guard var current = buffer else {
            return grown
        }
        if used != current.dim(1) {
            current = current[0..., ..<used, 0...]
        }
        return concatenated([current, grown], axis: 1)
    }

    /// Append `newKeys` `[B, S, D]` and return the writable segment. `newPositions` `[B, S, 3]`
    /// are the new tokens' (t, h, w) positions, required once the cache keeps positions.
    func append(_ newKeys: MLXArray, positions newPositions: MLXArray?) -> MLXArray {
        let previous = offset
        let used = previous - sharedPrefixLength
        keys = reserve(keys, used: used, for: newKeys)
        offset += newKeys.dim(1)
        keys![0..., used ..< (used + newKeys.dim(1)), 0...] = newKeys
        if let newPositions {
            if positions == nil, previous > 0 {
                // Text before the first image sits at its index on every axis.
                let index = broadcast(
                    MLXArray.arange(0, previous, dtype: .int32).reshaped(1, previous, 1),
                    to: [newKeys.dim(0), previous, 3])
                positions = reserve(nil, used: 0, for: index)
                positions![0..., ..<previous, 0...] = index
            }
            positions = reserve(positions, used: previous, for: newPositions)
            positions![0..., previous ..< offset, 0...] = newPositions.asType(.int32)
        } else {
            precondition(positions == nil, "Qwen4ExpIndexerKeyCache needs the token positions")
        }
        return keys![0..., ..<(offset - sharedPrefixLength), 0...]
    }

    /// Only a block straddling the split needs raw keys from both buffers.
    private func rawKeys(_ rows: Range<Int>) -> MLXArray {
        let start = rows.lowerBound
        let end = rows.upperBound
        let split = sharedPrefixLength
        if start >= split {
            return keys![0..., (start - split) ..< (end - split), 0...]
        }
        if end <= split {
            return prefixKeys![0..., rows, 0...]
        }
        return concatenated(
            [prefixKeys![0..., start..., 0...], keys![0..., ..<(end - split), 0...]], axis: 1)
    }

    fileprivate func configurePooling(ratio: Int) {
        if ratio != pooledRatio {
            pooledRatio = ratio
            pooledCount = 0
            prefixPooled = nil
            pooled = nil
        }
    }

    /// Complete blocks in chronological order. The last partial prefix block is
    /// pooled in the private segment once its remaining tokens arrive.
    func pooledSegments(ratio: Int, pool: (MLXArray, Int, MLXArray?) -> MLXArray) -> [MLXArray] {
        configurePooling(ratio: ratio)
        let blockCount = offset / ratio
        if blockCount > pooledCount {
            let first = pooledCount
            let rows = (first * ratio) ..< (blockCount * ratio)
            let starts = positions.map { $0[0..., rows, 0...][0..., .stride(by: ratio), 0...] }
            let new = pool(rawKeys(rows), first, starts)
            let used = first - sharedBlocks
            pooled = reserve(pooled, used: used, for: new, ratio: ratio)
            pooled![0..., used ..< (blockCount - sharedBlocks), 0...] = new
            pooledCount = blockCount
        }
        var result = [MLXArray]()
        if let prefixPooled { result.append(prefixPooled) }
        if let pooled, blockCount > sharedBlocks {
            result.append(pooled[0..., ..<(blockCount - sharedBlocks), 0...])
        }
        precondition(!result.isEmpty, "Qwen4ExpIndexerKeyCache has no complete block")
        return result
    }

    func pooledBlocks(ratio: Int, pool: (MLXArray, Int, MLXArray?) -> MLXArray) -> MLXArray {
        let blocks = pooledSegments(ratio: ratio, pool: pool)
        return blocks.count == 1 ? blocks[0] : concatenated(blocks, axis: 1)
    }

    override func innerState() -> [MLXArray] {
        [prefixKeys, prefixPooled, keys, positions, pooled].compactMap { $0 }
    }

    override var state: [MLXArray] {
        get {
            // Legacy serialization requires one chronological raw history.
            if prefixKeys != nil {
                return [rawKeys(0 ..< offset)]
                    + (positions.map { [$0[0..., ..<offset, 0...]] } ?? [])
            }
            guard let keys else { return [] }
            return [keys, positions].compactMap { buffer in
                buffer.map { offset == $0.dim(1) ? $0 : $0[0..., ..<offset, 0...] }
            }
        }
        set {
            precondition(newValue.count <= 2, "Qwen4ExpIndexerKeyCache state holds two arrays")
            prefixKeys = nil
            prefixPooled = nil
            keys = newValue.first
            positions = newValue.count > 1 ? newValue[1] : nil
            offset = keys?.dim(1) ?? 0
            pooled = nil
            pooledCount = 0
        }
    }

    override var isTrimmable: Bool { true }

    // A block that loses a token is pooled again once it is complete.
    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        pooledCount = Swift.min(pooledCount, offset / pooledRatio)
        if offset < sharedPrefixLength {
            prefixKeys = offset > 0 ? prefixKeys?[0..., ..<offset, 0...] : nil
            keys = nil
            pooled = nil
            if pooledCount < sharedBlocks {
                prefixPooled = pooledCount > 0 ? prefixPooled?[0..., ..<pooledCount, 0...] : nil
            }
            pooledCount = sharedBlocks
        }
        if offset == 0 {
            positions = nil
        }
        return trimmed
    }

    override func copy() -> any KVCache {
        copyRow()
    }

    func copyRow() -> Qwen4ExpIndexerKeyCache {
        let new = Qwen4ExpIndexerKeyCache()
        new.prefixKeys = prefixKeys?[.ellipsis]
        new.bankIdentity = bankIdentity
        new.prefixPooled = prefixPooled?[.ellipsis]
        new.prefixKeyBytes = prefixKeyBytes
        new.prefixPooledBytes = prefixPooledBytes
        new.offset = offset
        new.keys = keys?[0..., ..<(offset - sharedPrefixLength), 0...]
        new.positions = positions?[0..., ..<offset, 0...]
        new.pooled = pooled?[0..., ..<(pooledCount - sharedBlocks), 0...]
        new.keyBytes = keyBytes
        new.pooledBytes = pooledBytes
        new.pooledCount = pooledCount
        new.pooledRatio = pooledRatio
        return new
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("Qwen4ExpIndexerKeyCache stores indexer keys; use append(_:)")
    }
}

/// Select, per query, a budget of compressed key blocks.
private final class Qwen4ExpQSAIndexer: Module {
    let heads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4ExpRMSNorm
    let rotary: Qwen4ExpRotaryEmbedding
    // Block n starts at position n * compress_ratio.
    let blockRope: RoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        heads = args.indexerHeads
        headDim = args.indexerHeadDim
        tokenBudget = args.indexerBudget
        compressRatio = args.indexerCompressRatio
        blockTopK = tokenBudget / compressRatio
        _indexQKProj.wrappedValue = Linear(
            args.hiddenSize, (heads + args.indexerKVHeads) * headDim, bias: false)
        _qLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        rotary = Qwen4ExpRotaryEmbedding(args)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        blockRope = RoPE(dimensions: rotaryDim, base: args.ropeTheta, scale: Float(compressRatio))
        super.init()
    }

    /// Pool raw keys `[B, n * ratio, D]` into `[B, n, D]` blocks, the first being block `first`.
    /// Each block rotates to its first token: `starts` `[B, n, 3]` after an image.
    private func pool(
        _ keys: MLXArray, first: Int, starts: MLXArray?, rotaryPosition: Qwen4ExpRotary
    ) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = kLayerNorm(blocks.asType(.float32).mean(axis: 2).asType(keys.dtype))
        if case .mtp = rotaryPosition {
            // The head groups tokens [1, r], [r+1, 2r], ... . Shift the
            // rotation, leaving physical cache indices and causal masks alone.
            let count = pooled.dim(1)
            let starts = MLXArray.arange(first, first + count, dtype: .int32) * compressRatio + 1
            let offsets = tiled(starts, repetitions: [pooled.dim(0)])
            return rotary.rope(pooled.reshaped(-1, 1, headDim), offset: offsets).reshaped(
                pooled.shape)
        }
        guard let starts else {
            return blockRope(pooled, offset: first)
        }
        return rotary.mrope(expandedDimensions(pooled, axis: 1), positions: starts)[0..., 0]
    }

    /// One query per reader. The large operand is identical across rows; only
    /// the short tails need separate pooling and products with ragged lengths.
    private func sharedDecode(
        _ qk: MLXArray, rows: [Qwen4ExpIndexerKeyCache], bank: MLXArray
    ) -> Qwen4ExpSelection {
        let count = rows.count
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(count, 1, heads, headDim)
        let offsets = MLXArray(rows.map { Int32($0.offset) })
        let queries = rotary(
            qLayerNorm(q).transposed(0, 2, 1, 3), .cacheOffset, offset: .batch(offsets)
        ).asType(.float32)
        let width = bank.dim(1)
        let products = matmul(
            queries.reshaped(count * heads, headDim), bank.squeezed(axis: 0).transposed())
        let common = maximum(products.reshaped(count, heads, 1, width), 0).sum(axis: 1)
        let r = compressRatio
        let longest = (rows.map(\.offset).max()! + 1) / r - width
        var privateScores = [MLXArray]()
        for (index, row) in rows.enumerated() {
            let range = index ..< index + 1
            _ = row.append(qk[range, 0..., split...], positions: nil)
            let parts = row.pooledSegments(ratio: r) {
                pool($0, first: $1, starts: $2, rotaryPosition: .cacheOffset)
            }
            guard longest > 0 else { continue }
            guard parts.count == 2 else {
                privateScores.append(
                    MLXArray.full([1, 1, longest], values: MLXArray(-Float.infinity)))
                continue
            }
            let keys = expandedDimensions(parts[1].asType(.float32), axis: 1).swappedAxes(-1, -2)
            let scores = maximum(matmul(queries[range], keys), 0).sum(axis: 1)
            let pad = longest - scores.dim(-1)
            privateScores.append(
                pad == 0
                    ? scores
                    : padded(
                        scores, widths: [0, 0, .init((0, pad))], value: MLXArray(-Float.infinity)))
        }

        let scores =
            privateScores.isEmpty
            ? common : concatenated([common, concatenated(privateScores, axis: 0)], axis: -1)
        let top = topBlocks(scores / Float(headDim).squareRoot(), k: blockTopK)
        let ends = offsets.reshaped(count, 1, 1)
        let partial = floorDivide(ends + 1, r)
        let blocks = concatenated([top.asType(.int32), partial], axis: -1)
        let tokens =
            (expandedDimensions(blocks, axis: -1) * Int32(r)
            + MLXArray.arange(0, r, dtype: .int32)).reshaped(count, 1, -1)
        return Qwen4ExpSelection(tokens: minimum(tokens, ends), valid: tokens .<= ends)
    }

    private func topBlocks(_ scores: MLXArray, k: Int) -> MLXArray {
        if Qwen4ServingOptions.current.fastBlockSelection, !training, k == 512,
            scores.dtype == .float32, scores.dim(-1) >= 4096,
            Device.defaultDevice().deviceType == .gpu
        {
            return stopGradient(Qwen4TopBlocks.select(scores))
        }
        return stopGradient(argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k])
    }

    /// Pool and select in each row's logical coordinates. Translate to the padded KV
    /// buffer only after selection, so a short row's first block starts at its first token.
    func batchSelection(
        _ qk: MLXArray, cache: Qwen4ExpBatchIndexerKeyCache, rotary: Qwen4ExpRotary,
        leftPadding: MLXArray
    ) -> Qwen4ExpSelection? {
        let length = qk.dim(1)
        if Qwen4ServingOptions.current.batchedIndexer, !training, length == 1,
            case .cacheOffset = rotary, heads == 4, headDim == 128,
            (2 ... 16).contains(cache.rows.count), Device.defaultDevice().deviceType == .gpu,
            let bank = cache.rows.first?.commonBank(with: cache.rows, ratio: compressRatio),
            bank.dim(1) >= max(4096, blockTopK), bank.dim(1) * cache.rows.count <= 8 << 20
        {
            let selected = sharedDecode(qk, rows: cache.rows, bank: bank)
            return Qwen4ExpSelection(
                tokens: selected.tokens + leftPadding.reshaped(-1, 1, 1), valid: selected.valid)
        }
        let selections = cache.rows.enumerated().map { row, keys in
            let range = row ..< row + 1
            let position: Qwen4ExpRotary
            switch rotary {
            case .cacheOffset, .mtp:
                position = rotary
            case .shifted(let shifts, let positions):
                position =
                    keys.hasPositions
                    ? .shifted(shifts[range], positions: positions[range]) : .cacheOffset
            case .positions(let positions):
                position = .positions(positions[range])
            }
            return self(qk[range], cache: keys, rotary: position)
        }
        guard selections.contains(where: { $0 != nil }) else { return nil }

        // Dense rows take their whole causal prefix. Pad each list of indices to the
        // same width, with invalid entries, for a single batched attention call.
        let widths = zip(selections, cache.rows).map { selection, keys in
            selection?.tokens.dim(2) ?? keys.offset
        }
        let width = widths.max()!
        var indices = [MLXArray]()
        var valid = [MLXArray]()
        for (row, selection) in selections.enumerated() {
            let tokens: MLXArray
            let keep: MLXArray
            if let selection {
                tokens = selection.tokens
                keep = selection.valid
            } else {
                let end = cache.rows[row].offset
                tokens = broadcast(MLXArray.arange(end, dtype: .int32), to: [1, length, end])
                keep = tokens
                    .<= MLXArray.arange(end - length, end, dtype: .int32)
                    .reshaped(1, length, 1)
            }
            let padding: [IntOrPair] = [0, 0, .init((0, width - widths[row]))]
            indices.append(padded(tokens, widths: padding))
            valid.append(padded(keep, widths: padding))
        }
        return Qwen4ExpSelection(
            tokens: concatenated(indices, axis: 0) + leftPadding.reshaped(-1, 1, 1),
            valid: concatenated(valid, axis: 0))
    }

    /// The key positions each query reads, or `nil` when the causal mask is enough.
    func callAsFunction(
        _ qk: MLXArray, cache: Qwen4ExpIndexerKeyCache?,
        rotary position: Qwen4ExpRotary, decodeOrder: Bool = false
    ) -> Qwen4ExpSelection? {
        let B = qk.dim(0)
        let S = qk.dim(1)
        let r = compressRatio
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(B, S, heads, headDim)
        // One key head (`indexer_kv_heads` is 1).
        let rawK = qk[.ellipsis, split...].reshaped(B, S, headDim)

        let offset = cache?.offset ?? 0
        if let cache {
            cache.configurePooling(ratio: r)
            _ = cache.append(rawK, positions: position.positions)
        }
        let kvLength = offset + S

        // Every visible token fits in the budget: the causal mask is enough.
        if kvLength <= tokenBudget {
            return nil
        }

        // Indexer keys use logical positions, without the attention cache's left padding.
        let blockCount = kvLength / r
        let pooled =
            cache?.pooledSegments(ratio: r) {
                pool($0, first: $1, starts: $2, rotaryPosition: position)
            }
            ?? [
                pool(
                    rawK[0..., ..<(blockCount * r), 0...], first: 0,
                    starts: position.positions.map {
                        $0[0..., ..<(blockCount * r), 0...][0..., .stride(by: r), 0...]
                    }, rotaryPosition: position)
            ]

        let queries = rotary(
            qLayerNorm(q).transposed(0, 2, 1, 3), position, offset: .scalar(offset))

        let prefix = pooled.count == 2 ? pooled[0] : nil
        let nax =
            !training
            && (pooled.count == 1 || (prefix != nil && cache?.hasWidenedBF16Prefix == true))
            && Qwen4ExpSparseAttention.supportsIndexer(
                queries: queries, keys: pooled.last!, ratio: r, prefix: prefix)
        let prefixOnly =
            nax
            && Qwen4ExpSparseAttention.scoresOnlyPrefix(
                keys: pooled.last!, prefix: prefix)
        let blockKeys: [MLXArray]
        if nax {
            // Widen just the private tail once for all slices. Never copy the shared bank.
            blockKeys = prefix.map { [$0, pooled[1].asType(.float32)] } ?? pooled
            #if QWEN4_CACHE_BENCH
            if let prefix {
                let marker = prefixOnly ? "QWEN4_CACHE_NAX_SHORT" : "QWEN4_CACHE_NAX"
                print(marker, prefix.dim(1), pooled[1].dim(1), S)
            }
            #endif
        } else {
            blockKeys = pooled.map {
                expandedDimensions($0.asType(.float32), axis: 1).swappedAxes(-1, -2)
            }
        }
        // Preserve the original slice shapes for MLX's private matmul.
        let planes = nax && !prefixOnly ? 1 : heads
        let rows = Swift.max(1, (128 << 20) / (B * planes * blockCount * 4))
        if !training && rows < S {
            let parts = stride(from: 0, to: S, by: rows).map { start in
                select(
                    queries[0..., 0..., start ..< Swift.min(S, start + rows), 0...],
                    blockKeys: blockKeys, offset: offset + start, kvLength: kvLength, nax: nax)
            }
            return Qwen4ExpSelection(
                tokens: concatenated(parts.map(\.tokens), axis: 1),
                valid: concatenated(parts.map(\.valid), axis: 1))
        }
        return select(
            queries, blockKeys: blockKeys, offset: offset, kvLength: kvLength, nax: nax,
            decodeOrder: decodeOrder)
    }

    private func select(
        _ queries: MLXArray, blockKeys: [MLXArray], offset: Int, kvLength: Int, nax: Bool,
        decodeOrder: Bool = false
    ) -> Qwen4ExpSelection {
        let B = queries.dim(0)
        let S = queries.dim(2)
        let r = compressRatio
        let blockCount = kvLength / r
        let queryPositions = MLXArray(Int32(offset)) + MLXArray.arange(0, S, dtype: .int32)
        let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), r)
        let k = Swift.min(blockTopK, blockCount)
        let top: MLXArray
        let picked: MLXArray
        if nax {
            let scores = Qwen4ExpSparseAttention.indexerScores(
                queries: queries, keys: blockKeys.last!, offset: offset,
                prefix: blockKeys.count == 2 ? blockKeys[0] : nil)
            top = topBlocks(scores, k: k)
            picked = (top.asType(.int32) .< expandedDimensions(completeBlocks, axis: 1))
        } else if decodeOrder && blockKeys.count == 1 {
            // A batch of matrix-vector products keeps the single-query reduction.
            // Partition queries together only when they see the same key count.
            let vectors = queries.asType(.float32).transposed(2, 1, 3, 0)
            let dots = matmul(blockKeys[0].swappedAxes(-1, -2), vectors)
            let scores =
                maximum(dots, 0).sum(axis: 1).transposed(2, 0, 1) / Float(headDim).squareRoot()
            var picks = [MLXArray]()
            var i = 0
            while i < S {
                let count = (offset + i + 1) / r
                let end = Swift.min(S, (count + 1) * r - offset - 1)
                picks.append(topBlocks(scores[0..., i ..< end, ..<count], k: k))
                i = end
            }
            top = concatenated(picks, axis: 1)
            picked = MLXArray.ones(top.shape, dtype: .bool)
        } else {
            // Concatenate scores, never the bank of pooled keys. Top-k spans both segments.
            let q = queries.asType(.float32)
            let parts = blockKeys.map { maximum(matmul(q, $0), 0).sum(axis: 1) }
            var scores =
                (parts.count == 1 ? parts[0] : concatenated(parts, axis: -1))
                / Float(headDim).squareRoot()
            let visible = broadcast(
                MLXArray.arange(0, blockCount, dtype: .int32)
                    .< expandedDimensions(completeBlocks, axis: 1),
                to: [B, S, blockCount])
            scores = MLX.where(visible, scores, MLXArray(-Float.infinity))
            top = topBlocks(scores, k: k)
            picked = takeAlong(visible, top, axis: -1)
        }

        // The picked blocks, then each query's own partial block (the reference's `tail`):
        // its positions up to the query.
        let blocks = concatenated(
            [
                top.asType(.int32),
                broadcast(expandedDimensions(completeBlocks, axis: 1), to: [B, S, 1]),
            ],
            axis: -1)
        let tokens =
            (expandedDimensions(blocks, axis: -1) * Int32(r) + MLXArray.arange(0, r, dtype: .int32))
            .reshaped(B, S, -1)
        let queryColumns = expandedDimensions(queryPositions, axis: 1)
        let blockPicked = concatenated([picked, MLXArray.ones([B, S, 1], dtype: .bool)], axis: -1)
        let valid = repeated(blockPicked, count: r, axis: -1) .&& (tokens .<= queryColumns)
        // The own block can run past the keys: those positions are masked.
        return Qwen4ExpSelection(
            tokens: minimum(tokens, Int32(kvLength - 1)), valid: stopGradient(valid))
    }
}

/// The key positions `[B, S, K]` each query reads, and which of them are valid.
private struct Qwen4ExpSelection {
    let tokens: MLXArray
    let valid: MLXArray

    /// The selection as a boolean mask `[B, 1, S, keys]`.
    func mask(keys: Int) -> MLXArray {
        let columns = MLX.where(valid, tokens, MLXArray(Int32(keys)))
        let keep = putAlong(
            MLXArray.zeros([tokens.dim(0), tokens.dim(1), keys + 1], dtype: .bool), columns,
            values: broadcast(MLXArray(true), to: columns.shape), axis: -1)
        return expandedDimensions(keep[.ellipsis, ..<keys], axis: 1)
    }
}

private final class Qwen4ExpAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    // q_proj also carries the output gate.
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4ExpQSAIndexer
    let rotary: Qwen4ExpRotaryEmbedding

    init(_ args: Qwen4ExpTextConfiguration) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        headDim = args.headDim
        scale = pow(Float(headDim), -0.5)
        let d = args.hiddenSize
        _qProj.wrappedValue = Linear(d, heads * headDim * 2, bias: false)
        _kProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, d, bias: false)
        _qNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpQSAIndexer(args)
        rotary = Qwen4ExpRotaryEmbedding(args)
        super.init()
    }

    private var projections: [Linear] { [qProj, kProj, vProj, indexer.indexQKProj] }
    private let inputProjection = Qwen4ExpFusedProjection()

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { inputProjection.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { inputProjection.isReady(projections) }
    var fusedModules: [Module] { inputProjection.modules }

    func prepareFusedProjection() throws {
        try inputProjection.prepare(projections) { views in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(views[0]), "k_proj": .value(views[1]),
                    "v_proj": .value(views[2]),
                ]), verify: [])
            try indexer.update(
                modules: ModuleChildren(values: ["index_qk_proj": .value(views[3])]),
                verify: [])
        }
    }

    /// Each row reads logical token indices regardless of the other rows' lengths.
    /// Decode still runs one SDPA over the gathered selections, as in the padded batch.
    private func splitAttention(
        _ rows: [Qwen4SplitKV], queries: MLXArray, keys: MLXArray, values: MLXArray,
        selection: Qwen4ExpSelection?
    ) -> MLXArray {
        let length = queries.dim(2)
        let metal =
            !training
            && Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: headDim, dtype: queries.dtype)
        let tails = rows.enumerated().map { i, row in
            row.tail.update(keys: keys[i ..< i + 1], values: values[i ..< i + 1])
        }
        if length == 1, let selection {
            let canGather =
                !training && Device.defaultDevice().deviceType == .gpu
                && Qwen4ExpSparseAttention.defaultVariant != nil
            let gathered = rows.enumerated().map { i, row -> (MLXArray, MLXArray) in
                let indices = selection.tokens[i]
                if canGather, let prefix = row.prefix {
                    return Qwen4ExpSparseAttention.gather(
                        prefixKeys: prefix.unbatchedKeys, prefixValues: prefix.unbatchedValues,
                        keys: tails[i].0.squeezed(axis: 0), values: tails[i].1.squeezed(axis: 0),
                        indices: indices)
                }
                let (k, v) = row.currentKeyValues()!
                let picks = expandedDimensions(indices, axis: -1)
                return (
                    takeAlong(k.squeezed(axis: 0), picks, axis: 1),
                    takeAlong(v.squeezed(axis: 0), picks, axis: 1)
                )
            }
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: stacked(gathered.map { $0.0 }),
                values: stacked(gathered.map { $0.1 }), scale: scale,
                mask: .array(expandedDimensions(selection.valid, axis: 1)))
        }
        return stacked(
            rows.enumerated().map { i, row in
                if metal, let selection, let prefix = row.prefix {
                    let indices = MLX.where(selection.valid[i], selection.tokens[i], Int32(-1))
                    return Qwen4ExpSparseAttention.attention(
                        queries: queries[i], prefixKeys: prefix.unbatchedKeys,
                        prefixValues: prefix.unbatchedValues,
                        keys: tails[i].0.squeezed(axis: 0), values: tails[i].1.squeezed(axis: 0),
                        indices: indices, scale: scale)
                }
                let (k, v) = row.currentKeyValues()!
                var mask: MLXFast.ScaledDotProductAttentionMaskMode = length == 1 ? .none : .causal
                if let selection {
                    let picks = Qwen4ExpSelection(
                        tokens: selection.tokens[i ..< i + 1], valid: selection.valid[i ..< i + 1])
                    mask = .array(picks.mask(keys: row.offset))
                }
                return MLXFast.scaledDotProductAttention(
                    queries: queries[i ..< i + 1], keys: k, values: v, scale: scale, mask: mask)[0]
            })
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        rotary position: Qwen4ExpRotary, decodeOrder: Bool = false
    ) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        // `cache` holds the attention keys and values, then the indexer keys.
        let kvCache = cache?[0]

        // A round can cross the boundary between dense and sparse attention.
        // Keep the original per-query key sets when the two layouts differ.
        if decodeOrder, let kvCache, kvCache.offset < indexer.tokenBudget,
            kvCache.offset + S > indexer.tokenBudget
        {
            return concatenated(
                (0 ..< S).map { i in
                    self(x[0..., i ..< (i + 1), 0...], mask: .none, cache: cache, rotary: position)
                }, axis: 1)
        }
        let projected =
            decodeOrder
            ? inputProjection.verify(x, projections)
            : inputProjection(x, projections)
        let qSplit = (projected?[0] ?? qProj(x)).reshaped(B, S, heads, -1)
            .split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, S, -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        var keys = kNorm((projected?[1] ?? kProj(x)).reshaped(B, S, kvHeads, -1))
            .transposed(0, 2, 1, 3)
        let values = (projected?[2] ?? vProj(x)).reshaped(B, S, kvHeads, -1)
            .transposed(0, 2, 1, 3)

        let offset = kvCache?.ropeOffset
        queries = rotary(queries, position, offset: offset)
        keys = rotary(keys, position, offset: offset)

        let qk = projected?[3] ?? indexer.indexQKProj(x)
        let selection: Qwen4ExpSelection?
        if let batch = cache?[1] as? Qwen4ExpBatchIndexerKeyCache {
            let padding: MLXArray
            if let cache = kvCache as? BatchKVCache {
                padding = cache.leftPadding
            } else if kvCache is Qwen4SplitBatch {
                padding = MLXArray.zeros([B], dtype: .int32)
            } else if let cache = kvCache as? BatchQuantizedKVCache {
                padding = cache.leftPadding
            } else {
                preconditionFailure("Qwen4 batched indexer requires a batched attention cache")
            }
            selection = indexer.batchSelection(
                qk, cache: batch, rotary: position, leftPadding: padding)
        } else {
            let keys = cache?[1] as? Qwen4ExpIndexerKeyCache
            precondition(cache == nil || keys != nil, "Qwen4 requires an indexer key cache")
            selection = indexer(qk, cache: keys, rotary: position, decodeOrder: decodeOrder)
        }
        let output: MLXArray
        if decodeOrder, let selection, let kvCache {
            let (k, v) = kvCache.update(keys: keys, values: values)
            let rows = selection.tokens.reshaped(S, 1, -1, 1)
            output = MLXFast.scaledDotProductAttention(
                queries: queries.swappedAxes(0, 2), keys: takeAlong(k, rows, axis: 2),
                values: takeAlong(v, rows, axis: 2), scale: scale,
                mask: .array(selection.valid.reshaped(S, 1, 1, -1))
            ).swappedAxes(0, 2)
        } else if decodeOrder, let kvCache {
            // Padding the dense key dimension changes SDPA reductions. Build all
            // queries in one graph over views of the same block write.
            let (k, v) = kvCache.update(keys: keys, values: values)
            let rows = (0 ..< S).map { i in
                let end = k.dim(2) - S + i + 1
                return MLXFast.scaledDotProductAttention(
                    queries: queries[0..., 0..., i ..< (i + 1), 0...],
                    keys: k[0..., 0..., ..<end, 0...], values: v[0..., 0..., ..<end, 0...],
                    scale: scale, mask: .none)
            }
            output = concatenated(rows, axis: 2)
        } else if let row = kvCache as? Qwen4SplitKV {
            output = splitAttention(
                [row], queries: queries, keys: keys, values: values,
                selection: selection)
        } else if let batch = kvCache as? Qwen4SplitBatch, S == 1, let selection,
            !training, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpSparseAttention.defaultVariant != nil, let common = batch.commonPrefixBatch()
        {
            let (k, v) = common.tails.update(keys: keys, values: values)
            let (pickedK, pickedV) = Qwen4ExpSparseAttention.gatherBatch(
                prefixKeys: common.prefix.keys, prefixValues: common.prefix.values,
                keys: k, values: v, indices: selection.tokens, leftPadding: common.tails.leftPadding
            )
            output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: pickedK, values: pickedV, scale: scale,
                mask: .array(expandedDimensions(selection.valid, axis: 1)))
        } else if let batch = kvCache as? Qwen4SplitBatch {
            output = splitAttention(
                batch.rows, queries: queries, keys: keys, values: values,
                selection: selection)
        } else if let selection, let kvCache,
            (S == 1 && type(of: kvCache) == KVCacheSimple.self) || kvCache is BatchKVCache
        {
            let (cachedKeys, cachedValues) = kvCache.update(keys: keys, values: values)
            if S == 1 {
                // Decode reads only the selected keys.
                let rows = expandedDimensions(selection.tokens, axis: -1)
                output = MLXFast.scaledDotProductAttention(
                    queries: queries, keys: takeAlong(cachedKeys, rows, axis: 2),
                    values: takeAlong(cachedValues, rows, axis: 2), scale: scale,
                    mask: .array(expandedDimensions(selection.valid, axis: 1)))
            } else {
                // The physical KV width can include padding shared by every row.
                output = MLXFast.scaledDotProductAttention(
                    queries: queries, keys: cachedKeys, values: cachedValues, scale: scale,
                    mask: .array(selection.mask(keys: cachedKeys.dim(2))))
            }
        } else if !training, let selection, B == 1, let cache = kvCache as? KVCacheSimple,
            type(of: cache) == KVCacheSimple.self,
            Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: headDim, dtype: queries.dtype)
        {
            // Prefill reads only the selected keys, in one kernel, from the cache buffers.
            _ = cache.update(keys: keys, values: values)
            output = expandedDimensions(
                Qwen4ExpSparseAttention.attention(
                    queries: queries[0], keys: cache.keys!.squeezed(axis: 0),
                    values: cache.values!.squeezed(axis: 0),
                    indices: MLX.where(selection.valid, selection.tokens, Int32(-1))[0],
                    scale: scale, logicalKeyCount: cache.offset),
                axis: 0)
        } else {
            // Selected physical columns already exclude padding and future keys.
            let keyCount = (kvCache?.offset ?? 0) + S
            output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: kvCache, scale: scale,
                mask: selection.map { .array($0.mask(keys: keyCount)) } ?? mask)
        }
        return qwen4Projection(
            oProj, output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate),
            decodeOrder: decodeOrder)
    }
}

// MARK: - Gated DeltaNet

/// The last `n` steps of `x`; a right-padded row ends at its length.
private func keepLast(_ x: MLXArray, n: Int, lengths: MLXArray?) -> MLXArray {
    guard let lengths else {
        // A copy: a slice would keep all of `x` alive in the cache.
        return contiguous(x[0..., (x.dim(1) - n)...])
    }
    var positions =
        clip(lengths, min: 0, max: x.dim(1) - n)[0..., .newAxis]
        + MLXArray.arange(0, n, dtype: .int32)
    if x.ndim == 3 {
        positions = positions[.ellipsis, .newAxis]
    }
    return takeAlong(x, positions, axis: 1)
}

private final class Qwen4ExpGatedDeltaNet: Module {
    let numValueHeads: Int
    let numKeyHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4ExpRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear
    private let inputProjection = Qwen4ExpFusedProjection()

    init(_ args: Qwen4ExpTextConfiguration) {
        numValueHeads = args.linearNumValueHeads
        numKeyHeads = args.linearNumKeyHeads
        keyHeadDim = args.linearKeyHeadDim
        valueHeadDim = args.linearValueHeadDim
        keyDim = keyHeadDim * numKeyHeads
        valueDim = valueHeadDim * numValueHeads
        convKernelSize = args.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        let d = args.hiddenSize

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            padding: 0, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(d, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(d, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(d, numValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(d, numValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([numValueHeads])
        _norm.wrappedValue = Qwen4ExpRMSNormGated(
            dimensions: valueHeadDim, activation: args.outputGateType, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, d, bias: false)
        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { inputProjection.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { inputProjection.isReady([inProjQKV, inProjZ, inProjB, inProjA]) }
    var fusedModules: [Module] { inputProjection.modules }

    func prepareFusedProjection() throws {
        try inputProjection.prepare([inProjQKV, inProjZ, inProjB, inProjA]) { views in
            try update(
                modules: ModuleChildren(values: [
                    "in_proj_qkv": .value(views[0]), "in_proj_z": .value(views[1]),
                    "in_proj_b": .value(views[2]), "in_proj_a": .value(views[3]),
                ]), verify: [])
        }
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: ArraysCache?) -> MLXArray {
        let (out, convState, recurrentState) = forward(
            x, mask: mask, convState: cache?[0], recurrentState: cache?[1],
            lengths: cache?.currentLengths, verification: cache as? Qwen4VerificationCache)
        if let cache {
            cache[0] = convState
            cache[1] = recurrentState
            cache.advance(x.dim(1))
        }
        return out
    }

    /// The states a sequence starts from.
    func initialStates(batch: Int, dtype: DType) -> (conv: MLXArray, recurrent: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numValueHeads, valueHeadDim, keyHeadDim], dtype: .float32)
        )
    }

    /// The output and the new conv and recurrent states, without a cache.
    func forward(
        _ x: MLXArray, mask: MLXArray?, convState: MLXArray?, recurrentState: MLXArray?,
        lengths: MLXArray?, verification: Qwen4VerificationCache? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let S = x.dim(1)
        let projections = [inProjQKV, inProjZ, inProjB, inProjA]
        let projected =
            verification != nil
            ? inputProjection.verify(x, projections)
            : inputProjection(x, projections) ?? projections.map { $0(x) }
        // One token runs the rest of the step in one kernel.
        if S == 1, mask == nil, lengths == nil, !training, let convState, let recurrentState,
            qwen4ExpSupportsGatedDeltaNetDecode(
                qkv: projected[0], convState: convState, state: recurrentState,
                convWeight: conv1d.weight,
                parameters: [projected[1], projected[2], projected[3], aLog, dtBias, norm.weight],
                keyHeads: numKeyHeads, valueHeads: numValueHeads, keyHeadDim: keyHeadDim,
                valueHeadDim: valueHeadDim, sigmoidGate: norm.sigmoidGate,
                allowBatch: Qwen4ServingOptions.current.gdn)
        {
            let (y, newConvState, state) = qwen4ExpGatedDeltaNetDecode(
                qkv: projected[0], z: projected[1], b: projected[2], a: projected[3],
                convState: convState, convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias,
                state: recurrentState, normWeight: norm.weight, keyHeads: numKeyHeads,
                valueHeads: numValueHeads, keyHeadDim: keyHeadDim, valueHeadDim: valueHeadDim,
                normEps: norm.eps)
            return (outProj(y.reshaped(B, S, -1)), newConvState, state)
        }
        var mixedQKV = projected[0]
        let z = projected[1].reshaped(B, S, numValueHeads, valueHeadDim)
        let b = projected[2]
        let a = projected[3]

        let convState = convState ?? initialStates(batch: B, dtype: x.dtype).conv
        if let mask {
            mixedQKV = MLX.where(
                mask[.ellipsis, .newAxis], mixedQKV, MLXArray(0, dtype: mixedQKV.dtype))
        }
        let convInput = concatenated([convState, mixedQKV], axis: 1)
        let newConvState = keepLast(convInput, n: convKernelSize - 1, lengths: lengths)
        let convOut = silu(conv1d(convInput))

        let qkv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = qkv[0].reshaped(B, S, numKeyHeads, keyHeadDim)
        var k = qkv[1].reshaped(B, S, numKeyHeads, keyHeadDim)
        let v = qkv[2].reshaped(B, S, numValueHeads, valueHeadDim)

        // normalize_qk: rmsNorm adds eps to mean(x^2), the reference l2norm to sum(x^2).
        let invScale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 * invScale * invScale
        q =
            MLXArray(invScale * invScale).asType(q.dtype)
            * MLXFast.rmsNorm(q, weight: .mlxNone, eps: qkEps)
        k = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: .mlxNone, eps: qkEps)

        let out: MLXArray
        let state: MLXArray
        if let verification, Qwen4Verification.chatQ4, !training, mask == nil, lengths == nil,
            let result = Qwen4DeltaReplay.run(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, initial: recurrentState)
        {
            (out, state) = (result.output, result.state)
            verification.width = S
            verification.convolution = convInput
            verification.recurrent = result.replay
        } else if let verification {
            // MLX switches to a different reduction above eight positions.
            // Keep one wide target pass, splitting only the recurrent update.
            func update(_ range: Range<Int>, _ initial: MLXArray?) -> (MLXArray, MLXArray) {
                func rows(_ x: MLXArray) -> MLXArray {
                    range.count == S ? x : x[0..., range, .ellipsis]
                }
                return gatedDeltaUpdate(
                    q: rows(q), k: rows(k), v: rows(v), a: rows(a), b: rows(b),
                    aLog: self.aLog, dtBias: self.dtBias, state: initial)
            }
            let split = min(8, S)
            let (first, checkpoint) = update(0 ..< split, recurrentState)
            if S > split {
                let (rest, final) = update(split ..< S, checkpoint)
                out = concatenated([first, rest], axis: 1)
                state = final
            } else {
                (out, state) = (first, checkpoint)
            }
            verification.width = S
            verification.convolution = convInput
            verification.recurrent = { count in
                if count == split { return checkpoint }
                if count > split { return update(split ..< count, checkpoint).1 }
                return update(0 ..< count, recurrentState).1
            }
        } else {
            (out, state) = gatedDeltaUpdate(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
                state: recurrentState, mask: mask, useKernel: !training)
        }
        return (
            qwen4Projection(
                outProj, norm(out, gate: z).reshaped(B, S, -1), decodeOrder: verification != nil),
            newConvState, state
        )
    }
}

// MARK: - MoE

/// All-gather stacks ranks first. Each rank owns consecutive features of every row.
func qwen4JoinedFeatures(_ shards: MLXArray) -> MLXArray {
    shards.movedAxis(source: 0, destination: -2).flattened(start: -2)
}

private func qwen4GatherFeatures(_ local: MLXArray, group: MLXDistributed.Group) -> MLXArray {
    qwen4JoinedFeatures(MLXDistributed.allGather(local.expandedDimensions(axis: 0), group: group))
}

private final class Qwen4ExpMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

private final class Qwen4ExpSparseMoeBlock: Module {
    var routeObserver: ((MLXArray) -> Void)?

    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    let pages: Qwen4ExpertPages.Layer?
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU?
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4ExpMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4ExpTextConfiguration, pages: Qwen4ExpertPages.Layer?) {
        self.pages = pages
        topK = args.numExpertsPerTok
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        if pages == nil {
            _switchMLP.wrappedValue = SwitchGLU(
                inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
                numExperts: args.numExperts)
        }
        _sharedExpert.wrappedValue = Qwen4ExpMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
        super.init()
    }

    private(set) var shardingGroup: MLXDistributed.Group?

    private var outputRows: Range<Int>?

    func shard(group: MLXDistributed.Group) throws {
        guard let switchMLP else { throw Qwen4ExpertPages.invalid("cannot shard streamed experts") }
        // Complete each dot product locally. Summing rounded partials changes later routes.
        let width = try switchMLP.inputDims / group.size
        let start = try group.rank * width
        try shardInPlace(switchMLP, sharding: .allToSharded, group: group)
        outputRows = start ..< start + width
        shardingGroup = group
    }

    func callAsFunction(
        _ x: MLXArray, access: Qwen4ExpertPages.Access, pending: ExpertForward?
    ) -> MLXArray {
        guard !training, x.size == x.dim(-1), shardingGroup == nil, routeObserver == nil,
            let weights = access.traceInputs
        else {
            return forward(x, residual: nil, access: access, forward: pending)
        }
        // Decoding runs as one compiled trace, which merges the elementwise steps.
        let fused = fusionState
        if tracedWithFusion != fused {
            compiledForward.invalidate()
            tracedWithFusion = fused
        }
        return compiledForward(self, [x] + weights)[0]
    }

    private var tracedWithFusion: [Bool]?
    private let compiledForward = CompiledTrace<Qwen4ExpSparseMoeBlock>(
        state: { [$0] + $0.fusedModules }
    ) { block, arguments in
        [block.forward(arguments[0], residual: nil, access: .traced(arguments.dropFirst()))]
    }

    /// With `residual`, the hyper-connection streams `hyper` with the output injected, as
    /// `connection.injectResidual(hyper, forward(x), inject)` gives them.
    func forward(
        _ x: MLXArray,
        residual: (hyper: MLXArray, inject: MLXArray, connection: Qwen4ExpGatedResidual)?,
        access: Qwen4ExpertPages.Access,
        decodeOrder: Bool = false, forward: ExpertForward? = nil,
        profile: Qwen4LayerProfile? = nil
    ) -> MLXArray {
        let projection = training ? gate : router.ready(for: gate) ?? gate
        let logits = qwen4Projection(projection, x.asType(.float32), decodeOrder: decodeOrder)
        let indices: MLXArray
        let topLogits: MLXArray
        let packed: Qwen4ExpBatchRoutes?
        if !training, Qwen4ServingOptions.current.moe, shardingGroup == nil,
            let switchMLP, type(of: switchMLP) == SwitchGLU.self,
            switchMLP.activationProduct != nil,
            switchMLP.upProj is QuantizedSwitchLinear,
            shouldSortExpertRoutes(routeCount: x.dim(0) * topK, quantized: true)
        {
            packed = Qwen4ExpBatchRoutes.pack(logits, k: topK)
        } else {
            packed = nil
        }
        if let packed {
            (indices, topLogits) = (packed.selected, packed.scores)
        } else if !training, Device.defaultDevice().deviceType == .gpu,
            supportsFusedRouterTopK(logits, k: topK)
        {
            (indices, topLogits) = fusedRouterTopK(
                selection: logits, values: logits, k: topK, normalize: false,
                order: .descending)
        } else {
            indices = stopGradient(
                argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
            topLogits = takeAlong(logits, indices, axis: -1)
        }
        routeObserver?(indices)
        profile?.finish("routing", indices, topLogits)
        // Keep the shared expert at its original width so its quantized matmuls round
        // like the whole model. Each rank uses only the rows it combines locally.
        let fullShared: MLXArray
        let sharedGate: MLXArray
        if decodeOrder {
            let gateProj = sharedExpert.gateProj
            let upProj = sharedExpert.upProj
            let pair =
                pages == nil && shardingGroup == nil
                ? pairedQwen4Verification(gateProj, upProj, x) : nil
            let a = pair?.gate ?? qwen4Projection(gateProj, x, decodeOrder: true)
            let b = pair?.up ?? qwen4Projection(upProj, x, decodeOrder: true)
            fullShared = qwen4Projection(sharedExpert.downProj, swiGLU(a, b), decodeOrder: true)
            sharedGate = qwen4Projection(sharedExpertGate, x, decodeOrder: true)
        } else if let projected = sharedProjection(x, sharedProjections) {
            fullShared = sharedExpert.downProj(swiGLU(projected[0], projected[1]))
            sharedGate = projected[2]
        } else {
            fullShared = sharedExpert(x)
            sharedGate = sharedExpertGate(x)
        }

        let shared = outputRows.map { fullShared[.ellipsis, $0] } ?? fullShared
        profile?.finish("shared", shared, sharedGate)
        let sorted: (output: MLXArray, inverseOrder: MLXArray)?
        let routed: MLXArray
        if let pages {
            let result = pages.project(x, indices: indices, forward: forward, access: access)
            routed = result.output
            sorted = result.inverseOrder.map { (routed, $0) }
        } else if let switchMLP, let shardingGroup {
            sorted = nil
            routed = switchMLP(x, indices) { local, _ in
                qwen4GatherFeatures(local, group: shardingGroup)
            }
        } else if decodeOrder, !training, Qwen4Verification.routedQ4,
            let switchMLP, logits.dim(-1) == switchMLP.numExperts,
            let direct = routedQwen4Verification(switchMLP, x, indices: indices)
        {
            sorted = nil
            routed = direct
        } else if let switchMLP {
            if let packed {
                sorted = packed.project(x, using: switchMLP)
            } else if shouldSortExpertRoutes(
                routeCount: indices.size, quantized: switchMLP.upProj is QuantizedSwitchLinear)
            {
                sorted = switchMLP.sortedExpertOutputs(x, indices)
            } else {
                sorted = nil
            }
            routed = sorted?.output ?? switchMLP(x, indices)
        } else {
            preconditionFailure("missing Qwen expert source")
        }
        let order = sorted?.inverseOrder ?? MLXArray.arange(0, indices.size, dtype: .uint32)
        profile?.finish("experts", routed, order)

        // A repair replaces just the routed mixture. Reuse the verified logits,
        // shared expert and residual, including the original arithmetic order.
        func combine(_ routed: MLXArray) -> MLXArray {
            let y: MLXArray
            if !training,
                qwen4ExpSupportsMoECombine(
                    sorted: routed, inverseOrder: order, logits: topLogits, sharedGate: sharedGate,
                    shared: shared)
            {
                if let residual, shardingGroup == nil,
                    qwen4ExpSupportsMoECombineInject(
                        shared: shared, hyper: residual.hyper, inject: residual.inject,
                        streams: residual.connection.hc)
                {
                    return qwen4ExpMoECombine(
                        sorted: routed, inverseOrder: order, logits: topLogits,
                        sharedGate: sharedGate, shared: shared,
                        residual: (residual.hyper, residual.inject, residual.connection.hc))
                }
                y = qwen4ExpMoECombine(
                    sorted: routed, inverseOrder: order, logits: topLogits, sharedGate: sharedGate,
                    shared: shared)
            } else {
                // The softmax of the top-k logits: the reference's renormalized top-k.
                let weights = softmax(topLogits, axis: -1)
                let unsorted =
                    sorted.map {
                        scatterUnsort(x: $0.output, invOrder: $0.inverseOrder, shape: indices.shape)
                            .squeezed(axis: -2)
                    } ?? routed
                y = combineExperts(
                    unsorted, expandedDimensions(weights, axis: -1), sharedGate, shared)
            }
            // Join the combined output rows before injecting the replicated residual.
            let output = shardingGroup.map { qwen4GatherFeatures(y, group: $0) } ?? y
            guard let residual else { return output }
            return residual.connection.injectResidual(residual.hyper, output, residual.inject)
        }
        if case .lookup(let step) = access { step.combine = combine }
        return combine(routed)
    }

    private var sharedProjections: [Linear] {
        [sharedExpert.gateProj, sharedExpert.upProj, sharedExpertGate]
    }
    private let sharedProjection = Qwen4ExpFusedProjection()
    private let router = Qwen4ExpRouterProjection()

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer {
            sharedProjection.invalidate()
            router.invalidate()
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { sharedProjection.isReady(sharedProjections) }
    var fusionState: [Bool] { [isFused, router.ready(for: gate) != nil] }
    var fusedModules: [Module] { sharedProjection.modules + router.modules }

    func prepareFusedProjection() throws {
        router.prepare(gate)
        try sharedProjection.prepare(sharedProjections) { views in
            try sharedExpert.update(
                modules: ModuleChildren(values: [
                    "gate_proj": .value(views[0]), "up_proj": .value(views[1]),
                ]), verify: [])
            try update(
                modules: ModuleChildren(values: ["shared_expert_gate": .value(views[2])]),
                verify: [])
        }
    }
}

/// The router weight in float32, as the float32 router input promotes it on every call.
///
/// The promotion keeps the layout of the transposed weight, so a float32 copy of the weight
/// gives the matmul the same operands and the same logits.
private final class Qwen4ExpRouterProjection {
    private var linear: Linear?
    private var source: MLXArray?

    func prepare(_ gate: Linear) {
        guard ready(for: gate) == nil else { return }
        invalidate()
        guard type(of: gate) == Linear.self, gate.bias == nil, gate.weight.dtype != .float32
        else { return }
        let weight = gate.weight.asType(.float32)
        eval(weight)
        linear = Linear(weight: weight)
        source = gate.weight
    }

    func invalidate() {
        linear = nil
        source = nil
    }

    /// The float32 router while `gate` still holds the weight it was made from.
    func ready(for gate: Linear) -> Linear? {
        guard let linear, let source, gate.weight === source else { return nil }
        return linear
    }

    var modules: [Module] { linear.map { [$0] } ?? [] }
}

/// The routed experts weighted and summed, plus the gated shared expert.
private let combineExperts = compile(shapeless: true) {
    (routed: MLXArray, weights: MLXArray, sharedGate: MLXArray, shared: MLXArray) in
    (routed * weights).sum(axis: -2).asType(shared.dtype) + sigmoid(sharedGate) * shared
}

// MARK: - Hyper-connections

private final class Qwen4ExpGatedResidual: Module {
    let hc: Int
    let d: Int
    let lowrank: Int
    let useCombine: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpRMSNorm
    // The last hc rows are the checkpoint's block inject: one matmul for both.
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    let fusions: Qwen4ExpHyperConnectionFusions

    init(_ args: Qwen4ExpTextConfiguration, useCombine: Bool = true) {
        fusions = .forStreams(args.hcCount)
        hc = args.hcCount
        d = args.hiddenSize
        lowrank = args.hcLowrank
        self.useCombine = useCombine
        let hcDim = hc * d
        _hcNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _inputMixWeightDown.wrappedValue = Linear(
            hcDim, lowrank + (useCombine ? hc : 0), bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowrank, hcDim, bias: false)
        super.init()
    }

    /// The mixed streams `[..., d]` and, with `useCombine`, the checkpoint's block inject
    /// `[..., hc]` for ``injectResidual(_:_:_:)``.
    func callAsFunction(_ hyper: MLXArray, decodeOrder: Bool = false) -> (
        mixed: MLXArray, inject: MLXArray?
    ) {
        let prefix = Array(hyper.shape.dropLast())
        if !training,
            qwen4ExpSupportsHyperConnection(
                hyper, normWeight: hcNorm.weight, down: inputMixWeightDown, up: inputMixWeightUp,
                streams: hc, lowrank: lowrank)
        {
            let (mixed, down) = qwen4ExpHyperConnection(
                hyper, normWeight: hcNorm.weight, eps: hcNorm.eps, down: inputMixWeightDown,
                up: inputMixWeightUp, streams: hc, lowrank: lowrank)
            return (
                mixed.reshaped(prefix + [d]),
                useCombine ? down[lowrank...].reshaped(prefix + [hc]) : nil
            )
        }
        let batched =
            !training && Qwen4ServingOptions.current.hyperConnection
            && Qwen4ExpBatchHC.supports(hyper, weight: hcNorm.weight, streams: hc)
        let normed =
            batched
            ? Qwen4ExpBatchHC.norm(hyper, weight: hcNorm.weight, eps: hcNorm.eps) : hcNorm(hyper)
        let down = qwen4Projection(inputMixWeightDown, normed, decodeOrder: decodeOrder)
        let up = qwen4Projection(
            inputMixWeightUp, fusions.lowrankGate(down[.ellipsis, ..<lowrank]),
            decodeOrder: decodeOrder)
        let mixed =
            batched && up.dtype == normed.dtype
            ? Qwen4ExpBatchHC.mix(up, normed: normed)
            : fusions.mix(up.reshaped(prefix + [hc, d]), normed.reshaped(prefix + [hc, d]))
        guard useCombine else { return (mixed, nil) }
        return (mixed, down[.ellipsis, lowrank...])
    }

    /// Add `x` to every stream of `hyper`, scaled per stream by `2 * sigmoid(inject / hc)`.
    func injectResidual(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> MLXArray {
        let prefix = Array(x.shape.dropLast())
        return fusions.inject(
            hyper.reshaped(prefix + [hc, d]), expandedDimensions(x, axis: -2),
            expandedDimensions(inject, axis: -1)
        ).reshaped(prefix + [hc * d])
    }
}

/// The elementwise steps of the hyper-connections, each compiled into one kernel.
private struct Qwen4ExpHyperConnectionFusions {
    let lowrankGate: @Sendable (MLXArray) -> MLXArray
    let mix: @Sendable (MLXArray, MLXArray) -> MLXArray
    let inject: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache = [Int: Qwen4ExpHyperConnectionFusions]()

    /// The fusions for `hc` streams, shared by the layers of every model.
    static func forStreams(_ hc: Int) -> Self {
        lock.withLock {
            if let fusions = cache[hc] { return fusions }
            let streams = Float(hc)
            let fusions = Self(
                lowrankGate: compile(shapeless: true) { silu($0 / streams) },
                mix: compile(shapeless: true) { up, normed in
                    (sigmoid(up) * normed).mean(axis: -2)
                },
                inject: compile(shapeless: true) { hyper, x, inject in
                    hyper + x * (2 * sigmoid(inject / streams))
                })
            cache[hc] = fusions
            return fusions
        }
    }
}

// MARK: - N-gram embedding (PLE)

/// splitmix64 and the n-gram hash constants, with Python's arbitrary-precision math as
/// wrapping `UInt64` arithmetic.
enum Qwen4ExpNGramHash {
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let m1: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let m2: UInt64 = 0x94D0_49BB_1331_11EB
    static let layerSeedPrime = 10007

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ gamma
        v = (v ^ (v >> 30)) &* m1
        v = (v ^ (v >> 27)) &* m2
        return v ^ (v >> 31)
    }

    /// Odd hash multipliers, small enough that `token * multiplier` fits in int64.
    static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(Swift.max(1, Int.max / Swift.max(vocabularySize, 1) / 2))
        let seed = UInt64(bitPattern: Int64(seed))
        return (0 ..< ngramSize).map { i in
            Int64(2 * (splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1)
        }
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }

    /// The primes from `start` on, skipping the first `skip` of them.
    static func primes(from start: Int, skipping skip: Int, count: Int) -> [Int] {
        var result: [Int] = []
        var seen = 0
        var candidate = start
        while result.count < count {
            if isPrime(candidate) {
                if seen >= skip { result.append(candidate) }
                seen += 1
            }
            candidate += 1
        }
        return result
    }
}

/// N-gram hash tables, one per head.
private final class Qwen4ExpNGramEmbedding: Module {
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    let headVocabSizes: [Int]
    private let storage: Qwen4NGramStorage?
    var isResident: Bool { storage == nil }

    // One table per head keeps each checkpoint file small (~6 GB in bf16).
    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: [Embedding]

    // Not parameters: rebuilt from the config, checked in `prepareCheckpoint`.
    let _mults: MLXArray
    let _sizes: MLXArray
    let _offsets: MLXArray

    init(
        _ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int,
        storage: Qwen4NGramStorage? = nil
    ) {
        self.storage = storage
        ngramSize = args.ngramSize
        headsPerNgram = args.headsPerNgram
        ngramHeads = (ngramSize - 1) * headsPerNgram
        eosTokenId = args.eosTokenId
        let headDim = args.pleEmbedDim / ngramHeads

        // Head g of all layers takes the (g+1)-th prime from ngram_vocab_size_base on.
        let sizes = Qwen4ExpNGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: pleLayerIndex * ngramHeads,
            count: ngramHeads)
        headVocabSizes = sizes
        _ngramEmbedding.wrappedValue =
            storage != nil
            ? []
            : sizes.map {
                Embedding(embeddingCount: $0, dimensions: headDim)
            }

        let multipliers = Qwen4ExpNGramHash.multipliers(
            vocabularySize: args.vocabularySize, ngramSize: ngramSize,
            seed: args.seed + Qwen4ExpNGramHash.layerSeedPrime * pleLayerIndex)
        _mults = MLXArray(multipliers)
        _sizes = MLXArray(sizes.map(Int64.init))
        _offsets = MLXArray(sizes.indices.map { Int64(sizes[..<$0].reduce(0, +)) })
        super.init()
    }

    /// x[t], x[t-1], ... for the new tokens; `history` starts with the n-1 tokens
    /// before them. Older tokens past an EOS read as EOS.
    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let n = ngramSize
        let new = history.dim(1) - (n - 1)
        // HF's `_shift_right_ignore_eos`, at the new positions only.
        var tokens = [history[0..., (n - 1)...], history[0..., (n - 2) ..< (n - 2 + new)]]
        for s in 2 ..< n {
            let older = history[0..., (n - 1 - s) ..< (n - 1 - s + new)]
            tokens.append(
                MLX.where(tokens.last! .== eosTokenId, MLXArray(Int64(eosTokenId)), older))
        }
        return tokens
    }

    func callAsFunction(_ ids: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = ngramSize
        // Slot 3 holds `token ^ eos`: XOR with eos again gives the token, and the
        // zeros that batching puts in a new row read as EOS (no tokens yet).
        // Sampled tokens can arrive as int64; the slot stays int32 so its state keeps one dtype.
        let ids = ids.asType(.int32)
        let previous =
            cache?[3].map { $0 ^ eosTokenId }
            ?? MLXArray.full(
                [ids.dim(0), n - 1], values: MLXArray(eosTokenId), dtype: ids.dtype)
        let history = concatenated([previous, ids], axis: 1)
        if let cache {
            if let verification = cache as? Qwen4VerificationCache {
                verification.history = history ^ eosTokenId
            }
            cache[3] = keepLast(history, n: n - 1, lengths: cache.currentLengths) ^ eosTokenId
        }

        let tokens = ngramTokens(history.asType(.int64))

        // Step s gives the hash of the (s+1)-gram.
        var mixed = tokens[0] * _mults[0]
        var rows: [MLXArray] = []
        for s in 1 ..< n {
            mixed = mixed ^ (tokens[s] * _mults[s])
            let lo = (s - 1) * headsPerNgram
            rows.append(mixed[.ellipsis, .newAxis] % _sizes[lo ..< (lo + headsPerNgram)])
        }
        let hashed = concatenated(rows, axis: -1)

        if let storage { return storage.lookup(hashed) }
        return concatenated(
            ngramEmbedding.enumerated().map { h, table in table(hashed[.ellipsis, h]) },
            axis: -1)
    }

    /// The constant a checkpoint stores under `name`, rebuilt from the config.
    func rebuiltConstant(_ name: String) -> MLXArray? {
        switch name {
        case "layer_multipliers": _mults
        case "ngram_heads_vocab_sizes": _sizes
        case "ngram_heads_offsets": _offsets
        default: nil
        }
    }
}

private final class Qwen4ExpPLELayer: Module {
    let d: Int
    let hc: Int
    let shortConvStateLength: Int

    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4ExpNGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4ExpRMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    init(_ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        d = args.hiddenSize
        hc = args.hcCount
        let hcDim = d * hc
        let k = args.pleConvKernelSize
        let dilation = args.ngramSize
        shortConvStateLength = (k - 1) * dilation
        _pleEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(args, pleLayerIndex: pleLayerIndex)
        _keyProj.wrappedValue = Linear(args.pleEmbedDim, hcDim, bias: false)
        _valueProj.wrappedValue = Linear(args.pleEmbedDim, d, bias: false)
        _normKey.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normQuery.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normConv.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: hcDim, outputChannels: hcDim, kernelSize: k, dilation: dilation,
            groups: hcDim, bias: false)
        super.init()
    }

    private func shortConv(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = shortConvStateLength
        let state = cache?[2] ?? MLXArray.zeros([x.dim(0), n, x.dim(-1)], dtype: x.dtype)
        let full = concatenated([state, x], axis: 1)
        if let cache {
            (cache as? Qwen4VerificationCache)?.ple = full
            cache[2] = keepLast(full, n: n, lengths: cache.currentLengths)
        }
        return silu(conv1d(full))
    }

    func callAsFunction(
        _ hidden: MLXArray, ids: MLXArray, cache: ArraysCache?, mask: MLXArray?
    ) -> MLXArray {
        var ids = ids
        if let mask {
            // Padding reads as EOS, like the start of a prompt.
            ids = MLX.where(mask, ids, MLXArray(pleEmbedding.eosTokenId, dtype: ids.dtype))
        }
        let embedding = pleEmbedding(ids, cache: cache)

        let prefix = Array(hidden.shape.dropLast())
        let decodeOrder = cache is Qwen4VerificationCache
        let key = normKey(qwen4Projection(keyProj, embedding, decodeOrder: decodeOrder))
            .reshaped(prefix + [hc, d])
        let value = qwen4Projection(valueProj, embedding, decodeOrder: decodeOrder)
        let query = normQuery(hidden).reshaped(prefix + [hc, d])

        var gate = (key * query).sum(axis: -1, keepDims: true) / Float(d).squareRoot()
        gate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
        var gated = (sigmoid(gate) * value[.ellipsis, .newAxis, 0...]).reshaped(prefix + [-1])
        if let mask {
            gated = MLX.where(mask[.ellipsis, .newAxis], gated, MLXArray(0, dtype: gated.dtype))
        }

        return gated + shortConv(normConv(gated), cache: cache)
    }
}

// MARK: - Model

/// A diagnostic forward deliberately fences the lazy graph at each boundary.
private final class Qwen4LayerProfile {
    private let report: @Sendable (Int, Int, String, Double) -> Void
    private let index: Int
    private let rows: Int
    private var start: TimeInterval

    init?(_ input: MLXArray, layer: Int) {
        guard let observer = Qwen4Verification.observeLayer else { return nil }
        report = observer
        index = layer
        rows = input.dim(1)
        eval(input)
        start = ProcessInfo.processInfo.systemUptime
    }

    func finish(_ stage: String, _ outputs: MLXArray...) {
        eval(outputs)
        report(index, rows, stage, ProcessInfo.processInfo.systemUptime - start)
        start = ProcessInfo.processInfo.systemUptime
    }
}

private final class Qwen4ExpDecoderLayer: Module {
    let isLinear: Bool
    let index: Int

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4ExpSparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration, layerIndex: Int, pages: Qwen4ExpertPages.Layer? = nil) {
        index = layerIndex
        isLinear = args.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttn.wrappedValue = Qwen4ExpGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4ExpAttention(args)
        }
        _mlp.wrappedValue = Qwen4ExpSparseMoeBlock(args, pages: pages)
        // `ple_layer_ids` counts layers from 1.
        if let pleIndex = args.pleLayerIds.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4ExpPLELayer(args, pleLayerIndex: pleIndex)
        }
        _attnHyperConnection.wrappedValue = Qwen4ExpGatedResidual(args)
        _mlpHyperConnection.wrappedValue = Qwen4ExpGatedResidual(args)
        super.init()
    }

    func callAsFunction(
        _ h: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?,
        cache: KVCache?,
        ids: MLXArray,
        rotary: Qwen4ExpRotary,
        decodeOrder: Bool = false, forward: ExpertForward? = nil,
        lookup: Qwen4ExpertPages.Access? = nil, capture: ((MLXArray) -> Void)? = nil
    ) -> MLXArray {
        // Pass full banks as trace arguments. Captured constants or module state
        // would retain the first bank after the cache evicted it.
        let access =
            lookup
            ?? mlp.pages?.access(
                for: h, topK: mlp.topK, retainPrompt: !decodeOrder, verification: decodeOrder)
            ?? .resident
        // Decoding one token runs the layer as compiled traces, which merge the elementwise
        // steps. The attention and its caches stay outside: the caches grow every token.
        if !training, h.dim(1) == 1, convMask == nil, ple == nil, mlp.shardingGroup == nil,
            mlp.routeObserver == nil, let weights = access.traceInputs
        {
            // This path has no PLE. Keep compiled decode unchanged and compute the
            // selected mixed input separately, outside the compiled trace.
            if let capture {
                capture(attnHyperConnection(h).mixed)
            }
            if isLinear, let cache = cache as? ArraysCache, cache.currentLengths == nil {
                return decodeLinearLayer(h, cache: cache, weights: weights)
            }
            if !isLinear, let cache = cache as? CacheList {
                return decodeAttentionLayer(
                    h, mask: mask, cache: cache, rotary: rotary, weights: weights)
            }
        }
        if decodeOrder, Qwen4Verification.chatQ4, !training, case .full(let weights) = access,
            h.ndim == 3, h.dim(0) == 1, h.dim(1) == 3, convMask == nil,
            case .cacheOffset = rotary, capture == nil, mlp.shardingGroup == nil,
            mlp.routeObserver == nil, Qwen4Verification.observeLayer == nil,
            Qwen4Verification.observeRoutes == nil, Qwen4Verification.observeOutput == nil,
            Device.defaultDevice().deviceType == .gpu, let cache,
            isLinear ? cache is Qwen4VerificationCache : cache is CacheList
        {
            return verifyThree(h, mask: mask, cache: cache, ids: ids, weights: weights)
        }
        let profile = decodeOrder ? Qwen4LayerProfile(h, layer: index) : nil
        var h = h
        if isLinear {
            let cache = cache.map { cache -> ArraysCache in
                guard let arrays = cache as? ArraysCache else {
                    preconditionFailure(
                        "qwen4_exp linear cache must come from newCache(parameters:)")
                }
                return arrays
            }
            if let ple {
                h = h + ple(h, ids: ids, cache: cache, mask: convMask)
            }
            let (x, inject) = attnHyperConnection(h, decodeOrder: decodeOrder)
            capture?(x)
            h = attnHyperConnection.injectResidual(
                h, linearAttn!(x, mask: convMask, cache: cache), inject!)
        } else {
            let cache = cache.map { cache -> CacheList in
                guard let list = cache as? CacheList else {
                    preconditionFailure(
                        "qwen4_exp attention cache must come from newCache(parameters:)")
                }
                return list
            }
            let (x, inject) = attnHyperConnection(h, decodeOrder: decodeOrder)
            capture?(x)
            h = attnHyperConnection.injectResidual(
                h, selfAttn!(x, mask: mask, cache: cache, rotary: rotary, decodeOrder: decodeOrder),
                inject!)
        }

        profile?.finish("attention", h)
        let (x, inject) = mlpHyperConnection(h, decodeOrder: decodeOrder)
        // One row outside the layer traces takes the compiled MoE block.
        if x.size == x.dim(-1) {
            // Keep the original separate residual injection for single-row decode.
            let update = mlp(x, access: access, pending: forward)
            if case .lookup(let step) = access {
                step.inject = { [h, connection = mlpHyperConnection] repaired in
                    connection.injectResidual(h, repaired, inject!)
                }
            }
            return mlpHyperConnection.injectResidual(h, update, inject!)
        }
        let output = mlp.forward(
            x, residual: (h, inject!, mlpHyperConnection), access: access, decodeOrder: decodeOrder,
            forward: forward, profile: profile)
        profile?.finish("combine", output)
        return output
    }

    // MARK: Three-position verification

    private var verificationFusionState: [Bool]?

    private let verificationInput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0.attnHyperConnection] },
        body: { layer, args in
            let (x, inject) = layer.attnHyperConnection(args[0], decodeOrder: true)
            return [x, inject!]
        })

    // The nine planes belong to this forward. A pressure event can replace them.
    fileprivate let verificationOutput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0.attnHyperConnection, $0.mlpHyperConnection, $0.mlp] + $0.mlp.fusedModules },
        body: { layer, args in
            let h = layer.attnHyperConnection.injectResidual(args[0], args[1], args[2])
            let (x, inject) = layer.mlpHyperConnection(h, decodeOrder: true)
            let out = layer.mlp.forward(
                x, residual: (h, inject!, layer.mlpHyperConnection),
                access: .traced(args.dropFirst(3)), decodeOrder: true)
            return [out]
        })

    private func verifyThree(
        _ input: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache,
        ids: MLXArray, weights: [MLXArray]
    ) -> MLXArray {
        let state =
            fusionState + [
                Qwen4Verification.expandedQ4, Qwen4Verification.shareWeights,
                Qwen4Verification.pairQ4, Qwen4Verification.routedQ4,
            ]
        if verificationFusionState != state {
            verificationInput.invalidate()
            verificationOutput.invalidate()
            verificationFusionState = state
        }
        // PLE, growing KV arrays and the rollback closure must run on every call.
        var h = input
        if let ple {
            h = h + ple(h, ids: ids, cache: cache as? ArraysCache, mask: nil)
        }
        let parts = verificationInput(self, [h])
        let out: MLXArray
        if isLinear {
            out = linearAttn!(parts[0], mask: nil, cache: cache as? Qwen4VerificationCache)
        } else {
            out = selfAttn!(
                parts[0], mask: mask, cache: cache as? CacheList, rotary: .cacheOffset,
                decodeOrder: true)
        }
        return verificationOutput(self, [h, out, parts[1]] + weights)[0]
    }

    // MARK: Compiled decoding

    private var fusionState: [Bool] {
        let options = Qwen4ServingOptions.current
        return [linearAttn?.isFused ?? false, selfAttn?.isFused ?? false]
            + mlp.fusionState + [options.gdn, options.hyperConnection, options.moe]
    }
    private var fusedModules: [Module] {
        (linearAttn?.fusedModules ?? []) + (selfAttn?.fusedModules ?? []) + mlp.fusedModules
    }
    private var tracedFusionState: [Bool]?

    /// Drop the traces when a projection fusion changed since they were built.
    private func validateTraces() {
        let state = fusionState
        if tracedFusionState != state {
            for trace in [compiledLinearLayer, compiledAttentionInput, compiledAttentionOutput] {
                trace.invalidate()
            }
            tracedFusionState = state
        }
    }

    private let compiledLinearLayer = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        let (out, convState, recurrentState) = layer.linearAttn!.forward(
            x, mask: nil, convState: arguments[1], recurrentState: arguments[2], lengths: nil)
        let h = layer.attnHyperConnection.injectResidual(arguments[0], out, inject!)
        return [layer.mlpBlock(h, .traced(arguments.dropFirst(3))), convState, recurrentState]
    }

    private let compiledAttentionInput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        return [x, inject!]
    }

    private let compiledAttentionOutput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let h = layer.attnHyperConnection.injectResidual(arguments[0], arguments[1], arguments[2])
        return [layer.mlpBlock(h, .traced(arguments.dropFirst(3)))]
    }

    /// The MoE block with its hyper-connection, inside a layer trace.
    private func mlpBlock(_ h: MLXArray, _ access: Qwen4ExpertPages.Access) -> MLXArray {
        let (x, inject) = mlpHyperConnection(h)
        return mlp.forward(x, residual: (h, inject!, mlpHyperConnection), access: access)
    }

    private func decodeLinearLayer(_ h: MLXArray, cache: ArraysCache, weights: [MLXArray])
        -> MLXArray
    {
        validateTraces()
        let initial = linearAttn!.initialStates(batch: h.dim(0), dtype: h.dtype)
        let out = compiledLinearLayer(
            self, [h, cache[0] ?? initial.conv, cache[1] ?? initial.recurrent] + weights)
        cache[0] = out[1]
        cache[1] = out[2]
        cache.advance(1)
        return out[0]
    }

    private func decodeAttentionLayer(
        _ h: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList,
        rotary: Qwen4ExpRotary, weights: [MLXArray]
    ) -> MLXArray {
        validateTraces()
        let input = compiledAttentionInput(self, [h])
        let out = selfAttn!(input[0], mask: mask, cache: cache, rotary: rotary)
        return compiledAttentionOutput(self, [h, out, input[1]] + weights)[0]
    }
}

/// Only a tentative second layer needs undo. The first layer's attention
/// always received a verified input, even when its own MoE needs repair.
struct Qwen4LookupCheckpoint {
    static func supports(_ cache: KVCache, positions: Int) -> Bool {
        guard (1 ... 8).contains(positions) else { return false }
        if let arrays = cache as? ArraysCache {
            guard arrays.batchSize == 1, arrays.currentLengths == nil, arrays.leftPadding == nil
            else { return false }
            if let block = arrays as? Qwen4VerificationCache {
                return positions > 1 && block.width == 0 && block.convolution == nil
                    && block.recurrent == nil && block.ple == nil && block.history == nil
            }
            return positions == 1
                && (type(of: arrays) == ArraysCache.self || arrays is Qwen4RecurrentCache)
        }
        guard let pair = cache as? CacheList, type(of: pair) == CacheList.self,
            pair.children.count == 2, pair.isTrimmable(after: positions),
            pair[0].offset == pair[1].offset
        else { return false }
        if let batch = pair[0] as? BatchKVCache, let keys = pair[1] as? Qwen4ExpBatchIndexerKeyCache
        {
            guard positions == 1, batch.batchSize == 1, keys.rows.count == 1,
                case .none = batch.makeMask(n: 1, windowSize: nil, returnArray: false)
            else { return false }
            return !keys.rows[0].hasPositions
        }
        return type(of: pair[0]) == KVCacheSimple.self
            && (pair[1] as? Qwen4ExpIndexerKeyCache)?.hasPositions == false
    }

    private let undo: () -> Void

    init?(_ cache: KVCache, positions: Int) {
        guard Self.supports(cache, positions: positions) else { return nil }
        if let arrays = cache as? ArraysCache, let prior = arrays.copy() as? ArraysCache {
            undo = {
                prior.copyContents(to: arrays)
                // These captures belong to the outer MTP round and are not array slots.
                if let block = arrays as? Qwen4VerificationCache {
                    block.width = 0
                    block.convolution = nil
                    block.recurrent = nil
                    block.ple = nil
                    block.history = nil
                }
            }
        } else if let pair = cache as? CacheList {
            let offset = pair[0].offset
            undo = {
                let removed = pair.trim(positions)
                precondition(
                    removed == positions && pair[0].offset == offset && pair[1].offset == offset)
            }
        } else {
            return nil
        }
    }

    func restore() { undo() }
}

package final class Qwen4ExpModelInner: Module {
    /// Benchmark only. Install before inference. Both compiled paths would capture the
    /// callback at trace time instead of reporting each token's routing decision.
    package func observeExpertRoutes(_ observe: @escaping (Int, MLXArray) -> Void) {
        for (index, layer) in layers.enumerated() {
            layer.mlp.routeObserver = { observe(index, $0) }
        }
    }

    let configuration: Qwen4ExpTextConfiguration
    let hc: Int
    let firstAttention: Int
    let firstLinear: Int

    @ModuleInfo(key: "embed_tokens") package var embedTokens: Embedding
    fileprivate let layers: [Qwen4ExpDecoderLayer]
    // No final norm: the mixer normalizes the streams before it merges them.
    @ModuleInfo(key: "hyper_connection_mixer") fileprivate var hyperConnectionMixer:
        Qwen4ExpGatedResidual

    package convenience init(_ args: Qwen4ExpTextConfiguration, pages: Qwen4ExpertPages? = nil) {
        self.init(args, expertLayers: pages?.layers)
    }

    init(_ args: Qwen4ExpTextConfiguration, expertLayers: [Qwen4ExpertPages.Layer]?) {
        configuration = args
        hc = args.hcCount
        firstAttention = args.layerTypes.firstIndex(of: "full_attention")!
        firstLinear = args.layerTypes.firstIndex(of: "linear_attention")!
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map {
            Qwen4ExpDecoderLayer(args, layerIndex: $0, pages: expertLayers?[$0])
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        // Prompt cache files name the indexer key cache.
        Qwen4ExpIndexerKeyCache.register()
        super.init()
    }

    /// Count traces without adding instrumentation to each verification forward.
    var compiledVerificationLayerCount: Int {
        layers.filter { $0.verificationOutput.isCompiled }.count
    }

    /// The LoRA targets.
    package var decoderLayers: [Module] { layers }

    package var supportsResidentDecode: Bool {
        supportsBlockVerification && layers.allSatisfy { $0.ple?.pleEmbedding.isResident != false }
    }

    package var supportsBlockVerification: Bool {
        !training && !configuration.tieWordEmbeddings
            && layers.allSatisfy {
                $0.mlp.pages == nil && $0.mlp.shardingGroup == nil
            }
    }

    // Only the standard MTP verifier can use the rolling expert reader.
    package var supportsMTPVerification: Bool {
        supportsBlockVerification
            || (!training && !configuration.tieWordEmbeddings
                && layers.allSatisfy {
                    $0.mlp.pages?.cache != nil && $0.mlp.shardingGroup == nil
                })
    }

    package func shardExperts(group: MLXDistributed.Group) throws {
        guard layers.first?.mlp.shardingGroup == nil else {
            throw TensorParallelError.alreadySharded
        }
        try validateExpertSharding(size: group.size)
        for layer in layers {
            try layer.mlp.shard(group: group)
        }
    }

    package func validateExpertSharding(size: Int) throws {
        let routedWidth = configuration.moeIntermediateSize
        try requireDivisible(
            ["expert width": routedWidth, "hidden size": configuration.hiddenSize], by: size)
        guard layers.allSatisfy({ $0.mlp.switchMLP != nil }) else {
            throw Qwen4ExpertPages.invalid("cannot shard streamed experts")
        }
    }

    /// The number of fused projections in use.
    package var fusedProjectionCount: Int {
        layers.reduce(0) { count, layer in
            count
                + [layer.linearAttn?.isFused, layer.selfAttn?.isFused, layer.mlp.isFused]
                .count { $0 == true }
        }
    }

    /// Fuse the quantized projections that read the same input; see `Qwen4ExpFusedProjection`.
    package func prepareFusedProjections() throws {
        // Rebuilding a fusion replaces the arrays captured by layer and MoE decode traces.
        defer { invalidateCompiledTraces() }
        for layer in layers {
            try layer.linearAttn?.prepareFusedProjection()
            try layer.selfAttn?.prepareFusedProjection()
            try layer.mlp.prepareFusedProjection()
        }
        // Keep complete banks inside the load reservation. Pressure can still trim them.
        for layer in layers {
            try layer.mlp.pages?.prepareFullBank()
        }
    }

    package func imageHiddenStates(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        let embeddings = embedTokens(tokens)
        input.insert(into: embeddings)
        return self(
            tokens, embeddings: embeddings, cache: cache.isEmpty ? nil : cache,
            positions: input.positions?.expandedDimensions(axis: 0))
    }

    /// The final hidden states of `ids` `[B, S]`.
    ///
    /// - Parameters:
    ///   - embeddings: the input embeddings, when they hold image features. The n-gram
    ///     embedding still reads `ids`.
    ///   - positions: the (t, h, w) positions `[B, S, 3]` of a prompt with an image. Without
    ///     them, text continues one past the last position the cache keeps.
    package func callAsFunction(
        _ ids: MLXArray, embeddings: MLXArray? = nil, cache: [KVCache]?,
        positions: MLXArray? = nil
    ) -> MLXArray {
        mix(forwardStreams(ids, embeddings: embeddings, cache: cache, positions: positions))
    }

    package func mix(_ h: MLXArray, decodeOrder: Bool = false) -> MLXArray {
        hyperConnectionMixer(h, decodeOrder: decodeOrder).mixed
    }

    // The MTP head consumes the pre-mixer residual streams.
    package func forwardStreams(
        _ ids: MLXArray, embeddings: MLXArray? = nil, cache: [KVCache]?,
        positions: MLXArray? = nil,
        decodeOrder: Bool = false, captureAfter: Set<Int> = [],
        observe: ((Int, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        var h = embeddings ?? embedTokens(ids)

        // Each kind of layer shares the mask of its first layer.
        let attentionCache = (cache?[firstAttention] as? CacheList)?[0]
        let mask = createAttentionMask(h: h, cache: attentionCache)
        // The deltanet and PLE must skip the padding.
        let convMask = (cache?[firstLinear] as? ArraysCache)?.makeMask(N: h.dim(1))
        let rotary = rotary(positions: positions, batch: h.dim(0), length: h.dim(1), cache: cache)

        let count = h.dim(1)
        let pages = layers.first?.mlp.pages
        let forward = (count == 1 || decodeOrder) && pages != nil ? ExpertForward() : nil
        defer { forward?.finish() }
        h = tiled(h, repetitions: [1, 1, hc])
        guard let reader = pages?.cache, reader.lookupEnabled(positions: count), !training,
            !Task.isCancelled,
            Device.defaultDevice().deviceType == .gpu, embeddings == nil,
            case .cacheOffset = rotary,
            ids.ndim == 2, ids.dim(0) == 1, ids.size == count, convMask == nil,
            decodeOrder ? (2 ... 8).contains(count) : count == 1,
            captureAfter.isEmpty, Qwen4Verification.observeLayer == nil,
            Qwen4Verification.observeOutput == nil, Qwen4Verification.observeRoutes == nil,
            let cache, cache.count == layers.count,
            zip(layers, cache).allSatisfy({ layer, entry in
                layer.mlp.routeObserver == nil && layer.mlp.shardingGroup == nil
                    && layer.isLinear == (entry is ArraysCache)
                    && Qwen4LookupCheckpoint.supports(entry, positions: count)
            })
        else {
            for (i, layer) in layers.enumerated() {
                h = layer(
                    h, mask: mask, convMask: convMask, cache: cache?[i], ids: ids, rotary: rotary,
                    decodeOrder: decodeOrder, forward: forward,
                    capture: captureAfter.contains(i - 1) ? { observe?(i - 1, $0) } : nil)
            }
            return h
        }

        var i = 0
        while i < layers.count {
            // Keep the same pair boundary on replay. A discarded second layer
            // runs alone with the repaired hidden state.
            let limit = min(2 - i % 2, layers.count - i)
            guard let window = reader.window(startingAt: i, positions: count, limit: limit) else {
                h = layers[i](
                    h, mask: mask, convMask: convMask, cache: cache[i], ids: ids, rotary: rotary,
                    decodeOrder: decodeOrder, forward: forward)
                i += 1
                continue
            }
            let checkpoint =
                window.count == 2 ? Qwen4LookupCheckpoint(cache[i + 1], positions: count) : nil
            precondition(window.count == 1 || checkpoint != nil)
            for offset in 0 ..< window.count {
                h = layers[i + offset](
                    h, mask: mask, convMask: convMask, cache: cache[i + offset], ids: ids,
                    rotary: rotary, decodeOrder: decodeOrder, forward: forward,
                    lookup: window[offset])
            }
            let result = window.finish(h, forward: forward)
            if result.count < window.count { checkpoint?.restore() }
            h = result.output
            i += result.count
        }
        return h
    }

    private func rotary(positions: MLXArray?, batch: Int, length: Int, cache: [KVCache]?)
        -> Qwen4ExpRotary
    {
        if let positions {
            return .positions(positions)
        }
        let indexer = (cache?[firstAttention] as? CacheList)?[1]
        let starts: MLXArray
        let offsets: MLXArray
        if let keys = indexer as? Qwen4ExpBatchIndexerKeyCache {
            guard keys.rows.contains(where: \.hasPositions) else { return .cacheOffset }
            offsets = MLXArray(keys.rows.map { Int32($0.offset) })
            starts = concatenated(
                keys.rows.map { row in
                    row.lastPosition.map { $0.max(axis: -1) + 1 } ?? MLXArray([Int32(row.offset)])
                })
        } else if let keys = indexer as? Qwen4ExpIndexerKeyCache, let last = keys.lastPosition {
            starts = last.max(axis: -1) + 1
            offsets = MLXArray(Int32(keys.offset))
        } else {
            return .cacheOffset
        }
        // After media each row continues from its own last spatial position.
        let positions1D = starts[0..., .newAxis] + MLXArray.arange(0, length, dtype: .int32)
        let tokens = broadcast(positions1D[0..., 0..., .newAxis], to: [batch, length, 3])
        return .shifted(starts - offsets, positions: tokens)
    }

    /// The position the next text token of a one-row `cache` takes: one past the largest
    /// position after an image, else the cache offset. Reads the position back from the GPU.
    package func nextPosition(cache: [KVCache]) -> Int {
        guard let keys = (cache[firstAttention] as? CacheList)?[1] as? Qwen4ExpIndexerKeyCache
        else {
            return 0
        }
        guard let last = keys.lastPosition else {
            return keys.offset
        }
        return last.max().item(Int.self) + 1
    }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys.
    /// Linear layers keep the deltanet conv and recurrent state; a PLE layer adds its conv
    /// state and n-gram context.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    package func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: layers.count { !$0.isLinear })
        }
        return layers.map { layer in
            if layer.isLinear {
                let size = layer.ple == nil ? 2 : 4
                if parameters?.kvCache?.rewind != nil { return Qwen4RecurrentCache(size: size) }
                return ArraysCache(size: size)
            }
            return CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache())
        }
    }
}

// MARK: - Checkpoint

extension Qwen4ExpModelInner {
    /// Replace the tables only after checkpoint preparation has checked the hash constants
    /// and used the original shard names to choose the normalization convention.
    func installNGramStorage(
        _ plan: Qwen4NGramPlan, checkpoint: inout ModelCheckpoint
    ) throws {
        guard plan.layers.count == configuration.pleLayerIds.count else {
            throw ModelFactoryError.invalidConfiguration("Qwen4 PLE layer count changed")
        }
        for (position, id) in configuration.pleLayerIds.enumerated() {
            let index = id - 1
            guard let ple = layers[index].ple, let layer = plan.layers[index],
                layer.sizes == ple.pleEmbedding.headVocabSizes,
                configuration.pleEmbedDim == layer.headDim * layer.sizes.count
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Qwen4 PLE layout changed at layer \(index)")
            }
            for (head, count) in layer.sizes.enumerated() {
                let path = "model.layers.\(index).ple.ple_embedding.ngram_embedding.\(head)"
                guard let q = checkpoint.perLayerQuantization?.quantization(layer: path),
                    q == layer.quantization,
                    checkpoint.weights.removeValue(forKey: path + ".weight")?.shape
                        == [count, layer.headDim * q.bits / 32],
                    checkpoint.weights.removeValue(forKey: path + ".scales")?.shape
                        == [count, layer.headDim / q.groupSize],
                    checkpoint.weights.removeValue(forKey: path + ".biases")?.shape
                        == [count, layer.headDim / q.groupSize]
                else {
                    throw ModelFactoryError.invalidConfiguration("Qwen4 table changed: \(path)")
                }
            }
            let replacement = Qwen4ExpNGramEmbedding(
                configuration, pleLayerIndex: position, storage: layer.storage)
            try ple.update(
                modules: .unflattened(["ple_embedding": replacement]), verify: [.noUnusedKeys])
        }
    }

    /// The components a Qwen4Exp checkpoint can carry.
    package static let components: [ModelComponent: [CheckpointComponent]] = [
        .vision: [
            CheckpointComponent(
                name: "vision_tower",
                namespaces: ["vision_tower", "model.vision_tower", "model.visual", "visual"],
                destination: "vision_tower")
        ]
    ]

    /// The checkpoint names and tensors of this model, under `model.` and `lm_head.`.
    ///
    /// With `vision`, the vision tower's tensors stay, under `vision_tower.`; without it,
    /// they are dropped. The MTP head is always dropped.
    package func prepareCheckpoint(_ checkpoint: ModelCheckpoint, vision: Bool) throws
        -> ModelCheckpoint
    {
        // HF and mlx-vlm (flat layout, `shards.{i}` n-gram names) store these norms as
        // `w` for a `1 + w` scale; other checkpoints already hold `1 + w`.
        let fold = checkpoint.weights.keys.contains { key in
            key.hasPrefix("model.language_model.")
                || (key.hasPrefix("language_model.") && key.contains(".ngram_embedding.shards."))
        }

        var checkpoint = try checkpoint.mapNames { Self.checkpointName($0, vision: vision) }
        var weights = filterLMHeadWeights(
            from: qwen4ExpDecodingFP8(checkpoint.weights),
            tiedWordEmbeddings: configuration.tieWordEmbeddings)

        for key in weights.keys.sorted() {
            let value = weights[key]!

            // The n-gram hash constants: check them against the config, then drop.
            if Self.ngramConstants.contains(where: { key.hasSuffix($0) }) {
                try checkNGramConstant(key, value: value)
                weights[key] = nil
                continue
            }

            // The experts stack as (E, out, in); gate_up_proj holds gate, then up.
            if key.hasSuffix("mlp.experts.gate_up_proj") {
                let base = key.dropLast("experts.gate_up_proj".count)
                let mid = value.dim(-2) / 2
                weights[key] = nil
                weights["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<mid, 0...]
                weights["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, mid..., 0...]
                continue
            }
            if key.hasSuffix("mlp.experts.down_proj") {
                let base = key.dropLast("experts.down_proj".count)
                weights[key] = nil
                weights["\(base)switch_mlp.down_proj.weight"] = value
                continue
            }

            // torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
            if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
                weights[key] = value.transposed(0, 2, 1)
            }
            if fold, Self.foldOne.contains(where: { key.hasSuffix($0) }) {
                weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }

        // Merge the checkpoint's block inject into the mix down.
        for key in weights.keys.sorted() where key.hasSuffix("block_inject_weight.weight") {
            let prefix = key.dropLast("block_inject_weight.weight".count)
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)block_inject_weight"
            try Self.moveQuantization(&checkpoint, from: [down, inject], to: [down])
            Self.mergeLinears(&weights, [down, inject], target: down)
        }

        // The checkpoint has equal row shards; the model keeps one table per head.
        for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.shards.0.weight") {
            let prefix = String(key.dropLast("shards.0.weight".count))
            let count = weights.keys.count {
                $0.hasPrefix("\(prefix)shards.") && $0.hasSuffix(".weight")
            }
            let sizes = try ngramEmbedding(forKey: key).headVocabSizes
            try Self.moveQuantization(
                &checkpoint, from: (0 ..< count).map { "\(prefix)shards.\($0)" },
                to: sizes.indices.map { "\(prefix)\($0)" })
            // A quantized table splits its scales and biases by the same rows.
            for name in ["weight", "scales", "biases"]
            where weights["\(prefix)shards.0.\(name)"] != nil {
                let shards = try (0 ..< count).map { i in
                    guard let shard = weights.removeValue(forKey: "\(prefix)shards.\(i).\(name)")
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "qwen4_exp: missing \(prefix)shards.\(i).\(name)")
                    }
                    return shard
                }
                for (h, table) in try Self.splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(prefix)\(h).\(name)"] = table
                }
            }
        }

        checkpoint.weights = weights
        return checkpoint
    }

    // Norms stored as `w` for a `1 + w` scale; `linear_attn.norm` is not one.
    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    private static let ngramConstants = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    /// The model name of a checkpoint tensor or layer, or `nil` to drop it.
    private static func checkpointName(_ name: String, vision: Bool) -> String? {
        for prefix in ["model.visual.", "model.vision_tower.", "visual.", "vision_tower."]
        where name.hasPrefix(prefix) {
            return vision ? "vision_tower." + name.dropFirst(prefix.count) : nil
        }
        var name = name
        // Prefixes: HF `model.language_model.`, mlx-vlm `language_model.`.
        if name.hasPrefix("model.language_model.") {
            name = "model." + name.dropFirst("model.language_model.".count)
        } else if name.hasPrefix("language_model.") {
            name.removeFirst("language_model.".count)
        }
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") {
            return nil
        }
        // Rename the n-gram shards to `shards.{i}`, as mlx-vlm saves them.
        return name.replacing(/\.ngram_embedding\.shard_(\d+)(?=\.|$)/) {
            ".ngram_embedding.shards.\($0.1)"
        }
    }

    private func ngramEmbedding(forKey key: String) throws -> Qwen4ExpNGramEmbedding {
        let index = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let index, layers.indices.contains(index),
            let ple = layers[index].ple
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key) is not in a ple_layer_ids layer")
        }
        return ple.pleEmbedding
    }

    private func checkNGramConstant(_ key: String, value: MLXArray) throws {
        let table = try ngramEmbedding(forKey: key)
        let rebuilt = table.rebuiltConstant(String(key.split(separator: ".").last!))!
        if !arrayEqual(rebuilt, value.asType(rebuilt.dtype)).item(Bool.self) {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key): the n-gram hash constants rebuilt from the config do not "
                    + "match the checkpoint (\(rebuilt.asArray(Int64.self)) vs "
                    + "\(value.asType(.int64).asArray(Int64.self))); check `seed` and the hash "
                    + "parameters")
        }
    }

    /// Give the layers `destinations` the one quantization the layers `sources` share,
    /// in place of the sources' own settings.
    fileprivate static func moveQuantization(
        _ checkpoint: inout ModelCheckpoint, from sources: [String], to destinations: [String]
    ) throws {
        guard var settings = checkpoint.perLayerQuantization, let first = sources.first else {
            return
        }
        let quantization = settings.quantization(layer: first)
        guard sources.allSatisfy({ settings.quantization(layer: $0) == quantization }) else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(sources.joined(separator: ", ")) are stored as one layer "
                    + "but quantized differently")
        }
        for source in sources {
            settings.perLayerQuantization[source] = nil
        }
        for destination in destinations {
            settings.perLayerQuantization[destination] = quantization.map { .quantize($0) } ?? .skip
        }
        checkpoint.perLayerQuantization = settings
    }

    /// Concatenate the layers `parts` into `target` along the output axis, with their
    /// scales and biases when quantized.
    fileprivate static func mergeLinears(
        _ weights: inout [String: MLXArray], _ parts: [String], target: String
    ) {
        for name in ["weight", "scales", "biases"] {
            let keys = parts.map { "\($0).\(name)" }
            if keys.allSatisfy({ weights[$0] != nil }) {
                weights["\(target).\(name)"] = concatenated(
                    keys.map { weights.removeValue(forKey: $0)! }, axis: -2)
            }
        }
    }

    /// Split a table stored as equal row shards into tables of `sizes` rows.
    private static func splitRows(_ shards: [MLXArray], sizes: [Int]) throws -> [MLXArray] {
        let rows = shards[0].dim(0)
        guard sizes.reduce(0, +) <= rows * shards.count else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: n-gram shards hold \(rows * shards.count) rows, need \(sizes.reduce(0, +))"
            )
        }
        var tables: [MLXArray] = []
        var start = 0
        for size in sizes {
            let end = start + size
            let first = start / rows
            let last = (end - 1) / rows
            let pieces = (first ... last).map { i in
                shards[i][Swift.max(start - i * rows, 0) ..< Swift.min(end - i * rows, rows)]
            }
            tables.append(concatenated(pieces))
            start = end
        }
        return tables
    }
}

// MARK: - Optional Qwen4 multi-token prediction

/// Qwen4's one-layer residual multi-token head. Load separately from the target
/// with the head checkpoint's own per-layer quantization settings.
public final class Qwen4MTPHead: Module, BaseLanguageModel {
    @ModuleInfo(key: "mtp") private var predictor: Qwen4MTPBlock
    private let deltaNorms: Bool
    package let width: Int
    package let streams: Int
    package let vocabulary: Int

    package let proposals: Qwen4Proposals?

    /// Set deltaNorms for checkpoints storing zero-centered norm weights.
    public convenience init(_ configuration: Qwen4ExpConfiguration, deltaNorms: Bool) {
        self.init(configuration, deltaNorms: deltaNorms, proposals: nil)
    }

    package init(
        _ configuration: Qwen4ExpConfiguration, deltaNorms: Bool, proposals: Qwen4Proposals?
    ) {
        self.proposals = proposals
        let args = configuration.text
        width = args.hiddenSize
        streams = args.hcCount
        vocabulary = args.vocabularySize
        self.deltaNorms = deltaNorms
        _predictor.wrappedValue = Qwen4MTPBlock(args)
        super.init()
    }

    public var excludedCheckpointNamespaces: [String] {
        [
            "model.layers", "model.embed_tokens", "lm_head", "vision_tower", "model.visual",
            "language_model.model.layers", "language_model.model.embed_tokens",
            "model.language_model.layers", "model.language_model.embed_tokens",
        ]
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try checkpoint.mapNames { key in
            for prefix in [
                "language_model.", "model.", "model.language_model.", "language_model.model.",
            ]
            where key.hasPrefix(prefix + "mtp.") {
                return String(key.dropFirst(prefix.count))
            }
            return key.hasPrefix("mtp.") ? key : nil
        }
        var weights = qwen4ExpDecodingFP8(checkpoint.weights)
        guard weights["mtp.fc_hidden.weight"] != nil,
            weights["mtp.fc_embedding.weight"] != nil
        else { throw ModelFactoryError.invalidConfiguration("Missing Qwen4 residual MTP head") }
        for key in weights.keys.sorted() {
            if deltaNorms,
                key.hasSuffix("norm.weight") || key.hasSuffix("layernorm.weight")
                    || key.hasSuffix("pre_fc_norm_embedding.weight")
                    || key.hasSuffix("pre_fc_norm_hidden.weight")
            {
                let w = weights[key]!
                weights[key] = w + MLXArray(1, dtype: w.dtype)
            }
            if key.hasSuffix("block_inject_weight.weight") {
                let prefix = key.dropLast("block_inject_weight.weight".count)
                let down = "\(prefix)input_mix_weight_down"
                let inject = "\(prefix)block_inject_weight"
                try Qwen4ExpModelInner.moveQuantization(
                    &checkpoint, from: [down, inject], to: [down])
                Qwen4ExpModelInner.mergeLinears(&weights, [down, inject], target: down)
            }
        }
        checkpoint.weights = weights
        return checkpoint
    }

    package func newHistory() -> CacheList {
        CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache())
    }

    /// A chain sees prior draft rows but can never overwrite accepted history.
    /// For split input the immutable prefix stays shared and only the short tail forks.
    package func draftHistory(_ history: CacheList, scratch: Bool) -> CacheList {
        if scratch, let kv = history[0] as? KVCacheSimple,
            let indexer = history[1] as? Qwen4ExpIndexerKeyCache,
            kv.offset > predictor.budget, kv.offset == indexer.offset,
            let view = kv.currentKeyValues(),
            view.keys.dtype == .bfloat16 || view.keys.dtype == .float16,
            let shared = indexer.sharedPrefixCopy(widenPooled: false)
        {
            let prefix = Qwen4KVPrefix(keys: view.keys, values: view.values)
            return CacheList(Qwen4SplitKV(prefix: prefix), shared)
        }
        return history.copy() as! CacheList
    }

    package func advance(
        _ ids: MLXArray, embeddings: MLXArray, previous: MLXArray,
        cache: CacheList
    ) -> MLXArray {
        predictor(ids, embeddings: embeddings, previous: previous, cache: cache)
    }

    package func mix(_ stream: MLXArray) -> MLXArray { predictor.mixer(stream).mixed }
}

private final class Qwen4MTPBlock: Module {
    @ModuleInfo(key: "pre_fc_norm_embedding") var embeddingNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var hiddenNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") var embeddingProjection: Linear
    @ModuleInfo(key: "fc_hidden") var hiddenProjection: Linear
    @ModuleInfo(key: "hyper_connection_mixer") var mixer: Qwen4ExpGatedResidual
    let layers: [Qwen4ExpDecoderLayer]
    let width: Int
    let budget: Int

    init(_ args: Qwen4ExpTextConfiguration) {
        var layer = args
        layer.pleLayerIds = []
        layer.layerTypes = ["full_attention"]
        layer.hiddenLayers = 1
        let d = args.hiddenSize
        width = d
        budget = args.indexerBudget
        _embeddingNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: d, eps: args.rmsNormEps)
        _hiddenNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: d * args.hcCount, eps: args.rmsNormEps)
        _embeddingProjection.wrappedValue = Linear(d, d, bias: false)
        _hiddenProjection.wrappedValue = Linear(d, d, bias: false)
        _mixer.wrappedValue = Qwen4ExpGatedResidual(layer, useCombine: false)
        layers = [Qwen4ExpDecoderLayer(layer, layerIndex: 0)]
        super.init()
    }

    func callAsFunction(
        _ ids: MLXArray, embeddings: MLXArray, previous: MLXArray,
        cache: CacheList
    ) -> MLXArray {
        let x = embeddingProjection(embeddingNorm(embeddings))
        let h = hiddenProjection(hiddenNorm(previous).reshaped(ids.dim(0), ids.dim(1), -1, width))
        let input = (h + x[0..., 0..., .newAxis, 0...]).reshaped(previous.shape)
        let mask = createAttentionMask(h: input, cache: cache[0])
        return layers[0](
            input, mask: mask, convMask: nil, cache: cache, ids: ids, rotary: .mtp)
    }
}

/// `weights` with FP8 weights in bfloat16: the blocks scaled by `weight_scale_inv`, and the
/// n-gram tables by their shared `weight_scale`, which also scales quantized tables.
private func qwen4ExpDecodingFP8(_ weights: [String: MLXArray]) -> [String: MLXArray] {
    var weights = weights
    for key in weights.keys.sorted() where key.hasSuffix(".weight_scale_inv") {
        let name = String(key.dropLast("_scale_inv".count))
        let scaleInv = weights.removeValue(forKey: key)!
        if let weight = weights[name] {
            weights[name] = qwen4ExpDequantizedFP8(weight, scaleInv: scaleInv)
        }
    }
    for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.weight_scale") {
        let prefix = key.dropLast("weight_scale".count)
        let scale = weights.removeValue(forKey: key)!
        for name in weights.keys where name.hasPrefix(prefix) {
            var value = weights[name]!
            if value.dtype == .uint8, name.hasSuffix(".weight") {
                value = fromFP8(value, dtype: scale.dtype)
            }
            if value.dtype.isFloatingPoint {
                weights[name] = value * scale
            }
        }
    }
    return weights
}

/// An FP8 weight with one scale for each 128 x 128 block, in bfloat16.
private func qwen4ExpDequantizedFP8(_ weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
    let block = 128
    let (rows, columns) = (weight.dim(0), weight.dim(1))
    let padded = padded(
        fromFP8(weight, dtype: .bfloat16),
        widths: [
            .init((0, (block - rows % block) % block)),
            .init((0, (block - columns % block) % block)),
        ])
    let (paddedRows, paddedColumns) = (padded.dim(0), padded.dim(1))
    let scaled =
        padded.reshaped(paddedRows / block, block, paddedColumns / block, block)
        * scaleInv[0..., .newAxis, 0..., .newAxis]
    return scaled.reshaped(paddedRows, paddedColumns)[..<rows, ..<columns].asType(.bfloat16)
}
