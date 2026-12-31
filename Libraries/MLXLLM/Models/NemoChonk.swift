// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Configuration for NemoChonk text checkpoints. The layer pattern counts attention
/// and feed-forward sublayers separately, while the cache has one entry per block.
public struct NemoChonkConfiguration: Codable, Sendable, ModelConfigurationValidating {
    struct GDP: Codable, Sendable {
        struct Decay: Codable, Sendable {
            let activation: String
            let lowerBound: Float?
            enum CodingKeys: String, CodingKey {
                case activation
                case lowerBound = "lower_bound"
            }
        }
        let nQkHeads: Int
        let nVHeads: Int
        let qkHeadDim: Int
        let vHeadDim: Int
        let convKernelSize: Int
        let numHouseholder: Int
        let decay: Decay?
        let outputGate: String?
        enum CodingKeys: String, CodingKey {
            case nQkHeads = "n_qk_heads"
            case nVHeads = "n_v_heads"
            case qkHeadDim = "qk_head_dim"
            case vHeadDim = "v_head_dim"
            case convKernelSize = "conv_kernel_size"
            case numHouseholder = "num_householder"
            case decay
            case outputGate = "output_gate"
        }
    }
    struct DSA: Codable, Sendable {
        let nHeads: Int
        let headDim: Int
        let topK: Int
        let normEps: Float
        let ropeHeadDim: Int?
        enum CodingKeys: String, CodingKey {
            case nHeads = "n_heads"
            case headDim = "head_dim"
            case topK = "topk"
            case normEps = "norm_eps"
            case ropeHeadDim = "rope_head_dim"
        }
    }
    struct MoE: Codable, Sendable {
        let numExperts: Int
        let numExpertsPerTok: Int
        let expertHiddenDim: Int
        let expertLatentDim: Int
        let routedScale: Float
        let renormStrategy: String
        let routerBiasSpace: String
        enum CodingKeys: String, CodingKey {
            case numExperts = "num_experts"
            case numExpertsPerTok = "num_experts_per_tok"
            case expertHiddenDim = "expert_hidden_dim"
            case expertLatentDim = "expert_latent_dim"
            case routedScale = "routed_scale"
            case renormStrategy = "renorm_strategy"
            case routerBiasSpace = "router_bias_space"
        }
    }
    struct Residual: Codable, Sendable {
        struct WideResidual: Codable, Sendable {
            let numResiduals: Int
            let wideEmbedding: Bool?
            enum CodingKeys: String, CodingKey {
                case numResiduals = "num_residuals"
                case wideEmbedding = "wide_embedding"
            }
        }
        let wideResidual: WideResidual
        enum CodingKeys: String, CodingKey {
            case wideResidual = "wide_residual"
        }
    }
    struct MTP: Codable, Sendable {
        let nLayers: Int
        let depth: Int
        let normStrategy: String
        let isMoE: Bool
        let shortcutMoE: Bool?
        let dsa: DSA
        enum CodingKeys: String, CodingKey {
            case nLayers = "n_layers"
            case normStrategy = "norm_strategy"
            case isMoE = "is_moe"
            case shortcutMoE = "shortcut_moe"
            case dsa, depth
        }
    }
    let mtp: MTP?
    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let hybridLayerPattern: String
    let squaredReluTanhClampScale: Float
    let gdp: GDP
    let dsa: DSA
    let moe: MoE
    let residual: Residual
    let tieWordEmbeddings: Bool?
    enum CodingKeys: String, CodingKey {
        case mtp
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case hybridLayerPattern = "hybrid_layer_pattern"
        case squaredReluTanhClampScale = "squared_relu_tanh_clamp_scale"
        case gdp
        case dsa
        case moe
        case residual
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    var streams: Int { residual.wideResidual.numResiduals }

    // The pattern counts attention and feed-forward sublayers separately.
    var blocks: [String] {
        var result = [String]()
        for c in hybridLayerPattern {
            if c == "M" || c == "*" {
                result.append(String(c))
            } else if c == "-" || c == "E", result.last?.count == 1 {
                result[result.count - 1].append(c)
            } else {
                return []
            }
        }
        return result
    }

    /// Throws if the layer pattern, head dimensions, or routing settings are unsupported.
    public func validateModelConfiguration() throws {
        func invalid(_ reason: String) -> ModelFactoryError {
            .invalidConfiguration("NemoChonk: " + reason)
        }
        guard !blocks.isEmpty, hybridLayerPattern.count == numHiddenLayers else {
            throw invalid("hybrid_layer_pattern must describe num_hidden_layers sublayers.")
        }
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, streams > 0, rmsNormEps > 0
        else {
            throw invalid("Model dimensions, streams and rms_norm_eps must be positive.")
        }
        guard tieWordEmbeddings != true, residual.wideResidual.wideEmbedding != true else {
            throw invalid("Tied or wide embeddings are unsupported.")
        }
        guard gdp.nQkHeads > 0, gdp.nQkHeads == gdp.nVHeads else {
            throw invalid("gdp.n_qk_heads and gdp.n_v_heads must be equal and positive.")
        }
        guard gdp.qkHeadDim > 0, gdp.vHeadDim > 0, gdp.convKernelSize > 0, gdp.numHouseholder > 0
        else {
            throw invalid("GDP head widths, conv_kernel_size and num_householder must be positive.")
        }
        guard (gdp.decay?.activation ?? "softplus") == "softplus",
            (gdp.outputGate ?? "mamba2") == "mamba2"
        else {
            throw invalid("GDP requires softplus decay and a mamba2 output gate.")
        }
        guard numAttentionHeads > 0, numKeyValueHeads == 1, headDim > 0 else {
            throw invalid("Attention requires positive dimensions and num_key_value_heads = 1.")
        }
        guard dsa.nHeads > 0, dsa.headDim > 0, dsa.topK > 0, dsa.normEps > 0 else {
            throw invalid("DSA n_heads, head_dim, topk and norm_eps must be positive.")
        }
        guard (dsa.ropeHeadDim ?? 0) == 0 else {
            throw invalid("Rotary index keys are unsupported. dsa.rope_head_dim must be zero.")
        }
        guard moe.numExpertsPerTok > 0, moe.numExpertsPerTok <= moe.numExperts else {
            throw invalid("moe.num_experts_per_tok must be between 1 and \(moe.numExperts).")
        }
        guard moe.expertHiddenDim > 0, moe.expertLatentDim > 0 else {
            throw invalid("moe.expert_hidden_dim and moe.expert_latent_dim must be positive.")
        }
        guard moe.renormStrategy == "NORMALIZED_SIGMOID",
            ["score", "logit"].contains(moe.routerBiasSpace)
        else {
            throw invalid("MoE requires NORMALIZED_SIGMOID and router_bias_space score or logit.")
        }
    }
}

// Keep the time axis out of the matrix rows during verification. This selects
// the same reduction as a decode step while broadcasting one set of weights.
func nemoProject(_ layer: Linear, _ x: MLXArray, verifying: Bool, decode: NanoDecode = .stock)
    -> MLXArray
{
    guard verifying else { return decode.project(layer, x) }
    if x.dim(0) == 1, type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear,
        q.mode == .affine, q.bias == nil
    {
        let y = quantizedMM(
            x.swappedAxes(0, 1), expandedDimensions(q.weight, axis: 0),
            scales: expandedDimensions(q.scales, axis: 0),
            biases: q.biases.map { expandedDimensions($0, axis: 0) },
            groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        return y.swappedAxes(0, 1)
    }
    return nemoSteps(x) { layer($0) }
}

// Materialize strided two-row slices so MLX sees the usual decode batch.
private func nemoSteps(_ x: MLXArray, _ step: (MLXArray) -> MLXArray) -> MLXArray {
    concatenated(
        (0 ..< x.dim(1)).map { i in step(x[0..., i ..< (i + 1), 0...].contiguous()) }, axis: 1)
}

// MARK: - Gated DeltaProduct

private let computeDecay: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { aLog, a, dtBias in
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

final class NemoGDP: Module {
    private let decode: NanoDecode
    let gdp: NemoChonkConfiguration.GDP
    let eps: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "o_gate") var oGate: Linear
    @ModuleInfo(key: "beta_proj") var betaProj: Linear
    @ModuleInfo(key: "decay_proj") var decayProj: Linear
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "o_norm") var oNorm: MLXArray
    let conv1d: Conv1d
    private let inputProjection = FusedQuantizedLinearProjectionCache()

    init(_ args: NemoChonkConfiguration, decode: NanoDecode = .stock) {
        self.decode = decode
        let gdp = args.gdp
        self.gdp = gdp
        eps = args.rmsNormEps
        let heads = gdp.nQkHeads
        let reflections = gdp.numHouseholder
        let hidden = args.hiddenSize
        let queryWidth = heads * gdp.qkHeadDim
        let valueWidth = heads * gdp.vHeadDim
        let channels = queryWidth + (queryWidth + valueWidth) * reflections
        _qProj.wrappedValue = Linear(hidden, queryWidth, bias: false)
        _kProj.wrappedValue = Linear(hidden, queryWidth * reflections, bias: false)
        _vProj.wrappedValue = Linear(hidden, valueWidth * reflections, bias: false)
        _oGate.wrappedValue = Linear(hidden, valueWidth, bias: false)
        _oProj.wrappedValue = Linear(valueWidth, hidden, bias: false)
        _decayProj.wrappedValue = Linear(hidden, heads, bias: false)
        _betaProj.wrappedValue = Linear(hidden, heads * reflections, bias: false)
        _aLog.wrappedValue = .zeros([heads])
        _dtBias.wrappedValue = .zeros([heads])
        _oNorm.wrappedValue = .ones([valueWidth])
        conv1d = Conv1d(
            inputChannels: channels, outputChannels: channels, kernelSize: gdp.convKernelSize,
            groups: channels, bias: false)
    }

    override func updateModule(key: String, _ value: Any) throws {
        inputProjection.invalidate()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        inputProjection.invalidate()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    @discardableResult
    func prepareProjection() throws -> Bool {
        guard let q = qProj as? QuantizedLinear, q.bits == 4, q.groupSize == 64, q.mode == .affine
        else {
            return false
        }
        return try inputProjection.prepare(
            enabled: true, linears: [qProj, kProj, vProj, oGate, decayProj, betaProj]
        ) { views in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(views[0]), "k_proj": .value(views[1]),
                    "v_proj": .value(views[2]), "o_gate": .value(views[3]),
                    "decay_proj": .value(views[4]), "beta_proj": .value(views[5]),
                ]), verify: [])
        }
    }

    private func project(_ x: MLXArray, verification: NemoVerification?) -> (
        qkv: MLXArray, gate: MLXArray, decay: MLXArray, beta: MLXArray
    ) {
        // Larger matmuls can change the reduction order when the output width changes.
        if !training, x.dim(0) == 1, x.dim(1) == 1, let fused = inputProjection.fused {
            let channels = conv1d.weight.dim(0)
            let end = channels + gdp.nVHeads * gdp.vHeadDim
            let parts = split(fused(x), indices: [channels, end, end + gdp.nQkHeads], axis: -1)
            return (parts[0], parts[1], parts[2], parts[3])
        }
        func apply(_ layer: Linear) -> MLXArray {
            if verification?.shareGDPWeights == true,
                let projected = nemoSharedVerificationProjection(layer, x)
            {
                return projected
            }
            return nemoProject(layer, x, verifying: verification != nil, decode: decode)
        }
        return (
            concatenated([apply(qProj), apply(kProj), apply(vProj)], axis: -1),
            apply(oGate), apply(decayProj), apply(betaProj)
        )
    }

    func callAsFunction(_ x: MLXArray, cache: MambaCache?, verification: NemoVerification? = nil)
        -> MLXArray
    {
        let b = x.dim(0)
        let t = x.dim(1)
        let h = gdp.nQkHeads
        let dk = gdp.qkHeadDim
        let dv = gdp.vHeadDim
        let r = gdp.numHouseholder
        // Preserve the single-step kernel when the checkpoint can fuse GDP.
        if let verification, let cache, !training, b == 1,
            inputProjection.fused != nil
                || (dtBias.dtype == x.dtype && dk == 128 && dv == 64 && r == 3)
        {
            var snapshots = [[MLXArray]]()
            let result = nemoSteps(x) { step in
                let y = self(step, cache: cache)
                snapshots.append(cache.state)
                return y
            }
            verification.record(cache, snapshots: snapshots)
            return result
        }
        let (qkv, gate, decayInput, betaInput) = project(x, verification: verification)
        let history =
            cache?[0]
            ?? MLXArray.zeros([b, gdp.convKernelSize - 1, qkv.dim(-1)], dtype: qkv.dtype)
        let input = concatenated([history, qkv], axis: 1)
        cache?[0] = input[0..., t..., 0...]
        let state = cache?[1] ?? MLXArray.zeros([b, h, dv, dk], dtype: .float32)
        if verification == nil, !training, t == 1, b == 1, dk == 128, dv == 64, r == 3, h > 1,
            gdp.convKernelSize == 4, Device.defaultDevice().deviceType == .gpu,
            input.dtype == conv1d.weight.dtype, input.dtype == gate.dtype,
            input.dtype == oNorm.dtype, decayInput.dtype == input.dtype,
            dtBias.dtype == input.dtype, betaInput.dtype == input.dtype, state.dtype == .float32,
            state.shape == [1, h, dv, dk], input.shape == [1, 4, h * (dk + r * (dk + dv))],
            [.float32, .float16, .bfloat16].contains(input.dtype)
        {
            let (y, next) = nemoDeltaDecode(
                input: input, conv: conv1d.weight, gate: gate, decay: decayInput,
                beta: betaInput, aLog: aLog, bias: dtBias, norm: oNorm, state: state,
                eps: eps, floor: gdp.decay?.lowerBound.map { exp($0) } ?? 0)
            cache?[1] = next
            return oProj(y)
        }
        let mixed = split(silu(conv1d(input)), indices: [h * dk, h * dk * (1 + r)], axis: -1)
        // Combine the query and normalization scales before rounding to Float.
        let queryScale = 1 / Float(dk)
        let keyScale = pow(Float(dk), -0.5)
        let normEps = 1e-6 / Float(dk)
        let q =
            MLXFast.rmsNorm(mixed[0].reshaped(b, t, h, dk), weight: .mlxNone, eps: normEps)
            * queryScale
        let k =
            MLXFast.rmsNorm(mixed[1].reshaped(b, t * r, h, dk), weight: .mlxNone, eps: normEps)
            * keyScale
        let v = mixed[2].reshaped(b, t * r, h, dv)
        var decay = computeDecay(aLog, decayInput, dtBias)
        if let lower = gdp.decay?.lowerBound { decay = maximum(decay, exp(lower)) }
        let beta = sigmoid(betaInput.asType(.float32)).reshaped(b, t * r, h)
        let (y, next) = nemoDeltaProduct(
            q: q, k: k, v: v, decay: decay.asType(q.dtype), beta: beta.asType(q.dtype),
            state: state, capture: verification != nil
        )
        if let verification, let cache {
            verification.record(cache, history: input, states: next)
        } else {
            cache?[1] = next
        }
        let gated = y * silu(gate).reshaped(b, t, h, dv)
        let normalized =
            MLXFast.rmsNorm(gated, weight: .mlxNone, eps: eps).reshaped(b, t, h * dv) * oNorm
        if verification?.shareGDPWeights == true,
            let projected = nemoSharedVerificationProjection(oProj, normalized)
        {
            return projected
        }
        return nemoProject(oProj, normalized, verifying: verification != nil, decode: decode)
    }
}

// MARK: - Sparse attention

// Sparse attention needs every index key, but no values or pooled blocks.
private final class NemoIndexerCache: BaseKVCache, AuxiliaryKVCache, BatchableKVCache {
    // Mirror the attention batch's padding and admission through the same row operations.
    // Index keys have no values, so use a single placeholder channel per position.
    private var batch: BatchKVCache?

    private static func placeholder(_ key: MLXArray) -> MLXArray {
        MLXArray.zeros([key.dim(0), 1, key.dim(2), 1], dtype: key.dtype)
    }

    static func merge(_ caches: [any KVCache]) throws -> any BatchableKVCache {
        guard let rows = caches as? [NemoIndexerCache], let first = rows.first,
            rows.allSatisfy({ $0.headDim == first.headDim && $0.batch == nil })
        else { throw ModelFactoryError.invalidConfiguration("Incompatible Nemo index rows") }
        let storage: [any KVCache] = rows.map { row in
            let cache = KVCacheSimple()
            if let key = row.state.first {
                _ = cache.update(keys: key, values: placeholder(key))
            }
            return cache
        }
        let merged = NemoIndexerCache(headDim: first.headDim)
        merged.batch = try BatchKVCache.merge(storage) as? BatchKVCache
        merged.offset = merged.batch?.offset ?? 0
        return merged
    }

    func filter(batchIndices: MLXArray) {
        batch?.filter(batchIndices: batchIndices)
        offset = batch?.offset ?? 0
    }
    func validateExtension(other: any KVCache) throws {
        guard let batch, let other = other as? NemoIndexerCache, headDim == other.headDim,
            let addition = other.batch
        else {
            throw ModelFactoryError.invalidConfiguration("Incompatible Nemo index batches")
        }
        try batch.validateExtension(other: addition)
    }
    func extend(other: any KVCache) {
        guard let batch, let addition = (other as? NemoIndexerCache)?.batch else {
            preconditionFailure("Expected validated Nemo index batches")
        }
        batch.extend(other: addition)
        offset = batch.offset
    }
    func extract(_ index: Int) -> any KVCache {
        let row = NemoIndexerCache(headDim: headDim)
        row.state = Array(batch?.extract(index).state.prefix(1) ?? [])
        return row
    }
    override func prepare(lengths: [Int]?) { batch?.prepare(lengths: lengths) }
    override func prepare(lengths: MLXArray?) { batch?.prepare(lengths: lengths) }
    override func finalize() {
        batch?.finalize()
        if let batch { offset = batch.offset }
    }

    override class var serializedClassName: String? { "MLXLLM.NemoIndexerCache" }
    static let registration = Result { try registerKVCacheType(NemoIndexerCache.self) }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard state.count <= 1,
            state.allSatisfy({ $0.ndim == 4 && $0.dim(1) == 1 && $0.dim(3) > 0 })
        else { throw CorruptState() }
        let headDim: Int?
        if metaState == [""] {
            // Earlier caches stored only the key tensor.
            headDim = state.first?.dim(3)
        } else {
            guard metaState.count == 1, let width = Int(metaState[0]), width > 0,
                state.allSatisfy({ $0.dim(3) == width })
            else { throw CorruptState() }
            headDim = width
        }
        let cache = NemoIndexerCache(headDim: headDim)
        cache.state = state
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Invalid NemoChonk index cache. Expected one key tensor matching the saved head width."
        }
    }

    private let headDim: Int?

    init(headDim: Int?) {
        self.headDim = headDim
        super.init()
    }

    override var metaState: [String] {
        get { [(headDim ?? keys?.dim(3)).map(String.init) ?? ""] }
        set { precondition(newValue == metaState) }
    }

    private var keys: MLXArray?
    private let step = 256

    var estimatedGrowth: (bytesPerToken: Int, fixedBytes: Int) {
        guard let keys, keys.dim(2) > 0 else { return (0, 0) }
        let row = keys.nbytes / keys.dim(2)
        return (row, (step - 1) * row)
    }

    func append(_ new: MLXArray) -> MLXArray {
        if let batch {
            let (result, _) = batch.update(keys: new, values: Self.placeholder(new))
            offset = batch.offset
            return result
        }
        let end = offset + new.dim(2)
        let buffer: MLXArray
        if let keys, end <= keys.dim(2) {
            buffer = keys
        } else {
            let capacity = (end + step - 1) / step * step
            let extra = MLXArray.zeros(
                [new.dim(0), 1, capacity - offset, new.dim(3)], dtype: new.dtype)
            buffer = offset == 0 ? extra : concatenated(state + [extra], axis: 2)
            keys = buffer
        }
        buffer[.ellipsis, offset ..< end, 0...] = new
        offset = end
        return buffer[.ellipsis, ..<end, 0...]
    }

    override func innerState() -> [MLXArray] { batch?.innerState() ?? [keys].compactMap { $0 } }

    override var state: [MLXArray] {
        get {
            if let batch { return batch.innerState() }
            guard let keys else { return [] }
            return [keys[.ellipsis, ..<offset, 0...]]
        }
        set {
            keys = newValue.first
            offset = keys?.dim(2) ?? 0
        }
    }

    override var isTrimmable: Bool { true }

    override func trim(_ n: Int) -> Int {
        if let batch {
            let count = batch.trim(n)
            offset = batch.offset
            return count
        }
        let count = Swift.min(offset, Swift.max(0, n))
        offset -= count
        return count
    }

    override func copy() -> any KVCache {
        let cache = NemoIndexerCache(headDim: headDim)
        if batch == nil { cache.state = state }
        cache.batch = batch?.copy() as? BatchKVCache
        cache.offset = offset
        return cache
    }
}

private final class NemoIndexer: Module {
    private let decode: NanoDecode
    let dsa: NemoChonkConfiguration.DSA
    @ModuleInfo(key: "q_input_norm") var inputNorm: LayerNorm
    @ModuleInfo(key: "wq_b") var wq: Linear
    @ModuleInfo var wk: Linear
    @ModuleInfo(key: "k_norm") var keyNorm: LayerNorm
    @ModuleInfo(key: "weights_proj") var weights: Linear

    init(_ args: NemoChonkConfiguration, dsa: NemoChonkConfiguration.DSA, decode: NanoDecode) {
        self.decode = decode
        let hidden = args.hiddenSize
        self.dsa = dsa
        _inputNorm.wrappedValue = LayerNorm(dimensions: hidden, eps: dsa.normEps)
        _keyNorm.wrappedValue = LayerNorm(dimensions: dsa.headDim, eps: dsa.normEps)
        _wq.wrappedValue = Linear(hidden, dsa.nHeads * dsa.headDim, bias: false)
        _wk.wrappedValue = Linear(hidden, dsa.headDim, bias: false)
        _weights.wrappedValue = Linear(hidden, dsa.nHeads, bias: false)
    }

    func keys(_ x: MLXArray, cache: NemoIndexerCache?) -> MLXArray {
        let key = keyNorm(decode.project(wk, x)).reshaped(x.dim(0), 1, x.dim(1), dsa.headDim)
        return cache?.append(key) ?? key
    }

    func callAsFunction(_ x: MLXArray, keys: MLXArray, mask: MLXArray?) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let n = keys.dim(2)
        let q = decode.project(wq, inputNorm(x)).reshaped(b, t, dsa.nHeads, dsa.headDim)
            .swappedAxes(1, 2).asType(
                .float32)
        let w =
            (decode.project(weights, x).asType(.float32)
            * pow(Float(dsa.headDim * dsa.nHeads), -0.5))
            .swappedAxes(1, 2)[.ellipsis, .newAxis]
        let kt = keys.asType(.float32).swappedAxes(-1, -2)
        // Accumulate one index head at a time during prefill to bound score storage.
        var scores: MLXArray
        if t == 1 {
            scores = (maximum(matmul(q, kt), 0) * w).sum(axis: 1, keepDims: true)
        } else {
            func score(_ i: Int) -> MLXArray {
                let range = i ..< i + 1
                return maximum(matmul(q[0..., range], kt), 0) * w[0..., range]
            }
            scores = score(0)
            for i in 1 ..< dsa.nHeads { scores = scores + score(i) }
        }
        if let mask { scores = which(mask, scores, MLXArray(-Float.infinity)) }
        return argPartition(scores, kth: n - dsa.topK, axis: -1)[.ellipsis, (n - dsa.topK)...]
    }
}

private final class NemoAttention: Module {
    private let decode: NanoDecode
    let heads: Int
    let dim: Int
    let indexer: NemoIndexer
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(
        _ args: NemoChonkConfiguration, dsa: NemoChonkConfiguration.DSA? = nil,
        decode: NanoDecode = .stock
    ) {
        self.decode = decode
        heads = args.numAttentionHeads
        dim = args.headDim
        indexer = NemoIndexer(args, dsa: dsa ?? args.dsa, decode: decode)
        _qProj.wrappedValue = Linear(args.hiddenSize, heads * dim, bias: false)
        _kProj.wrappedValue = Linear(args.hiddenSize, dim, bias: false)
        _vProj.wrappedValue = Linear(args.hiddenSize, dim, bias: false)
        _oProj.wrappedValue = Linear(heads * dim, args.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cache: CacheList?) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let q = decode.project(qProj, x).reshaped(b, t, heads, dim).swappedAxes(1, 2)
        var k = decode.project(kProj, x).reshaped(b, 1, t, dim)
        var v = decode.project(vProj, x).reshaped(b, 1, t, dim)
        let topK = indexer.dsa.topK
        let scale = pow(Float(dim), -0.5)
        let indexCache = cache?[1] as? NemoIndexerCache
        let kv = cache?[0]
        let offset = kv?.offset ?? 0
        let n = offset + t
        let y: MLXArray
        let padding =
            (kv as? BatchKVCache)?.leftPadding
            ?? (kv as? BatchQuantizedKVCache)?.leftPadding
        if decode.padding, t == 1, n <= topK, let batch = kv as? BatchKVCache, let padding {
            // Start at each row's first key so padding does not shift the reduction.
            if indexCache != nil { _ = indexer.keys(x, cache: indexCache) }
            let (k, v) = batch.update(keys: k, values: v)
            y = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, leftPadding: padding)
        } else if let padding {
            let keys = indexer.keys(x, cache: indexCache)
            var mask = createCausalMask(n: t, offset: offset, leftPadding: padding)
            if n > topK {
                let indices = indexer(x, keys: keys, mask: mask)
                let selected = putAlong(
                    MLXArray.zeros([b, 1, t, n], dtype: .bool), indices,
                    values: MLXArray(true), axis: -1)
                mask = selected & mask
            }
            y = attentionWithCacheUpdate(
                queries: q, keys: k, values: v, cache: kv, scale: scale, mask: .array(mask))
        } else if n <= topK {
            // Every causal key fits. Save index keys for later decode without scoring them.
            if indexCache != nil { _ = indexer.keys(x, cache: indexCache) }
            y = attentionWithCacheUpdate(
                queries: q, keys: k, values: v, cache: kv, scale: scale,
                mask: t == 1 ? .none : .causal)
        } else {
            let keys = indexer.keys(x, cache: indexCache)
            // Only a plain cache exposes rows for a sparse gather at decode.
            let plain = kv as? KVCacheSimple
            if let plain { (k, v) = plain.update(keys: k, values: v) }
            if t == 1, plain != nil {
                let indices = indexer(x, keys: keys, mask: nil)
                let rows = broadcast(indices.swappedAxes(2, 3), to: [b, 1, topK, dim])
                y = MLXFast.scaledDotProductAttention(
                    queries: q, keys: takeAlong(k, rows, axis: 2),
                    values: takeAlong(v, rows, axis: 2), scale: scale, mask: .none)
            } else {
                // Native caches append each tile. Plain caches already hold the whole prefix.
                let native = plain == nil ? kv : nil
                func attend(_ range: Range<Int>, mask: MLXFast.ScaledDotProductAttentionMaskMode)
                    -> MLXArray
                {
                    let rows = native == nil ? 0 ..< (offset + range.upperBound) : range
                    return attentionWithCacheUpdate(
                        queries: q[0..., 0..., range], keys: k[0..., 0..., rows],
                        values: v[0..., 0..., rows], cache: native, scale: scale, mask: mask)
                }
                var parts = [MLXArray]()
                let prefix = max(0, topK - offset)
                if prefix > 0 { parts.append(attend(0 ..< prefix, mask: .causal)) }
                // Limit each FP32 score tile to 32 MiB, or one row for very long inputs.
                let tensorTiles =
                    native == nil && !training && b == 1 && heads == 16
                    && dim == 256 && topK <= 2048 && topK.isMultiple(of: 32)
                    && n >= 2 * topK && nemoHasTensorOps
                let scoreWidth = tensorTiles ? max(n, heads * topK) : n
                let blockSize = max(1, min(512, (8 * 1024 * 1024) / b / scoreWidth))
                for start in stride(from: prefix, to: t, by: blockSize) {
                    let end = min(t, start + blockSize)
                    let range = start ..< end
                    let length = offset + end
                    let causal = createCausalMask(n: range.count, offset: offset + start)
                    let indices = indexer(
                        x[0..., range], keys: keys[0..., 0..., ..<length], mask: causal)
                    // The dense prefix guarantees at least topK visible rows for every query.
                    if tensorTiles, length >= 2 * topK,
                        let sparse = nemoSparseAttention(
                            queries: q[0..., 0..., range], keys: k, values: v,
                            indices: indices, scale: scale)
                    {
                        parts.append(sparse)
                    } else {
                        let selected = putAlong(
                            MLXArray.zeros([b, 1, range.count, length], dtype: .bool),
                            indices, values: MLXArray(true), axis: -1)
                        parts.append(attend(range, mask: .array(selected & causal)))
                    }
                }
                y = parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
            }
        }
        return decode.project(oProj, y.swappedAxes(1, 2).reshaped(b, t, heads * dim))
    }
}

// MARK: - Feed-forward layers

private let clampedSquaredReLU: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { x, limit in
    let y = maximum(limit * tanh(x * (1 / limit)), 0)
    return y * y
}

func squaredReLU(_ x: MLXArray, limit: Float) -> MLXArray {
    if limit > 0 { return clampedSquaredReLU(x, MLXArray(limit).asType(x.dtype)) }
    let y = maximum(x, 0)
    return y * y
}

private final class NemoMLP: Module {
    private let decode: NanoDecode
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear
    let limit: Float

    init(_ args: NemoChonkConfiguration, width: Int, decode: NanoDecode) {
        self.decode = decode
        _w1.wrappedValue = Linear(args.hiddenSize, width, bias: false)
        _w2.wrappedValue = Linear(width, args.hiddenSize, bias: false)
        limit = args.squaredReluTanhClampScale
    }

    func callAsFunction(_ x: MLXArray, verifying: Bool) -> MLXArray {
        let hidden = squaredReLU(
            nemoProject(w1, x, verifying: verifying, decode: decode), limit: limit)
        return nemoProject(w2, hidden, verifying: verifying, decode: decode)
    }
}

private final class NemoExperts: Module {
    @ModuleInfo var w1: SwitchLinear
    @ModuleInfo var w2: SwitchLinear
    let limit: Float

    init(_ args: NemoChonkConfiguration) {
        let moe = args.moe
        _w1.wrappedValue = SwitchLinear(
            inputDims: moe.expertLatentDim, outputDims: moe.expertHiddenDim,
            numExperts: moe.numExperts,
            bias: false)
        _w2.wrappedValue = SwitchLinear(
            inputDims: moe.expertHiddenDim, outputDims: moe.expertLatentDim,
            numExperts: moe.numExperts,
            bias: false)
        limit = args.squaredReluTanhClampScale
    }

    func callAsFunction(_ latent: MLXArray, indices: MLXArray) -> MLXArray {
        var x = expandedDimensions(latent, axes: [-2, -3])
        var idx = indices
        var inverse: MLXArray?
        // Match the internal MLXLMCommon shouldSortExpertRoutes thresholds.
        let sorted = indices.size >= (w1 is QuantizedSwitchLinear ? 16 : 64)
        if sorted { (x, idx, inverse) = gatherSort(x: x, indices: indices) }
        x = squaredReLU(w1(x, idx, sortedIndices: sorted), limit: limit)
        x = w2(x, idx, sortedIndices: sorted)
        if let inverse { x = scatterUnsort(x: x, invOrder: inverse, shape: indices.shape) }
        return x.squeezed(axis: -2)
    }
}

private final class NemoMoE: Module {
    private let decode: NanoDecode
    var rankGroup: MLXDistributed.Group?
    let moe: NemoChonkConfiguration.MoE
    @ModuleInfo var gate: Linear
    @ParameterInfo(key: "router_biases") var routerBiases: MLXArray
    @ModuleInfo(key: "routed_expert_down_proj") var down: Linear
    @ModuleInfo(key: "routed_expert_up_proj") var up: Linear
    @ModuleInfo(key: "routed_expert_norm") var norm: RMSNorm
    @ModuleInfo(key: "switch_mlp") var experts: NemoExperts?
    let pages: NemoExpertPages.Layer?
    @ModuleInfo(key: "shared_experts") var shared: NemoMLP

    init(_ args: NemoChonkConfiguration, pages: NemoExpertPages.Layer?, decode: NanoDecode = .stock)
    {
        self.decode = decode
        self.pages = pages
        let moe = args.moe
        self.moe = moe
        _gate.wrappedValue = Linear(args.hiddenSize, moe.numExperts, bias: false)
        _routerBiases.wrappedValue = .zeros([moe.numExperts])
        _down.wrappedValue = Linear(args.hiddenSize, moe.expertLatentDim, bias: false)
        _up.wrappedValue = Linear(moe.expertLatentDim, args.hiddenSize, bias: false)
        _norm.wrappedValue = RMSNorm(dimensions: moe.expertLatentDim, eps: args.rmsNormEps)
        if pages == nil { _experts.wrappedValue = NemoExperts(args) }
        _shared.wrappedValue = NemoMLP(args, width: moe.expertHiddenDim, decode: decode)
    }

    // Forecasting can include near misses. Keep the real gate's top-k and weights unchanged.
    func forecastIDs(_ shortcut: MLXArray, count: Int) -> MLXArray {
        let logits = decode.project(gate, shortcut).asType(.float32)
        let selection = (moe.routerBiasSpace == "logit" ? logits : sigmoid(logits)) + routerBiases
        if supportsFusedRouterTopK(selection, k: count) {
            return fusedRouterTopK(
                selection: selection, values: selection, k: count, normalize: false,
                order: .descending
            ).0
        }
        return argSort(-selection, axis: -1)[.ellipsis, ..<count]
    }

    func route(_ shortcut: MLXArray, verifying: Bool = false) -> (MLXArray, MLXArray) {
        if verifying {
            // Fused decode routing and bulk partition can order ties differently.
            let rows = (0 ..< shortcut.dim(1)).map { i in
                route(shortcut[0..., i ..< (i + 1), 0...].contiguous())
            }
            return (
                concatenated(rows.map { $0.0 }, axis: 1), concatenated(rows.map { $0.1 }, axis: 1)
            )
        }
        let logits = decode.project(gate, shortcut).asType(.float32)
        let probs = sigmoid(logits)
        let selection = (moe.routerBiasSpace == "logit" ? logits : probs) + routerBiases
        let topExperts = moe.numExpertsPerTok
        let indices: MLXArray
        var weights: MLXArray
        if !training, supportsFusedRouterTopK(selection, k: topExperts) {
            // Bias affects selection only. Keep the sigmoid normalization and its epsilon below.
            (indices, weights) = fusedRouterTopK(
                selection: selection, values: probs, k: topExperts, normalize: false,
                order: .descending)
        } else {
            let order = argPartition(-selection, kth: topExperts - 1, axis: -1)
            indices = order[.ellipsis, ..<topExperts]
            weights = takeAlong(probs, indices, axis: -1)
        }
        weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20)
        weights = (weights * moe.routedScale).asType(shortcut.dtype)
        return (indices, weights)
    }

    func callAsFunction(
        _ x: MLXArray, shortcut: MLXArray,
        early: (MLXArray, MLXArray)?, verifying: Bool = false, stage: () -> Void = {}
    ) -> MLXArray {
        let (indices, weights) = early ?? route(shortcut, verifying: verifying)
        let common = shared(x, verifying: verifying)
        let latent = nemoProject(down, shortcut, verifying: verifying, decode: decode)
        let y: MLXArray
        if let pages {
            y = pages.project(
                latent, indices: indices, verifying: verifying, reusePrefill: decode.reusePrefill
            ) {
                if x.dim(1) == 1 || (verifying && early != nil) {
                    if early != nil {
                        asyncEval(common, latent)
                        stage()
                    } else {
                        eval(common, latent, indices)
                    }
                }
            }
        } else {
            y = experts!(latent, indices: indices)
        }
        var routed = (y * weights[.ellipsis, .newAxis]).sum(axis: -2)
        if let rankGroup { routed = MLXDistributed.allSum(routed, group: rankGroup) }
        return common + nemoProject(up, norm(routed), verifying: verifying, decode: decode)
    }
}

// MARK: - Wide residual streams

private let readStreams: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    x, weight in
    (x * expandedDimensions(weight.asType(x.dtype), axis: -1)).sum(axis: 2)
}

private let writeStreams: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
    inputs in
    let x = inputs[0]
    let update = inputs[1]
    let retain = expandedDimensions(inputs[2].asType(x.dtype), axis: -1)
    let write = expandedDimensions(inputs[3].asType(x.dtype), axis: -1)
    return [x * retain + expandedDimensions(update, axis: 2) * write]
}

private final class NemoConnection: Module {
    @ParameterInfo(key: "read_weight") var readWeight: MLXArray
    @ParameterInfo(key: "retain_weight") var retainWeight: MLXArray
    @ParameterInfo(key: "write_weight") var writeWeight: MLXArray

    init(_ count: Int) {
        _readWeight.wrappedValue = MLXArray.ones([count]) / Float(count)
        _retainWeight.wrappedValue = .ones([count])
        _writeWeight.wrappedValue = .ones([count])
    }

    func write(_ x: MLXArray, _ update: MLXArray) -> MLXArray {
        writeStreams([x, update, retainWeight, writeWeight])[0]
    }
}

private final class NemoBlock: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "attn_conn") var attnConnection: NemoConnection
    @ModuleInfo(key: "linear_attn") var linear: NemoGDP?
    @ModuleInfo(key: "self_attn") var attention: NemoAttention?
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm?
    @ModuleInfo(key: "ffn_conn") var ffnConnection: NemoConnection?
    @ParameterInfo(key: "shortcut_read_weight") var shortcutWeight: MLXArray?
    @ModuleInfo(key: "shortcut_pre_norm") var shortcutNorm: RMSNorm?
    @ModuleInfo var mlp: Module?

    init(
        _ args: NemoChonkConfiguration, block: String, pages: NemoExpertPages.Layer?,
        decode: NanoDecode
    ) {
        func norm() -> RMSNorm { RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps) }
        _inputNorm.wrappedValue = norm()
        _attnConnection.wrappedValue = NemoConnection(args.streams)
        if block.first == "M" {
            _linear.wrappedValue = NemoGDP(args, decode: decode)
        } else {
            _attention.wrappedValue = NemoAttention(args, decode: decode)
        }
        if block.count == 2 {
            _postNorm.wrappedValue = norm()
            _ffnConnection.wrappedValue = NemoConnection(args.streams)
            if block.last == "E" {
                _shortcutNorm.wrappedValue = norm()
                _shortcutWeight.wrappedValue = MLXArray.ones([args.streams]) / Float(args.streams)
                _mlp.wrappedValue = NemoMoE(args, pages: pages, decode: decode)
            } else {
                _mlp.wrappedValue = NemoMLP(args, width: args.intermediateSize, decode: decode)
            }
        }
    }

    func callAsFunction(
        _ streams: MLXArray, cache: KVCache?, verification: NemoVerification? = nil,
        next: NemoBlock? = nil
    )
        -> MLXArray
    {
        // The shortcut reads the incoming streams, independent of this block's mixer.
        var early: (MLXArray, MLXArray)?
        var shortcutInput: MLXArray?
        var destination: NemoExpertPages.Layer?
        var prediction: MLXArray?
        let decoding = streams.dim(1) == 1 || verification != nil
        func forecast(_ source: MLXArray, afterMixer: Bool) -> MLXArray? {
            guard decoding, let next, let moe = next.mlp as? NemoMoE,
                let page = moe.pages, let mode = page.stageMode, mode.predicts,
                mode.afterMixer == afterMixer, page.prefetch, let norm = next.shortcutNorm,
                let weight = next.shortcutWeight
            else { return nil }
            destination = page
            let approximation = norm(readStreams(source, weight))
            if mode.targetsSet {
                let count = min(
                    moe.moe.numExperts, moe.moe.numExpertsPerTok + (mode == .expand ? 6 : 0))
                if verification != nil {
                    let rows = (0 ..< approximation.dim(1)).map { i in
                        moe.forecastIDs(
                            approximation[0..., i ..< (i + 1), 0...].contiguous(), count: count)
                    }
                    return concatenated(rows, axis: 1)
                }
                return moe.forecastIDs(approximation, count: count)
            }
            return moe.route(approximation, verifying: verification != nil).0
        }
        func stageNext() {
            if let prediction { destination?.forecast(prediction) } else { destination?.replay() }
        }
        if streams.dim(1) == 1 || verification != nil, let moe = mlp as? NemoMoE,
            moe.pages?.prefetch == true,
            let shortcutNorm, let shortcutWeight
        {
            let input = shortcutNorm(readStreams(streams, shortcutWeight))
            shortcutInput = input
            let route = moe.route(input, verifying: verification != nil)
            early = route
        }
        prediction = forecast(streams, afterMixer: false)
        if let early {
            if let prediction { asyncEval(early.0, prediction) } else { asyncEval(early.0) }
        } else if let prediction {
            asyncEval(prediction)
        }
        if let next, let page = (next.mlp as? NemoMoE)?.pages,
            page.stageMode?.shouldReplay(
                sourcePartial: early != nil, destinationPartial: page.prefetch,
                decoding: streams.dim(1) == 1 || verification != nil) == true
        {
            // A resident layer never calls beforeReadback. Start its successor's
            // replay here without scheduling a read of the resident route.
            if early == nil {
                page.replay()
            } else {
                destination = page
            }
        }
        let x = inputNorm(readStreams(streams, attnConnection.readWeight))
        let update: MLXArray
        if let linear {
            update = linear(x, cache: cache as? MambaCache, verification: verification)
        } else if let attention {
            if verification != nil {
                // Each query must score exactly its own causal prefix, including at the sparse cutoff.
                update = nemoSteps(x) { attention($0, cache: cache as? CacheList) }
            } else {
                update = attention(x, cache: cache as? CacheList)
            }
        } else {
            preconditionFailure("Missing NemoChonk attention layer")
        }
        let y = attnConnection.write(streams, update)
        guard let ffnConnection, let postNorm else { return y }
        if let later = forecast(y, afterMixer: true) {
            prediction = later
            asyncEval(later)
        }
        let input = postNorm(readStreams(y, ffnConnection.readWeight))
        if let moe = mlp as? NemoMoE, let shortcutNorm, let shortcutWeight {
            // Routed experts read the pre-attention streams, shared experts the updated ones.
            let shortcut = shortcutInput ?? shortcutNorm(readStreams(streams, shortcutWeight))
            let output = ffnConnection.write(
                y,
                moe(
                    input, shortcut: shortcut, early: early, verifying: verification != nil,
                    stage: stageNext))
            if early == nil, prediction != nil {
                // Keep resident computation in flight while reading only the forecast.
                asyncEval(output)
                stageNext()
            }
            return output
        }
        guard let dense = mlp as? NemoMLP else {
            preconditionFailure("Missing NemoChonk feed-forward layer")
        }
        return ffnConnection.write(y, dense(input, verifying: verification != nil))
    }
}

// The prediction layer has ordinary residuals. Nano routes from its shortcut
// while Flash routes from the normalized input of the feed-forward sublayer.
final class NemoPredictionLayer: Module {
    @ModuleInfo(key: "input_layernorm") private var inputNorm: RMSNorm
    @ModuleInfo(key: "self_attn") private var attention: NemoAttention
    @ModuleInfo(key: "post_attention_layernorm") private var postNorm: RMSNorm
    @ModuleInfo(key: "shortcut_pre_norm") private var shortcutNorm: RMSNorm?
    @ModuleInfo private var mlp: NemoMoE

    init(_ args: NemoChonkConfiguration, dsa: NemoChonkConfiguration.DSA, shortcut: Bool) {
        func norm() -> RMSNorm { RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps) }
        _inputNorm.wrappedValue = norm()
        _attention.wrappedValue = NemoAttention(args, dsa: dsa)
        _postNorm.wrappedValue = norm()
        if shortcut { _shortcutNorm.wrappedValue = norm() }
        _mlp.wrappedValue = NemoMoE(args, pages: nil)
    }

    func newCache() -> CacheList {
        CacheList(KVCacheSimple(), NemoIndexerCache(headDim: attention.indexer.dsa.headDim))
    }

    func callAsFunction(_ input: MLXArray, cache: CacheList, lastOnly: Bool = false) -> MLXArray {
        // Every position updates attention and index history. Only the final
        // position needs the feed-forward layer when seeding a proposal.
        let full = input + attention(inputNorm(input), cache: cache)
        let last = lastOnly && input.dim(1) > 1
        let residual = last ? full[0..., (-1)..., 0...] : full
        let shortcut = last ? input[0..., (-1)..., 0...] : input
        let x = postNorm(residual)
        return residual + mlp(x, shortcut: shortcutNorm?(shortcut) ?? x, early: nil)
    }
}

private final class NemoChonkModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [NemoBlock]
    var ahead = [Int: Int]()
    @ParameterInfo(key: "head_read_weight") var headReadWeight: MLXArray
    let norm: RMSNorm

    init(_ args: NemoChonkConfiguration, pages: NemoExpertPages?, decode: NanoDecode) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        layers = args.blocks.enumerated().map {
            NemoBlock(args, block: $0.element, pages: pages?.layers[$0.offset], decode: decode)
        }
        _headReadWeight.wrappedValue = MLXArray.ones([args.streams]) / Float(args.streams)
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ tokens: MLXArray, cache: [KVCache]?, verification: NemoVerification? = nil
    ) -> MLXArray {
        return run(embedTokens(tokens), cache: cache, verification: verification)
    }

    func run(_ embeddings: MLXArray, cache: [KVCache]?, verification: NemoVerification? = nil)
        -> MLXArray
    {
        var streams = expandedDimensions(embeddings, axis: 2)
        for (i, layer) in layers.enumerated() {
            streams = layer(
                streams, cache: cache?[i], verification: verification,
                next: ahead[i].map { layers[$0] })
        }
        return norm(readStreams(streams, headReadWeight))
    }
}

/// NemoChonk decoder with recurrent and sparse attention blocks.
/// Checkpoint loading skips the optional multi-token prediction weights under `mtp.*`.
public final class NemoChonkModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    private let decode: NanoDecode
    public var toolCallFormat: ToolCallFormat? { .mistral }

    public var reasoningConfig: ReasoningConfig? {
        ReasoningConfig(
            startDelimiter: "[THINK]", endDelimiter: "[/THINK]",
            promptStrategy: .alwaysOn, isSpecialToken: true)
    }

    private let model: NemoChonkModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    public let kvHeads: [Int]
    let configuration: NemoChonkConfiguration

    let pages: NemoExpertPages?
    public convenience init(_ args: NemoChonkConfiguration) {
        self.init(args, pages: nil, decode: .resident(args))
    }
    init(_ args: NemoChonkConfiguration, pages: NemoExpertPages?, decode: NanoDecode = .stock) {
        self.decode = decode
        self.pages = pages
        configuration = args
        _ = NemoIndexerCache.registration
        model = NemoChonkModelInner(args, pages: pages, decode: decode)
        _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
        kvHeads = Array(repeating: args.numKeyValueHeads, count: args.blocks.count)
    }

    var isTensorParallel: Bool {
        model.layers.contains { ($0.mlp as? NemoMoE)?.rankGroup != nil }
    }

    func embedForPrediction(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }
    func predictionHidden(_ ids: MLXArray, cache: [KVCache], verification: NemoVerification? = nil)
        -> MLXArray
    {
        model(ids, cache: cache, verification: verification)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        decode.project(lmHead, model(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = model(input.tokens, cache: cache)
        return .init(
            logits: decode.project(
                lmHead, quantizedVocabularyProjectionInput(hidden, projection: lmHead)))
    }

    public func prepare() throws {
        for layer in model.layers { try layer.linear?.prepareProjection() }
    }

    /// Creates recurrent state and an unbounded cache for sparse attention.
    /// The indexer needs the full prefix even when the KV cache is quantized.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded cache.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: model.layers.count { $0.attention != nil })
        }
        try NemoIndexerCache.registration.get()
        return model.layers.map { layer in
            guard let attention = layer.attention else { return MambaCache() }
            let headDim = attention.indexer.dsa.headDim
            return CacheList(KVCacheSimple(), NemoIndexerCache(headDim: headDim))
        }
    }

    public var excludedCheckpointNamespaces: [String] {
        let experts =
            pages.map { bank in bank.layers.keys.map { "\(bank.root).\($0).mlp.switch_mlp" } } ?? []
        return ["mtp", "language_model.mtp", "vision_tower", "multi_modal_projector"] + experts
    }

    package func startExpertProfile() {
        for layer in pages?.layers.values ?? [:].values {
            layer.decodeProfile = NemoDecodeProfile()
        }
    }

    package func finishExpertProfile() -> [Int: [String: [UInt64]]] {
        var result = [Int: [String: [UInt64]]]()
        for (id, layer) in pages?.layers ?? [:] {
            result[id] = layer.decodeProfile?.snapshot
            layer.decodeProfile = nil
        }
        return result
    }

    package var stageCounts: [Int] {
        var counts = [Int](repeating: 0, count: 5)
        for layer in pages?.layers.values ?? [:].values {
            let row = layer.stageCounts
            for i in counts.indices { counts[i] += row[i] }
        }
        return counts
    }

    package var stagingByLayer: [[Int]] {
        guard let pages else { return [] }
        return pages.layers.keys.sorted().map { [$0] + pages.layers[$0]!.stageCounts }
    }

    /// Benchmark only. Configure once before the first prefill.
    package func configureStaging(_ name: String, layout: String, trace: [Int: [[Int]]]) throws {
        guard let pages, let mode = NemoExpertStaging.Mode(rawValue: name),
            let layout = NemoExpertStaging.Layout(rawValue: layout)
        else {
            throw NemoExpertPages.invalid("invalid staging configuration")
        }
        for (i, layer) in pages.layers {
            try layer.configureStaging(mode, layout: layout, trace: trace[i] ?? [])
        }
        if mode == .legacy || mode == .oracle || mode.predicts {
            let ids = pages.layers.keys.sorted()
            model.ahead = Dictionary(uniqueKeysWithValues: zip(ids, ids.dropFirst()))
        }
    }

    package var routeLog: [Int: [[Int]]] { pages?.layers.mapValues { $0.routeLog } ?? [:] }

    package var stagedExpertBytes: (prefill: Int, decode: Int) {
        pages?.layers.values.reduce((0, 0)) { sum, layer in
            let counts = layer.staged
            return (sum.0 + counts.prefill, sum.1 + counts.decode)
        } ?? (0, 0)
    }

    public var expertStatistics: (requests: Int, misses: Int, allocated: Int) {
        pages?.layers.values.reduce((0, 0, 0)) { sum, layer in
            let stats = layer.stats
            return (sum.0 + stats.0, sum.1 + stats.1, sum.2 + stats.2)
        } ?? (0, 0, 0)
    }
    public var loraLayers: [Module] { model.layers }
}

extension NemoChonkModel: BatchDecodableModel, ResumablePrefillModel {}

extension NemoChonkModel: TensorParallelImageModel {
    public var imageFeatureWidth: Int { configuration.hiddenSize }
    public var imagePositionWidth: Int { 0 }
    public var imagePlaceholderID: Int { 10 }

    public func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
    {
        let embeddings = model.embedTokens(tokens)
        input.insert(into: embeddings)
        let hidden = model.run(embeddings, cache: cache.isEmpty ? nil : cache)
        return decode.project(
            lmHead, quantizedVocabularyProjectionInput(hidden, projection: lmHead))
    }

    /// Split each routed expert's inner width. Replicate the mixer and routing
    /// so both ranks see the same shortcut and keep the single KV head intact.
    public func shard(group: MLXDistributed.Group) throws {
        guard pages == nil else { throw NemoExpertPages.invalid("Streaming requires one rank") }
        try validateShardable(self)
        let size = try group.size
        let width = configuration.moe.expertHiddenDim
        try requireDivisible(["expert width": width], by: size)
        let layers = model.layers.compactMap { $0.mlp as? NemoMoE }
        for layer in layers {
            guard layer.rankGroup == nil else { throw TensorParallelError.alreadySharded }
            if let q = layer.experts?.w2 as? any Quantized,
                !(width / size).isMultiple(of: q.groupSize)
            {
                throw ShardingError.quantizationGroup(
                    inputDimensions: width, groupSize: q.groupSize, across: size)
            }
        }
        for layer in layers {
            try shardInPlace(
                layer.experts!,
                predicate: { name, value in
                    (name.hasPrefix("w2.") ? -1 : value.ndim - 2, .count(1))
                }, group: group)
            layer.rankGroup = group
        }
    }
}
