//
//  Inkling2.swift
//  mlx-swift-lm
//

// Port of `mlx_lm/models/inkling2/{layers,model}.py` from jundot/mlx-lm@0c4c9919 (MIT), the
// draft mlx-lm support for Thinking Machines' Inkling 2 (ml-explore/mlx-lm#2061, #2086).
//
// Inkling 2 has no rotary embedding. Attention adds a learned relative-position bias and a
// per-token sink, keys and values pass through short causal convolutions, and each layer's
// input is an attention over the outputs of earlier blocks. Inkling 2 Mini runs its middle
// layers several times per token; each run of a layer has its own cache.
//
// The text model lives here so that MLXLLM's and MLXVLM's wrappers share it.

import Foundation
import MLX
import MLXNN

/// The process default for ``Inkling2TextModel/orderedVerification``.
private let inkling2DecodeOrder =
    ProcessInfo.processInfo.environment["MLX_INKLING2_DECODE_ORDER"] == "1"

private let routerScoreEpsilon: Float = 1e-20

/// `rms_norm` without a weight on `x` in float32, as `mx.fast.rms_norm(x, None, eps)`,
/// returned as `dtype`.
func inkling2UnitRMS(_ x: MLXArray, eps: Float = 1e-6, dtype: DType = .float32) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: nil, eps: eps).asType(dtype)
}

/// `norm(x).asType(dtype)`.
func inkling2Normed(_ norm: RMSNorm, _ x: MLXArray, dtype: DType) -> MLXArray {
    if inkling2UsesKernels(), x.dtype == .float32 {
        // MLX's float32 norm multiplies by the weight last, so applying it after the
        // unweighted norm gives the same bits, and the casts fuse into a compiled multiply.
        return (MLXFast.rmsNorm(x, weight: nil, eps: norm.eps) * norm.weight.asType(.float32))
            .asType(dtype)
    }
    return norm(x).asType(dtype)
}

func inkling2L2Clip(
    _ x: MLXArray, scale: MLXArray?, threshold: Float, useKernel: Bool = true
) -> MLXArray {
    if useKernel, inkling2L2ClipKernelTakes(x) {
        return inkling2L2ClipKernel(x, scale: scale, threshold: threshold)
    }
    var states = x.asType(.float32)
    if let scale {
        states = states * scale
    }
    let norm = sqrt((states * states).sum(axis: -1, keepDims: true))
    return (states * MLX.minimum(threshold / (norm + 1e-6), MLXArray(Float(1))))
        .asType(x.dtype)
}

/// The gate is capped before the product but not inside its sigmoid, as in the reference.
private func softcappedSwiGLU(
    gate: MLXArray, up: MLXArray, gateCap: Float, upCap: Float
) -> MLXArray {
    let gate32 = gate.asType(.float32)
    let up32 = up.asType(.float32)
    let gateCapped = tanh(gate32 / gateCap) * gateCap
    let upCapped = tanh(up32 / upCap) * upCap
    return (gateCapped * sigmoid(gate32) * upCapped).asType(gate.dtype)
}

private func usesGPU() -> Bool {
    Device.defaultDevice().deviceType == .gpu
}

// MARK: - Small modules

/// A learned per-head scale followed by an L2 clip.
final class Inkling2ScaledClip: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray
    let threshold: Float

    init(heads: Int, dimensions: Int, threshold: Float) {
        self.threshold = threshold
        _scale.wrappedValue = MLXArray.ones([heads, dimensions])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        inkling2L2Clip(x, scale: scale, threshold: threshold, useKernel: !training)
    }
}

/// Projects each query's relative state onto a bias profile over key distances.
final class Inkling2RelativeLogits: Module {
    @ParameterInfo(key: "proj") var projection: MLXArray

    init(relativeDim: Int, extent: Int) {
        _projection.wrappedValue = MLXArray.zeros([relativeDim, extent])
    }

    func callAsFunction(_ x: MLXArray, orderRows: Bool = false) -> MLXArray {
        let weight = projection.asType(x.dtype)
        guard orderRows else { return matmul(x, weight) }
        // Preserve the single request's head count in the matrix reduction.
        return concatenated((0 ..< x.dim(0)).map { matmul(x[$0 ..< $0 + 1], weight) })
    }
}

/// The convolution input: the previous `kernelSize - 1` positions, then `x` with masked
/// (padding) positions zeroed, in float32.
private func convolutionWindow(
    _ x: MLXArray, state: MLXArray?, mask: MLXArray?, kernelSize: Int
) -> MLXArray {
    var x = x.asType(.float32)
    if let mask {
        x = which(mask[.ellipsis, .newAxis], x, MLXArray(Float(0)))
    }
    let state =
        state ?? MLXArray.zeros([x.dim(0), kernelSize - 1, x.dim(-1)], dtype: .float32)
    return concatenated([state, x], axis: 1)
}

/// The last `count` valid positions of each row of `window`, which become the next state.
private func convolutionState(_ window: MLXArray, lengths: MLXArray?, count: Int) -> MLXArray {
    let positions: MLXArray
    if let lengths {
        let ends = clip(lengths, min: 0, max: window.dim(1) - count)
        positions = expandedDimensions(
            expandedDimensions(ends, axis: 1) + MLXArray(Int32(0) ..< Int32(count)), axis: -1)
    } else {
        positions = MLXArray(Int32(window.dim(1) - count) ..< Int32(window.dim(1)))
            .reshaped(1, count, 1)
    }
    // A gather copies, so the state does not keep the whole input alive.
    return takeAlong(window, positions, axis: 1)
}

/// A depthwise causal convolution with a residual, scaled by `1/sqrt(K + 1)`.
final class Inkling2ShortConvolution: Module {
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    let kernelSize: Int

    init(dimensions: Int, kernelSize: Int) {
        self.kernelSize = kernelSize
        _conv1d.wrappedValue = Conv1d(
            inputChannels: dimensions, outputChannels: dimensions, kernelSize: kernelSize,
            groups: dimensions, bias: false)
    }

    /// Returns the output and the next state: each row's last `kernelSize - 1` valid inputs.
    /// `lengths` are the rows' valid lengths of a right-padded batch prompt. With
    /// `keepWindow`, the second value is the whole window instead: the previous state, then
    /// the inputs, in float32.
    func callAsFunction(
        _ x: MLXArray, state: MLXArray?, mask: MLXArray?, lengths: MLXArray? = nil,
        forceReference: Bool = false, keepWindow: Bool = false
    ) -> (MLXArray, MLXArray) {
        if !forceReference, !training, mask == nil, lengths == nil, inkling2UsesKernels() {
            let (out, next) = inkling2ShortConvolutionKernel(x, state: state, weight: conv1d.weight)
            guard keepWindow else { return (out, next) }
            return (out, convolutionWindow(x, state: state, mask: nil, kernelSize: kernelSize))
        }
        let window = convolutionWindow(x, state: state, mask: mask, kernelSize: kernelSize)
        // As the reference, the convolution runs in the weight's dtype.
        var out = conv1d(window.asType(conv1d.weight.dtype)).asType(.float32)
        out = (out + x.asType(.float32)) / sqrt(Float(kernelSize + 1))
        return (
            out.asType(x.dtype),
            keepWindow ? window : convolutionState(window, lengths: lengths, count: kernelSize - 1)
        )
    }

    /// Keeps this process' channels; `groups` is fixed when a convolution is made.
    func shard(rank: Int, size: Int) {
        let channels = conv1d.weight.dim(0) / size
        let conv = Conv1d(
            inputChannels: channels, outputChannels: channels, kernelSize: kernelSize,
            groups: channels, bias: false)
        conv.update(
            parameters: ModuleParameters.unflattened([
                "weight": contiguous(conv1d.weight.split(parts: size, axis: 0)[rank])
            ]))
        update(modules: ModuleChildren(values: ["conv1d": .value(conv)]))
    }
}

/// A causal convolution whose per-head taps add a projection of `dynamicInput` to static
/// taps, scaled by `1/sqrt(2K + 1)`.
final class Inkling2DynamicConvolution: Module {
    @ParameterInfo(key: "static_weight") var staticWeight: MLXArray
    @ModuleInfo(key: "weight_proj") var weightProjection: Linear
    let kernelSize: Int
    var heads: Int

    init(dimensions: Int, inputDimensions: Int, heads: Int, kernelSize: Int) {
        self.kernelSize = kernelSize
        self.heads = heads
        _staticWeight.wrappedValue = MLXArray.zeros([kernelSize, dimensions])
        _weightProjection.wrappedValue = Linear(inputDimensions, heads * kernelSize, bias: false)
    }

    /// Returns the output and the next state or the window, as ``Inkling2ShortConvolution``
    /// does.
    func callAsFunction(
        _ x: MLXArray, dynamicInput: MLXArray, state: MLXArray?, mask: MLXArray?,
        lengths: MLXArray?, keepWindow: Bool = false, decodeOrder: Bool = false
    ) -> (MLXArray, MLXArray) {
        let (B, L, C) = (x.dim(0), x.dim(1), x.dim(2))
        let K = kernelSize
        let dynamicWeights = inkling2Projection(
            weightProjection, dynamicInput, decodeOrder: decodeOrder
        ).asType(.float32)
            .reshaped(B, L, heads, 1, K)
        let staticWeights = staticWeight.asType(.float32).T.reshaped(heads, -1, K)
        let weights = staticWeights + dynamicWeights

        let window = convolutionWindow(x, state: state, mask: mask, kernelSize: K)
        let windows = stacked(
            (0 ..< K).map { lag in window[0..., (K - 1 - lag) ..< (K - 1 - lag + L)] },
            axis: -1
        ).reshaped(B, L, heads, -1, K)
        var out = (windows * weights).sum(axis: -1).reshaped(B, L, C)
        out = (out + x.asType(.float32)) / sqrt(Float(2 * K + 1))
        return (
            out.asType(x.dtype),
            keepWindow ? window : convolutionState(window, lengths: lengths, count: K - 1)
        )
    }
}

/// Attention of learned queries over the depth sources of each token: the completed
/// blocks and the current partial block, all unit-RMS float32 `[B, L, D]`.
/// Returns `[B, L, Q, D]`. The kernel has no gradient, so training passes
/// `useKernel: false`.
func inkling2DepthAttention(
    blocks: MLXArray?, partial: MLXArray, query: MLXArray, useKernel: Bool = true
) -> MLXArray {
    let query = query.asType(.float32).reshaped(-1, partial.dim(-1))
    let scale = pow(Float(partial.dim(-1)), -0.5)
    if useKernel, inkling2UsesKernels(), let blocks, blocks.dim(0) > 0 {
        return inkling2DepthAttentionKernel(
            blocks: blocks, partial: partial, query: query, scale: scale)
    }
    var sources = partial[.newAxis]
    if let blocks, blocks.dim(0) > 0 {
        sources = concatenated([blocks, sources], axis: 0)
    }
    sources = sources.movedAxis(source: 0, destination: -2)
    let weights = softmax(matmul(sources, query.T) * scale, axis: -2, precise: true)
    return matmul(weights.swappedAxes(-1, -2), sources)
}

/// Learned depth-attention queries (an attention residual).
final class Inkling2DepthQuery: Module {
    @ParameterInfo(key: "query") var query: MLXArray

    init(dimensions: Int, queries: Int = 1) {
        _query.wrappedValue =
            queries == 1
            ? MLXArray.zeros([dimensions], dtype: .float32)
            : MLXArray.zeros([queries, dimensions], dtype: .float32)
    }

    func callAsFunction(blocks: MLXArray?, partial: MLXArray) -> MLXArray {
        inkling2DepthAttention(
            blocks: blocks, partial: partial, query: query, useKernel: !training)
    }
}

/// Mixes a message from the previous loop pass into a layer input.
final class Inkling2MessageGate: Module {
    @ModuleInfo(key: "down_proj") var downProjection: Linear
    @ModuleInfo(key: "forget_gate_proj") var forgetGate: Linear
    @ModuleInfo(key: "message_gate_proj") var messageGate: Linear

    init(dimensions: Int, rank: Int) {
        _downProjection.wrappedValue = Linear(2 * dimensions, rank, bias: false)
        _forgetGate.wrappedValue = Linear(rank, dimensions, bias: false)
        _messageGate.wrappedValue = Linear(rank, dimensions, bias: false)
    }

    /// Mixes row `gate` of `messages` `[B, L, 4, D]` into `x`; both are float32.
    fileprivate func callAsFunction(
        _ x: MLXArray, messages: Inkling2Messages, gate: Int, decodeOrder: Bool
    ) -> MLXArray {
        let message = messages.raw[.ellipsis, gate, 0...]
        var states = concatenated(
            [inkling2UnitRMS(x), messages.normed[.ellipsis, gate, 0...]],
            axis: -1)
        let dtype =
            (downProjection as? QuantizedLinear)?.scales.dtype ?? downProjection.weight.dtype
        states = inkling2Projection(
            downProjection, states.asType(dtype), decodeOrder: decodeOrder
        )
        .asType(.float32)
        let forget = tanh(inkling2Projection(forgetGate, states, decodeOrder: decodeOrder))
        let gain = tanh(inkling2Projection(messageGate, states, decodeOrder: decodeOrder))
        return (1 - forget) * x + gain * message
    }
}

/// The message queries of every looped layer: query, key, value and MLP.
final class Inkling2MessageInput: Module {
    @ParameterInfo(key: "query") var query: MLXArray

    init(dimensions: Int, loopedLayers: Int) {
        _query.wrappedValue = MLXArray.zeros([loopedLayers, 4, dimensions], dtype: .float32)
    }

    func callAsFunction(_ bank: Inkling2MessageBank, loopedLayer: Int) -> MLXArray {
        // A slice, not an index: an index gathers.
        inkling2DepthAttention(
            blocks: bank.blocks, partial: bank.partial,
            query: query[loopedLayer ..< loopedLayer + 1].squeezed(axis: 0), useKernel: !training)
    }
}

/// What a loop pass hands the next: the blocks it completed and its unit-RMS output.
struct Inkling2MessageBank {
    let blocks: MLXArray?
    let partial: MLXArray
}

// MARK: - Experts

/// An expert projection whose NVFP4 form carries a per-expert global scale.
final class Inkling2SwitchLinear: SwitchLinear {
    override public func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode)
        -> Module
    {
        guard mode == .nvfp4 else {
            return super.toQuantized(groupSize: groupSize, bits: bits, mode: mode)
        }
        return Inkling2ScaledSwitchLinear(self, groupSize: groupSize, bits: bits, mode: mode)
    }
}

/// NVFP4 experts with a global scale per expert, in MLX's convention: the output is
/// multiplied by `global_scale / (448 * 6)`. Applied after the matmul, so it also runs on
/// the CPU.
final class Inkling2ScaledSwitchLinear: QuantizedSwitchLinear {
    static let unitScale: Float = 448 * 6

    @ParameterInfo(key: "global_scale") var globalScale: MLXArray

    override init(
        _ other: SwitchLinear, groupSize: Int = 16, bits: Int = 4, mode: QuantizationMode = .nvfp4
    ) {
        _globalScale.wrappedValue =
            MLXArray.ones([other.numExperts], dtype: .float32) * Self.unitScale
        super.init(other, groupSize: groupSize, bits: bits, mode: mode)
    }

    override public func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let y = super.callAsFunction(x, indices, sortedIndices: sortedIndices)
        let scale = (globalScale[indices] / Self.unitScale).asType(y.dtype)
        return y * scale.reshaped(scale.shape + [1, 1])
    }
}

/// Routed experts. `gate_up_proj` keeps the checkpoint's rows, which alternate between
/// gate and up.
final class Inkling2Experts: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUpProjection: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProjection: SwitchLinear
    let gateCap: Float
    let upCap: Float

    init(_ args: Inkling2TextConfiguration) {
        _gateUpProjection.wrappedValue = Inkling2SwitchLinear(
            inputDims: args.hiddenSize, outputDims: 2 * args.intermediateSize,
            numExperts: args.routedExperts, bias: false)
        _downProjection.wrappedValue = Inkling2SwitchLinear(
            inputDims: args.intermediateSize, outputDims: args.hiddenSize,
            numExperts: args.routedExperts, bias: false)
        gateCap = args.gateSoftcap
        upCap = args.upSoftcap
    }

    /// Evaluate short NVFP4 verify blocks in expert order and return the original route order.
    func orderedVerify(_ x: MLXArray, indices: MLXArray) -> MLXArray? {
        guard inkling2UsesKernels(), !training, x.dtype == .bfloat16,
            x.ndim == 3, x.dim(0) == 1, (2 ... 4).contains(x.dim(1)),
            indices.ndim == 3, indices.dim(0) == 1, indices.dim(1) == x.dim(1),
            indices.dim(2) > 0,
            let gateUp = Inkling2FusedExpertTensors(gateUpProjection, inputDimensions: x.dim(2)),
            let down = Inkling2FusedExpertTensors(
                downProjection, inputDimensions: gateUp.weight.dim(1) / 2),
            gateUp.weight.dim(0) == down.weight.dim(0),
            down.weight.dim(1) == x.dim(2),
            gateUp.supportsOrderedVerify(pairs: indices.size, inputDimensions: x.dim(2)),
            down.supportsOrderedVerify(
                pairs: indices.size, inputDimensions: gateUp.weight.dim(1) / 2)
        else { return nil }

        let routes = indices.flattened().asType(.uint32)
        let order = argSort(routes)
        let gateUpRows = inkling2OrderedExpertProjection(
            x, experts: gateUp, routes: routes, order: order, pairsPerInput: indices.dim(2))
        let activated = softcappedSwiGLU(
            gate: gateUpRows[.ellipsis, .stride(from: 0, by: 2)],
            up: gateUpRows[.ellipsis, .stride(from: 1, by: 2)],
            gateCap: gateCap, upCap: upCap)
        let projected = inkling2OrderedExpertProjection(
            activated, experts: down, routes: routes, order: order, pairsPerInput: 1)
        return projected.reshaped(indices.shape + [x.dim(2)])
    }

    /// `[..., k, D]` expert outputs for `x` `[..., D]` and `indices` `[..., k]`.
    func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        Self.project(
            x, indices: indices, quantized: gateUpProjection is QuantizedSwitchLinear,
            gateCap: gateCap, upCap: upCap, gateUp: gateUpProjection.callAsFunction,
            down: downProjection.callAsFunction)
    }

    static func project(
        _ x: MLXArray, indices: MLXArray, quantized: Bool, gateCap: Float, upCap: Float,
        orderRows: Bool = false,
        gateUp: (MLXArray, MLXArray, Bool) -> MLXArray,
        down: (MLXArray, MLXArray, Bool) -> MLXArray
    ) -> MLXArray {
        var x = expandedDimensions(x, axes: [-2, -3])
        let sort =
            !orderRows && shouldSortExpertRoutes(routeCount: indices.size, quantized: quantized)
        var routes = indices
        var inverseOrder = MLXArray()
        if sort {
            (x, routes, inverseOrder) = gatherSort(x: x, indices: indices)
        }
        let gateUp = gateUp(x, routes, sort)
        let activated = softcappedSwiGLU(
            gate: gateUp[.ellipsis, .stride(from: 0, by: 2)],
            up: gateUp[.ellipsis, .stride(from: 1, by: 2)],
            gateCap: gateCap, upCap: upCap)
        var y = down(activated, routes, sort)
        if sort {
            y = scatterUnsort(x: y, invOrder: inverseOrder, shape: indices.shape)
        }
        return y.squeezed(axis: -2)
    }
}

/// Sigmoid router: top-k by score plus correction bias, weights from the unbiased scores,
/// renormalized and scaled.
final class Inkling2Router: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray
    let topK: Int
    let routeScale: Float

    init(_ args: Inkling2TextConfiguration) {
        topK = args.expertsPerToken
        routeScale = args.routeScale
        _weight.wrappedValue = MLXArray.zeros(
            [args.routedExperts, args.hiddenSize], dtype: .float32)
        _correctionBias.wrappedValue = MLXArray.zeros([args.routedExperts], dtype: .float32)
    }

    func callAsFunction(
        _ x: MLXArray, forceReference: Bool = false, decodeOrder: Bool = false
    ) -> (indices: MLXArray, weights: MLXArray) {
        let inputs = x.asType(.float32)
        let w = weight.asType(.float32)
        let logits = decodeOrder ? inkling2MatrixVector(w, inputs) : matmul(inputs, w.T)
        if !forceReference, !training, usesGPU(), supportsFusedRouterTopK(logits, k: topK) {
            if let routed = inkling2SIMDRouterKernel(
                logits: logits, bias: correctionBias.asType(.float32), k: topK,
                routeScale: routeScale)
            {
                return routed
            }
            return inkling2RouterKernel(
                logits: logits, bias: correctionBias.asType(.float32), k: topK,
                routeScale: routeScale)
        }
        let scores = sigmoid(logits)
        let biased = scores + correctionBias.asType(.float32)
        if !training, usesGPU(), supportsFusedRouterTopK(biased, k: topK) {
            let (indices, weights) = fusedRouterTopK(
                selection: biased, values: scores, k: topK, normalize: true,
                order: .descending)
            return (indices, weights * routeScale)
        }
        // The choice of experts has no gradient; the weights of the chosen ones do.
        let indices = stopGradient(
            argPartition(-biased, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var weights = takeAlong(scores, indices, axis: -1)
        weights = weights / (weights.sum(axis: -1, keepDims: true) + routerScoreEpsilon)
        return (indices, weights * routeScale)
    }
}

final class Inkling2SparseMoE: Module {
    @ModuleInfo(key: "gate") var router: Inkling2Router
    @ModuleInfo(key: "experts") var experts: Inkling2Experts?
    let pages: Inkling2ExpertPages.Layer?

    /// The group the experts are split across, once the block holds a shard.
    var shardingGroup: MLXDistributed.Group?
    var routeObserver: ((MLXArray) -> Void)?

    init(_ args: Inkling2TextConfiguration, pages: Inkling2ExpertPages.Layer? = nil) {
        self.pages = pages
        _router.wrappedValue = Inkling2Router(args)
        if pages == nil { _experts.wrappedValue = Inkling2Experts(args) }
    }

    func callAsFunction(
        _ x: MLXArray, orderedVerify: Bool = false, orderRows: Bool = false,
        forward: Inkling2ExpertPages.Forward? = nil, expertWeights: [MLXArray]? = nil
    ) -> MLXArray {
        let (indices, weights) = router(x, decodeOrder: orderRows)
        if let routeObserver {
            forward?.finish()
            routeObserver(indices)
        }
        if let pages {
            let outputs =
                expertWeights.map {
                    pages.project(x, indices: indices, weights: $0, orderRows: orderRows)
                } ?? pages(x, indices: indices, orderRows: orderRows, forward: forward)
            return combine(outputs, weights: weights, dtype: x.dtype)
        }
        guard let experts else { preconditionFailure("Missing Inkling experts") }
        let outputs =
            (orderedVerify && shardingGroup == nil && inkling2OrderedVerifyExpertsEnabled
                ? experts.orderedVerify(x, indices: indices) : nil)
            ?? experts(x, indices: indices)
        guard let shardingGroup else {
            return combine(outputs, weights: weights, dtype: x.dtype)
        }
        let y = combine(outputs, weights: weights, dtype: .float32)
        return MLXDistributed.allSum(y, group: shardingGroup).asType(x.dtype)
    }

    /// The experts' outputs `[..., k, D]` weighted and summed in float32, as `dtype`.
    func combine(
        _ outputs: MLXArray, weights: MLXArray, dtype: DType, forceReference: Bool = false
    ) -> MLXArray {
        if !forceReference, !training, usesGPU() {
            return inkling2ExpertCombineKernel(outputs, weights: weights, dtype: dtype)
        }
        return weightedExpertSum(outputs.asType(.float32), weights).asType(dtype)
    }
}

// MARK: - Attention

/// The caches of one layer visit. `positions` stores each key's position plus one, written
/// through a cache of the same kind as `keyValues`, so it follows every trim, wrap, merge
/// and roll of the keys; a zero marks a slot that holds no key.
///
/// The four convolution states, of the key, value, post-attention and post-MLP
/// convolutions, are the slots of one `ArraysCache`. When generation asks for a rewind window
/// (``KVCacheConfiguration/Rewind``), each convolution has an ``Inkling2ConvolutionCache``
/// instead, which also keeps its last call's inputs, so a speculative round can step back
/// over the positions it rejects.
struct Inkling2VisitCache {
    let keyValues: KVCache
    let positions: KVCache
    let convolutions: [ArraysCache]
    var promptChunk = false
    var decodeRows: Inkling2DecodeRows?

    /// Whether the convolutions keep their last call's inputs. Their calls then return
    /// windows.
    var rewinds: Bool { convolutions.count > 1 }

    /// Each row's valid length during a ragged prefill.
    var lengths: MLXArray? { convolutions[0].currentLengths }

    func makeMask(N: Int) -> MLXArray? { convolutions[0].makeMask(N: N) }

    // Custom caches may not support copying. A probe must never advance live
    // history, even when the rotating window wraps during the tentative step.
    var canProbe: Bool {
        func supported(_ cache: KVCache) -> Bool {
            cache is BatchKVCache || cache is BatchRotatingKVCache
        }
        return !promptChunk && !rewinds && type(of: convolutions[0]) == ArraysCache.self
            && lengths == nil && supported(keyValues) && supported(positions)
            && (0 ..< 4).allSatisfy { state($0) != nil }
    }

    /// The state of convolution `i`.
    func state(_ i: Int) -> MLXArray? { rewinds ? convolutions[i][0] : convolutions[0][i] }

    /// Stores what the four convolutions return for `length` new positions: their next
    /// states, or, with ``rewinds``, their windows.
    func commit(_ results: [MLXArray], length: Int) {
        guard rewinds else {
            for (i, state) in results.enumerated() {
                convolutions[0][i] = state
            }
            convolutions[0].advance(length)
            return
        }
        precondition(lengths == nil, "A rewindable Inkling 2 cache holds one unpadded row")
        for (cache, window) in zip(convolutions, results) {
            (cache as! Inkling2ConvolutionCache).record(window: window, length: length)
        }
    }
}

/// One convolution's state and its last call's inputs, for a cache with a rewind window.
///
/// A staged speculative round writes through an auxiliary entry and trims it back to the
/// accepted positions, so this cache joins rounds whose sliding layers stage their keys.
/// (LFM2 rewinds its `RewindableConvolutionCache`s in place instead, which a wrapped ring
/// cannot.)
///
/// A round's trim steps back within its one verify call, so, as in mlx-vlm, the cache keeps
/// only that call's window, and the state and a trim are views of it. The base class's rolling
/// history copies on every call and trim instead: Inkling 2 Mini's 192 convolutions record
/// every step, and those copies cost about 3 ms of each.
final class Inkling2ConvolutionCache: RewindableConvolutionCache, AuxiliaryKVCache {
    override class var serializedClassName: String? { "Inkling2ConvolutionCache" }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        let restored = try RewindableConvolutionCache.restore(state: state, metaState: metaState)
        return (restored as! RewindableConvolutionCache).converted()
    }

    override func copy() -> any KVCache { converted() }

    /// Records a call's window: the previous state, then `length` inputs, in float32. Its end
    /// is the next state, and the history a trim steps back over.
    func record(window: MLXArray, length: Int) {
        if length == 1 && Inkling2Verification.ordered {
            // Reference verification issues several singleton writes per round.
            // Keep the entire rewind window until the accepted prefix is known.
            record(
                input: window[0..., (-1)...], initialState: window[0..., ..<stateLength],
                currentState: window[0..., 1...])
            return
        }
        // A prompt keeps only what a trim can step back over, as a copy that frees the rest.
        let history =
            length > rollbackCapacity
            ? contiguous(window[0..., (length - rollbackCapacity)...]) : window
        self[0] = history[0..., (history.dim(1) - stateLength)...]
        self[1] = history
        offset += length
        advance(length)
    }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        guard n > 0, n <= maxTrimCount, let history = self[1] else { return 0 }
        let retained = history[0..., ..<(history.dim(1) - n)]
        self[0] = retained[0..., (retained.dim(1) - stateLength)...]
        self[1] = retained
        offset -= n
        return n
    }
}

extension RewindableConvolutionCache {
    /// A copy as an ``Inkling2ConvolutionCache``.
    fileprivate func converted() -> Inkling2ConvolutionCache {
        let cache = Inkling2ConvolutionCache(
            stateLength: stateLength, rollbackCapacity: rollbackCapacity)
        copyContents(to: cache)
        return cache
    }
}

/// A sliding layer's keys and values, or their positions, for a cache with a rewind window: a
/// ring of `window + reserve` slots, position `p` in slot `p % capacity`, then one slot of
/// zeros.
///
/// A write of up to `reserve + 1` positions, such as a speculative round's verify, goes in
/// place. Once the ring has wrapped, the call reads the whole ring in ring order: the stored
/// positions say where each key belongs, and the zero slot takes each query's sink (see
/// ``Inkling2Attention/ringAttention``). Before that, the slots up to the offset are in order
/// and the call reads them. A wrapped rotating cache returns its keys in temporal order
/// instead, which copies the window on every call, and a staged round copies it again to
/// append the staged keys. Longer writes, prompts, return the last `window - 1` positions in
/// temporal order and then the new ones, for the prefill kernel.
///
/// A trim of up to `reserve` positions only moves the offset. What the trimmed write left is
/// ahead of every later query, so masked, until a write replaces it, and what it overwrote is
/// older than any later query's window. A speculative round writes through this auxiliary
/// entry and trims it back, as mlx-vlm's rounds write their rotating caches and roll back.
final class Inkling2RingCache: BaseKVCache, AuxiliaryKVCache {
    override class var serializedClassName: String? { "Inkling2RingCache" }

    let window: Int
    let reserve: Int
    private var keys: MLXArray?
    private var values: MLXArray?
    /// The furthest offset written. A trim reaches at most `reserve` back from it.
    private var furthest = 0

    /// A multi-token prefill leaves the ordinary rotating cache in temporal order.
    /// Once full, its next singleton overwrites slot zero. Remember that phase across
    /// subsequent writes and rollbacks, independently of this larger ring's cursor.
    private var decodeOrigin = 0
    // An ordinary ring filled by exactly one window keeps the transposed
    // prompt layout until the next multi-row write. Restored tensors are contiguous.
    private var keepsPromptLayout = false

    /// The oldest query in the block fixes the initial rotation. Each later query
    /// replaces just one column. Keep the arithmetic inside MLX's decode attention.
    func decodeWindows(keys: MLXArray, values: MLXArray, positions: MLXArray, count: Int)
        -> (keys: MLXArray, values: MLXArray, positions: MLXArray)
    {
        let end = offset - count + 1
        precondition(count > 0 && end >= window)
        if window == 1024, count <= 4, keys.dim(0) == 1, keys.dim(3) == 128,
            values.dim(3) == 128, keys.dtype == .bfloat16, values.dtype == .bfloat16,
            inkling2UsesKernels()
        {
            let split = (end - decodeOrigin) % window
            return inkling2DecodeWindowsKernel(
                keys: keys, values: values, positions: positions, rows: count,
                start: (end - split) % capacity, split: split, capacity: capacity)
        }
        let slots = decodeSlots(count: count)
        func windows(_ x: MLXArray) -> MLXArray {
            x.take(slots, axis: 2).squeezed(axis: 0).transposed(1, 0, 2, 3)
        }
        return (windows(keys), windows(values), positions.take(slots, axis: 1).squeezed(axis: 0))
    }

    /// Map each full window to the physical slots ordinary one-token attention reads.
    /// The newest prefix of that layout comes before the older suffix. Even a cyclic
    /// permutation changes the floating-point reduction, despite identical visible keys.
    func decodeSlots(count: Int) -> MLXArray {
        precondition(count > 0 && offset - count + 1 >= window)
        var indices = [Int32]()
        indices.reserveCapacity(count * window)
        for end in (offset - count + 1) ... offset {
            let split = (end - decodeOrigin) % window
            for run in runs(from: end - split, count: split)
                + runs(from: end - window, count: window - split)
            {
                indices.append(
                    contentsOf: Int32(run.slots.lowerBound) ..< Int32(run.slots.upperBound))
            }
        }
        return MLXArray(indices, [count, window])
    }

    init(window: Int, reserve: Int) {
        precondition(window > 0 && reserve > 0)
        self.window = window
        self.reserve = reserve
        super.init()
    }

    var capacity: Int { window + reserve }

    override var maxSize: Int? { window }

    override var evictedTokenCount: Int { Swift.max(0, offset - capacity) }

    /// Whether a write of `count` positions goes in place, so that its call reads the ring.
    func writesInPlace(_ count: Int) -> Bool { count <= reserve + 1 }

    override func innerState() -> [MLXArray] { [keys, values].compactMap { $0 } }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        update(keys: keys, values: values, promptChunk: false)
    }

    /// A short multi-token prompt remainder has the same width as a verify block.
    /// Only the former returns temporal order and resets the next decode slot.
    func update(keys newKeys: MLXArray, values newValues: MLXArray, promptChunk: Bool)
        -> (MLXArray, MLXArray)
    {
        let count = newKeys.dim(2)
        if keys == nil {
            func zeros(_ x: MLXArray) -> MLXArray {
                MLXArray.zeros([x.dim(0), x.dim(1), capacity + 1, x.dim(3)], dtype: x.dtype)
            }
            (keys, values) = (zeros(newKeys), zeros(newValues))
        }
        var presented: (MLXArray, MLXArray)?
        if (promptChunk && count > 1) || !writesInPlace(count) {
            // Concatenating even an empty history changes the leading strides
            // and therefore the CPU attention reduction on the first prompt.
            if Inkling2Verification.ordered && offset == 0 {
                presented = (newKeys, newValues)
                keepsPromptLayout = count == window
            } else {
                let previous = Swift.min(offset, window - 1)
                presented = (
                    concatenated([recent(keys!, previous), newKeys], axis: 2),
                    concatenated([recent(values!, previous), newValues], axis: 2)
                )
                keepsPromptLayout = false
            }
        }
        // The last `capacity` positions of a long write fill the ring.
        let written = Swift.min(count, capacity)
        for (slots, rows) in runs(from: offset + count - written, count: written) {
            let rows = (count - written + rows.lowerBound) ..< (count - written + rows.upperBound)
            keys![.ellipsis, slots, 0...] = newKeys[.ellipsis, rows, 0...]
            values![.ellipsis, slots, 0...] = newValues[.ellipsis, rows, 0...]
        }
        offset += count
        if presented != nil {
            decodeOrigin = offset >= window ? offset % window : 0
        }
        furthest = Swift.max(furthest, offset)
        if let presented {
            return presented
        }
        if count == 1 && offset > window && Inkling2Verification.ordered {
            // Return the same physical order as an ordinary rotating cache, including
            // the singleton at the end of a prompt or a partially accepted round.
            let slots = decodeSlots(count: 1).flattened()
            func gathered(_ x: MLXArray) -> MLXArray {
                let ordered = x.take(slots, axis: 2)
                return keepsPromptLayout ? ordered : contiguous(ordered)
            }
            return (gathered(keys!), gathered(values!))
        }
        // Until the ring wraps, its slots hold the positions in order.
        if furthest <= capacity {
            return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...])
        }
        return (keys!, values!)
    }

    /// Whether the write of `count` positions just made returned the ring in ring order: an
    /// in-place write once the ring has wrapped.
    func returnedRing(writing count: Int) -> Bool {
        writesInPlace(count) && furthest > capacity
    }

    /// The slots of `count` positions from `start`, and their rows among those positions, as
    /// at most two runs.
    private func runs(from start: Int, count: Int) -> [(slots: Range<Int>, rows: Range<Int>)] {
        guard count > 0 else { return [] }
        let first = start % capacity
        let head = Swift.min(count, capacity - first)
        var runs = [(slots: first ..< first + head, rows: 0 ..< head)]
        if head < count {
            runs.append((slots: 0 ..< count - head, rows: head ..< count))
        }
        return runs
    }

    /// The last `count` positions before the offset, in temporal order.
    private func recent(_ ring: MLXArray, _ count: Int) -> MLXArray {
        let parts = runs(from: offset - count, count: count).map {
            ring[.ellipsis, $0.slots, 0...]
        }
        return switch parts.count {
        case 0: ring[.ellipsis, ..<0, 0...]
        case 1: parts[0]
        default: concatenated(parts, axis: 2)
        }
    }

    override var isTrimmable: Bool { true }

    override func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= reserve
    }

    override var maxTrimCount: Int {
        Swift.max(0, Swift.min(offset, reserve - (furthest - offset)))
    }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        guard n > 0, n <= maxTrimCount else { return 0 }
        offset -= n
        return n
    }

    override func copy() -> any KVCache {
        let copy = Inkling2RingCache(window: window, reserve: reserve)
        // New array objects: a write assigns through a subscript, which would reach a shared one.
        copy.keys = keys.map { $0[.ellipsis] }
        copy.values = values.map { $0[.ellipsis] }
        copy.offset = offset
        copy.furthest = furthest
        copy.decodeOrigin = decodeOrigin
        copy.keepsPromptLayout = keepsPromptLayout
        return copy
    }

    override var state: [MLXArray] {
        get { innerState() }
        set {
            precondition(newValue.isEmpty || newValue.count == 2, "a ring holds keys and values")
            keys = newValue.first
            values = newValue.count == 2 ? newValue[1] : nil
        }
    }

    override var metaState: [String] {
        get {
            let fields = ["\(offset)", "\(furthest)", "\(window)", "\(reserve)"]
            return decodeOrigin == 0 ? fields : fields + [String(decodeOrigin)]
        }
        set {
            assertionFailure(
                "Inkling2RingCache.metaState cannot be set directly; restore through prompt-cache loading."
            )
        }
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        let numbers = metaState.compactMap { Int($0) }
        guard (4 ... 5).contains(metaState.count), numbers.count == metaState.count else {
            throw KVCacheError(message: "Corrupt prompt cache: invalid Inkling2RingCache metadata.")
        }
        let (offset, furthest, window, reserve) = (numbers[0], numbers[1], numbers[2], numbers[3])
        // Legacy caches did not record the phase of their last prefill.
        let origin = numbers.count == 5 ? numbers[4] : 0
        guard window > 0, reserve > 0, offset >= 0, furthest >= offset,
            origin >= 0, origin < window,
            furthest - offset <= reserve,
            state.isEmpty
                ? offset == 0
                : state.count == 2
                    && state.allSatisfy({ $0.ndim == 4 && $0.dim(2) == window + reserve + 1 })
        else {
            throw KVCacheError(message: "Corrupt prompt cache: invalid Inkling2RingCache state.")
        }
        let cache = Inkling2RingCache(window: window, reserve: reserve)
        cache.state = state
        cache.offset = offset
        cache.furthest = furthest
        cache.decodeOrigin = origin
        return cache
    }
}

final class Inkling2Attention: Module {
    let isSliding: Bool
    var heads: Int
    var kvHeads: Int
    let headDim: Int
    let window: Int
    let scale: Float
    let qkClipThreshold: Float
    let logScalingFloor: Float
    let logScalingAlpha: Float
    let eps: Float

    @ModuleInfo(key: "q_proj") var qProjection: Linear
    @ModuleInfo(key: "k_proj") var kProjection: Linear
    @ModuleInfo(key: "v_proj") var vProjection: Linear
    @ModuleInfo(key: "r_proj") var rProjection: Linear
    @ModuleInfo(key: "o_proj") var oProjection: Linear
    @ModuleInfo(key: "gate_proj") var gateProjection: Linear
    @ModuleInfo(key: "sink_proj") var sinkProjection: Linear
    @ModuleInfo(key: "rel_logits_proj") var relativeLogits: Inkling2RelativeLogits
    @ModuleInfo(key: "q_l2_clip") var queryClip: Inkling2ScaledClip
    @ModuleInfo(key: "rel_l2_clip") var relativeClip: Inkling2ScaledClip
    /// An `Inkling2ShortConvolution` on sliding layers, an `Inkling2DynamicConvolution`
    /// on global ones.
    @ModuleInfo(key: "k_sconv") var keyConvolution: Module
    @ModuleInfo(key: "v_sconv") var valueConvolution: Module

    init(_ args: Inkling2TextConfiguration, sliding: Bool) {
        isSliding = sliding
        heads = sliding ? args.slidingAttentionHeads : args.attentionHeads
        kvHeads = sliding ? args.slidingKVHeads : args.kvHeads
        headDim = sliding ? args.slidingHeadDim : args.headDim
        window = sliding ? args.slidingWindow : 0
        scale = pow(Float(headDim), -0.5)
        qkClipThreshold = args.qkClipThreshold
        logScalingFloor = Float(args.logScalingFloor)
        logScalingAlpha = args.logScalingAlpha
        eps = args.rmsNormEps

        let dim = args.hiddenSize
        let qDim = heads * headDim
        let kvDim = kvHeads * headDim
        _qProjection.wrappedValue = Linear(dim, qDim, bias: false)
        _kProjection.wrappedValue = Linear(dim, kvDim, bias: false)
        _vProjection.wrappedValue = Linear(dim, kvDim, bias: false)
        _rProjection.wrappedValue = Linear(dim, heads * args.relativeDim, bias: false)
        _oProjection.wrappedValue = Linear(qDim, dim, bias: false)
        _gateProjection.wrappedValue = Linear(dim, qDim, bias: false)
        _sinkProjection.wrappedValue = Linear(dim, heads, bias: false)
        _relativeLogits.wrappedValue = Inkling2RelativeLogits(
            relativeDim: args.relativeDim,
            extent: sliding ? args.slidingWindow : args.relativeExtent)
        _queryClip.wrappedValue = Inkling2ScaledClip(
            heads: heads, dimensions: headDim, threshold: args.qkClipThreshold)
        _relativeClip.wrappedValue = Inkling2ScaledClip(
            heads: heads, dimensions: args.relativeDim, threshold: args.relativeClipThreshold)
        if sliding {
            _keyConvolution.wrappedValue = Inkling2ShortConvolution(
                dimensions: kvDim, kernelSize: args.convKernelSize)
            _valueConvolution.wrappedValue = Inkling2ShortConvolution(
                dimensions: kvDim, kernelSize: args.convKernelSize)
        } else {
            _keyConvolution.wrappedValue = Inkling2DynamicConvolution(
                dimensions: kvDim, inputDimensions: dim, heads: kvHeads,
                kernelSize: args.convKernelSize)
            _valueConvolution.wrappedValue = Inkling2DynamicConvolution(
                dimensions: kvDim, inputDimensions: dim, heads: kvHeads,
                kernelSize: args.convKernelSize)
        }
    }

    private func convolve(
        _ convolution: Module, _ x: MLXArray, input: MLXArray, state: MLXArray?, mask: MLXArray?,
        lengths: MLXArray?, keepWindow: Bool, decodeOrder: Bool
    ) -> (MLXArray, MLXArray) {
        if let convolution = convolution as? Inkling2ShortConvolution {
            return convolution(
                x, state: state, mask: mask, lengths: lengths, keepWindow: keepWindow)
        }
        return (convolution as! Inkling2DynamicConvolution)(
            x, dynamicInput: input, state: state, mask: mask, lengths: lengths,
            keepWindow: keepWindow, decodeOrder: decodeOrder)
    }

    /// Everything before the cache write, from the normed inputs of the query, key and value
    /// projections: clipped queries `[B, L, H, D]` and relative states, keys and values
    /// `[B, Hkv, L, D]`, the output gate, the sinks, and the next key and value convolution
    /// states, or with `keepWindows` their windows.
    func project(
        query: MLXArray, key: MLXArray, value: MLXArray, states: (MLXArray?, MLXArray?),
        mask: MLXArray?, lengths: MLXArray?, keepWindows: Bool = false, decodeOrder: Bool = false
    ) -> (
        queries: MLXArray, relative: MLXArray, keys: MLXArray, values: MLXArray,
        gate: MLXArray, sinks: MLXArray, keyState: MLXArray, valueState: MLXArray
    ) {
        if let fused = fusedDecodePrologue(
            query: query, key: key, value: value, states: states, mask: mask, lengths: lengths,
            keepWindows: keepWindows, orderRows: decodeOrder && !keepWindows)
        {
            return fused
        }
        let (B, L) = (query.dim(0), query.dim(1))
        let (keys, keyState) = convolve(
            keyConvolution, inkling2Projection(kProjection, key, decodeOrder: decodeOrder),
            input: key,
            state: states.0, mask: mask,
            lengths: lengths, keepWindow: keepWindows, decodeOrder: decodeOrder)
        let (values, valueState) = convolve(
            valueConvolution, inkling2Projection(vProjection, value, decodeOrder: decodeOrder),
            input: value, state: states.1, mask: mask,
            lengths: lengths, keepWindow: keepWindows, decodeOrder: decodeOrder)

        let queries = queryClip(
            inkling2Projection(qProjection, query, decodeOrder: decodeOrder).reshaped(
                B, L, heads, -1))
        let relative = relativeClip(
            inkling2Projection(rProjection, query, decodeOrder: decodeOrder).reshaped(
                B, L, heads, -1))
        let clippedKeys = inkling2L2Clip(
            keys.reshaped(B, L, kvHeads, -1), scale: nil, threshold: qkClipThreshold,
            useKernel: !training)
        let headValues = values.reshaped(B, L, kvHeads, -1)
        let normedValues = inkling2UnitRMS(
            headValues, eps: eps, dtype: headValues.dtype)
        return (
            queries, relative, clippedKeys.transposed(0, 2, 1, 3),
            normedValues.transposed(0, 2, 1, 3),
            inkling2Projection(gateProjection, query, decodeOrder: decodeOrder),
            inkling2Projection(sinkProjection, query, decodeOrder: decodeOrder),
            keyState, valueState
        )
    }

    /// Longer contexts scale a global layer's queries and relative states up.
    func lengthScaled(
        queries: MLXArray, relative: MLXArray, positions: MLXArray
    ) -> (MLXArray, MLXArray) {
        guard !isSliding else { return (queries, relative) }
        let tau =
            1 + logScalingAlpha
            * log(MLX.maximum((positions + 1) / logScalingFloor, MLXArray(Float(1))))
        let tau4 = tau.reshaped(positions.dim(0), positions.dim(1), 1, 1)
        return (
            (queries.asType(.float32) * tau4).asType(queries.dtype),
            (relative.asType(.float32) * tau4).asType(relative.dtype)
        )
    }

    /// The gated output projection of the attention output `[B, L, H, D]`.
    func output(_ attention: MLXArray, gate: MLXArray, decodeOrder: Bool = false) -> MLXArray {
        let (B, L) = (attention.dim(0), attention.dim(1))
        let gated = attention.reshaped(B, L, -1).asType(.float32) * sigmoid(gate.asType(.float32))
        return inkling2Projection(
            oProjection, gated.asType(gate.dtype), decodeOrder: decodeOrder)
    }

    /// `query`, `key` and `value` are the normed inputs of the three projections. Returns
    /// the output and the next key and value convolution states, or their windows when the
    /// cache ``Inkling2VisitCache/rewinds``.
    func callAsFunction(
        query: MLXArray, key: MLXArray, value: MLXArray, cache: Inkling2VisitCache?,
        states: (MLXArray?, MLXArray?), mask: MLXArray?, lengths: MLXArray?
    ) -> (MLXArray, MLXArray, MLXArray) {
        let (B, L) = (query.dim(0), query.dim(1))
        let projected = project(
            query: query, key: key, value: value, states: states, mask: mask, lengths: lengths,
            keepWindows: cache?.rewinds ?? false)
        var keys = projected.keys
        var values = projected.values

        // Positions follow the cache after its write, which may roll ragged rows.
        let queryPositions: MLXArray
        var storedKeyPositions: MLXArray
        if let cache {
            (keys, values) = Self.store(
                keys, values, in: cache.keyValues, promptChunk: cache.promptChunk)
            queryPositions = Self.queryPositions(cache.keyValues, batch: B, length: L)
            // Padding stores zero, which marks no key, also once a cache rolls it ahead of
            // the row's tokens.
            var stored = queryPositions + 1
            if let mask {
                stored = which(mask, stored, MLXArray(Float(0)))
            }
            stored = stored.reshaped(B, 1, L, 1)
            storedKeyPositions = Self.storePositions(
                stored, in: cache.positions, promptChunk: cache.promptChunk
            ).reshaped(B, -1)
        } else {
            queryPositions = broadcast(
                MLXArray(Int32(0) ..< Int32(L)).asType(.float32)[.newAxis], to: [B, L])
            storedKeyPositions = queryPositions + 1
        }

        let (queries, relative) = lengthScaled(
            queries: projected.queries, relative: projected.relative, positions: queryPositions)
        let output = attention(
            queries: queries.transposed(0, 2, 1, 3), keys: keys, values: values,
            positionBias: relativeLogits(relative), sinks: projected.sinks,
            queryPositions: queryPositions, storedKeyPositions: storedKeyPositions,
            keyOrder: cache.map {
                Self.keyOrder($0.keyValues, writing: L, promptChunk: $0.promptChunk)
            } ?? .temporal,
            // The prefill kernel has no gradient.
            forceReference: training)
        return (
            self.output(output, gate: projected.gate), projected.keyState, projected.valueState
        )
    }

    /// Writes the key positions `[B, 1, L, 1]` to `cache` and returns every stored key
    /// position.
    ///
    /// The cache stores the positions as both keys and values, and attention reads only the
    /// keys. The result also depends on the values write: with
    /// ``KVCacheEvaluationPolicy/attentionDependencies`` nothing else evaluates it, and each
    /// unevaluated write keeps that step's positions alive until the cache is freed.
    static func storePositions(
        _ positions: MLXArray, in cache: KVCache, promptChunk: Bool = false
    ) -> MLXArray {
        let (keys, values) = store(positions, positions, in: cache, promptChunk: promptChunk)
        return depends(input: keys, dependencies: [values])
    }

    private static func store(
        _ keys: MLXArray, _ values: MLXArray, in cache: KVCache, promptChunk: Bool
    ) -> (MLXArray, MLXArray) {
        if promptChunk, let ring = cache as? Inkling2RingCache {
            return ring.update(keys: keys, values: values, promptChunk: true)
        }
        return cache.update(keys: keys, values: values)
    }

    /// Each row's positions of the `length` tokens just written, `[B, L]` float32, or with
    /// `written: false` of the next `length` tokens.
    static func queryPositions(
        _ cache: KVCache, batch: Int, length: Int, written: Bool = true
    ) -> MLXArray {
        let start = written ? -length : 0
        switch cache.ropeOffset {
        case .scalar(let offset):
            let positions = (0 ..< length).map { Float(offset + start + $0) }
            return broadcast(MLXArray(positions)[.newAxis], to: [batch, length])
        case .batch(let offsets):
            let steps = MLXArray(Int32(0) ..< Int32(length))[.newAxis]
            return (expandedDimensions(offsets.asType(.int32), axis: 1) + Int32(start) + steps)
                .asType(.float32)
        }
    }

    /// The order of the keys a cache write returns.
    enum KeyOrder {
        /// Temporal, ending at the new keys, as the prefill kernel requires.
        case temporal
        /// An ``Inkling2RingCache``'s ring order, ending at a slot of zeros.
        case ring
        /// Anything else, such as a ring with a pinned prefix.
        case other
    }

    /// The order of the keys the write of `count` positions to `cache` just made returned.
    fileprivate static func keyOrder(
        _ cache: KVCache, writing count: Int, promptChunk: Bool = false
    ) -> KeyOrder {
        switch cache {
        case let cache as Inkling2RingCache:
            !promptChunk && cache.returnedRing(writing: count) ? .ring : .temporal
        case let cache as RotatingKVCache: cache.keepCount == 0 ? .temporal : .other
        // A speculative round's view of a ring: its window, then the staged keys.
        case let cache as RotatingStagedKVCache: cache.live.keepCount == 0 ? .temporal : .other
        case is KVCacheSimple, is BatchKVCache, is BatchRotatingKVCache: .temporal
        default: .other
        }
    }

    /// Attention with the relative-position bias and a sink per query and head.
    /// `queries` `[B, H, L, D]`; returns `[B, L, H, D]`. The prefill kernel requires
    /// `keyOrder` ``KeyOrder/temporal``.
    func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, positionBias: MLXArray,
        sinks: MLXArray, queryPositions: MLXArray, storedKeyPositions: MLXArray,
        keyOrder: KeyOrder = .temporal, forceReference: Bool = false
    ) -> MLXArray {
        let (B, L) = (queries.dim(0), queries.dim(2))
        if !forceReference, L > 1, keyOrder == .temporal, inkling2UsesKernels(), headDim % 8 == 0,
            [queries.dtype, keys.dtype, values.dtype].allSatisfy({ $0 == .bfloat16 })
        {
            // Each row's keys before its first position are padding.
            let S = keys.dim(2)
            let keyStart = MLX.maximum(
                Float(S) - (queryPositions[0..., L - 1] + 1), MLXArray(Float(0)))
            return inkling2RelativeAttentionKernel(
                queries: queries, keys: keys, values: values, positionBias: positionBias,
                sinks: sinks, keyStart: keyStart, scale: scale, window: window)
        }
        if !forceReference, L == 1 {
            return decodeAttention(
                queries: queries, keys: keys, values: values, positionBias: positionBias,
                sinks: sinks, queryPositions: queryPositions,
                storedKeyPositions: storedKeyPositions)
        }
        if !forceReference, L > 1, keyOrder == .ring, inkling2UsesKernels() {
            return ringAttention(
                queries: queries, keys: keys, values: values, positionBias: positionBias,
                sinks: sinks, queryPositions: queryPositions,
                storedKeyPositions: storedKeyPositions)
        }

        // The dense bias of a call stays under 2^26 elements.
        let S = keys.dim(2)
        let block = Swift.max(1, (1 << 26) / Swift.max(1, B * heads * S))
        var outputs = [MLXArray]()
        var start = 0
        while start < L {
            let end = Swift.min(L, start + block)
            outputs.append(
                referenceAttention(
                    queries: queries[0..., 0..., start ..< end], keys: keys, values: values,
                    positionBias: positionBias[0..., start ..< end],
                    sinks: sinks[0..., start ..< end],
                    queryPositions: queryPositions[0..., start ..< end],
                    storedKeyPositions: storedKeyPositions))
            start = end
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }

    /// Distances from each query to each key, `[B, L, S]`, and whether each key is visible.
    private func distances(
        queryPositions: MLXArray, storedKeyPositions: MLXArray
    ) -> (distance: MLXArray, visible: MLXArray) {
        let keyPositions = storedKeyPositions - 1
        let distance =
            expandedDimensions(queryPositions, axis: 2) - expandedDimensions(keyPositions, axis: 1)
        var visible = (distance .>= 0) & (expandedDimensions(storedKeyPositions, axis: 1) .> 0)
        if window > 0 {
            visible = visible & (distance .< Float(window))
        }
        return (distance, visible)
    }

    private func referenceAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, positionBias: MLXArray,
        sinks: MLXArray, queryPositions: MLXArray, storedKeyPositions: MLXArray
    ) -> MLXArray {
        let (B, L, D) = (queries.dim(0), queries.dim(2), queries.dim(3))
        let S = keys.dim(2)
        let R = positionBias.dim(-1)
        let groups = heads / kvHeads

        let (distance, visible) = distances(
            queryPositions: queryPositions, storedKeyPositions: storedKeyPositions)
        let headDistance = expandedDimensions(distance, axis: 1)
        let index = broadcast(
            clip(headDistance, min: 0, max: R - 1).asType(.int32), to: [B, heads, L, S])
        var bias = takeAlong(positionBias.transposed(0, 2, 1, 3), index, axis: -1)
            .asType(.float32)
        bias = which(headDistance .< Float(R), bias, MLXArray(Float(0)))
        let mask = which(expandedDimensions(visible, axis: 1), bias, MLXArray(-Float.infinity))
            .reshaped(B, kvHeads, groups, L, S)

        let q = queries.asType(.float32).reshaped(B, kvHeads, groups, L, D)
        let k = expandedDimensions(keys.asType(.float32), axis: 2)
        let scores = matmul(q, k.swappedAxes(-1, -2)) * scale + mask
        let sinkLogits = sinks.asType(.float32).transposed(0, 2, 1)
            .reshaped(B, kvHeads, groups, L, 1)
        let weights = softmax(concatenated([scores, sinkLogits], axis: -1), axis: -1)[
            .ellipsis, ..<S]
        let output = matmul(weights.asType(values.dtype), expandedDimensions(values, axis: 2))
        return output.reshaped(B, heads, L, -1).transposed(0, 2, 1, 3)
    }

    // Verify each position as an additional group of query heads over the same keys.
    // The time dimension is one, so SDPA uses the decode reduction and one sink per query.
    func verifyAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, positionBias: MLXArray,
        sinks: MLXArray, queryPositions: MLXArray, storedKeyPositions: MLXArray, keyOrder: KeyOrder,
        ring: Inkling2RingCache? = nil
    ) -> MLXArray {
        let length = queries.dim(2)
        // Longer sequences can select a different two-pass partition when heads
        // are grouped. Use each query's original decode shape at that boundary.
        let full = ring.map { min(length, max(0, $0.offset - $0.window + 1)) } ?? 0
        if keys.dim(2) >= 1024 || full > 0 {
            let prefix = length - full
            var rows = (0 ..< prefix).map { i -> MLXArray in
                let r = i ..< (i + 1)
                let n = keyOrder == .temporal ? keys.dim(2) - length + i + 1 : keys.dim(2)
                return decodeAttention(
                    queries: queries[0..., 0..., r, 0...], keys: keys[0..., 0..., ..<n, 0...],
                    values: values[0..., 0..., ..<n, 0...],
                    positionBias: positionBias[0..., r, 0..., 0...],
                    sinks: sinks[0..., r, 0...], queryPositions: queryPositions[0..., r],
                    storedKeyPositions: storedKeyPositions[0..., ..<n])
            }
            // A block can straddle the first wrap. Only its full windows have the
            // same width, so batch those rows through the ordinary decode kernel.
            if let ring, full > 0 {
                let windows = ring.decodeWindows(
                    keys: keys, values: values, positions: storedKeyPositions, count: full)
                let batch = decodeAttention(
                    queries: queries[0..., 0..., prefix...].transposed(2, 1, 0, 3),
                    keys: windows.keys, values: windows.values,
                    positionBias: positionBias[0..., prefix...].transposed(1, 0, 2, 3),
                    sinks: sinks[0..., prefix...].transposed(1, 0, 2),
                    queryPositions: queryPositions[0..., prefix...].transposed(1, 0),
                    storedKeyPositions: windows.positions)
                rows.append(batch.transposed(1, 0, 2, 3))
            }
            return rows.count == 1 ? rows[0] : concatenated(rows, axis: 1)
        }
        let mask = inkling2DecodeMaskKernel(
            positionBias: positionBias, queryPositions: queryPositions,
            storedKeyPositions: storedKeyPositions, window: window)
        let output = MLXFast.scaledDotProductAttention(
            queries: queries.reshaped(1, heads * length, 1, -1),
            keys: keys, values: values, scale: scale,
            mask: mask.asType(queries.dtype).reshaped(1, heads * length, 1, -1),
            sinks: sinks.transposed(0, 2, 1).reshaped(-1).asType(queries.dtype))
        return output.reshaped(1, heads, length, -1).transposed(0, 2, 1, 3)
    }

    /// One query per row: the fused attention takes the bias as an additive mask. It takes
    /// one sink per head, so each row's heads become heads of a single row.
    func decodeAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, positionBias: MLXArray,
        sinks: MLXArray, queryPositions: MLXArray, storedKeyPositions: MLXArray
    ) -> MLXArray {
        let B = queries.dim(0)
        let mask = decodeMask(
            positionBias: positionBias, queryPositions: queryPositions,
            storedKeyPositions: storedKeyPositions)
        let output = MLXFast.scaledDotProductAttention(
            queries: queries.reshaped(1, B * heads, 1, -1),
            keys: keys.reshaped(1, B * kvHeads, keys.dim(2), -1),
            values: values.reshaped(1, B * kvHeads, values.dim(2), -1), scale: scale,
            mask: mask.asType(queries.dtype).reshaped(1, B * heads, 1, -1),
            sinks: sinks.reshaped(-1).asType(queries.dtype))
        return output.reshaped(B, heads, 1, -1).transposed(0, 2, 1, 3)
    }

    /// A few queries per row over an ``Inkling2RingCache``'s keys, in ring order.
    ///
    /// The fused attention takes one sink per head, and Inkling 2's sinks vary by query. So the
    /// mask kernel gives each visible key its bias and the ring's last slot, whose key and
    /// value are zeros, each query's sink. That slot's score is then exactly the sink, and it
    /// adds nothing to the output, as a sink column does.
    func ringAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, positionBias: MLXArray,
        sinks: MLXArray, queryPositions: MLXArray, storedKeyPositions: MLXArray
    ) -> MLXArray {
        let mask = inkling2DecodeMaskKernel(
            positionBias: positionBias, queryPositions: queryPositions,
            storedKeyPositions: storedKeyPositions, window: window, sinks: sinks)
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale,
            mask: mask.asType(queries.dtype))
        return output.transposed(0, 2, 1, 3)
    }

    /// The additive mask of one query per row, `[B, H, 1, S]` in `positionBias`'s dtype.
    func decodeMask(
        positionBias: MLXArray, queryPositions: MLXArray, storedKeyPositions: MLXArray,
        forceReference: Bool = false
    ) -> MLXArray {
        if !forceReference, !training, inkling2UsesKernels() {
            return inkling2DecodeMaskKernel(
                positionBias: positionBias, queryPositions: queryPositions,
                storedKeyPositions: storedKeyPositions, window: window)
        }
        let (B, R) = (positionBias.dim(0), positionBias.dim(-1))
        let (distance, visible) = distances(
            queryPositions: queryPositions, storedKeyPositions: storedKeyPositions)
        let index = clip(distance, min: 0, max: R - 1).asType(.int32)
        var bias = takeAlong(
            positionBias[0..., 0], broadcast(index, to: [B, heads, distance.dim(2)]), axis: -1)
        bias = which(distance .< Float(R), bias, MLXArray(Float(0)).asType(bias.dtype))
        return which(visible, bias, MLXArray(-Float.infinity).asType(bias.dtype))
            .reshaped(B, heads, 1, -1)
    }
}

// MARK: - Decoder layer

/// A loop pass's messages for a layer `[B, L, 4, D]` (query, key, value and MLP) and their
/// unit RMS, normed once for the four gates.
private typealias Inkling2Messages = (raw: MLXArray, normed: MLXArray)

package final class Inkling2DecoderLayer: Module {
    let index: Int
    let isSliding: Bool
    let isBlockBoundary: Bool

    @ModuleInfo(key: "attention_input") var attentionInput: Inkling2DepthQuery?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2DepthQuery
    @ModuleInfo(key: "mlp") var mlp: Inkling2SparseMoE
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "post_attention_convolution") var postAttentionConvolution:
        Inkling2ShortConvolution
    @ModuleInfo(key: "post_mlp_convolution") var postMLPConvolution: Inkling2ShortConvolution
    @ModuleInfo(key: "self_attn") var attention: Inkling2Attention

    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm?
    @ModuleInfo(key: "q_input_layernorm") var queryInputNorm: RMSNorm?
    @ModuleInfo(key: "k_input_layernorm") var keyInputNorm: RMSNorm?
    @ModuleInfo(key: "v_input_layernorm") var valueInputNorm: RMSNorm?

    @ModuleInfo(key: "q_message_gate") var queryMessageGate: Inkling2MessageGate?
    @ModuleInfo(key: "k_message_gate") var keyMessageGate: Inkling2MessageGate?
    @ModuleInfo(key: "v_message_gate") var valueMessageGate: Inkling2MessageGate?
    @ModuleInfo(key: "mlp_message_gate") var mlpMessageGate: Inkling2MessageGate?

    /// Set by ``Inkling2TextModel/orderedVerification``.
    fileprivate var orderedVerification = inkling2DecodeOrder

    init(_ args: Inkling2TextConfiguration, index: Int, pages: Inkling2ExpertPages.Layer? = nil) {
        self.index = index
        isSliding = args.isSliding(index)
        isBlockBoundary = index % args.layersPerResidualBlock == 0
        let dim = args.hiddenSize
        let eps = args.rmsNormEps

        if index > 0 {
            _attentionInput.wrappedValue = Inkling2DepthQuery(
                dimensions: dim, queries: isSliding ? 1 : 3)
        }
        _mlpInput.wrappedValue = Inkling2DepthQuery(dimensions: dim)
        _mlp.wrappedValue = Inkling2SparseMoE(args, pages: pages)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        _postAttentionConvolution.wrappedValue = Inkling2ShortConvolution(
            dimensions: dim, kernelSize: args.convKernelSize)
        _postMLPConvolution.wrappedValue = Inkling2ShortConvolution(
            dimensions: dim, kernelSize: args.convKernelSize)
        _attention.wrappedValue = Inkling2Attention(args, sliding: isSliding)

        if isSliding {
            _inputNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        } else {
            _queryInputNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
            _keyInputNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
            _valueInputNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        }

        if let loop = args.loop, loop.core.contains(index) {
            _queryMessageGate.wrappedValue = Inkling2MessageGate(
                dimensions: dim, rank: loop.gateRank)
            _keyMessageGate.wrappedValue = Inkling2MessageGate(dimensions: dim, rank: loop.gateRank)
            _valueMessageGate.wrappedValue = Inkling2MessageGate(
                dimensions: dim, rank: loop.gateRank)
            _mlpMessageGate.wrappedValue = Inkling2MessageGate(dimensions: dim, rank: loop.gateRank)
        }
    }

    /// The normed inputs of the query, key and value projections.
    private func attentionInputs(
        _ x: MLXArray, depth: MLXArray?, messages: Inkling2Messages?, decodeOrder: Bool = false
    ) -> (MLXArray, MLXArray, MLXArray) {
        let dtype = x.dtype
        var inputs: (MLXArray, MLXArray, MLXArray)
        if isSliding {
            let h = depth?[.ellipsis, 0, 0...] ?? x
            if messages == nil, let inputNorm {
                let normed = inkling2Normed(inputNorm, h, dtype: dtype)
                return (normed, normed, normed)
            }
            inputs = (h, h, h)
        } else if let depth {
            inputs = (
                depth[.ellipsis, 0, 0...], depth[.ellipsis, 1, 0...], depth[.ellipsis, 2, 0...]
            )
        } else {
            inputs = (x, x, x)
        }
        if let messages {
            inputs = (
                queryMessageGate!(inputs.0, messages: messages, gate: 0, decodeOrder: decodeOrder),
                keyMessageGate!(inputs.1, messages: messages, gate: 1, decodeOrder: decodeOrder),
                valueMessageGate!(inputs.2, messages: messages, gate: 2, decodeOrder: decodeOrder)
            )
        }
        if let inputNorm {
            return (
                inkling2Normed(inputNorm, inputs.0, dtype: dtype),
                inkling2Normed(inputNorm, inputs.1, dtype: dtype),
                inkling2Normed(inputNorm, inputs.2, dtype: dtype)
            )
        }
        return (
            inkling2Normed(queryInputNorm!, inputs.0, dtype: dtype),
            inkling2Normed(keyInputNorm!, inputs.1, dtype: dtype),
            inkling2Normed(valueInputNorm!, inputs.2, dtype: dtype)
        )
    }

    /// Returns the layer output and the blocks completed so far.
    func callAsFunction(
        _ x: MLXArray, blocks: MLXArray?, cache: Inkling2VisitCache?, mask: MLXArray?,
        messages: MLXArray?, decodeOrder: Bool = false, forward: Inkling2ExpertPages.Forward? = nil
    ) -> (MLXArray, MLXArray?) {
        let messages = messages.map { ($0, inkling2UnitRMS($0)) }
        if let step = decode(
            x, blocks: blocks, cache: cache, mask: mask, messages: messages,
            decodeOrder: decodeOrder, forward: forward)
        {
            return step
        }
        let lengths = cache?.lengths

        let normedInput = inkling2UnitRMS(x)
        let depth = attentionInput?(blocks: blocks, partial: normedInput)
        let (q, k, v) = attentionInputs(x, depth: depth, messages: messages)
        let (h, keyState, valueState) = attention(
            query: q, key: k, value: v, cache: cache,
            states: (cache?.state(0), cache?.state(1)), mask: mask, lengths: lengths)
        let (out, newBlocks, attentionState, mlpState) = feedForward(
            x, normedInput: normedInput, attention: h, blocks: blocks, messages: messages,
            states: (cache?.state(2), cache?.state(3)), mask: mask, lengths: lengths,
            keepWindows: cache?.rewinds ?? false, forward: forward)

        cache?.commit([keyState, valueState, attentionState, mlpState], length: x.dim(1))
        return (out, newBlocks)
    }

    private func prepareExperts(
        _ x: MLXArray, normedInput: MLXArray, attention h: MLXArray, blocks: MLXArray?,
        messages: Inkling2Messages?, states: (MLXArray?, MLXArray?), mask: MLXArray?,
        lengths: MLXArray?, keepWindows: Bool, decodeOrder: Bool
    ) -> (MLXArray, MLXArray, MLXArray?, MLXArray) {
        let dtype = x.dtype
        var blocks = blocks
        if isBlockBoundary {
            let block = normedInput[.newAxis]
            blocks = blocks.map { concatenated([$0, block], axis: 0) } ?? block
        }

        let residual: MLXArray
        let attentionState: MLXArray
        var m: MLXArray
        let normalized: MLXArray?
        if !training, !mlpInput.training, !postAttentionConvolution.training,
            mlp.shardingGroup == nil, mask == nil, lengths == nil,
            !keepWindows, dtype == .bfloat16, let blocks, let state = states.0,
            postAttentionConvolution.kernelSize == 4,
            let mix = inkling2FusedDepthMix(
                blocks: blocks, base: isBlockBoundary ? nil : x,
                convolution: (h, state, postAttentionConvolution.conv1d.weight),
                query: mlpInput.query,
                normWeight: messages == nil ? postAttentionNorm.weight : nil,
                eps: postAttentionNorm.eps, outputType: dtype)
        {
            residual = mix.residual
            attentionState = mix.state!
            m = mix.readout[.ellipsis, 0, 0...]
            normalized = mix.normalizedReadout.map { $0[.ellipsis, 0, 0...] }
        } else {
            normalized = nil
            let convolved = postAttentionConvolution(
                h, state: states.0, mask: mask, lengths: lengths, keepWindow: keepWindows)
            attentionState = convolved.1
            residual =
                isBlockBoundary
                ? convolved.0.asType(.float32) : x.asType(.float32) + convolved.0.asType(.float32)
            m =
                mlpInput(blocks: blocks, partial: inkling2UnitRMS(residual))[
                    .ellipsis, 0, 0...]
        }
        if let messages {
            m = mlpMessageGate!(m, messages: messages, gate: 3, decodeOrder: decodeOrder)
        }
        let expertInput = normalized ?? inkling2Normed(postAttentionNorm, m, dtype: dtype)
        return (expertInput, residual, blocks, attentionState)
    }

    /// The rest of the layer after the attention's output projection `h`. Returns the
    /// output, the blocks, and the next post-attention and post-MLP convolution states, or
    /// with `keepWindows` their windows.
    private func feedForward(
        _ x: MLXArray, normedInput: MLXArray, attention h: MLXArray, blocks: MLXArray?,
        messages: Inkling2Messages?, states: (MLXArray?, MLXArray?), mask: MLXArray?,
        lengths: MLXArray?, keepWindows: Bool = false, orderedVerify: Bool = false,
        decodeOrder: Bool = false, forward: Inkling2ExpertPages.Forward? = nil,
        expertWeights: [MLXArray]? = nil
    ) -> (MLXArray, MLXArray?, MLXArray, MLXArray) {
        let dtype = x.dtype
        let (expertInput, residual, blocks, attentionState) = prepareExperts(
            x, normedInput: normedInput, attention: h, blocks: blocks, messages: messages,
            states: states, mask: mask, lengths: lengths, keepWindows: keepWindows,
            decodeOrder: decodeOrder)
        if !training, mask == nil, lengths == nil,
            let fused = mlp.fusedExpertDecode(
                expertInput, residual: residual, state: states.1,
                convolutionWeight: postMLPConvolution.conv1d.weight, keepWindow: keepWindows,
                decodeOrder: decodeOrder)
        {
            return (fused.0, blocks, attentionState, fused.1)
        }
        let (out, mlpState) = postMLPConvolution(
            mlp(
                expertInput, orderedVerify: orderedVerify, orderRows: decodeOrder && !keepWindows,
                forward: forward, expertWeights: expertWeights),
            state: states.1, mask: mask,
            lengths: lengths, keepWindow: keepWindows)
        return ((residual + out.asType(.float32)).asType(dtype), blocks, attentionState, mlpState)
    }

    // MARK: Decode

    // A decode step runs as two compiled traces, before and after the cache writes, whose
    // offsets move every token. Arguments: `[x, key state, value state, positions]` and
    // `[x, normed input, attention, gate, post-attention state, post-MLP state]`, each
    // followed by the blocks (every layer but the first) and the loop messages and their
    // unit RMS, if any. A cache with a rewind window takes the second pair, whose
    // convolutions return their windows.
    private func decodeInputState() -> [Module] {
        let optional: [Module?] = [
            attentionInput, inputNorm, queryInputNorm, keyInputNorm, valueInputNorm,
            queryMessageGate, keyMessageGate, valueMessageGate,
        ]
        return [attention] + optional.compactMap { $0 }
    }

    private func decodeOutputState() -> [Module] {
        let state: [Module] = [
            attention.oProjection, postAttentionConvolution, mlpInput, postAttentionNorm, mlp,
            postMLPConvolution,
        ]
        return state + [mlpMessageGate].compactMap { $0 }
    }

    private let compiledDecodeInput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeInputState() }
    ) { layer, arguments in
        layer.decodeInput(arguments, keepWindows: false)
    }
    private let orderedBatchInput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeInputState() }
    ) { layer, arguments in
        layer.decodeInput(arguments, keepWindows: false, decodeOrder: true)
    }
    // Keep the ordered arithmetic separate from ordinary decode and rewind.
    // Pass the current expert planes at every call, including after a trim.
    private let orderedBatchOutput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeOutputState() },
        body: { layer, arguments in
            layer.tracedOutput(arguments, keepWindows: false, decodeOrder: true)
        }
    )
    private let compiledDecodeOutput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeOutputState() }
    ) { layer, arguments in
        layer.tracedOutput(arguments, keepWindows: false)
    }
    // Keep the mutable bank and per-step slot lookup outside both traces.
    private let compiledRoute = CompiledTrace<Inkling2DecoderLayer>(
        state: {
            [
                $0.attention.oProjection, $0.postAttentionConvolution, $0.mlpInput,
                $0.postAttentionNorm, $0.mlp.router,
            ]
        },
        body: { layer, args in
            let (input, residual, blocks, state) = layer.prepareExperts(
                args[0], normedInput: args[1],
                attention: layer.attention.output(args[2], gate: args[3]),
                blocks: args[6], messages: nil, states: (args[4], args[5]), mask: nil,
                lengths: nil, keepWindows: false, decodeOrder: false)
            let route = layer.mlp.router(input)
            return [input, route.indices, route.weights, residual, blocks!, state]
        }
    )

    private let compiledCombine = CompiledTrace<Inkling2DecoderLayer>(
        state: { [$0.postMLPConvolution] },
        body: { layer, args in
            let dtype = args[4].dtype
            let combined = layer.mlp.combine(args[0], weights: args[1], dtype: dtype)
            let (out, state) = layer.postMLPConvolution(
                combined, state: args[3], mask: nil, lengths: nil, keepWindow: false)
            return [(args[2] + out.asType(.float32)).asType(dtype), state]
        }
    )

    private let compiledWindowInput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeInputState() }
    ) { layer, arguments in
        layer.decodeInput(arguments, keepWindows: true)
    }
    private let compiledWindowOutput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeOutputState() }
    ) { layer, arguments in
        layer.tracedOutput(arguments, keepWindows: true)
    }

    // Keep the two arithmetic orders out of one compiled trace cache.
    private let alignedInput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeInputState() },
        body: { layer, arguments in
            layer.decodeInput(arguments, keepWindows: true, decodeOrder: true)
        })
    private let alignedOutput = CompiledTrace<Inkling2DecoderLayer>(
        state: { $0.decodeOutputState() },
        body: { layer, arguments in
            layer.decodeOutput(arguments, keepWindows: true, decodeOrder: true)
        })

    /// The blocks and messages after `count` leading arguments.
    private func extras(
        _ arguments: [MLXArray], after count: Int
    ) -> (MLXArray?, Inkling2Messages?) {
        let blocks = index > 0 ? arguments[count] : nil
        let start = count + (index > 0 ? 1 : 0)
        let messages =
            arguments.count > start
            ? (arguments[start], arguments[start + 1]) : nil
        return (blocks, messages)
    }

    /// Returns `[normed input, queries, keys, values, position bias, sinks, gate, stored
    /// positions, key state, value state]`, the states being windows with `keepWindows`.
    private func decodeInput(_ arguments: [MLXArray], keepWindows: Bool, decodeOrder: Bool = false)
        -> [MLXArray]
    {
        let (x, positions) = (arguments[0], arguments[3])
        let (blocks, messages) = extras(arguments, after: 4)
        let normedInput: MLXArray
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        let norms =
            inputNorm.map { $0.weight.reshaped(1, -1) }
            ?? stacked([queryInputNorm!.weight, keyInputNorm!.weight, valueInputNorm!.weight])
        let normEpsilon = inputNorm?.eps ?? queryInputNorm!.eps
        let sharedEpsilon =
            inputNorm != nil
            || (queryInputNorm!.eps == keyInputNorm!.eps
                && queryInputNorm!.eps == valueInputNorm!.eps)
        if !keepWindows, x.dtype == .bfloat16, let attentionInput, !attentionInput.training,
            let blocks, messages != nil || sharedEpsilon,
            let mix = inkling2FusedDepthMix(
                blocks: blocks, base: x, convolution: nil, query: attentionInput.query,
                normWeight: messages == nil ? norms : nil, eps: normEpsilon,
                outputType: x.dtype)
        {
            normedInput = mix.normed
            if let readout = mix.normalizedReadout {
                q = readout[.ellipsis, 0, 0...]
                k = isSliding ? q : readout[.ellipsis, 1, 0...]
                v = isSliding ? q : readout[.ellipsis, 2, 0...]
            } else {
                (q, k, v) = attentionInputs(
                    x, depth: mix.readout, messages: messages, decodeOrder: decodeOrder)
            }
        } else {
            normedInput = inkling2UnitRMS(x)
            let depth = attentionInput?(blocks: blocks, partial: normedInput)
            (q, k, v) = attentionInputs(
                x, depth: depth, messages: messages, decodeOrder: decodeOrder)
        }
        let projected = attention.project(
            query: q, key: k, value: v, states: (arguments[1], arguments[2]), mask: nil,
            lengths: nil, keepWindows: keepWindows, decodeOrder: decodeOrder)
        let (queries, relative) = attention.lengthScaled(
            queries: projected.queries, relative: projected.relative, positions: positions)
        return [
            normedInput, queries.transposed(0, 2, 1, 3), projected.keys, projected.values,
            attention.relativeLogits(relative, orderRows: decodeOrder && !keepWindows),
            projected.sinks, projected.gate,
            (positions + 1).reshaped(x.dim(0), 1, x.dim(1), 1), projected.keyState,
            projected.valueState,
        ]
    }

    private func tracedOutput(
        _ arguments: [MLXArray], keepWindows: Bool, decodeOrder: Bool = false
    ) -> [MLXArray] {
        guard let pages = mlp.pages else {
            return decodeOutput(arguments, keepWindows: keepWindows, decodeOrder: decodeOrder)
        }
        // The planes are trace inputs so eviction never leaves weights captured as constants.
        let count = pages.tensors.count
        return decodeOutput(
            Array(arguments.dropLast(count)), keepWindows: keepWindows, decodeOrder: decodeOrder,
            expertWeights: Array(arguments.suffix(count)))
    }

    /// Returns `[output, blocks, post-attention state, post-MLP state]`, the states being
    /// windows with `keepWindows`.
    private func decodeOutput(
        _ arguments: [MLXArray], keepWindows: Bool, decodeOrder: Bool = false,
        forward: Inkling2ExpertPages.Forward? = nil, expertWeights: [MLXArray]? = nil
    ) -> [MLXArray] {
        let (blocks, messages) = extras(arguments, after: 6)
        let (out, newBlocks, attentionState, mlpState) = feedForward(
            arguments[0], normedInput: arguments[1],
            attention: attention.output(arguments[2], gate: arguments[3], decodeOrder: decodeOrder),
            blocks: blocks,
            messages: messages, states: (arguments[4], arguments[5]), mask: nil, lengths: nil,
            keepWindows: keepWindows, orderedVerify: keepWindows, decodeOrder: decodeOrder,
            forward: forward, expertWeights: expertWeights)
        return [out, newBlocks!, attentionState, mlpState]
    }

    fileprivate var supportsOrderedAttention: Bool {
        mlp.shardingGroup == nil && mlp.pages == nil && mlp.routeObserver == nil
            && attention.headDim == 128
    }

    /// Runs on the GPU through the compiled traces: one token per row, or with a rewind
    /// window up to 16, a speculative round's verify. Nil where the general path must run:
    /// prompts, padding, training, a sharded layer, or no convolution states yet.
    private func decode(
        _ x: MLXArray, blocks: MLXArray?, cache: Inkling2VisitCache?, mask: MLXArray?,
        messages: Inkling2Messages?, decodeOrder: Bool, forward: Inkling2ExpertPages.Forward?
    ) -> (MLXArray, MLXArray?)? {
        let (B, L) = (x.dim(0), x.dim(1))
        guard let cache, L == 1 || (cache.rewinds && !cache.promptChunk && L <= 16), mask == nil,
            cache.lengths == nil, inkling2UsesKernels(), !training, mlp.shardingGroup == nil,
            (blocks != nil) == (index > 0)
        else { return nil }
        let states = (0 ..< 4).compactMap { cache.state($0) }
        guard states.count == 4 else { return nil }
        let extras = [blocks, messages?.raw, messages?.normed].compactMap { $0 }
        let (inputTrace, outputTrace) =
            decodeOrder
            ? (alignedInput, alignedOutput)
            : (cache.rewinds
                ? (compiledWindowInput, compiledWindowOutput)
                : (compiledDecodeInput, compiledDecodeOutput))

        // No row is padded, so the next positions are the query positions.
        let positions = Inkling2Attention.queryPositions(
            cache.keyValues, batch: B, length: L, written: false)
        // A separate trace keeps the ordinary batch arithmetic out of repeatable decode.
        let orderRows = cache.decodeRows != nil && B > 1
        let trace = orderRows ? orderedBatchInput : inputTrace
        let input = trace(self, [x, states[0], states[1], positions] + extras)
        let (keys, values) = cache.keyValues.update(keys: input[2], values: input[3])
        let stored = Inkling2Attention.storePositions(input[7], in: cache.positions)
            .reshaped(B, -1)
        let attended: MLXArray
        // Also align a singleton at the end of chunked prefill or after a rejection.
        let ring = cache.keyValues as? Inkling2RingCache
        let alignSingle =
            L == 1 && orderedVerification && !Inkling2Verification.ordered
            && B == 1 && x.dtype == .bfloat16
            && supportsOrderedAttention && (ring.map { $0.offset > $0.window } ?? false)
        if let rows = cache.decodeRows,
            rows.needsCompactAttention(width: keys.dim(2), cache: cache.keyValues)
        {
            attended = rows.attend(
                attention, cache: cache.keyValues, queries: input[1], keys: keys, values: values,
                positionBias: input[4], sinks: input[5], positions: positions, stored: stored)
        } else if decodeOrder || alignSingle {
            attended = attention.verifyAttention(
                queries: input[1], keys: keys, values: values, positionBias: input[4],
                sinks: input[5], queryPositions: positions, storedKeyPositions: stored,
                keyOrder: Inkling2Attention.keyOrder(cache.keyValues, writing: L),
                ring: ring.flatMap { $0.writesInPlace(L) ? $0 : nil })
        } else {
            attended = attention.attention(
                queries: input[1], keys: keys, values: values, positionBias: input[4],
                sinks: input[5], queryPositions: positions, storedKeyPositions: stored,
                keyOrder: Inkling2Attention.keyOrder(cache.keyValues, writing: L))
        }
        let arguments = [x, input[0], attended, input[6], states[2], states[3]] + extras
        // Host callbacks must see each visit, not just the first trace construction.
        let output: [MLXArray]
        let canTrace = mlp.routeObserver == nil && !orderRows
        if orderRows, !decodeOrder, L == 1, !cache.rewinds,
            !cache.promptChunk, mlp.routeObserver == nil,
            let pages = mlp.pages, pages.pool.supportsPinnedPrefill,
            let weights = pages.decodeWeights(
                batchSize: B, topK: mlp.router.topK, forward: forward)
        {
            output = orderedBatchOutput(self, arguments + weights)
        } else if canTrace, mlp.pages == nil {
            output = outputTrace(self, arguments)
        } else if canTrace, L == 1, !decodeOrder,
            let weights = mlp.pages?.decodeWeights(
                batchSize: B, topK: mlp.router.topK, forward: forward)
        {
            output = outputTrace(self, arguments + weights)
        } else if canTrace, B == 1, !decodeOrder, !cache.rewinds, blocks != nil,
            !cache.promptChunk, L == 1, messages == nil, cache.canProbe,
            let pages = mlp.pages, pages.pool.pipelinesDecode, (19 ..< 24).contains(pages.index)
        {
            let route = compiledRoute(self, arguments)
            let projected = pages(route[0], indices: route[1], forward: forward)
            let combined = compiledCombine(self, [projected, route[2], route[3], states[3], x])
            output = [combined[0], route[4], route[5], combined[1]]
        } else {
            output = decodeOutput(
                arguments, keepWindows: cache.rewinds, decodeOrder: decodeOrder || orderRows,
                forward: forward)
        }

        let next = [input[8], input[9], output[2], output[3]]
        if let probe = forward?.probe {
            let (key, value, position) = (input[2], input[3], input[7])
            probe.writes.append { target in
                _ = target.keyValues.update(keys: key, values: value)
                _ = Inkling2Attention.storePositions(position, in: target.positions)
                target.commit(next, length: 1)
            }
        } else {
            cache.commit(next, length: L)
        }
        return (output[0], output[1])
    }
}

// MARK: - Text model

/// Why an Inkling 2 cache or model cannot be built.
public enum Inkling2Error: LocalizedError {
    case unsupportedKVCacheStrategy
    case unsupportedLastLoopRewind

    public var errorDescription: String? {
        switch self {
        case .unsupportedKVCacheStrategy:
            "Inkling 2 attention reads full-precision keys and values only; "
                + "KV cache quantization and compression are not supported."
        case .unsupportedLastLoopRewind:
            "Inkling 2's experimental last_loop cache does not support rewind or speculative decoding."
        }
    }
}

/// The Inkling 2 text model: token embedding, decoder layers (looped for Inkling 2 Mini),
/// and the final depth attention and norm.
///
/// The caller owns the caches from ``newCache(parameters:)``. Convolution states are
/// per visit; attention history is per visit or per layer in experimental `last_loop` mode.
public final class Inkling2TextModel: Module {
    package let configuration: Inkling2TextConfiguration
    package let layerVisits: [Int]
    private let attentionOwners: [Int]
    private let attentionCacheCount: Int

    @ModuleInfo(key: "embed_tokens") package var embedTokens: Embedding
    @ModuleInfo(key: "embed_norm") var embedNorm: RMSNorm
    package let layers: [Inkling2DecoderLayer]
    @ModuleInfo(key: "final_input") var finalInput: Inkling2DepthQuery
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "message_input") var messageInput: Inkling2MessageInput?

    /// Whether a speculative round reproduces one-token decoding bit for bit. Only a round and
    /// a single token over a rewindable cache read it, so ordinary decoding stays as it is.
    /// Set it on an idle model.
    package var orderedVerification = inkling2DecodeOrder {
        didSet { for layer in layers { layer.orderedVerification = orderedVerification } }
    }

    /// Benchmark instrumentation. Install only on an idle model. All loop passes
    /// report the same physical layer index for a given set of weights.
    package func observeExpertRoutes(_ observer: ((Int, MLXArray) -> Void)?) {
        for (index, layer) in layers.enumerated() {
            layer.mlp.routeObserver = observer.map { callback in
                { ids in callback(index, ids) }
            }
        }
    }

    /// Greedy and seeded batches need the same reduction order and live attention
    /// columns as solo decode, whether experts are resident or streamed. Allow an
    /// explicit opt-out for comparisons with the original batch kernels.
    let repeatableBatch =
        ProcessInfo.processInfo.environment["MLX_INKLING2_REPEATABLE_BATCH"] != "0"

    package init(_ args: Inkling2TextConfiguration, pages: Inkling2ExpertPages? = nil) {
        configuration = args
        layerVisits = args.layerVisits
        if args.recurrentKVCacheMode == .lastLoop {
            let lastVisits = Dictionary(
                args.layerVisits.enumerated().map { ($1, $0) },
                uniquingKeysWith: { _, last in last })
            attentionOwners = args.layerVisits.map { lastVisits[$0]! }
            attentionCacheCount = 2 * lastVisits.count
        } else {
            attentionOwners = Array(args.layerVisits.indices)
            attentionCacheCount = 2 * args.layerVisits.count
        }
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        _embedNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        layers = (0 ..< args.hiddenLayers).map {
            Inkling2DecoderLayer(args, index: $0, pages: pages?.layers[$0])
        }
        _finalInput.wrappedValue = Inkling2DepthQuery(dimensions: args.hiddenSize)
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        if let loop = args.loop {
            _messageInput.wrappedValue = Inkling2MessageInput(
                dimensions: args.hiddenSize, loopedLayers: loop.core.count)
        }
    }

    /// Normed token embeddings `[B, L, hidden]`.
    package func embed(_ inputs: MLXArray) -> MLXArray {
        embedNorm(embedTokens(inputs))
    }

    /// Final normed hidden states `[B, L, hidden]` for token ids `[B, L]`.
    package func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        callAsFunction(embeddings: embed(inputs), cache: cache)
    }

    /// Final normed hidden states `[B, L, hidden]` for input embeddings `[B, L, hidden]`.
    package func callAsFunction(embeddings: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        hiddenStates(embeddings: embeddings, cache: cache, capturing: []).hidden
    }

    /// The prefill implementation joins all prompt taps, including earlier chunks.
    package var orderedPromptPrefill: Bool {
        orderedVerification && !training && inkling2UsesKernels()
            && layers.allSatisfy { $0.supportsOrderedAttention }
    }

    /// The measured Mini policy requires resident, unsharded experts on every visit.
    package var supportsMiniDecodeBuffers: Bool {
        !training && configuration.hiddenSize == 2304 && configuration.hiddenLayers == 24
            && configuration.routedExperts == 128 && configuration.expertsPerToken == 8
            && configuration.vocabularySize == 201024 && configuration.loop?.passes == 3
            && configuration.recurrentKVCacheMode == .perLoop
            && layers.allSatisfy { $0.supportsOrderedAttention }
    }

    /// Only single-stream, unpadded verification on a resident target uses this path.
    func supportsDecodeOrder(_ x: MLXArray, cache: [KVCache]?) -> Bool {
        guard !training, inkling2UsesKernels(), x.dtype == .bfloat16, x.dim(0) == 1,
            (2 ... 4).contains(x.dim(1)), let cache, cache.first?.offset ?? 0 > 0,
            cache.count == attentionCacheCount + 4 * layerVisits.count,
            let first = visitCaches(cache).first, first.rewinds, first.lengths == nil,
            first.makeMask(N: x.dim(1)) == nil
        else { return false }
        return layers.allSatisfy { layer in
            let a = layer.attention
            return layer.supportsOrderedAttention && a.heads / a.kvHeads * x.dim(1) <= 32
        }
    }

    // Run the mutable suffix against private cache views. A miss re-enters
    // the ordinary layer loop at the first unverified position.
    private func probeTail(
        _ h: MLXArray, blocks: MLXArray, visit: Int, caches: [Inkling2VisitCache],
        rows: Inkling2DecodeRows?, pool: Inkling2ExpertPages.Pool,
        forward: Inkling2ExpertPages.Forward
    ) -> (count: Int, hidden: MLXArray, blocks: MLXArray?)? {
        let tail = 19 ..< 24
        for (i, index) in tail.enumerated() {
            let layer = layers[index]
            guard attentionOwners[visit + i] == visit + i, caches[visit + i].canProbe,
                !layer.training, layer.mlp.shardingGroup == nil, layer.mlp.routeObserver == nil,
                layer.mlp.pages?.index == index, layer.mlp.pages?.pool === pool,
                layer.mlp.router.topK == 8
            else { return nil }
        }
        var outputs = [(MLXArray, MLXArray?)]()
        var writes = [(Inkling2VisitCache) -> Void]()
        let count = pool.speculate(start: tail.lowerBound, forward: forward) { probe in
            var state: (MLXArray, MLXArray?) = (h, blocks)
            for (i, index) in tail.enumerated() {
                let real = caches[visit + i]
                var shadow = Inkling2VisitCache(
                    keyValues: real.keyValues.copy(), positions: real.positions.copy(),
                    convolutions: [real.convolutions[0].copy() as! ArraysCache])
                shadow.decodeRows = rows
                state = layers[index](
                    state.0, blocks: state.1, cache: shadow, mask: nil,
                    messages: nil, forward: forward)
                outputs.append(state)
            }
            writes = probe.writes
        }
        guard count > 0, writes.count == tail.count else { return nil }
        for i in 0 ..< count { writes[i](caches[visit + i]) }
        let output = outputs[count - 1]
        return (count, output.0, output.1)
    }

    /// Final normed hidden states `[B, L, hidden]`, and a tap for each of `visits`: the
    /// hidden state entering that layer visit, the partial block, or for `layerVisits.count`
    /// the final normed state. A DSpark drafter reads these taps.
    package func hiddenStates(
        embeddings: MLXArray, cache: [KVCache]?, outputRows: Range<Int>? = nil,
        capturing visits: [Int], decodeOrder: Bool = false, promptChunk: Bool = false,
        decodeRows: Inkling2DecodeRows? = nil
    ) -> (hidden: MLXArray, captured: [MLXArray]) {
        precondition(
            cache.map {
                [1, 4].map { attentionCacheCount + $0 * layerVisits.count }.contains($0.count)
            } ?? true,
            "Inkling 2 requires the caches from newCache(parameters:)")
        precondition(
            visits.allSatisfy { (0 ... layerVisits.count).contains($0) },
            "Inkling 2 taps name layer visits 0 through \(layerVisits.count)")
        let dtype = embeddings.dtype
        let caches = cache.map { visitCaches($0, promptChunk: promptChunk) }
        let mask = caches?.first?.makeMask(N: embeddings.dim(1))
        var taps = [Int: MLXArray]()
        // A pass over a few positions, such as a speculative verify, costs mostly per-op
        // overhead. Starting what is built every four visits lets the GPU work while the rest
        // of the graph is built, as mlx-vlm's verify does; it saves 3-4 ms of a 2- to
        // 8-token verify on Inkling 2 Mini. Training traces the whole graph instead.
        let pipelines = !training && (2 ... 16).contains(embeddings.dim(1))

        let pages = layers.first?.mlp.pages
        let forward = pages.map { _ in Inkling2ExpertPages.Forward() }
        // Submit the repeated core in groups of eight while building the next group.
        let overlap = !training && embeddings.dim(1) == 1 && pages?.pool.pipelinesDecode == true
        defer { forward?.finish() }

        var visit = 0
        func run(
            _ range: Range<Int>, _ h: MLXArray, _ blocks: MLXArray?,
            bank: Inkling2MessageBank? = nil
        ) -> (MLXArray, MLXArray?) {
            var (h, blocks) = (h, blocks)
            // Decode reuses the same bank throughout a pass. Group its readouts once.
            let passMessages =
                h.dim(1) == 1 || decodeOrder ? bank.map { messageInput!.allMessages($0) } : nil
            var resumeAt = range.lowerBound
            for (i, index) in range.enumerated() {
                if index < resumeAt { continue }
                if index == 19, overlap, range == 18 ..< 24, bank == nil, h.dim(0) == 1,
                    !promptChunk, !decodeOrder, visits.isEmpty, mask == nil, inkling2UsesKernels(),
                    let pages, let caches, let forward, let completed = blocks,
                    let prefix = probeTail(
                        h, blocks: completed, visit: visit, caches: caches, rows: decodeRows,
                        pool: pages.pool, forward: forward)
                {
                    (h, blocks) = (prefix.hidden, prefix.blocks)
                    visit += prefix.count
                    resumeAt = index + prefix.count
                    continue
                }
                if visits.contains(visit) {
                    taps[visit] = h
                }
                let messages =
                    passMessages.map {
                        $0[0..., 0..., i ..< i + 1, 0..., 0...].squeezed(axis: 2)
                    } ?? bank.map { messageInput!($0, loopedLayer: i) }
                var visitCache = caches.map { caches -> Inkling2VisitCache in
                    let stored = caches[visit]
                    guard attentionOwners[visit] != visit else { return stored }
                    // A temporary update reads final-pass history without changing it. Copy
                    // only this visit's attention caches; convolution states stay pass-local.
                    return Inkling2VisitCache(
                        keyValues: stored.keyValues.copy(), positions: stored.positions.copy(),
                        convolutions: stored.convolutions)
                }
                visitCache?.decodeRows = decodeRows
                (h, blocks) = layers[index](
                    h, blocks: blocks, cache: visitCache, mask: mask, messages: messages,
                    decodeOrder: decodeOrder, forward: forward)
                visit += 1
                if (pipelines && visit.isMultiple(of: 4))
                    || (overlap && (14 ... 42).contains(visit) && (visit - 6).isMultiple(of: 8))
                {
                    asyncEval(h)
                }
            }
            return (h, blocks)
        }

        var h: MLXArray
        var blocks: MLXArray?
        if let loop = configuration.loop {
            let prelude = run(0 ..< loop.coreStart, embeddings, nil)
            let preludeBlocks = prelude.1?.dim(0) ?? 0
            (h, blocks) = prelude
            for pass in 0 ..< loop.passes {
                var bank: Inkling2MessageBank?
                if pass > 0 {
                    let completed = blocks.map { $0[(preludeBlocks + 1)...] }
                    bank = Inkling2MessageBank(
                        blocks: completed, partial: inkling2UnitRMS(h))
                    (h, blocks) = prelude
                }
                (h, blocks) = run(loop.core, h, blocks, bank: bank)
            }
            (h, blocks) = run(loop.coreEnd ..< configuration.hiddenLayers, h, blocks)
        } else {
            (h, blocks) = run(0 ..< configuration.hiddenLayers, embeddings, nil)
        }

        func readout(_ h: MLXArray, blocks: MLXArray?) -> MLXArray {
            let mixed = finalInput(blocks: blocks, partial: inkling2UnitRMS(h))[
                .ellipsis, 0, 0...]
            return inkling2Normed(norm, mixed, dtype: dtype)
        }
        if let outputRows {
            // DSpark needs every final tap. Compute the target's readout with
            // the ordinary row count, which controls the CPU reduction order.
            if visits.contains(layerVisits.count) {
                taps[layerVisits.count] = readout(h, blocks: blocks)
            }
            h = h[0..., outputRows, 0...]
            blocks = blocks.map { $0[0..., 0..., outputRows, 0...] }
        }
        let hidden = readout(h, blocks: blocks)
        if outputRows == nil { taps[layerVisits.count] = hidden }
        return (hidden, visits.map { taps[$0]! })
    }

    private func visitCaches(_ cache: [KVCache], promptChunk: Bool = false) -> [Inkling2VisitCache]
    {
        let convolutionCount = (cache.count - attentionCacheCount) / layerVisits.count
        let sharesHistory = attentionCacheCount < 2 * layerVisits.count
        return layerVisits.indices.map { visit in
            let i = sharesHistory ? 2 * layerVisits[visit] : (2 + convolutionCount) * visit
            let convolutionStart =
                sharesHistory ? attentionCacheCount + convolutionCount * visit : i + 2
            let convolutions = cache[convolutionStart ..< (convolutionStart + convolutionCount)].map
            { entry in
                guard let convolution = entry as? ArraysCache else {
                    preconditionFailure(
                        "Inkling 2 cache \(convolutionStart) must hold convolution states")
                }
                return convolution
            }
            precondition(
                usesPlainAttentionCacheRoute(cache[i]),
                "Inkling 2 attention reads full-precision keys and values only")
            return Inkling2VisitCache(
                keyValues: cache[i], positions: cache[i + 1], convolutions: convolutions,
                promptChunk: promptChunk)
        }
    }

    /// Each visit stores its four convolution states. In `last_loop`, all physical layers'
    /// attention pairs precede the visits' convolution entries. Otherwise they interleave.
    /// With a rewind
    /// window, sliding layers' keys and positions take an ``Inkling2RingCache`` each and the
    /// convolution states an ``Inkling2ConvolutionCache`` each.
    package func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let strategy = try parameters?.resolvedKVCacheConfiguration()?.strategy,
            strategy != .fullPrecision
        {
            throw Inkling2Error.unsupportedKVCacheStrategy
        }
        let rewind = parameters?.kvCache?.rewind?.maxTokens
        if rewind != nil, attentionCacheCount < 2 * layerVisits.count {
            throw Inkling2Error.unsupportedLastLoopRewind
        }
        let sharesHistory = attentionCacheCount < 2 * layerVisits.count
        let attentionLayers = sharesHistory ? Array(0 ..< configuration.hiddenLayers) : layerVisits
        let attentions = try attentionLayers.map { index -> [KVCache] in
            func attentionCache() throws -> KVCache {
                let cache = try makeHybridAttentionKVCache(
                    parameters: parameters, slidingWindow: configuration.slidingWindow,
                    usesSlidingWindow: configuration.isSliding(index))
                // A sliding layer with a rewind window writes in place, unless a smaller
                // `maxKVSize` shortens its window, which a rotating cache keeps. A global
                // layer keeps the rotating cache that a requested capacity gives it, with its
                // pinned prefix and no reserve in view.
                if configuration.isSliding(index), let rotating = cache as? RotatingKVCache,
                    rotating.rewindCapacity > 0, rotating.maxSize == configuration.slidingWindow
                {
                    return Inkling2RingCache(
                        window: configuration.slidingWindow, reserve: rotating.rewindCapacity)
                }
                return cache
            }
            return [try attentionCache(), try attentionCache()]
        }
        let convolutions: [[KVCache]] = layerVisits.map { _ in
            rewind.map { rewind in
                (0 ..< 4).map { _ in
                    Inkling2ConvolutionCache(
                        stateLength: configuration.convKernelSize - 1,
                        rollbackCapacity: rewind)
                }
            } ?? [ArraysCache(size: 4)]
        }
        if sharesHistory {
            return attentions.flatMap { $0 } + convolutions.flatMap { $0 }
        }
        return zip(attentions, convolutions).flatMap { $0 + $1 }
    }
}

enum Inkling2Verification {
    @TaskLocal static var shareHead = false
    @TaskLocal static var ordered = false
}

/// Vocabulary logits for final hidden states: a final softcap, then the unpadded vocabulary.
package func inkling2Logits(
    _ hidden: MLXArray, lmHead: Linear, configuration: Inkling2TextConfiguration,
    decodeOrder: Bool = false
) -> MLXArray {
    let cap = configuration.finalLogitSoftcap
    let shared =
        decodeOrder && Inkling2Verification.shareHead
        ? sharedVerificationProjection(lmHead, hidden, bits: 8) : nil
    let scores = shared ?? inkling2Projection(lmHead, hidden, decodeOrder: decodeOrder)
    let logits = tanh(scores.asType(.float32) / cap) * cap
    return logits[.ellipsis, ..<configuration.unpaddedVocabularySize]
}

// MARK: - Speculative decoding

/// An Inkling 2 model, whose text model and vocabulary head a DSpark drafter shares.
///
/// The drafter lives beside the text model; MLXLLM's and MLXVLM's wrappers, which conform,
/// live in other modules.
package protocol Inkling2LanguageModel: LanguageModel {
    var inkling2TextModel: Inkling2TextModel { get }
    var inkling2Head: Linear { get }
}

extension Inkling2LanguageModel {
    package func inkling2ImageLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        let embeddings = inkling2TextModel.embed(tokens)
        input.insert(into: embeddings)
        return inkling2Output(
            embeddings: embeddings, cache: cache.isEmpty ? nil : cache, state: nil
        ).logits
    }

    /// Logits for input embeddings `[B, L, hidden]`. When `state` asks for drafter state
    /// (``mtpEmitFlagKey``), the output state also holds the taps ``mtpTargetLayerIdsKey``
    /// names, concatenated in that order, under ``mtpLastHiddenStatesKey``.
    package func inkling2Output(
        embeddings: MLXArray, cache: [KVCache]?, state: LMOutput.State?,
        outputRows: Range<Int>? = nil
    ) -> LMOutput {
        let emits = state?[mtpEmitFlagKey] ?? false
        let visits = emits ? (state?[mtpTargetLayerIdsKey] ?? []) : []
        let decodeOrder =
            (Inkling2Verification.ordered || inkling2TextModel.orderedVerification)
            && emits && outputRows == nil
            && inkling2TextModel.supportsDecodeOrder(embeddings, cache: cache)
        if Inkling2Verification.ordered, !decodeOrder, emits, outputRows == nil,
            embeddings.dim(1) > 1
        {
            // CPU and unsupported Metal shapes have no ordered block kernels.
            // Verify each position in decode order, keeping taps for DSpark.
            let steps = (0 ..< embeddings.dim(1)).map { i in
                inkling2Output(
                    embeddings: embeddings[0..., i ..< (i + 1), 0...], cache: cache, state: state)
            }
            var result = steps[0].state!
            result[mtpLastHiddenStatesKey] = concatenated(
                steps.map { $0.state![mtpLastHiddenStatesKey]! }, axis: 1)
            return LMOutput(
                logits: concatenated(steps.map(\.logits), axis: 1), state: result,
                targetModelCallCount: steps.count)
        }
        let rows =
            inkling2TextModel.repeatableBatch && !emits && outputRows == nil
                && !inkling2TextModel.training
                && inkling2TextModel.layers.first?.mlp.shardingGroup == nil
            ? Inkling2DecodeRows(embeddings: embeddings, cache: cache) : nil
        let fullReadout = emits && (!Inkling2Verification.ordered || visits.isEmpty)
        let (hidden, taps) = inkling2TextModel.hiddenStates(
            embeddings: embeddings, cache: cache, outputRows: fullReadout ? nil : outputRows,
            capturing: visits, decodeOrder: decodeOrder,
            promptChunk: outputRows != nil && embeddings.dim(1) > 1
                && (Inkling2Verification.ordered || inkling2TextModel.orderedPromptPrefill),
            decodeRows: rows)
        let readout = fullReadout ? outputRows.map { hidden[0..., $0, 0...] } ?? hidden : hidden
        let logits = inkling2Logits(
            readout, lmHead: inkling2Head, configuration: inkling2TextModel.configuration,
            decodeOrder: decodeOrder || (rows != nil && embeddings.dim(0) > 1))
        guard emits else { return LMOutput(logits: logits) }

        var output = state ?? LMOutput.State()
        output[mtpLastHiddenStatesKey] = taps.isEmpty ? hidden : concatenated(taps, axis: -1)
        // DSpark reads hidden states, not the target's keys and values.
        output[mtpSharedKVStatesKey] = [:]
        output[mtpSharedKVOffsetsKey] = [:]
        output[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: output)
    }
}

// MARK: - Tensor parallelism

/// Splits an expert's hidden width: gate and up by output row, down by input column. A
/// per-expert global scale applies to whole outputs, so it stays whole.
private func inkling2ExpertSharding(
    down: Bool
) -> (String, MLXArray) -> (axis: Int, segments: Segments)? {
    { path, weight in
        guard path == "weight" || path == "scales" || path == "biases" else { return nil }
        return (down ? -1 : weight.ndim - 2, .count(1))
    }
}

extension Inkling2TextModel {
    /// Keeps this process' share of every attention head and every expert's width.
    /// Embeddings, norms, routers, message gates and the post-attention and post-MLP
    /// convolutions stay whole.
    package func shard(group: MLXDistributed.Group) throws {
        let size = try group.size
        let rank = try group.rank
        let args = configuration
        try requireDivisible(
            [
                "attention heads": args.attentionHeads, "key-value heads": args.kvHeads,
                "sliding attention heads": args.slidingAttentionHeads,
                "sliding key-value heads": args.slidingKVHeads,
            ], by: size)
        // A shard of a quantized expert must hold whole quantization groups.
        let projections = try layers.map { layer in
            guard let experts = layer.mlp.experts else {
                throw ModelFactoryError.invalidConfiguration(
                    "Cannot shard streamed Inkling experts")
            }
            let down = experts.downProjection
            let groupSize = (down as? QuantizedSwitchLinear)?.groupSize ?? 1
            try requireDivisible(
                ["expert width in groups of \(groupSize)": args.intermediateSize / groupSize],
                by: size)
            return experts
        }

        func part(_ array: MLXArray, axis: Int) -> MLXArray {
            contiguous(array.split(parts: size, axis: axis)[rank])
        }

        for (layer, experts) in zip(layers, projections) {
            let attention = layer.attention
            try attention.shardLinears(
                allToSharded: ["q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj"],
                shardedToAll: ["o_proj"], group: group)
            attention.queryClip.update(
                parameters: ModuleParameters.unflattened([
                    "scale": part(attention.queryClip.scale, axis: 0)
                ]))
            attention.relativeClip.update(
                parameters: ModuleParameters.unflattened([
                    "scale": part(attention.relativeClip.scale, axis: 0)
                ]))
            for convolution in [attention.keyConvolution, attention.valueConvolution] {
                if let convolution = convolution as? Inkling2ShortConvolution {
                    convolution.shard(rank: rank, size: size)
                } else if let convolution = convolution as? Inkling2DynamicConvolution {
                    convolution.update(
                        parameters: ModuleParameters.unflattened([
                            "static_weight": part(convolution.staticWeight, axis: 1)
                        ]))
                    try convolution.shardLinears(allToSharded: ["weight_proj"], group: group)
                    convolution.heads /= size
                }
            }
            attention.heads /= size
            attention.kvHeads /= size

            try shardInPlace(
                experts.gateUpProjection, predicate: inkling2ExpertSharding(down: false),
                group: group)
            try shardInPlace(
                experts.downProjection, predicate: inkling2ExpertSharding(down: true),
                group: group)
            layer.mlp.shardingGroup = group
        }
    }
}
