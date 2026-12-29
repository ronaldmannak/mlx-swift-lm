// Copyright © 2026 Apple Inc.
//
// Port of mlx-lm's deepseek_v41/layers.py and deepseek_v41/kernels.py.

import MLX
import MLXLMCommon
import MLXNN

final class DeepseekV41Router: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray

    @ParameterInfo(key: "bias_vl") var imageBias: MLXArray?

    private let topK: Int
    private let temperature: Float
    private let scoring: String
    private let normalize: Bool
    private let routeScale: Float

    init(_ args: DeepseekV41Configuration) {
        _weight.wrappedValue = MLXArray.zeros([args.nRoutedExperts, args.hiddenSize])
        _correctionBias.wrappedValue = MLXArray.zeros([args.nRoutedExperts])
        _imageBias.wrappedValue = args.imageTokenId.map { _ in MLXArray.zeros([args.nRoutedExperts])
        }
        topK = args.numExpertsPerTok
        temperature = args.gateTemp
        scoring = args.scoringFunc
        normalize = args.normTopkProb
        routeScale = args.routedScalingFactor
        super.init()
    }

    func callAsFunction(_ x: MLXArray, imageMask: MLXArray? = nil) -> (MLXArray, MLXArray) {
        let logits = x.asType(.float32).matmul(weight.asType(.float32).T) / temperature
        let scores: MLXArray
        switch scoring {
        case "sigmoid": scores = sigmoid(logits)
        case "softmax": scores = softmax(logits, axis: -1)
        default: scores = sqrt(softplus(logits))
        }

        // The correction bias affects selection only.
        let bias: MLXArray
        if let imageMask, let imageBias {
            bias = MLX.where(imageMask.reshaped(-1, 1), imageBias, correctionBias)
        } else {
            bias = correctionBias
        }
        let selected = stopGradient(
            argPartition(-(scores + bias), kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var weights = takeAlong(scores, selected, axis: -1)
        if normalize && topK > 1 {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20)
        }
        return (selected, weights * routeScale)
    }
}

func clampedSwiGLU(_ gate: MLXArray, _ up: MLXArray, limit: Float) -> MLXArray {
    let g = gate.asType(.float32)
    let u = up.asType(.float32)
    let product =
        limit > 0
        ? swiGLU(clip(g, max: limit), clip(u, min: -limit, max: limit))
        : swiGLU(g, u)
    return product
}

private final class DeepseekV41Experts: Module {
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    private let roundsInputs: Bool

    init(_ args: DeepseekV41Configuration) {
        let limit = args.swigluLimit
        let rounds = args.omlx != nil
        roundsInputs = rounds
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.nRoutedExperts,
            activationProduct: { gate, up in
                let product = clampedSwiGLU(gate, up, limit: limit)
                return rounds ? product : product.asType(up.dtype)
            })
        super.init()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray) -> MLXArray {
        if roundsInputs {
            // oMLX applies the routing score in float32 *before* FP8 rounding.
            // Moving it past the down projection changes the quantization bins.
            let outputs = switchMLP(x, indices) { hidden, order in
                let scores = order.map { weights.flattened()[$0] } ?? weights
                let weighted = hidden * scores[.ellipsis, .newAxis, .newAxis]
                return deepseekV41RoundFP8(weighted.asType(x.dtype))
            }
            return outputs.asType(.float32).sum(axis: -2)
        }
        let outputs = switchMLP(x, indices).asType(.float32)
        return weightedExpertSum(outputs, weights)
    }
}

private final class DeepseekV41SharedExpert: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    private let limit: Float
    private let roundsInputs: Bool

    init(_ args: DeepseekV41Configuration) {
        let width = args.moeIntermediateSize
        _gateProj.wrappedValue = Linear(args.hiddenSize, width, bias: false)
        _upProj.wrappedValue = Linear(args.hiddenSize, width, bias: false)
        _downProj.wrappedValue = Linear(width, args.hiddenSize, bias: false)
        roundsInputs = args.omlx != nil
        limit = args.swigluLimit
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let hidden = clampedSwiGLU(gateProj(x), upProj(x), limit: limit).asType(x.dtype)
        return downProj(roundsInputs ? deepseekV41RoundFP8(hidden) : hidden)
    }
}

final class DeepseekV41MoE: Module {
    @ModuleInfo(key: "gate") var gate: DeepseekV41Router
    @ModuleInfo(key: "experts") private var experts: DeepseekV41Experts?
    let streamed: DeepseekV41StreamedExperts?
    @ModuleInfo(key: "shared_experts") private var sharedExperts: DeepseekV41SharedExpert

    private let roundsInputs: Bool
    private let width: Int
    private var shardingGroup: MLXDistributed.Group?
    private var reduceGradients: ((MLXArray) -> MLXArray)?

    init(_ args: DeepseekV41Configuration, streamed: DeepseekV41StreamedExperts? = nil) {
        self.streamed = streamed
        _gate.wrappedValue = DeepseekV41Router(args)
        _experts.wrappedValue = streamed == nil ? DeepseekV41Experts(args) : nil
        _sharedExperts.wrappedValue = DeepseekV41SharedExpert(args)
        roundsInputs = args.omlx != nil
        width = args.moeIntermediateSize
        super.init()
    }

    func callAsFunction(_ x: MLXArray, imageMask: MLXArray? = nil) -> MLXArray {
        let input = training ? reduceGradients?(x) ?? x : x
        let flat = input.reshaped(-1, x.dim(-1))
        let (indices, weights) = gate(flat, imageMask: imageMask)
        let overlap = streamed?.overlapShared == true && !training && x.dim(1) == 1
        if overlap { asyncEval(indices) }
        let projected: MLXArray
        if roundsInputs, let streamed, streamed.prefill.mode(for: flat.dim(0)) != .serial,
            DeepseekV41Metal.canRound(flat)
        {
            projected = DeepseekV41Metal.round(flat)
        } else {
            projected = roundsInputs ? deepseekV41RoundFP8(flat) : flat
        }
        let early = overlap ? sharedExperts(projected) : nil
        if let early { asyncEval(early) }
        let routed: MLXArray
        if let experts {
            routed = experts(projected, indices, weights)
        } else if let streamed {
            routed = streamed(projected, indices, weights, batchRows: input.dim(0))
        } else {
            preconditionFailure("Missing routed experts")
        }
        let partial = routed + (early ?? sharedExperts(projected)).asType(.float32)
        // Each rank has part of every expert. Reduce once, before adding the residual.
        let output = shardingGroup.map { MLXDistributed.allSum(partial, group: $0) } ?? partial
        return output.reshaped(x.shape).asType(x.dtype)
    }

    func validateSharding(size: Int) throws {
        guard shardingGroup == nil else { throw TensorParallelError.alreadySharded }
        try requireDivisible(["expert width": width], by: size)
        guard let experts else { throw DeepseekV41Error("Streamed experts require one rank") }
        let downProjections: [Module] = [experts.switchMLP.downProj, sharedExperts.downProj]
        for case let quantized as any Quantized in downProjections {
            guard (width / size).isMultiple(of: quantized.groupSize) else {
                throw ShardingError.quantizationGroup(
                    inputDimensions: width, groupSize: quantized.groupSize, across: size)
            }
        }
    }

    func shard(_ group: MLXDistributed.Group) throws {
        try validateSharding(size: group.size)
        guard let experts else { throw DeepseekV41Error("Streamed experts require one rank") }
        reduceGradients = try sumGradients(group: group)
        try shardInPlace(experts.switchMLP, predicate: expertSharding, group: group)
        try shardInPlace(sharedExperts, predicate: expertSharding, group: group)
        shardingGroup = group
    }
}

final class DeepseekV41HyperConnection: Module {
    @ParameterInfo(key: "fn") var fn: MLXArray
    @ParameterInfo(key: "base") var base: MLXArray
    @ParameterInfo(key: "scale") var scale: MLXArray

    private let count: Int
    private let iterations: Int
    private let eps: Float
    private let normEps: Float

    init(_ args: DeepseekV41Configuration) {
        count = args.hcMult
        iterations = args.hcSinkhornIters
        eps = args.hcEps
        normEps = args.rmsNormEps
        let mixes = (2 + count) * count
        _fn.wrappedValue = MLXArray.zeros([mixes, count * args.hiddenSize])
        _base.wrappedValue = MLXArray.zeros([mixes])
        _scale.wrappedValue = MLXArray.ones([3])
        super.init()
    }

    func callAsFunction(_ streams: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let flat = streams.flattened(start: -2).asType(.float32)
        let normalized = MLXFast.rmsNorm(flat, weight: .mlxNone, eps: normEps)
        let mix = normalized.matmul(fn.asType(.float32).T)
        let cutoff = 2 * count
        let pre = sigmoid(mix[.ellipsis, ..<count] * scale[0] + base[..<count]) + eps
        let post = 2 * sigmoid(mix[.ellipsis, count ..< cutoff] * scale[1] + base[count ..< cutoff])
        let comb = mix[.ellipsis, cutoff...] * scale[2] + base[cutoff...]
        let matrix = comb.reshaped(streams.dim(0), streams.dim(1), count, count)
        return (pre, post, sinkhorn(softmax(matrix, axis: -1) + eps))
    }

    private func sinkhorn(_ matrix: MLXArray) -> MLXArray {
        let rows = matrix.dim(0) * matrix.dim(1)
        if !training, count == 4, rows > 0, Device.defaultDevice().deviceType == .gpu {
            return deepseekV41Sinkhorn(
                [matrix, MLXArray([eps])], template: [("ITERS", iterations)],
                grid: (rows, 1, 1), threadGroup: (min(rows, 256), 1, 1),
                outputShapes: [matrix.shape], outputDTypes: [.float32]
            )[0]
        }
        var comb = matrix / (matrix.sum(axis: -2, keepDims: true) + eps)
        for _ in 1 ..< iterations {
            comb = comb / (comb.sum(axis: -1, keepDims: true) + eps)
            comb = comb / (comb.sum(axis: -2, keepDims: true) + eps)
        }
        return comb
    }

    static func collapse(
        _ streams: MLXArray, _ pre: MLXArray, prefill: DeepseekV41Model.StreamingPrefill = .serial
    ) -> MLXArray {
        if prefill != .serial && streams.dim(-2) == 4 && DeepseekV41Metal.canRound(streams) {
            return DeepseekV41Metal.collapse(streams, pre, ordered: prefill == .tiled)
        }
        return (pre.expandedDimensions(axis: -1) * streams.asType(.float32))
            .sum(axis: 2).asType(streams.dtype)
    }

    static func expand(
        _ x: MLXArray, _ residual: MLXArray, _ post: MLXArray, _ comb: MLXArray,
        prefill: DeepseekV41Model.StreamingPrefill = .serial
    ) -> MLXArray {
        if prefill != .serial && residual.dim(-2) == 4 && DeepseekV41Metal.canRound(residual) {
            return DeepseekV41Metal.expand(x, residual, post, comb, ordered: prefill == .tiled)
        }
        let mixed: MLXArray
        if prefill == .fast {
            // Contract the source streams directly without a [B, T, S, S, H] temporary.
            mixed = matmul(comb.swappedAxes(-1, -2), residual.asType(.float32))
        } else {
            mixed =
                (comb.expandedDimensions(axis: -1)
                * residual.asType(.float32).expandedDimensions(axis: -2)).sum(axis: 2)
        }
        let injected =
            post.expandedDimensions(axis: -1) * x.asType(.float32).expandedDimensions(axis: -2)
        return (injected + mixed).asType(residual.dtype)
    }
}

// One thread per 4×4 matrix avoids launching a separate reduction for each normalization.
private let deepseekV41Sinkhorn = MLXFast.metalKernel(
    name: "deepseek_v41_sinkhorn", inputNames: ["matrix", "eps"], outputNames: ["out"],
    source: """
        if (thread_position_in_grid.x >= uint(matrix_shape[0] * matrix_shape[1])) return;
        uint start = thread_position_in_grid.x * 16;
        float m[16];
        for (int i = 0; i < 16; ++i) m[i] = matrix[start + i];
        for (int step = 0; step < 2 * ITERS - 1; ++step) {
            for (int i = 0; i < 4; ++i) {
                int base = (step % 2) ? 4 * i : i;
                int stride = (step % 2) ? 1 : 4;
                float sum = 0;
                for (int j = 0; j < 4; ++j) sum += m[base + j * stride];
                for (int j = 0; j < 4; ++j) m[base + j * stride] /= sum + eps[0];
            }
        }
        for (int i = 0; i < 16; ++i) out[start + i] = m[i];
        """, ensureRowContiguous: true)
