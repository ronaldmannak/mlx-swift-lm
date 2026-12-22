// Copyright © 2026 Apple Inc.
// Port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/deepseek_v41

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Shared for one forward pass. Only source layers own the persistent compressed caches.
struct DeepseekV41Shared {
    var compressKV: MLXArray?
    var indexK: MLXArray?
    var topk: MLXArray?
    var candidates: MLXArray?
}

private func appending(_ rows: MLXArray, to cache: MLXArray?) -> MLXArray {
    guard let cache else { return rows }
    return concatenated([cache, rows], axis: 1)
}

/// Interleaved RoPE rotates only the last channels. Compressed rows use the position
/// of their first token. The output projection expects the inverse rotation.
private struct DeepseekV41RoPE {
    private let dimensions: Int
    private let rope: YarnRoPE?

    init(_ args: DeepseekV41Configuration, compressed: Bool) {
        dimensions = args.qkRopeHeadDim
        let scaling = compressed ? args.ropeScaling : nil
        rope =
            dimensions == 0
            ? nil
            : YarnRoPE(
                dimensions: dimensions, traditional: true,
                base: compressed ? args.compressRopeTheta : args.ropeTheta,
                scalingFactor: scaling?.factor ?? 1,
                originalMaxPositionEmbeddings: scaling?.originalMaxPositionEmbeddings
                    ?? args.maxPositionEmbeddings,
                betaFast: scaling?.betaFast ?? 32, betaSlow: scaling?.betaSlow ?? 1, mscale: 0)
    }

    func callAsFunction(
        _ x: MLXArray, offset: Int, stride: Int = 1, inverse: Bool = false
    ) -> MLXArray {
        guard let rope else { return x }
        let prefix = x.dim(-1) - dimensions
        var tail = x[.ellipsis, prefix...].asType(.float32)
        if x.ndim == 4 { tail = tail.swappedAxes(1, 2) }
        if inverse {
            // Conjugation on both sides reverses the rotation.
            let signs = tiled(MLXArray([Float(1), -1]), repetitions: [dimensions / 2])
            tail = rope(tail * signs, offset: offset) * signs
        } else if stride == 1 {
            tail = rope(tail, offset: offset)
        } else {
            let length = x.dim(1)
            let positions = MLXArray(offset ..< (offset + length)) * stride
            let byPosition = tail.swappedAxes(0, 1).reshaped(length, -1, 1, dimensions)
            tail = rope(byPosition, offset: positions).reshaped(length, x.dim(0), dimensions)
                .swappedAxes(0, 1)
        }
        if x.ndim == 4 { tail = tail.swappedAxes(1, 2) }
        tail = tail.asType(x.dtype)
        return prefix == 0 ? tail : concatenated([x[.ellipsis, ..<prefix], tail], axis: -1)
    }
}

/// The smallest power of two that scales a positive, normal peak to at most `limit`.
/// Metal's pow and exp2 can miss negative powers by one ulp, which breaks rounding ties.
func deepseekV41BlockScale(_ peak: MLXArray, limit: Float) -> MLXArray {
    // Carry into the exponent when the peak's fraction exceeds the limit's.
    let carry = MLXArray(0x7F_FFFF - limit.significandBitPattern)
    let bias = MLXArray(UInt32(limit.exponent) << 23)
    let bits = (peak.view(dtype: .uint32) + carry) & MLXArray(UInt32(0x7F80_0000))
    return (bits - bias).view(dtype: .float32)
}

// Match training-time rounding of the cache and indexer without changing storage dtype.
func deepseekV41RoundFP8(_ x: MLXArray) -> MLXArray {
    guard x.dim(-1) % 32 == 0 else { return x }
    let blocks = x.asType(.float32).reshaped(-1, 32)
    let peak = maximum(abs(blocks).max(axis: -1, keepDims: true), 1e-4)
    let scale = deepseekV41BlockScale(peak, limit: 448)
    let bytes = toFP8(clip(blocks / scale, min: -448, max: 448))
    return (fromFP8(bytes, dtype: .float32) * scale).reshaped(x.shape).asType(x.dtype)
}

private func roundFP4(_ x: MLXArray, e4m3Scale: Bool = false) -> MLXArray {
    let blockSize = e4m3Scale ? 16 : 32
    guard x.dim(-1) % blockSize == 0 else { return x }
    let blocks = x.asType(.float32).reshaped(-1, blockSize)
    let floor: Float = e4m3Scale ? 6.0 / 512 : 6.0 * Float.leastNormalMagnitude
    let peak = maximum(abs(blocks).max(axis: -1, keepDims: true), floor)
    let scale =
        e4m3Scale
        ? fromFP8(toFP8(peak / 6), dtype: .float32) : deepseekV41BlockScale(peak, limit: 6)
    let magnitude = abs(blocks / scale)
    // E2M1 ties round to the even code.
    var code = MLXArray.zeros(magnitude.shape, dtype: .int32)
    for threshold: Float in [0.25, 1.25, 2.5, 5.0] {
        code = code + (magnitude .> threshold).asType(.int32)
    }
    for threshold: Float in [0.75, 1.75, 3.5] {
        code = code + (magnitude .>= threshold).asType(.int32)
    }
    let levels = MLXArray([Float(0), 0.5, 1, 1.5, 2, 3, 4, 6])
    return (sign(blocks) * levels[code] * scale).reshaped(x.shape).asType(x.dtype)
}

private final class DeepseekV41Compressor: Module {
    @ModuleInfo(key: "kv_proj") var kvProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear?
    @ModuleInfo(key: "kv_norm") var kvNorm: RMSNorm
    let ratio: Int

    init(_ args: DeepseekV41Configuration, ratio: Int) {
        self.ratio = ratio
        _kvProj.wrappedValue = Linear(args.hiddenSize, args.headDim, bias: false)
        if ratio > 1 {
            _gateProj.wrappedValue = Linear(args.hiddenSize, args.headDim, bias: false)
        }
        _kvNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, cache: DeepseekV41Cache) -> MLXArray? {
        guard let gateProj else { return kvNorm(kvProj(x)) }

        let h = x.asType(.float32)
        let values = appending(kvProj(h), to: cache.pendingKV)
        let gates = appending(gateProj(h), to: cache.pendingGate)
        cache.staging?.recordPending(values, gates, added: x.dim(1))
        let end = values.dim(1) - values.dim(1) % ratio
        cache.pendingKV = end == values.dim(1) ? nil : values[0..., end...]
        cache.pendingGate = end == values.dim(1) ? nil : gates[0..., end...]
        guard end > 0 else { return nil }

        let shape = [x.dim(0), end / ratio, ratio, values.dim(-1)]
        let weights = softmax(gates[0..., ..<end].reshaped(shape), axis: 2)
        let pooled = sum(values[0..., ..<end].reshaped(shape) * weights, axis: 2)
        return kvNorm(pooled.asType(x.dtype))
    }
}

private final class DeepseekV41Indexer: Module {
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear
    @ModuleInfo(key: "weights_proj") var weightsProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear?
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm?

    let args: DeepseekV41Configuration
    let isCandidateSource: Bool
    let ratio: Int

    init(_ args: DeepseekV41Configuration, layer: Int) {
        self.args = args
        self.isCandidateSource =
            layer == args.candidateSourceLayerId && args.candidateTopkBlocks > 0
        self.ratio = args.compressRatios[layer]
        _qBProj.wrappedValue = Linear(
            args.qLoraRank, args.indexNHeads * args.indexHeadDim, bias: false)
        _weightsProj.wrappedValue = Linear(args.hiddenSize, args.indexNHeads, bias: false)
        if args.kvSourceLayerIds.contains(layer) {
            _kProj.wrappedValue = Linear(args.headDim, args.indexHeadDim, bias: false)
            _kNorm.wrappedValue = RMSNorm(dimensions: args.indexHeadDim, eps: args.rmsNormEps)
        }
    }

    private func candidateMask(_ scores: MLXArray, lengths: MLXArray) -> MLXArray {
        let block = args.candidateBlockSize
        let count = (scores.dim(-1) + block - 1) / block
        let padding = count * block - scores.dim(-1)
        let paddedScores = padded(
            scores, widths: [0, 0, .init((0, padding))], value: MLXArray(-Float.infinity))
        let blocks = paddedScores.reshaped(scores.dim(0), scores.dim(1), count, block).max(axis: -1)
        // Always include the newest visible block even when it is only partially filled.
        let last = which(lengths .> 0, floorDivide(lengths - 1, block), -1)
        let pinned = which(MLXArray(0 ..< count) .== last, Float.infinity, blocks)
        let k = min(count, args.candidateTopkBlocks)
        let chosen = argPartition(-pinned, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let valid = takeAlong(blocks, chosen, axis: -1) .> -Float.infinity
        let mask = putAlong(
            MLXArray.zeros(blocks.shape, dtype: .bool), chosen, values: valid, axis: -1)
        return repeated(mask, count: block, axis: -1)[.ellipsis, ..<scores.dim(-1)]
    }

    private func scores(_ q: MLXArray, keys: MLXArray, weights: MLXArray) -> MLXArray {
        // Bound temporary per-head scores during long prefills.
        let width = max(1, (1 << 26) / (q.dim(0) * q.dim(1) * args.indexNHeads))
        let chunks = stride(from: 0, to: keys.dim(1), by: width).map { start in
            let end = min(start + width, keys.dim(1))
            let rows = keys[0..., start ..< end, 0...].expandedDimensions(axis: 1).asType(.float32)
            let dot = matmul(q, rows.swappedAxes(-1, -2))
            let scaled = maximum(dot, 0) * (1 / sqrt(Float(args.indexHeadDim)))
            return sum(scaled * weights[.ellipsis, .newAxis], axis: 2)
        }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: -1)
    }

    func callAsFunction(
        _ x: MLXArray, residual: MLXArray, offset: Int,
        rope: DeepseekV41RoPE, shared: inout DeepseekV41Shared
    ) {
        guard let keys = shared.indexK else {
            shared.topk = nil
            return
        }
        let batch = x.dim(0)
        let length = x.dim(1)
        let q = qBProj(residual).reshaped(batch, length, args.indexNHeads, args.indexHeadDim)
        let queries = roundFP4(rope(q, offset: offset)).asType(.float32)
        let weights = weightsProj(x).asType(.float32) * (1 / sqrt(Float(args.indexNHeads)))
        let positions = MLXArray((offset + 1) ..< (offset + 1 + length))
        let lengths = floorDivide(positions, ratio)[0..., .newAxis]
        let visible = MLXArray(0 ..< keys.dim(1)) .< lengths
        var logits = which(visible, scores(queries, keys: keys, weights: weights), -Float.infinity)

        if isCandidateSource {
            shared.candidates = candidateMask(logits, lengths: lengths)
        } else if let mask = shared.candidates {
            logits = which(mask, logits, -Float.infinity)
        }
        let k = min(args.indexTopk, keys.dim(1))
        let chosen = argPartition(-logits, kth: k - 1, axis: -1)[.ellipsis, ..<k].asType(.int32)
        let valid = takeAlong(logits, chosen, axis: -1) .> -Float.infinity
        shared.topk = which(valid, chosen, -1)
    }
}

final class DeepseekV41Attention: Module {
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear
    @ModuleInfo(key: "q_a_norm") var qANorm: RMSNorm
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear
    @ModuleInfo(key: "kv_proj") var kvProj: Linear
    @ModuleInfo(key: "kv_norm") var kvNorm: RMSNorm
    @ModuleInfo(key: "o_a_proj") var oAProj: SwitchLinear
    @ModuleInfo(key: "o_b_proj") var oBProj: Linear
    @ParameterInfo(key: "sinks") var sinks: MLXArray
    var numHeads: Int
    var oGroups: Int

    private let roundsInputs: Bool
    private let compressor: DeepseekV41Compressor?
    private let indexer: DeepseekV41Indexer?
    private let rope: DeepseekV41RoPE
    private let ratio: Int
    private let windowSize: Int
    private let headDim: Int
    private let prefill: DeepseekV41Model.StreamingPrefill

    init(
        _ args: DeepseekV41Configuration, layer: Int,
        prefill: DeepseekV41Model.StreamingPrefill = .serial
    ) {
        self.prefill = prefill
        roundsInputs = args.omlx != nil
        numHeads = args.numAttentionHeads
        oGroups = args.oGroups
        headDim = args.headDim
        windowSize = args.slidingWindow
        ratio = layer < args.compressRatios.count ? args.compressRatios[layer] : 0
        rope = DeepseekV41RoPE(args, compressed: ratio > 0)
        compressor =
            args.kvSourceLayerIds.contains(layer) ? DeepseekV41Compressor(args, ratio: ratio) : nil
        indexer =
            args.indexSourceLayerIds.contains(layer) ? DeepseekV41Indexer(args, layer: layer) : nil
        _qAProj.wrappedValue = Linear(args.hiddenSize, args.qLoraRank, bias: false)
        _qANorm.wrappedValue = RMSNorm(dimensions: args.qLoraRank, eps: args.rmsNormEps)
        _qBProj.wrappedValue = Linear(args.qLoraRank, numHeads * headDim, bias: false)
        _kvProj.wrappedValue = Linear(args.hiddenSize, headDim, bias: false)
        _kvNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _oAProj.wrappedValue = SwitchLinear(
            inputDims: numHeads * headDim / oGroups, outputDims: args.oLoraRank,
            numExperts: oGroups, bias: false)
        _oBProj.wrappedValue = Linear(oGroups * args.oLoraRank, args.hiddenSize, bias: false)
        _sinks.wrappedValue = MLXArray.zeros([numHeads])
    }

    private func compress(
        _ x: MLXArray, cache: DeepseekV41Cache, shared: inout DeepseekV41Shared
    ) {
        guard let compressor else { return }
        if let latent = compressor(x, cache: cache) {
            let first = cache.offset / ratio
            let kv = rope(latent, offset: first, stride: ratio)
            cache.compressKV = appending(roundFP4(kv, e4m3Scale: true), to: cache.compressKV)
            if let kProj = indexer?.kProj, let kNorm = indexer?.kNorm {
                let key = rope(kNorm(kProj(latent)), offset: first, stride: ratio)
                cache.indexK = appending(roundFP4(key), to: cache.indexK)
            }
        }
        // Even a chunk with no completed group must replace the previous layer's pool.
        shared.compressKV = cache.compressKV
        if indexer != nil { shared.indexK = cache.indexK }
    }

    private func gather(_ kv: MLXArray, indices: MLXArray) -> MLXArray {
        let base = (MLXArray(0 ..< kv.dim(0)) * kv.dim(1)).reshaped(-1, 1, 1)
        let rows = maximum(indices, 0) + base
        return kv.reshaped(-1, headDim)[rows]
    }

    // Both modes gather the same sparse rows in tiles. Only fast mode treats
    // the heads at one position as the rows of a matrix product.
    private func attendBatched(
        _ queries: MLXArray, window: MLXArray, indices: MLXArray, shared: DeepseekV41Shared
    ) -> MLXArray {
        let batch = queries.dim(0)
        let length = queries.dim(1)
        var keys = window
        var positions = indices
        var valid = indices .>= 0
        if ratio > 0, let compressed = shared.compressKV, let topk = shared.topk {
            keys = concatenated([window, compressed], axis: 1)
            positions = concatenated([indices, maximum(topk, 0) + window.dim(1)], axis: 2)
            valid = concatenated([valid, topk .>= 0], axis: 2)
        }
        // Each tile holds at most 256 MiB of BF16 rows or 512 MiB of FP32 rows.
        let step = max(1, (1 << 27) / (batch * positions.dim(-1) * headDim))
        let metal =
            keys.dtype == .bfloat16 && positions.dtype == .int32
            && headDim == 512 && DeepseekV41Metal.available
        let tiles = stride(from: 0, to: length, by: step).map { start in
            let range = start ..< min(start + step, length)
            let count = batch * range.count
            let rows = positions[0..., range]
            let kv =
                metal
                ? DeepseekV41Metal.gather(keys, positions: rows)
                : gather(keys, indices: rows).reshaped(count, -1, headDim).asType(.float32)
            if prefill == .tiled {
                // Keep the singleton query axis, sinks and FP32 scaling of the original
                // attention. Flattening heads into a matrix changes reduction order.
                let output = attendRows(
                    queries[0..., range], rows: kv, mask: valid[0..., range])
                if length > step { eval(output) }
                return output
            }
            let q = queries[0..., range].reshaped(count, numHeads, headDim).asType(kv.dtype)
            let scale = 1 / sqrt(Float(headDim))
            // Keep both large products in BF16 on Metal. Scale, mask and softmax in float32.
            let scores =
                metal
                ? matmul(q, kv.swappedAxes(-1, -2)).asType(.float32) * scale
                : matmul(q * scale, kv.swappedAxes(-1, -2))
            let mask = valid[0..., range].reshaped(count, 1, -1)
            let logits: MLXArray
            if metal {
                logits = DeepseekV41Metal.mask(scores, valid: mask, sinks: sinks.asType(.float32))
            } else {
                let masked = which(mask, scores, -Float.greatestFiniteMagnitude)
                let sink = broadcast(
                    sinks.asType(.float32).reshaped(1, numHeads, 1), to: [count, numHeads, 1])
                logits = concatenated([sink, masked], axis: -1)
            }
            let p = softmax(logits, axis: -1, precise: true)
            let output = matmul(p[0..., 0..., 1...].asType(kv.dtype), kv).reshaped(
                batch, range.count, numHeads, headDim
            ).asType(queries.dtype)
            if length > step { eval(output) }
            return output
        }
        return tiles.count == 1 ? tiles[0] : concatenated(tiles, axis: 1)
    }

    private func attend(
        _ queries: MLXArray, window: MLXArray, shared: DeepseekV41Shared
    ) -> MLXArray {
        let batch = queries.dim(0)
        let length = queries.dim(1)
        let previous = window.dim(1) - length
        let end = MLXArray(previous ..< window.dim(1))[0..., .newAxis]
        let width = min(windowSize, window.dim(1))
        let start = maximum(end - windowSize + 1, 0)
        let positions = start + MLXArray(0 ..< width)
        let local = which(positions .<= end, positions, -1)
        let indices = broadcast(local, to: [batch, length, width])
        if prefill.mode(for: length) != .serial {
            return attendBatched(queries, window: window, indices: indices, shared: shared)
        }
        var rows = gather(window, indices: indices)
        var mask = indices .>= 0
        if ratio > 0, let compressed = shared.compressKV, let topk = shared.topk {
            rows = concatenated([rows, gather(compressed, indices: topk)], axis: 2)
            mask = concatenated([mask, topk .>= 0], axis: 2)
        }
        return attendRows(queries, rows: rows, mask: mask)
    }

    private func attendRows(_ queries: MLXArray, rows: MLXArray, mask: MLXArray) -> MLXArray {
        let count = queries.dim(0) * queries.dim(1)
        // Each query has its own sparse set of keys. Treat the queries as separate batches.
        let keys = rows.reshaped(count, 1, -1, headDim).asType(.float32)
        let result = MLXFast.scaledDotProductAttention(
            queries: queries.reshaped(count, numHeads, 1, headDim).asType(.float32),
            keys: keys, values: keys, scale: 1 / sqrt(Float(headDim)),
            mask: .array(mask.reshaped(count, 1, 1, -1)), sinks: sinks.asType(.float32))
        return result.reshaped(queries.shape).asType(queries.dtype)
    }

    private func rounded(_ x: MLXArray, length: Int) -> MLXArray {
        if prefill.mode(for: length) != .serial
            && DeepseekV41Metal.canRound(x)
        {
            return DeepseekV41Metal.round(x)
        }
        return deepseekV41RoundFP8(x)
    }

    func callAsFunction(
        _ x: MLXArray, cache: DeepseekV41Cache, shared: inout DeepseekV41Shared
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let offset = cache.offset
        let input = roundsInputs ? rounded(x, length: length) : x
        let normalized = qANorm(qAProj(input))
        let residual = roundsInputs ? rounded(normalized, length: length) : normalized
        let q = qBProj(residual).reshaped(batch, length, numHeads, headDim)
        let queries = rope(q, offset: offset)
        let kv = rounded(rope(kvNorm(kvProj(input)), offset: offset), length: length)
        let window = appending(kv, to: cache.window)
        cache.staging?.recordWindow(window, added: length, limit: windowSize, ratio: ratio)
        cache.window = window[0..., max(0, window.dim(1) - windowSize)...]
        if ratio > 0 {
            compress(x, cache: cache, shared: &shared)
            indexer?(x, residual: residual, offset: offset, rope: rope, shared: &shared)
        }
        cache.offset += length

        let attended = attend(queries, window: window, shared: shared)
        return project(attended, offset: offset)
    }

    func draftKeys(_ hidden: MLXArray, offset: Int) -> MLXArray {
        deepseekV41RoundFP8(rope(kvNorm(kvProj(hidden)), offset: offset))
    }

    func draft(_ x: MLXArray, context: MLXArray, offset: Int) -> MLXArray {
        // The whole noise block is visible to each query. Only target rows persist.
        let q = qBProj(qANorm(qAProj(x))).reshaped(x.dim(0), x.dim(1), numHeads, headDim)
        let queries = rope(q, offset: offset).swappedAxes(1, 2).asType(.float32)
        let block = draftKeys(x, offset: offset)
        let keys = concatenated([context, block], axis: 1).expandedDimensions(axis: 1)
            .asType(.float32)
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: keys,
            scale: 1 / sqrt(Float(headDim)), mask: .none, sinks: sinks.asType(.float32))
        return project(attended.swappedAxes(1, 2).asType(q.dtype), offset: offset, draft: true)
    }

    private func project(_ attended: MLXArray, offset: Int, draft: Bool = false) -> MLXArray {
        let batch = attended.dim(0)
        let length = attended.dim(1)
        let rotated = rope(attended, offset: offset, inverse: true)
        let output = draft || roundsInputs ? rounded(rotated, length: length) : rotated
        let groups = MLXArray(0 ..< oGroups)
        let projected: MLXArray
        if prefill.mode(for: length) == .fast {
            let grouped = output.reshaped(batch * length, oGroups, -1).swappedAxes(0, 1)
            projected = oAProj(grouped, groups).swappedAxes(0, 1)
        } else {
            projected = oAProj(output.reshaped(batch * length, oGroups, 1, -1), groups[.newAxis])
        }
        let hidden = projected.reshaped(batch, length, -1)
        return oBProj(roundsInputs ? rounded(hidden, length: length) : hidden)
    }
}
