// Copyright © 2026 Apple Inc.
//
// Gated latent attention of Hy4 Flash and its key indexer.
// Port of omlx/patches/hy_v4 (jundot/omlx, Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension RoPEOffset {
    fileprivate static func - (offset: RoPEOffset, count: Int) -> RoPEOffset {
        switch offset {
        case .scalar(let value): .scalar(value - count)
        case .batch(let values): .batch(values - Int32(count))
        }
    }
}

/// Picks the token groups that each query of a sparse layer attends to.
///
/// Every complete group of `ratio` tokens is pooled into one key. A query scores the groups
/// that closed before its own, and keeps the best ones and its own group.
///
/// The cache holds the token keys as keys. As values it holds each pooled key in the last slot
/// of its group, and zeros in the other slots. Trimming the cache then drops exactly the groups
/// that are open again, and batching needs no cache of its own.
final class HyV4FlashIndexer: Module {
    @ModuleInfo(key: "query_projection") var queryProjection: Linear
    @ModuleInfo(key: "head_weight_projection") var headWeightProjection: Linear
    @ModuleInfo(key: "token_key_projection") var tokenKeyProjection: Linear
    @ModuleInfo(key: "token_key_norm") var tokenKeyNorm: RMSNorm
    @ModuleInfo(key: "key_value_projection") var keyValueProjection: Linear
    @ModuleInfo(key: "key_gate_projection") var keyGateProjection: Linear
    @ModuleInfo(key: "key_norm") var keyNorm: RMSNorm
    @ParameterInfo(key: "intra_group_ape") var groupPositions: MLXArray

    private let heads: Int
    private let headDim: Int
    private let ratio: Int
    private let topk: Int
    private let ropeDim: Int
    private let rope: RoPE

    init(_ args: HyV4FlashConfiguration) {
        heads = args.indexHeads
        headDim = args.indexHeadDim
        ratio = args.indexRatio
        topk = args.indexTopk
        ropeDim = args.sparseHeads.rope
        rope = RoPE(dimensions: ropeDim, traditional: true, base: args.sparseRopeTheta)
        _queryProjection.wrappedValue = Linear(args.qLoraRank, heads * headDim, bias: false)
        _headWeightProjection.wrappedValue = Linear(args.hiddenSize, heads, bias: false)
        _tokenKeyProjection.wrappedValue = Linear(args.hiddenSize, headDim, bias: false)
        _tokenKeyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _keyValueProjection.wrappedValue = Linear(headDim, headDim, bias: false)
        _keyGateProjection.wrappedValue = Linear(headDim, headDim, bias: false)
        _keyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _groupPositions.wrappedValue = MLXArray.zeros([ratio, headDim])
        super.init()
    }

    /// The rotation covers only the last channels.
    private func rotate(_ x: MLXArray, offset: RoPEOffset) -> MLXArray {
        let fixed = headDim - ropeDim
        let rotated = applyRotaryPosition(rope, to: x[.ellipsis, fixed...], offset: offset)
        return fixed == 0 ? rotated : concatenated([x[.ellipsis, ..<fixed], rotated], axis: -1)
    }

    /// The pooled key of the `ratio` tokens that end at each new slot.
    private func pool(
        _ tokens: MLXArray, previous: MLXArray?, slots: MLXArray, offset: RoPEOffset
    ) -> MLXArray {
        let (batch, length, _) = tokens.shape3
        var parts = [tokens]
        let known = Swift.min(ratio - 1, previous?.dim(2) ?? 0)
        if let previous, known > 0 {
            parts.insert(previous[0..., 0, (previous.dim(2) - known)...], at: 0)
        }
        if known < ratio - 1 {
            parts.insert(
                MLXArray.zeros([batch, ratio - 1 - known, headDim], dtype: tokens.dtype), at: 0)
        }
        let rows = concatenated(parts, axis: 1).asType(.float32)
        let values = keyValueProjection(rows)
        let gates = keyGateProjection(rows)
        let v = stacked((0 ..< ratio).map { values[0..., $0 ..< $0 + length] }, axis: 2)
        let g = stacked((0 ..< ratio).map { gates[0..., $0 ..< $0 + length] }, axis: 2)
        let mixed = (v * softmax(g + groupPositions, axis: 2, precise: true)).sum(axis: 2)
        // A group takes the position of its first token.
        let pooled = rotate(
            keyNorm(mixed).asType(tokens.dtype).expandedDimensions(axis: 1),
            offset: offset - (ratio - 1))
        let closes = (slots .>= ratio - 1) & (remainder(slots, ratio) .== ratio - 1)
        return MLX.where(
            closes[0..., .newAxis, 0..., .newAxis], pooled, MLXArray(0, dtype: tokens.dtype))
    }

    /// Cache slots `[batch, 1, length, topk]` for each query, or `nil` while all keys fit.
    /// Slots past the last key mark unused picks.
    ///
    /// - Parameter offset: the position of the first new token in each row
    func callAsFunction(
        _ x: MLXArray, residual: MLXArray, cache: KVCache, offset: RoPEOffset
    ) -> MLXArray? {
        let (batch, length, _) = x.shape3
        // Before its first write a batch cache lists only per-row counters.
        let previous = cache.state.first.flatMap { $0.ndim == 4 ? $0 : nil }
        let start = previous?.dim(2) ?? 0
        let total = start + length
        let padding = (cache as? BatchKVCache)?.leftPadding.reshaped(-1, 1)
        // A row counts its groups from its own first token.
        var slots = MLXArray(Int32(start) ..< Int32(total))[.newAxis]
        if let padding { slots = slots - padding }

        let tokens = tokenKeyNorm(tokenKeyProjection(x))
        let (_, pooled) = cache.update(
            keys: tokens.expandedDimensions(axis: 1),
            values: pool(tokens, previous: previous, slots: slots, offset: offset))
        guard total > topk else { return nil }

        let count = total / ratio
        let ids = MLXArray(Int32(0) ..< Int32(count))
        var groups = pooled[0..., 0..., .stride(from: ratio - 1, to: count * ratio, by: ratio)]
        var closed: MLXArray?
        if let padding {
            let ends = padding + ids * ratio + (ratio - 1)
            let rows = minimum(ends, total - 1)[0..., .newAxis, 0..., .newAxis]
            groups = takeAlong(pooled, broadcast(rows, to: [batch, 1, count, headDim]), axis: 2)
            closed = (ends .< total).expandedDimensions(axis: 1)
        }
        let keys = groups.asType(.float32).swappedAxes(-1, -2)
        let queries = rotate(
            queryProjection(residual).reshaped(batch, length, heads, headDim).swappedAxes(1, 2),
            offset: offset
        ).asType(.float32)
        let weights =
            headWeightProjection(x).asType(.float32).swappedAxes(1, 2).expandedDimensions(axis: -1)
            / sqrt(Float(heads * headDim))
        let own = floorDivide(slots, ratio).expandedDimensions(axis: -1)
        let keep = Swift.min(topk / ratio - 1, count)

        // Tiles bound the [batch, heads, length, groups] scores.
        let tile = 256
        let picks = stride(from: 0, to: length, by: tile).map { first in
            let range = first ..< Swift.min(first + tile, length)
            let scores = maximum(matmul(queries[0..., 0..., range], keys), 0)
            var logits = (scores * weights[0..., 0..., range]).sum(axis: 1)
            let ownRows = own[0..., range]
            var visible = ids .< ownRows
            if let closed { visible = visible & closed }
            logits = MLX.where(visible, logits, -Float.infinity)
            let chosen = argPartition(-logits, kth: keep - 1, axis: -1)[.ellipsis, ..<keep]
            // With fewer visible groups than picks, the rest of the picks are unused.
            let used = takeAlong(logits, chosen, axis: -1) .> -Float.infinity
            let selected = MLX.where(used, chosen.asType(.int32), Int32(total / ratio + 1))
            return concatenated(
                [selected, broadcast(ownRows, to: [batch, range.count, 1])], axis: -1)
        }
        var firsts = (picks.count == 1 ? picks[0] : concatenated(picks, axis: 1)) * ratio
        if let padding { firsts = firsts + padding.expandedDimensions(axis: -1) }
        let expanded = firsts.expandedDimensions(axis: -1) + MLXArray(Int32(0) ..< Int32(ratio))
        return expanded.reshaped(batch, 1, length, -1)
    }
}

/// Multi-head latent attention with an output gate and one learned sink per head.
///
/// Sparse layers attend to the keys that their indexer picks, sliding layers to the last
/// `slidingWindow` keys. Both cache the shared latent as keys and its rotary part as values.
final class HyV4FlashAttention: Module {
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear
    @ModuleInfo(key: "q_a_layernorm") var qANorm: RMSNorm
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProj: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvANorm: RMSNorm
    @ModuleInfo(key: "k_b_proj") var kBProj: MultiLinear
    @ModuleInfo(key: "v_b_proj") var vBProj: MultiLinear
    @ModuleInfo(key: "linear_gate") var gateProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "post_proj_norm") var postNorm: RMSNorm
    @ModuleInfo(key: "compressed_indexer") var indexer: HyV4FlashIndexer?
    @ParameterInfo(key: "learnable_sink_param") var sinks: MLXArray

    private let heads: HyV4FlashConfiguration.Heads
    private let rank: Int
    private let scale: Float
    private let rope: RoPE

    init(_ args: HyV4FlashConfiguration, layer: Int) {
        let sparse = args.layerTypes[layer] == .sparse
        heads = args.heads(layer)
        rank = args.kvLoraRank
        scale = 1 / sqrt(Float(heads.nope + heads.rope))
        rope = RoPE(
            dimensions: heads.rope, traditional: true,
            base: sparse ? args.sparseRopeTheta : args.slidingRopeTheta)
        let (width, eps) = (args.hiddenSize, args.rmsNormEps)
        _qAProj.wrappedValue = Linear(width, args.qLoraRank, bias: false)
        _qANorm.wrappedValue = RMSNorm(dimensions: args.qLoraRank, eps: eps)
        _qBProj.wrappedValue = Linear(
            args.qLoraRank, heads.count * (heads.nope + heads.rope), bias: false)
        _kvAProj.wrappedValue = Linear(width, rank + heads.rope, bias: false)
        _kvANorm.wrappedValue = RMSNorm(dimensions: rank, eps: eps)
        _kBProj.wrappedValue = MultiLinear(
            inputDims: rank, outputDims: heads.nope, numHeads: heads.count)
        _vBProj.wrappedValue = MultiLinear(
            inputDims: rank, outputDims: heads.value, numHeads: heads.count)
        _gateProj.wrappedValue = Linear(width, heads.count * heads.value, bias: false)
        _oProj.wrappedValue = Linear(heads.count * heads.value, width, bias: false)
        _postNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _indexer.wrappedValue = sparse ? HyV4FlashIndexer(args) : nil
        _sinks.wrappedValue = MLXArray.zeros([heads.count])
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: KVCache, indexCache: KVCache?
    ) -> MLXArray {
        let (batch, length, _) = x.shape3
        // Batch caches change their offsets in update.
        let offset = cache.ropeOffset
        let residual = qANorm(qAProj(x))
        let q = qBProj(residual).reshaped(batch, length, heads.count, -1).swappedAxes(1, 2)
        let queries = q[.ellipsis, ..<heads.nope]
        let queryRope = applyRotaryPosition(rope, to: q[.ellipsis, heads.nope...], offset: offset)
        let kv = kvAProj(x).expandedDimensions(axis: 1)
        let newRope = applyRotaryPosition(rope, to: kv[.ellipsis, rank...], offset: offset)

        var picks: MLXArray?
        if let indexer, let indexCache {
            picks = indexer(x, residual: residual, cache: indexCache, offset: offset)
        }
        let (latent, keyRope) = cache.update(
            keys: kvANorm(kv[.ellipsis, ..<rank]), values: newRope)

        let attended =
            length == 1
            ? decode(queries, queryRope, latent, keyRope, picks: picks, mask: mask)
            : prefill(queries, queryRope, latent, keyRope, picks: picks, mask: mask)
        let gate = sigmoid(gateProj(x)).reshaped(batch, length, heads.count, heads.value)
        let gated = attended.swappedAxes(1, 2) * gate
        return postNorm(oProj(gated.reshaped(batch, length, -1)))
    }

    /// One query per row. Project the query into the latent space, so that all heads share the
    /// cached keys and only the attended latents are projected to values.
    private func decode(
        _ queries: MLXArray, _ queryRope: MLXArray, _ latent: MLXArray, _ keyRope: MLXArray,
        picks: MLXArray?, mask: MLXArray?
    ) -> MLXArray {
        var (latent, keyRope, mask) = (latent, keyRope, mask)
        if let picks {
            let (batch, total) = (latent.dim(0), latent.dim(2))
            var valid = picks .< total
            let slots = minimum(picks, total - 1)
            if let full = mask {
                valid =
                    valid
                    & takeAlong(broadcast(full, to: [batch, 1, 1, total]), slots, axis: -1)
            }
            let rows = slots.swappedAxes(-1, -2)
            func gather(_ x: MLXArray) -> MLXArray {
                takeAlong(x, broadcast(rows, to: rows.shape.dropLast() + [x.dim(-1)]), axis: 2)
            }
            (latent, keyRope, mask) = (gather(latent), gather(keyRope), valid)
        }
        // The rotary part of the scores enters as an additive mask.
        var scores = matmul(queryRope * scale, keyRope.swappedAxes(-1, -2))
        if let mask {
            scores = MLX.where(mask, scores, MLXArray(-Float.infinity, dtype: scores.dtype))
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: matmul(queries, kBProj.weight), keys: latent, values: latent, scale: scale,
            mask: .array(scores), sinks: sinks.asType(queries.dtype))
        return vBProj(attended)
    }

    private func prefill(
        _ queries: MLXArray, _ queryRope: MLXArray, _ latent: MLXArray, _ keyRope: MLXArray,
        picks: MLXArray?, mask: MLXArray?
    ) -> MLXArray {
        let (batch, total) = (latent.dim(0), latent.dim(2))
        var mask = mask ?? createCausalMask(n: queries.dim(2), offset: total - queries.dim(2))
        if let picks {
            // Unused picks land in a spare column.
            let hits = MLXArray.zeros([batch, 1, queries.dim(2), total + 1], dtype: .bool)
            mask =
                mask
                & putAlong(hits, minimum(picks, total), values: MLXArray(true), axis: -1)[
                    .ellipsis, ..<total]
        }
        let shape = [batch, heads.count, total, heads.rope]
        return MLXFast.scaledDotProductAttention(
            queries: concatenated([queries, queryRope], axis: -1),
            keys: concatenated([kBProj(latent), broadcast(keyRope, to: shape)], axis: -1),
            values: vBProj(latent), scale: scale, mask: .array(mask),
            sinks: sinks.asType(queries.dtype))
    }
}
