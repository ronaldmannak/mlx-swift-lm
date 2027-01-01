// Copyright © 2026 Apple Inc.
//
// Gated latent attention of Hy4 Flash and its key indexer.
// Port of omlx/patches/hy_v4 (jundot/omlx, Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension RoPEOffset {
    fileprivate static func + (offset: RoPEOffset, count: Int) -> RoPEOffset {
        switch offset {
        case .scalar(let value): .scalar(value + count)
        case .batch(let values): .batch(values + Int32(count))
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
    private func rotate(_ x: MLXArray, offset: RoPEOffset, rotation: HyV4FlashRotation?) -> MLXArray
    {
        let fixed = headDim - ropeDim
        let input = x[.ellipsis, fixed...]
        let rotated = rotation?(input) ?? applyRotaryPosition(rope, to: input, offset: offset)
        return fixed == 0 ? rotated : concatenated([x[.ellipsis, ..<fixed], rotated], axis: -1)
    }

    /// The pooled key of the `ratio` tokens that end at each new slot.
    private func pool(
        _ tokens: MLXArray, previous: MLXArray?, slots: MLXArray, offset: RoPEOffset,
        rotation: HyV4FlashRotation?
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
            offset: offset + (1 - ratio), rotation: rotation)
        let closes = (slots .>= ratio - 1) & (remainder(slots, ratio) .== ratio - 1)
        return MLX.where(
            closes[0..., .newAxis, 0..., .newAxis], pooled, MLXArray(0, dtype: tokens.dtype))
    }

    /// Cache slots `[batch, 1, length, topk]` for each query, or `nil` while all keys fit.
    /// Slots past the last key mark unused picks.
    ///
    /// - Parameter offset: the position of the first new token in each row
    func callAsFunction(
        _ x: MLXArray, residual: MLXArray, cache: KVCache, offset: RoPEOffset,
        rotations: HyV4FlashRotations? = nil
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
            values: pool(
                tokens, previous: previous, slots: slots, offset: offset,
                rotation: rotations?.pooled))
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
            offset: offset, rotation: rotations?.sparse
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

    /// The picks of each token of a block, computed as in one-token decode.
    func eachToken(
        _ x: MLXArray, residual: MLXArray, cache: KVCache, offset: RoPEOffset
    ) -> [MLXArray?] {
        (0 ..< x.dim(1)).map { row in
            self(
                x[0..., row ..< row + 1], residual: residual[0..., row ..< row + 1], cache: cache,
                offset: offset + row)
        }
    }
}

/// The cached keys of an attention layer, and the slots that each new query picked.
struct HyV4FlashHistory {
    let latent: MLXArray
    let rope: MLXArray
    /// `[batch, 1, length, topk]`, or `nil` when the queries see every slot. Slots past the last
    /// key are unused.
    let picks: MLXArray?

    /// The picked keys with one row per query, `[batch * length, 1, topk, _]`, and a mask of the
    /// used ones. Without picks, all keys and the same mask.
    ///
    /// - Parameter mask: the slots that each query may see, `[length, slots]` or with batch axes
    func selected(mask: MLXArray?) -> (latent: MLXArray, rope: MLXArray, mask: MLXArray?) {
        guard let picks else { return (latent, rope, mask) }
        let (batch, length, count) = (picks.dim(0), picks.dim(2), picks.dim(3))
        let total = latent.dim(2)
        var valid = picks .< total
        let slots = minimum(picks, total - 1)
        if let mask {
            let visible = broadcast(mask, to: [batch, 1, length, total])
            valid = valid & takeAlong(visible, slots, axis: -1)
        }
        let rows = slots.reshaped(batch, 1, length * count, 1)
        func gather(_ x: MLXArray) -> MLXArray {
            takeAlong(x, broadcast(rows, to: [batch, 1, length * count, x.dim(-1)]), axis: 2)
                .reshaped(batch * length, 1, count, -1)
        }
        return (gather(latent), gather(rope), valid.reshaped(batch * length, 1, 1, count))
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

    /// - Parameter indexed: the drafter's sparse layers have no indexer of their own.
    init(_ args: HyV4FlashConfiguration, kind: HyV4FlashConfiguration.AttentionKind, indexed: Bool)
    {
        let sparse = kind == .sparse
        heads = args.heads(kind)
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
        _indexer.wrappedValue = indexed ? HyV4FlashIndexer(args) : nil
        _sinks.wrappedValue = MLXArray.zeros([heads.count])
        super.init()
    }

    private struct Projections {
        let residual: MLXArray
        let queries: MLXArray
        let queryRope: MLXArray
        let latent: MLXArray
        let keyRope: MLXArray
    }

    private func projectInputs(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let residual = qANorm(HyV4FlashExact.project(qAProj, x))
        let q = HyV4FlashExact.project(qBProj, residual)
            .reshaped(x.dim(0), x.dim(1), heads.count, -1).swappedAxes(1, 2)
        let kv = HyV4FlashExact.project(kvAProj, x).expandedDimensions(axis: 1)
        return (residual, q, kv)
    }

    private func project(_ x: MLXArray, offset: RoPEOffset, rotation: HyV4FlashRotation? = nil)
        -> Projections
    {
        let (residual, q, kv) = projectInputs(x)
        return positioned(residual, q, kv, offset: offset, rotation: rotation)
    }

    private func positioned(
        _ residual: MLXArray, _ q: MLXArray, _ kv: MLXArray, offset: RoPEOffset,
        rotation: HyV4FlashRotation? = nil
    ) -> Projections {
        // Exact verification must use the same position arithmetic as single-token decode.
        func rotate(_ input: MLXArray) -> MLXArray {
            if let rotation { return rotation(input) }
            guard HyV4FlashExact.isOn, residual.dim(1) > 1 else {
                return applyRotaryPosition(rope, to: input, offset: offset)
            }
            return concatenated(
                (0 ..< residual.dim(1)).map { row in
                    applyRotaryPosition(
                        rope, to: input[0..., 0..., row ..< row + 1, 0...], offset: offset + row)
                }, axis: 2)
        }
        return Projections(
            residual: residual, queries: q[.ellipsis, ..<heads.nope],
            queryRope: rotate(q[.ellipsis, heads.nope...]),
            latent: kvANorm(kv[.ellipsis, ..<rank]),
            keyRope: rotate(kv[.ellipsis, rank...]))
    }

    private func output(_ x: MLXArray, _ attended: MLXArray) -> MLXArray {
        let (batch, length, _) = x.shape3
        let gate = sigmoid(HyV4FlashExact.project(gateProj, x))
            .reshaped(batch, length, heads.count, heads.value)
        let gated = attended.swappedAxes(1, 2) * gate
        return postNorm(HyV4FlashExact.project(oProj, gated.reshaped(batch, length, -1)))
    }

    /// - Parameter share: receives the keys that the drafter reads.
    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: KVCache, indexCache: KVCache?,
        rotations: HyV4FlashRotations? = nil, share: ((HyV4FlashHistory) -> Void)? = nil
    ) -> MLXArray {
        let length = x.dim(1)
        // Batch caches change their offsets in update.
        let offset = cache.ropeOffset
        let new = project(
            x, offset: offset, rotation: indexer == nil ? rotations?.sliding : rotations?.sparse)
        if rotations == nil, HyV4FlashExact.isOn, length > 1,
            let cache = cache as? any RowOrderedKVCache
        {
            let picks = indexer.flatMap { indexer in
                indexCache.map {
                    indexer.eachToken(x, residual: new.residual, cache: $0, offset: offset)
                }
            }
            return output(x, attendRows(new, picks: picks, cache: cache, share: share))
        }
        let attended = attendProjected(
            x, new: new, mask: mask, cache: cache, indexCache: indexCache, offset: offset,
            rotations: rotations, share: share)
        return output(x, attended)
    }

    /// Read projection weights together. Positions, picks and attention histories stay per row.
    func decodeBatch(_ rows: [MLXArray], masks: [MLXArray?], caches: [KVCache]) -> [MLXArray] {
        let x = concatenated(rows)
        let (residual, q, kv) = HyV4FlashExact.$isOn.withValue(true) { projectInputs(x) }
        let attended = rows.indices.map { i in
            let list = caches[i] as? CacheList
            let cache = list?[0] ?? caches[i]
            let offset = cache.ropeOffset
            let range = i ..< i + 1
            let new = positioned(residual[range], q[range], kv[range], offset: offset)
            return attendProjected(
                rows[i], new: new, mask: masks[i], cache: cache, indexCache: list?[1],
                offset: offset, rotations: nil, share: nil)
        }
        let result = HyV4FlashExact.$isOn.withValue(true) { output(x, concatenated(attended)) }
        return rows.indices.map { result[$0 ..< $0 + 1] }
    }

    private func attendProjected(
        _ x: MLXArray, new: Projections, mask: MLXArray?, cache: KVCache, indexCache: KVCache?,
        offset: RoPEOffset, rotations: HyV4FlashRotations?, share: ((HyV4FlashHistory) -> Void)?
    ) -> MLXArray {
        let length = x.dim(1)
        var picks: MLXArray?
        if let indexer, let indexCache {
            picks = indexer(
                x, residual: new.residual, cache: indexCache, offset: offset, rotations: rotations)
        }
        let (latent, keyRope) = cache.update(keys: new.latent, values: new.keyRope)
        let history = HyV4FlashHistory(latent: latent, rope: keyRope, picks: picks)
        share?(history)

        var mask = mask
        if length > 1, mask == nil {
            mask = createCausalMask(n: length, offset: latent.dim(2) - length)
        }
        // Projecting every cached key only pays off for long inputs.
        return length <= 8
            ? decode(new.queries, new.queryRope, history, mask: mask)
            : prefill(new.queries, new.queryRope, history, mask: mask!)
    }

    /// A block of draft positions, which attends to the picked keys of a target layer and,
    /// causally, to itself.
    func draft(_ x: MLXArray, history: HyV4FlashHistory, offset: Int) -> MLXArray {
        let length = x.dim(1)
        let new = project(x, offset: .scalar(offset))
        let (latent, keyRope, valid) = history.selected(mask: nil)
        var mask = createCausalMask(n: length, offset: latent.dim(2))
        if let valid {
            mask =
                mask
                & concatenated([valid, MLXArray.ones([1, 1, 1, length], dtype: .bool)], axis: -1)
        }
        return output(
            x,
            attend(
                new.queries, new.queryRope, concatenated([latent, new.latent], axis: 2),
                concatenated([keyRope, new.keyRope], axis: 2), mask: mask))
    }

    /// Each query of a block attends to the keys, in the order, of one-token decode.
    ///
    /// - Parameter picks: the slots of each query, for a layer with an indexer
    private func attendRows(
        _ new: Projections, picks: [MLXArray?]?, cache: any RowOrderedKVCache,
        share: ((HyV4FlashHistory) -> Void)?
    ) -> MLXArray {
        let views = cache.updateRows(keys: new.latent, values: new.keyRope)
        let (latent, keyRope) = views.last!
        if let share {
            // A query that sees every slot gets them as picks when others have picks.
            let count = picks?.compactMap { $0?.dim(3) }.first
            let slots = count.map { count in
                let all = MLXArray(Int32(0) ..< Int32(count)).reshaped(1, 1, 1, count)
                return concatenated(picks!.map { $0 ?? all }, axis: 2)
            }
            share(HyV4FlashHistory(latent: latent, rope: keyRope, picks: slots))
        }
        // MLX picks other kernels for several queries, so each one gets a pass of its own.
        let attended = views.enumerated().map { row, view in
            let keys = HyV4FlashHistory(latent: view.0, rope: view.1, picks: picks?[row])
                .selected(mask: nil)
            return attend(
                new.queries[0..., 0..., row ..< row + 1, 0...],
                new.queryRope[0..., 0..., row ..< row + 1, 0...],
                keys.latent, keys.rope, mask: keys.mask)
        }
        return concatenated(attended, axis: 2)
    }

    /// A few queries, each with its own picks.
    private func decode(
        _ queries: MLXArray, _ queryRope: MLXArray, _ history: HyV4FlashHistory, mask: MLXArray?
    ) -> MLXArray {
        let (latent, keyRope, mask) = history.selected(mask: mask)
        guard history.picks != nil else {
            return attend(queries, queryRope, latent, keyRope, mask: mask)
        }
        // Every query becomes a row, because its keys differ from those of the others.
        func rows(_ x: MLXArray) -> MLXArray {
            x.swappedAxes(1, 2).reshaped(-1, heads.count, 1, x.dim(-1))
        }
        return attend(rows(queries), rows(queryRope), latent, keyRope, mask: mask)
            .reshaped(queries.dim(0), queries.dim(2), heads.count, -1).swappedAxes(1, 2)
    }

    /// Project the queries into the latent space, so that all heads share the cached keys and
    /// only the attended latents are projected to values.
    private func attend(
        _ queries: MLXArray, _ queryRope: MLXArray, _ latent: MLXArray, _ keyRope: MLXArray,
        mask: MLXArray?
    ) -> MLXArray {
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
        _ queries: MLXArray, _ queryRope: MLXArray, _ history: HyV4FlashHistory, mask: MLXArray
    ) -> MLXArray {
        let (latent, keyRope) = (history.latent, history.rope)
        let (batch, total) = (latent.dim(0), latent.dim(2))
        var mask = mask
        if let picks = history.picks {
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
