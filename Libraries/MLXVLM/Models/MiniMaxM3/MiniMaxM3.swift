// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Native MiniMax M3 and M3.1 Flash decoder. Sparse index keys travel
/// through the same merge, trim, filter and prefix operations as KV.
public final class MiniMaxM3: Module, BatchDecodableModel, MiniMaxMediaModel {
    let plan: MiniMaxM3Checkpoint
    let weights: MiniMaxWeights
    private let readers: [Int: MiniMaxExperts]
    private let group: MLXDistributed.Group?
    private let rope: RoPE
    // Expose fixed and pinned tensors to Module.innerState.
    private let resident: [MLXArray]
    public var supportsVision: Bool { plan.vision }
    public var reasoningConfig: ReasoningConfig? {
        .init(startDelimiter: "<mm:think>", endDelimiter: "</mm:think>", promptStrategy: .none)
    }
    public var vocabularySize: Int { 200064 }
    public var imageFeatureWidth: Int { 6144 }
    public var imagePositionWidth: Int { 0 }
    public var imagePlaceholderID: Int { plan.config.imageTokenIndex }
    public var videoPlaceholderID: Int? { plan.config.videoTokenIndex }

    init(_ plan: MiniMaxM3Checkpoint, cacheBytes: Int?, group: MLXDistributed.Group?) throws {
        self.plan = plan
        self.group = group
        (weights, readers) = try MiniMaxExperts.load(plan, cacheBytes: cacheBytes)
        resident = Array(weights.arrays.values)
        rope = RoPE(dimensions: 64, traditional: false, base: plan.config.textConfig.ropeTheta)
    }

    public func validate(tokenizer: any Tokenizer) throws {
        try plan.validate(tokenizer: tokenizer)
    }

    public func shard(group: MLXDistributed.Group) throws {
        // The rank was selected before mapping any tensors.
        throw TensorParallelError.alreadySharded
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        guard parameters?.maxKVSize == nil, parameters?.kvBits == nil, parameters?.kvScheme == nil,
            parameters?.kvCache?.capacity == nil,
            (parameters?.kvCache?.strategy ?? .fullPrecision) == .fullPrecision
        else {
            throw ModelFactoryError.invalidConfiguration(
                "MiniMax sparse attention requires full precision, unbounded KV")
        }
        return (0 ..< 60).map { _ in KVCacheSimple() }
    }

    // A probe forward would load experts and could enter an unmatched collective.
    public func estimator(parameters: GenerateParameters?) throws -> GenerationEstimator {
        _ = try newCache(parameters: parameters)
        let sparse = plan.config.textConfig.sparseAttentionConfig.sparseAttentionFreq
        return GenerationEstimator(
            cache: .init(
                layers: sparse.indices.map { i in
                    .init(
                        path: [i], kind: .attention(maxSize: nil), strategy: nil,
                        bytesPerToken: (8 + sparse[i]) * 128 * DType.bfloat16.size, fixedBytes: 0,
                        capacity: nil)
                }))
    }

    private func norm(_ name: String, _ x: MLXArray) -> MLXArray {
        let scale = weights.arrays[name + ".weight"]!
        return MLXFast.rmsNorm(x, weight: scale, eps: plan.config.textConfig.rmsNormEps).asType(
            x.dtype)
    }

    // KVCacheSimple needs matching head counts, but supports different
    // widths. Append 32 index channels per K head. V stays at 128 channels.
    static func packKeys(_ keys: MLXArray, index: MLXArray) -> MLXArray {
        let chunks = index.reshaped(keys.dim(0), keys.dim(2), 4, 32).transposed(0, 2, 1, 3)
        return concatenated([keys, chunks], axis: -1)
    }

    static func indexKeys(_ packed: MLXArray) -> MLXArray {
        // Cast in token order so the FP32 score input is already contiguous.
        packed[.ellipsis, 128...].transposed(0, 2, 1, 3).asType(.float32)
            .reshaped(packed.dim(0), 1, packed.dim(2), 128)
    }

    private func attention(
        _ x: MLXArray, layer: Int, prefix: String, cache: KVCache?, offset: RoPEOffset?
    ) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        func project(_ name: String, _ heads: Int) -> MLXArray {
            // A mixed-precision projection can promote to FP32. Keep all
            // attention inputs consistent with the two-byte cache reservation.
            let y = weights.linear(prefix + name + "_proj", x).asType(.bfloat16).reshaped(
                b, n, heads, 128)
            if name == "v" { return y.transposed(0, 2, 1, 3) }
            let z = norm(prefix + name + "_norm", y).transposed(0, 2, 1, 3)
            return applyRotaryPosition(rope, to: z, offset: offset)
        }
        let q = project("q", 64)
        var k = project("k", 4)
        var v = project("v", 4)
        let indexed =
            plan.config.textConfig.sparseAttentionConfig.sparseAttentionFreq[layer] == 1
        if indexed { k = Self.packKeys(k, index: project("index_k", 1)) }
        if let cache { (k, v) = cache.update(keys: k, values: v) }
        let padding: MLXArray?
        if case .scalar(let position) = offset, position + n == k.dim(2) {
            padding = nil
        } else {
            padding = (cache as? BatchKVCache)?.leftPadding
        }
        let keys = indexed ? k[.ellipsis, ..<128] : k
        let values = v
        let output: MLXArray
        if indexed && k.dim(2) > 2048 {
            output = Self.sparseAttention(
                q, keys, values, indexQ: project("index_q", 4),
                indexK: Self.indexKeys(k), padding: padding)
        } else if let padding {
            output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: Self.scale, leftPadding: padding,
                causal: n > 1)
        } else {
            output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: Self.scale,
                mask: n > 1 ? .causal : .none)
        }
        return weights.linear(prefix + "o_proj", output.transposed(0, 2, 1, 3).reshaped(b, n, 8192))
    }

    private static let scale = 1 / sqrt(Float(128))

    /// Each index head selects sixteen 128-token blocks for its group of
    /// sixteen query heads. Score in prompt-relative coordinates so left
    /// padding cannot shift a row's block boundaries.
    static func sparseAttention(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
        indexQ: MLXArray, indexK: MLXArray, padding: MLXArray?
    ) -> MLXArray {
        let b = q.dim(0)
        let n = q.dim(2)
        let length = k.dim(2)
        let blocks = (length + 127) / 128
        let pad = padding?.reshaped(b, 1, 1, 1) ?? MLXArray(Int32(0))
        // Equal-length rows are already block-aligned. Decode needs no
        // per-key mask or full-history score gather in this common case.
        let columns = padding == nil ? nil : MLXArray.arange(blocks * 128) + pad
        let aligned = columns.map { minimum($0, length - 1) }
        let batch = MLXArray.arange(b).reshaped(b, 1, 1, 1)
        let heads = MLXArray.arange(4).reshaped(1, 4, 1, 1)
        let blockIDs = MLXArray.arange(blocks)
        let withinBlock = MLXArray.arange(128)
        let keyPositions = padding == nil && n > 1 ? MLXArray.arange(length) : nil
        let index = indexK.asType(.float32).swappedAxes(-2, -1)
        var outputs = [MLXArray]()
        // Bound both score and gathered KV working sets on long prefills.
        let chunk = max(1, min(16, 4_194_304 / (b * length)))
        for start in stride(from: 0, to: n, by: chunk) {
            let end = min(n, start + chunk)
            let m = end - start
            let last = MLXArray.arange(length - n + start, length - n + end).reshaped(1, 1, m, 1)
            let scores = matmul(indexQ[0..., 0..., start ..< end].asType(.float32), index)
            let valid: MLXArray
            if let columns, let aligned {
                valid = which(
                    columns .<= last, takeAlong(scores, aligned, axis: -1), -Float.infinity)
            } else {
                let causal =
                    keyPositions.map { which($0 .<= last, scores, -Float.infinity) } ?? scores
                let extra = blocks * 128 - length
                valid =
                    extra == 0
                    ? causal
                    : padded(
                        causal, widths: [0, 0, 0, .init((0, extra))],
                        value: MLXArray(-Float.infinity))
            }
            let maxima = valid.reshaped(b, 4, m, blocks, 128).max(axis: -1)
            let current = floorDivide(maximum(last - pad, 0), 128)
            let forced = which(blockIDs .== current, Float.infinity, maxima)
            let top = argPartition(-forced, kth: 15, axis: -1)[.ellipsis, ..<16]
            let ordered = sorted(top, axis: -1).asType(.int32)
            let positions =
                (ordered[.ellipsis, .newAxis] * 128 + withinBlock).reshaped(b, 4, m, 2048) + pad
            let offsets = minimum(positions, length - 1)
            func gather(_ source: MLXArray) -> MLXArray {
                // A growing cache can have gaps between heads. Flattening it
                // before indexing would copy the entire history for every tile.
                source[batch, heads, offsets, 0...].reshaped(-1, 1, 2048, 128)
            }
            let queries = q[0..., 0..., start ..< end].reshaped(b, 4, 16, m, 128)
                .transposed(0, 1, 3, 2, 4).reshaped(-1, 16, 1, 128)
            let mask = (positions .<= last).reshaped(-1, 1, 1, 2048)
            let y = MLXFast.scaledDotProductAttention(
                queries: queries, keys: gather(k), values: gather(v), scale: scale,
                mask: .array(mask))
            outputs.append(
                y.reshaped(b, 4, m, 16, 128).transposed(0, 1, 3, 2, 4).reshaped(b, 64, m, 128))
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }

    private func moe(_ x: MLXArray, layer: Int, prefix: String) -> MLXArray {
        let gates = sigmoid(weights.linear(prefix + "gate", x).asType(.float32))
        let biased = gates + weights.arrays[prefix + "e_score_correction_bias"]!
        let top = argPartition(-biased, kth: 3, axis: -1)[.ellipsis, ..<4]
        let original = takeAlong(gates, top, axis: -1)
        let scores = original / (original.sum(axis: -1, keepDims: true) + Float(1e-20))
        let order = argSort(top, axis: -1)
        let ids = takeAlong(top, order, axis: -1)
        let sortedScores = takeAlong(scores, order, axis: -1)
        let shared: MLXArray
        if plan.config.packed {
            let zero = MLXArray.zeros([x.dim(0), x.dim(1), 1], dtype: .uint32)
            shared = weights.experts(x, zero, prefix: prefix + "shared_bank", config: plan.config)
                .squeezed(axis: -2)
        } else {
            shared = weights.mlp(prefix + "shared_experts", x, config: plan.config.textConfig)
        }
        let owned = group.map { _ in
            logicalAnd(ids .>= plan.rows.lowerBound, ids .< plan.rows.upperBound)
        }
        var output: MLXArray
        if let reader = readers[layer] {
            output = reader.apply(x, ids: ids, shared: shared, plan: plan)
        } else {
            let local =
                owned.map { which($0, ids - plan.rows.lowerBound, 0).asType(.uint32) } ?? ids
            output = weights.experts(x, local, prefix: prefix + "switch_mlp", config: plan.config)
        }
        if let group, let owned {
            // Each route has one owner. Sum before applying the router weights
            // to preserve the same BF16 addition order on both Macs.
            output = MLXDistributed.allSum(
                which(owned[.ellipsis, .newAxis], output, 0), group: group)
        }
        let weighted = (output.asType(.float32) * sortedScores[.ellipsis, .newAxis]).asType(x.dtype)
        var sum = weighted[.ellipsis, 0, 0...]
        for i in 1 ..< 4 { sum = sum + weighted[.ellipsis, i, 0...] }
        return sum * plan.config.textConfig.routedScalingFactor + shared
    }

    private func forward(_ input: MLXArray, cache: [KVCache]?, cacheOnly: Bool = false) -> MLXArray
    {
        var x = input
        // Every layer appends the same tokens. Snapshot positions before
        // updating any cache and share one vector across all sixty layers.
        let offset = cache?.first?.ropeOffset
        for i in 0 ..< 60 {
            let prefix = "language_model.model.layers.\(i)."
            let h = norm(prefix + "input_layernorm", x)
            x =
                x
                + attention(
                    h, layer: i, prefix: prefix + "self_attn.", cache: cache?[i], offset: offset)
            // KV writes end at attention. The last MoE would force a
            // route readback and potentially stage a full layer for no logits.
            if cacheOnly && i == 59 { break }
            let z = norm(prefix + "post_attention_layernorm", x)
            let y =
                i < 3
                ? weights.mlp(prefix + "mlp", z, config: plan.config.textConfig)
                : moe(z, layer: i, prefix: prefix + "block_sparse_moe.")
            x = x + y
        }
        return x
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        weights.linear("language_model.lm_head", norm("language_model.model.norm", hidden))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(forward(weights.embedding(inputs), cache: cache))
    }

    public func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        let h = forward(weights.embedding(input.tokens), cache: cache)
        return LMOutput(logits: logits(h[0..., (-1)..., 0...]))
    }

    private func embed(_ tokens: MLXArray, media: TensorParallelImageInput?) -> MLXArray {
        let x = weights.embedding(tokens)
        if let media, !media.indices.isEmpty {
            x[0, MLXArray(media.indices), 0...] = media.features
        }
        return x
    }

    public func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
    {
        logits(forward(embed(tokens, media: input), cache: cache)[0..., (-1)..., 0...])
    }

    public func prefillChunks(for prompt: LMInput.Text, prefill: PrefillParameters) -> [Range<Int>]
    {
        prefill.chunkRanges(total: prompt.tokens.size)
    }

    public func prefillChunk(_ prompt: LMInput.Text, range: Range<Int>, cache: [KVCache]) {
        let tokens = prompt.tokens.reshaped(1, -1)[0..., range]
        prefillOnly(tokens, cache: cache)
    }

    public func prefillOnly(_ tokens: MLXArray, cache: [KVCache]) {
        _ = forward(weights.embedding(tokens), cache: cache, cacheOnly: true)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard input.audio == nil else {
            throw ModelFactoryError.invalidConfiguration("MiniMax does not accept audio")
        }
        let ids = input.text.tokens
        let tokens = ids.ndim == 1 ? ids[.newAxis, 0...] : ids
        let media = input.image != nil || input.video != nil ? try encodeImages(input) : nil
        let n = tokens.dim(1)
        func feed(_ range: Range<Int>) -> MLXArray {
            forward(
                embed(tokens[0..., range], media: media?.slice(range)), cache: cache,
                cacheOnly: range.upperBound < n)
        }
        let offset = try prefill.forEachChunk(total: n) { range in
            _ = feed(range)
            asyncEval(cache)
        }
        let hidden = feed(offset ..< n)
        prefill.progress?(n, n)
        return .logits(.init(logits: logits(hidden[0..., (-1)..., 0...])))
    }
}
