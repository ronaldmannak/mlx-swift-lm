// Copyright © 2026 Apple Inc.
//
// Port of ml-explore/mlx-lm's deepseek_v41 text decoder (ba37bdb7).
// https://github.com/ml-explore/mlx-lm/tree/ba37bdb7/mlx_lm/models/deepseek_v41

import Foundation
import MLX
import MLXLMCommon
import MLXNN

private typealias HC = DeepseekV41HyperConnection

final class DeepseekV41Layer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: DeepseekV41Attention
    @ModuleInfo(key: "attn_hc") var attentionHC: DeepseekV41HyperConnection
    @ModuleInfo(key: "ffn_hc") var ffnHC: DeepseekV41HyperConnection
    let mlp: DeepseekV41MoE
    let engram: DeepseekV41Engram?

    init(_ args: DeepseekV41Configuration, layer: Int, streamed: DeepseekV41StreamedExperts? = nil)
    {
        _inputNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _attention.wrappedValue = DeepseekV41Attention(
            args, layer: layer, prefill: streamed?.prefill ?? .serial)
        _attentionHC.wrappedValue = HC(args)
        _ffnHC.wrappedValue = HC(args)
        mlp = DeepseekV41MoE(args, streamed: streamed)
        engram = args.engramLayerIds.contains(layer) ? DeepseekV41Engram(args, layer: layer) : nil
    }

    func callAsFunction(
        _ streams: MLXArray, pre: MLXArray, cache: DeepseekV41BatchCache,
        shared: inout [DeepseekV41Shared], imageMask: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        forward(streams, pre: pre, imageMask: imageMask) { h in
            var start = 0
            var outputs = [MLXArray]()
            for (i, run) in cache.runs.enumerated() {
                let end = start + run.count
                let rows = run.count == h.dim(0) ? h : h[start ..< end]
                outputs.append(attention(rows, cache: run, shared: &shared[i]))
                start = end
            }
            cache.refreshOffset()
            return outputs.count == 1 ? outputs[0] : concatenated(outputs)
        }
    }

    func forward(
        _ streams: MLXArray, pre: MLXArray, imageMask: MLXArray? = nil,
        attend: (MLXArray) -> MLXArray
    ) -> (MLXArray, MLXArray) {
        // V4.1 staggers the pre-mix by one sublayer. The current attention
        // mix feeds the MLP, then the MLP mix feeds the following layer.
        let prefill = mlp.streamed?.prefill.mode(for: streams.dim(1)) ?? .serial
        let (attnPre, attnPost, attnComb) = attentionHC(streams)
        let h = inputNorm(HC.collapse(streams, pre, prefill: prefill))
        let result = attend(h)
        let residual = HC.expand(result, streams, attnPost, attnComb, prefill: prefill)
        let (ffnPre, ffnPost, ffnComb) = ffnHC(residual)
        let transformed = mlp(
            postNorm(HC.collapse(residual, attnPre, prefill: prefill)), imageMask: imageMask)
        return (HC.expand(transformed, residual, ffnPost, ffnComb, prefill: prefill), ffnPre)
    }
}

private final class DeepseekV41Backbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [DeepseekV41Layer]
    let norm: RMSNorm
    let args: DeepseekV41Configuration

    init(_ args: DeepseekV41Configuration, streamed: [DeepseekV41StreamedExperts]?) {
        self.args = args
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        layers = (0 ..< args.numHiddenLayers).map {
            DeepseekV41Layer(args, layer: $0, streamed: streamed?[$0])
        }
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]?, embeddings: MLXArray? = nil,
        imageMask: MLXArray? = nil,
        capture: ((Int, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let caches: [DeepseekV41BatchCache]
        if let cache, !cache.isEmpty {
            guard let entries = cache as? [DeepseekV41BatchCache], entries.count == layers.count
            else {
                preconditionFailure("DeepSeek V4.1 needs its per-layer caches")
            }
            caches = entries
        } else {
            caches = layers.indices.map { DeepseekV41BatchCache(layer: $0) }
        }
        let (batch, length) = (inputs.dim(0), inputs.dim(1))
        for entry in caches { entry.setBatchSize(batch) }

        // Only the first cache owns the token tail. Both Engram layers see
        // the same history, including when a chunk spans a compression boundary.
        // Mark image positions in the cached tail so hashes stop at a span even
        // when the next chunk starts with text.
        let ids =
            imageMask.map { MLX.where($0, MLXArray(Int32(-1)), inputs.asType(.int32)) } ?? inputs
        var history: MLXArray?
        if !args.engramLayerIds.isEmpty {
            let width = args.engramMaxNgramSize - 1
            var start = 0
            let previous = caches[0].runs.map { run in
                let old =
                    run.history
                    ?? MLXArray.full(
                        [run.count, width],
                        values: MLXArray(args.engramPadTokenId).asType(ids.dtype))
                let next = concatenated([old, ids[start ..< start + run.count]], axis: 1)
                run.staging?.recordHistory(next, added: length)
                run.history = next[0..., length...]
                start += run.count
                return old
            }
            history = previous.count == 1 ? previous[0] : concatenated(previous)
        }

        var shared = caches[0].runs.map { _ in DeepseekV41Shared() }
        var streams = broadcast(
            (embeddings ?? embedTokens(inputs)).expandedDimensions(axis: 2),
            to: [batch, length, args.hcMult, args.hiddenSize])
        var pre = MLXArray.zeros([batch, length, args.hcMult])
        pre[.ellipsis, 0] = MLXArray(Float(1))
        var engramInput: DeepseekV41EngramInput?
        for (i, layer) in layers.enumerated() {
            if let engram = layer.engram {
                if engramInput == nil && layer.mlp.streamed?.shareEngramInputs == true {
                    engramInput = DeepseekV41EngramInput(tokens: ids, history: history)
                }
                streams = engram(
                    streams, tokens: ids, history: history, imageMask: imageMask,
                    input: engramInput)
            }
            capture?(i, streams)
            (streams, pre) = layer(
                streams, pre: pre, cache: caches[i], shared: &shared, imageMask: imageMask)
        }
        return norm(HC.collapse(streams, pre))
    }
}

/// DeepSeek-V4.1-Flash for text inference with MLX-format weights.
public final class DeepseekV41Model: Module, LLMModel, KVCacheDimensionProvider,
    BatchDecodableModel, ResumablePrefillModel, TensorParallelModel, CheckpointSidecarLoading
{
    public let vocabularySize: Int
    public let kvHeads: [Int]
    let configuration: DeepseekV41Configuration
    private let model: DeepseekV41Backbone
    @ModuleInfo(key: "lm_head") private var lmHead: Linear
    public var loraLayers: [Module] { model.layers }

    let expertDirectory: URL?

    public convenience init(_ args: DeepseekV41Configuration) {
        self.init(args, directory: nil, streamed: nil)
    }

    /// Cumulative cache lookups after duplicate routes within each group have been combined.
    public var streamedExpertLookups: (hits: Int, misses: Int)? {
        guard expertDirectory != nil else { return nil }
        var hits = 0
        var misses = 0
        for layer in model.layers {
            guard let stats = layer.mlp.streamed?.statistics else { return nil }
            hits += stats.hits
            misses += stats.misses
        }
        return (hits, misses)
    }

    package var streamedExpertCounters: [Int] {
        var result = [0, 0, 0]
        for layer in model.layers {
            guard let counts = layer.mlp.streamed?.counters else { continue }
            for i in counts.indices { result[i] += counts[i] }
        }
        return result
    }

    package var streamedExpertSlots: [Int] {
        model.layers.compactMap { $0.mlp.streamed?.slotLimit }
    }

    /// Controls arithmetic and memory use for long file-backed prompts. Decode is unchanged.
    public enum StreamingPrefill: Sendable {
        /// Original MLX implementation, also used for short prompts.
        case serial
        /// Tile sparse attention and batch reads while retaining the serial projection kernels.
        /// Intended for comparisons on the same device and MLX build.
        case tiled
        /// Use matrix kernels and reduced precision for speed. Greedy output may differ.
        case fast

        func mode(for length: Int) -> Self {
            length >= 128 ? self : .serial
        }
    }

    /// Opt in to file-backed 2- or 3-bit affine experts before calling loadWeights on the same directory.
    /// The byte limit covers cached expert tensors only. Keep checkpoint files unchanged.
    /// Batched prefill uses matrix kernels for long prompts. Rounding can change greedy output.
    public convenience init(
        _ args: DeepseekV41Configuration, streamingExpertsAt directory: URL, expertCacheBytes: Int,
        batchedPrefill: Bool = false
    ) throws {
        try self.init(
            args, streamingExpertsAt: directory, expertCacheBytes: expertCacheBytes,
            prefill: batchedPrefill ? .fast : .serial)
    }

    /// Select how long prompts are processed before loading the checkpoint weights.
    /// On macOS, mapExpertPages experiments with read-only shared pages. Keep all
    /// shards intact until the last GPU operation has finished.
    public convenience init(
        _ args: DeepseekV41Configuration, streamingExpertsAt directory: URL, expertCacheBytes: Int,
        prefill: StreamingPrefill, mapExpertPages: Bool = false
    ) throws {
        try self.init(
            args, streamingExpertsAt: directory, expertCacheBytes: expertCacheBytes,
            prefill: prefill, mapExpertPages: mapExpertPages,
            options: mapExpertPages ? .init() : .slots)
    }

    package struct ExpertOptions: Sendable {
        package var leanDecode = false
        package var overlapShared = false
        package var seedPrompt = false
        package var shareEngramInputs = false
        package var persistent = false
        package var adaptive = false
        package var frequency = false
        /// Skip the macOS file cache, so every miss reads the disk.
        package var uncached = false

        /// Fixed MLX slots that protect the most used experts from eviction.
        package static var slots: Self {
            var options = Self()
            options.persistent = true
            options.frequency = true
            return options
        }

        package init() {}
    }

    package convenience init(
        _ args: DeepseekV41Configuration, streamingExpertsAt directory: URL, expertCacheBytes: Int,
        prefill: StreamingPrefill, mapExpertPages: Bool, options: ExpertOptions
    ) throws {
        let streamed = try DeepseekV41StreamedExperts.load(
            args, directory: directory, cacheBytes: expertCacheBytes, prefill: prefill,
            mapped: mapExpertPages, options: options
        )
        self.init(args, directory: directory.standardizedFileURL, streamed: streamed)
    }

    private init(
        _ args: DeepseekV41Configuration, directory: URL?, streamed: [DeepseekV41StreamedExperts]?
    ) {
        expertDirectory = directory
        configuration = args
        vocabularySize = args.vocabSize
        kvHeads = Array(repeating: 1, count: args.numHiddenLayers)
        model = DeepseekV41Backbone(args, streamed: streamed)
        _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        lmHead(model(inputs, cache: cache))
    }

    package var embeddingDType: DType { model.embedTokens(MLXArray([Int32(0)])).dtype }

    package func multimodalLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]?
    ) -> MLXArray {
        let embeddings = model.embedTokens(tokens)
        input.insert(into: embeddings)
        let mask = MLXArray.zeros(tokens.shape, dtype: .bool)
        if !input.indices.isEmpty { mask[0, MLXArray(input.indices)] = MLXArray(true) }
        let hidden = model(tokens, cache: cache, embeddings: embeddings, imageMask: mask)
        return lmHead(hidden[0..., (-1)..., 0...])
    }

    func draftEmbedding(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }
    func draftLogits(_ hidden: MLXArray) -> MLXArray { lmHead(hidden) }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        guard var state, state[mtpEmitFlagKey] == true else {
            return LMOutput(logits: self(input.tokens, cache: cache))
        }
        let ids = state[mtpTargetLayerIdsKey] ?? []
        let requested = Set(ids)
        precondition(requested.allSatisfy { model.layers.indices.contains($0) })
        func forward(_ tokens: MLXArray) -> (logits: MLXArray, taps: MLXArray) {
            var features = [Int: MLXArray]()
            let hidden = model(tokens, cache: cache) { layer, streams in
                // DSpark reads the mean across HC streams just before attention.
                if requested.contains(layer) {
                    features[layer] = streams.asType(.float32).mean(axis: 2).asType(streams.dtype)
                }
            }
            let taps = ids.isEmpty ? hidden : concatenated(ids.map { features[$0]! }, axis: -1)
            return (lmHead(hidden), taps)
        }

        let tokens = input.tokens
        let logits: MLXArray
        let calls: Int
        if expertDirectory != nil, RepeatableDecode.isOn, tokens.dim(0) == 1, tokens.dim(1) > 1,
            (cache?.first as? DeepseekV41BatchCache)?.runs.first?.staging != nil
        {
            // Grouped oQ2e projections can change the winning token. Keep one staged
            // round for rollback, but verify every proposal at ordinary decode width.
            let rows = (0 ..< tokens.dim(1)).map { forward(tokens[0..., $0 ..< ($0 + 1)]) }
            calls = rows.count
            logits = concatenated(rows.map { $0.logits }, axis: 1)
            state[mtpLastHiddenStatesKey] = concatenated(rows.map { $0.taps }, axis: 1)
        } else {
            let result = forward(tokens)
            calls = 1
            logits = result.logits
            state[mtpLastHiddenStatesKey] = result.taps
        }
        state[mtpSharedKVStatesKey] = [:]
        state[mtpSharedKVOffsetsKey] = [:]
        state[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: state, targetModelCallCount: calls)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: model.layers.count)
        }
        return model.layers.indices.map { DeepseekV41BatchCache(layer: $0) }
    }

    package func loadCheckpointSidecars(directory: URL) throws {
        if let expertDirectory, directory.standardizedFileURL != expertDirectory {
            throw DeepseekV41Error("Streamed experts must come from the same checkpoint")
        }
        let engrams = model.layers.compactMap(\.engram)
        guard !engrams.isEmpty else { return }
        let tokenMap = try DeepseekV41EngramTokenMap.load(
            directory: directory, allowTokenizer: configuration.omlx != nil)
        for engram in engrams {
            try engram.load(directory: directory, tokenMap: tokenMap)
        }
    }

    /// A rank owns whole attention output groups and a slice of each expert.
    /// The KV and index sources, Engram lookups and stream mixing stay replicated.
    public func shard(group: MLXDistributed.Group) throws {
        try validateShardable(self)
        let size = try group.size
        let rank = try group.rank
        try requireDivisible(
            [
                "attention heads": configuration.numAttentionHeads,
                "attention output groups": configuration.oGroups,
            ], by: size)
        let width = configuration.oGroups * configuration.oLoraRank
        for layer in model.layers {
            try layer.mlp.validateSharding(size: size)
            if let q = layer.attention.oBProj as? any Quantized,
                !(width / size).isMultiple(of: q.groupSize)
            {
                throw ShardingError.quantizationGroup(
                    inputDimensions: width, groupSize: q.groupSize, across: size)
            }
        }
        for layer in model.layers {
            let attention = layer.attention
            try attention.shardLinears(
                allToSharded: ["q_b_proj"], shardedToAll: ["o_b_proj"], group: group)
            try shardInPlace(attention.oAProj, predicate: { _, _ in (0, .count(1)) }, group: group)
            attention.numHeads /= size
            attention.oGroups /= size
            let start = rank * attention.numHeads
            try attention.update(
                parameters: .unflattened([
                    "sinks": attention.sinks[start ..< start + attention.numHeads]
                ]), verify: [.noUnusedKeys])
            try layer.mlp.shard(group)
        }
    }
}

// A peer receives the projected rows only. Token positions advance with the normal KV cache.
extension DeepseekV41Model: TensorParallelImageModel {
    public var imageFeatureWidth: Int { configuration.hiddenSize }
    public var imagePositionWidth: Int { 0 }
    public var imagePlaceholderID: Int { configuration.imageTokenId ?? -1 }

    public func imageLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        multimodalLogits(tokens: tokens, input: input, cache: cache)
    }
}
