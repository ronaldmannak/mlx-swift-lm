// Copyright © 2026 Apple Inc.
//
// Text decoder of Tencent's Hy4-flash and Hy4.1-flash.
// Port of omlx/patches/hy_v4 (jundot/omlx, Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Identity hyper-connections: a gated sum of the streams feeds each sublayer, whose output is
/// added back to every stream with its own gate. The gates are computed in float32.
final class HyV4FlashHyperConnection: Module {
    @ParameterInfo(key: "fn") var fn: MLXArray
    @ParameterInfo(key: "base") var base: MLXArray
    @ParameterInfo(key: "scale") var scale: MLXArray

    private let count: Int
    private let eps: Float
    private let normEps: Float
    private let magnitude: Float

    /// - Parameter head: the final connection only sums the streams.
    init(_ args: HyV4FlashConfiguration, head: Bool = false) {
        count = args.hcMult
        eps = args.hcEps
        normEps = args.rmsNormEps
        magnitude = args.hcMagnitude
        let sides = head ? 1 : 2
        _fn.wrappedValue = MLXArray.zeros([sides * count, count * args.hiddenSize])
        _base.wrappedValue = MLXArray.zeros([sides * count])
        _scale.wrappedValue = MLXArray.ones([sides])
        super.init()
    }

    private func mixes(_ streams: MLXArray) -> MLXArray {
        let flat = streams.flattened(start: -2).asType(.float32)
        return HyV4FlashExact.multiply(
            MLXFast.rmsNorm(flat, weight: .mlxNone, eps: normEps), fn)
    }

    private func sum(_ streams: MLXArray, _ mixes: MLXArray) -> MLXArray {
        let gate = sigmoid(mixes[.ellipsis, ..<count] * scale[0] + base[..<count]) + eps
        return (gate.expandedDimensions(axis: -1) * streams.asType(.float32)).sum(axis: -2)
            .asType(streams.dtype)
    }

    /// The final sum of the streams.
    func collapse(_ streams: MLXArray) -> MLXArray { sum(streams, mixes(streams)) }

    func callAsFunction(_ streams: MLXArray, sublayer: (MLXArray) -> MLXArray) -> MLXArray {
        let (input, gate) = prepare(streams)
        return combine(streams, gate: gate, output: sublayer(input))
    }

    func prepare(_ streams: MLXArray) -> (input: MLXArray, gate: MLXArray) {
        let mixes = mixes(streams)
        let gate = magnitude * sigmoid(mixes[.ellipsis, count...] * scale[1] + base[count...]) + eps
        return (sum(streams, mixes), gate)
    }

    func combine(_ streams: MLXArray, gate: MLXArray, output: MLXArray) -> MLXArray {
        let update = output.asType(.float32).expandedDimensions(axis: -2)
        return (streams.asType(.float32) + gate.expandedDimensions(axis: -1) * update)
            .asType(streams.dtype)
    }
}

final class HyV4FlashMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "post_fc2_norm") var postNorm: RMSNorm?

    init(_ args: HyV4FlashConfiguration, width: Int, postNorm: Bool = false) {
        _gateProj.wrappedValue = Linear(args.hiddenSize, width, bias: false)
        _upProj.wrappedValue = Linear(args.hiddenSize, width, bias: false)
        _downProj.wrappedValue = Linear(width, args.hiddenSize, bias: false)
        _postNorm.wrappedValue =
            postNorm ? RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps) : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gated =
            silu(HyV4FlashExact.project(gateProj, x)) * HyV4FlashExact.project(upProj, x)
        let y = HyV4FlashExact.project(downProj, gated)
        return postNorm?(y) ?? y
    }
}

private final class HyV4FlashRouter: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray

    private let topK: Int
    private let normalize: Bool
    private let routeScale: Float

    init(_ args: HyV4FlashConfiguration) {
        topK = args.numExpertsPerTok
        normalize = args.normTopkProb
        routeScale = args.routedScalingFactor
        _weight.wrappedValue = MLXArray.zeros([args.nRoutedExperts, args.hiddenSize])
        _correctionBias.wrappedValue = MLXArray.zeros([args.nRoutedExperts])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let scores = sigmoid(
            HyV4FlashExact.multiply(x.asType(.float32), weight.asType(.float32)))
        // The bias affects the selection only.
        let selected = argPartition(-(scores + correctionBias), kth: topK - 1, axis: -1)[
            .ellipsis, ..<topK]
        var weights = takeAlong(scores, selected, axis: -1)
        if normalize {
            let total = HyV4FlashExact.eachRow(weights) { $0.sum(axis: -1, keepDims: true) }
            weights = weights / (total + 1e-20)
        }
        return (selected, weights * routeScale)
    }
}

/// Routed experts that work in a narrower latent width, plus a shared expert.
private final class HyV4FlashMoE: Module, UnaryLayer {
    var rankGroup: MLXDistributed.Group?

    @ModuleInfo(key: "gate") var gate: HyV4FlashRouter
    @ModuleInfo(key: "routed_expert_down_proj") var latentDown: Linear
    @ModuleInfo(key: "routed_expert_up_proj") var latentUp: Linear
    @ModuleInfo(key: "experts") var experts: FusedGateUpSwitchGLU?
    @ModuleInfo(key: "shared_experts") var sharedExperts: HyV4FlashMLP
    @ModuleInfo(key: "combine_output_norm") var outputNorm: RMSNorm

    private let pages: HyV4FlashExpertPages?
    private let layer: Int
    private let activate: @Sendable (MLXArray, MLXArray) -> MLXArray

    init(_ args: HyV4FlashConfiguration, layer: Int, pages: HyV4FlashExpertPages?) {
        self.layer = layer
        self.pages = pages
        let latent = args.routedExpertHiddenSize
        let limit = args.swigluLimit
        _gate.wrappedValue = HyV4FlashRouter(args)
        _latentDown.wrappedValue = Linear(args.hiddenSize, latent, bias: false)
        _latentUp.wrappedValue = Linear(latent, args.hiddenSize, bias: false)
        let activate: @Sendable (MLXArray, MLXArray) -> MLXArray = {
            clampedSwiGLU($0, $1, limit: limit).asType($1.dtype)
        }
        self.activate = activate
        if pages == nil {
            _experts.wrappedValue = FusedGateUpSwitchGLU(
                inputDims: latent, hiddenDims: args.moeIntermediateSize,
                numExperts: args.nRoutedExperts, activation: silu, activationProduct: activate)
        }
        _sharedExperts.wrappedValue = HyV4FlashMLP(
            args, width: args.moeIntermediateSize * args.nSharedExperts)
        _outputNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        self(x, forward: nil)
    }

    func callAsFunction(_ x: MLXArray, forward: ExpertForward?) -> MLXArray {
        let flat = x.reshaped(-1, x.dim(-1))
        let (indices, weights) = gate(flat)
        let latent = HyV4FlashExact.project(latentDown, flat)
        let outputs =
            if let pages {
                pages.project(
                    latent, indices: indices, layer: layer, decoding: x.dim(1) == 1,
                    forward: forward, activate: activate)
            } else {
                experts!(latent, indices)
            }
        return combine(flat, weights: weights, outputs: outputs).reshaped(x.shape)
    }

    /// Share decode projections while keeping routing and each weighted sum in solo order.
    func grouped(_ inputs: [MLXArray], forward: ExpertForward) -> [MLXArray] {
        let flat = inputs.map { $0.reshaped(-1, $0.dim(-1)) }
        let routes = flat.map { gate($0) }
        let counts = flat.map { $0.dim(0) }
        let indices = concatenated(routes.map { $0.0 })
        if counts.allSatisfy({ $0 == 1 }) {
            let rows = concatenated(flat)
            let latent = HyV4FlashExact.$isOn.withValue(true) {
                HyV4FlashExact.project(latentDown, rows)
            }
            let outputs = pages!.project(
                latent, indices: indices, layer: layer, decoding: true,
                forward: forward, segments: counts, activate: activate)
            let routed = concatenated(
                inputs.indices.map { i in
                    weightedExpertSum(outputs[i ..< i + 1], routes[i].1.asType(outputs.dtype))
                })
            let result = HyV4FlashExact.$isOn.withValue(true) {
                outputNorm(HyV4FlashExact.project(latentUp, routed) + sharedExperts(rows))
            }
            return inputs.indices.map { result[$0 ..< $0 + 1].reshaped(inputs[$0].shape) }
        }
        let outputs = pages!.project(
            concatenated(flat.map { latentDown($0) }), indices: indices,
            layer: layer, decoding: false, forward: forward, segments: counts, activate: activate)
        var start = 0
        return inputs.indices.map { i in
            let range = start ..< start + counts[i]
            start += counts[i]
            return combine(flat[i], weights: routes[i].1, outputs: outputs[range])
                .reshaped(inputs[i].shape)
        }
    }

    private func combine(_ flat: MLXArray, weights: MLXArray, outputs: MLXArray) -> MLXArray {
        var routed = weightedExpertSum(outputs, weights.asType(outputs.dtype))
        // The latent up projection, shared experts and normalization run once per rank.
        if let rankGroup { routed = MLXDistributed.allSum(routed, group: rankGroup) }
        return outputNorm(HyV4FlashExact.project(latentUp, routed) + sharedExperts(flat))
    }
}

/// Per-token inputs of the Engram layers.
private struct HyV4FlashMemory {
    /// Table rows by layer index.
    let rows: [Int: MLXArray]
    let keep: MLXArray
}

private final class HyV4FlashLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: HyV4FlashAttention
    @ModuleInfo(key: "mlp") var mlp: Module & UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    @ModuleInfo(key: "hc_attn_layer") var attentionHC: HyV4FlashHyperConnection
    @ModuleInfo(key: "hc_mlp_layer") var mlpHC: HyV4FlashHyperConnection
    @ModuleInfo(key: "engram_layer") var engram: HyV4FlashEngram?

    init(_ args: HyV4FlashConfiguration, layer: Int, pages: HyV4FlashExpertPages?) {
        let kind = args.layerTypes[layer]
        _attention.wrappedValue = HyV4FlashAttention(args, kind: kind, indexed: kind == .sparse)
        _mlp.wrappedValue =
            layer < args.firstKDenseReplace
            ? HyV4FlashMLP(args, width: args.intermediateSize, postNorm: true)
            : HyV4FlashMoE(args, layer: layer, pages: pages)
        _inputNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _attentionHC.wrappedValue = HyV4FlashHyperConnection(args)
        _mlpHC.wrappedValue = HyV4FlashHyperConnection(args)
        _engram.wrappedValue = args.engramLayer(at: layer).map { _ in HyV4FlashEngram(args) }
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: KVCache, rotations: HyV4FlashRotations?,
        forward: ExpertForward?,
        share: ((HyV4FlashHistory) -> Void)?
    ) -> MLXArray {
        let streams = attend(x, mask: mask, cache: cache, rotations: rotations, share: share)
        return mlpHC(streams) {
            let input = postNorm($0)
            if let moe = mlp as? HyV4FlashMoE { return moe(input, forward: forward) }
            return mlp(input)
        }
    }

    func attend(
        _ x: MLXArray, mask: MLXArray?, cache: KVCache, rotations: HyV4FlashRotations? = nil,
        share: ((HyV4FlashHistory) -> Void)? = nil
    ) -> MLXArray {
        let list = cache as? CacheList
        return attentionHC(x) {
            attention(
                inputNorm($0), mask: mask, cache: list?[0] ?? cache, indexCache: list?[1],
                rotations: rotations, share: share)
        }
    }

    func decode(_ streams: [MLXArray], masks: [MLXArray?], caches: [KVCache]) -> [MLXArray] {
        let parts = streams.map { attentionHC.prepare($0) }
        let inputs = parts.map { inputNorm($0.input) }
        let outputs = attention.decodeBatch(inputs, masks: masks, caches: caches)
        return streams.indices.map { i in
            attentionHC.combine(streams[i], gate: parts[i].gate, output: outputs[i])
        }
    }

    func feedForward(_ streams: [MLXArray], forward: ExpertForward) -> [MLXArray] {
        let parts = streams.map { mlpHC.prepare($0) }
        let inputs = parts.map { postNorm($0.input) }
        let outputs: [MLXArray]
        if let moe = mlp as? HyV4FlashMoE {
            outputs = moe.grouped(inputs, forward: forward)
        } else {
            outputs = inputs.map { mlp($0) }
        }
        return streams.indices.map { i in
            mlpHC.combine(streams[i], gate: parts[i].gate, output: outputs[i])
        }
    }
}

private final class HyV4FlashBackbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [HyV4FlashLayer]
    @ModuleInfo(key: "hc_head") var head: HyV4FlashHyperConnection
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let args: HyV4FlashConfiguration
    private let streamed: Bool
    /// Engram tables by layer index.
    var tables = [Int: HyV4FlashNgramTable]()

    init(_ args: HyV4FlashConfiguration, pages: HyV4FlashExpertPages?) {
        self.args = args
        streamed = pages != nil
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        _layers.wrappedValue = (0 ..< args.numHiddenLayers).map {
            HyV4FlashLayer(args, layer: $0, pages: pages)
        }
        _head.wrappedValue = HyV4FlashHyperConnection(args, head: true)
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    /// The first layer's cache also keeps the token ids, so n-grams continue across calls.
    func newCache() -> [KVCache] {
        args.layerTypes.enumerated().map { layer, kind in
            switch kind {
            case .sliding: RotatingKVCache(maxSize: args.slidingWindow)
            case .sparse where layer == 0 && !args.engramLayerIds.isEmpty:
                CacheList(KVCacheSimple(), KVCacheSimple(), KVCacheSimple())
            case .sparse: CacheList(KVCacheSimple(), KVCacheSimple())
            }
        }
    }

    private func memory(_ tokens: MLXArray, history: KVCache) -> HyV4FlashMemory? {
        guard tables.count == args.engramLayerIds.count else {
            preconditionFailure("Load the Hy4 Engram tables first")
        }
        let (batch, length) = tokens.shape2
        let ids = tokens.asType(.int32)[0..., .newAxis, 0..., .newAxis]
        let (seen, _) = history.update(keys: ids, values: ids)
        let total = seen.dim(2)
        let known = min(HyV4FlashNgrams.history, total - length)
        let recent = seen[0..., 0, (total - length - known)..., 0].asArray(Int32.self)
        let padding = (history as? BatchKVCache)?.leftPadding.asArray(Int32.self)

        let pad = Int32(args.engramPadId)
        let missing = [Int32](repeating: pad, count: HyV4FlashNgrams.history - known)
        var keep = [Bool]()
        keep.reserveCapacity(batch * length)
        var windows = [[Int32]]()
        for row in 0 ..< batch {
            var window =
                missing + recent[row * (known + length) ..< (row + 1) * (known + length)]
            // Mask only the lookup. Later tokens still hash the media and padding IDs.
            for id in window.suffix(length) {
                keep.append(
                    id != pad && Int(id) != args.imageTokenId && Int(id) != args.videoTokenId)
            }
            // Slots before a row's first token.
            let unused = (padding.map { Int($0[row]) } ?? 0) - (total - window.count)
            for i in 0 ..< max(0, min(unused, window.count)) { window[i] = pad }
            windows.append(window)
        }
        guard keep.contains(true) else { return nil }
        let order = tables.keys.sorted()
        let rows = HyV4FlashNgramTable.lookup(
            order.map { layer in
                let table = tables[layer]!
                return (table, windows.flatMap { table.ngrams.rows($0[...]) })
            }, keep: keep.contains(false) ? keep : nil)
        return HyV4FlashMemory(
            rows: Dictionary(uniqueKeysWithValues: zip(order, rows)),
            keep: MLXArray(keep, [batch, length]))
    }

    /// Decode rows own separate caches. Prompt tiles share one cache and advance it in order.
    func grouped(_ tokens: [MLXArray], caches: [[KVCache]]) -> [MLXArray] {
        let forward = ExpertForward()
        defer { forward.finish() }
        let memories: [HyV4FlashMemory?] = tokens.indices.map { row in
            guard !args.engramLayerIds.isEmpty else { return nil }
            return memory(tokens[row], history: (caches[row][0] as! CacheList)[2])
        }
        var streams = tokens.map {
            broadcast(
                embedTokens($0).expandedDimensions(axis: 2),
                to: [1, $0.dim(1), args.hcMult, args.hiddenSize])
        }
        let decoding = tokens.allSatisfy { $0.dim(1) == 1 }
        // Each layer of a kind sees the same offsets, including through window rollover.
        var masks = [HyV4FlashConfiguration.AttentionKind: [MLXArray?]]()
        for (i, layer) in layers.enumerated() {
            let kind = args.layerTypes[i]
            var layerMasks = [MLXArray?]()
            let inputs = tokens.indices.map { row in
                let cache = caches[row][i]
                var x = streams[row]
                if let engram = layer.engram, let memory = memories[row] {
                    x = engram(x, rows: memory.rows[i]!, keep: memory.keep)
                }
                let mask: MLXArray?
                if let saved = masks[kind] {
                    mask = saved[row]
                } else {
                    let attention = (cache as? CacheList)?[0] ?? cache
                    let mode = attention.makeMask(
                        n: tokens[row].dim(1),
                        windowSize: kind == .sliding ? args.slidingWindow : nil,
                        returnArray: true)
                    if case .array(let array) = mode { mask = array } else { mask = nil }
                    layerMasks.append(mask)
                }
                // Prompt tiles share a cache. Each tile must advance it before the next mask.
                return decoding ? x : layer.attend(x, mask: mask, cache: cache)
            }
            if !layerMasks.isEmpty { masks[kind] = layerMasks }
            let attended =
                decoding
                ? layer.decode(
                    inputs, masks: masks[kind] ?? layerMasks, caches: caches.map { $0[i] })
                : inputs
            streams = layer.feedForward(attended, forward: forward)
        }
        return streams.map { norm(head.collapse($0)) }
    }

    /// - Parameter share: receives the keys of each layer that the drafter reads.
    func callAsFunction(
        _ tokens: MLXArray, cache: [KVCache]?, media: TensorParallelImageInput? = nil,
        positions: MLXArray? = nil, share: ((Int, HyV4FlashHistory) -> Void)? = nil
    ) -> MLXArray {
        let caches = cache.flatMap { $0.isEmpty ? nil : $0 } ?? newCache()
        precondition(caches.count == layers.count, "Hy4 Flash needs one cache per layer")
        let (batch, length) = tokens.shape2

        func mask(_ kind: HyV4FlashConfiguration.AttentionKind) -> MLXArray? {
            guard let layer = args.layerTypes.firstIndex(of: kind) else { return nil }
            let cache = (caches[layer] as? CacheList)?[0] ?? caches[layer]
            let mode = cache.makeMask(
                n: length, windowSize: kind == .sliding ? args.slidingWindow : nil,
                returnArray: true)
            guard case .array(let mask) = mode else { return nil }
            return mask
        }
        let masks = [
            HyV4FlashConfiguration.AttentionKind.sparse: mask(.sparse), .sliding: mask(.sliding),
        ]
        let memory =
            args.engramLayerIds.isEmpty
            ? nil : memory(tokens, history: (caches[0] as! CacheList)[2])

        let forward = streamed ? ExpertForward() : nil
        defer { forward?.finish() }
        let embeddings = embedTokens(tokens)
        media?.insert(into: embeddings)
        let rotations = positions.map { HyV4FlashRotations(args, history: $0, length: length) }
        var streams = broadcast(
            embeddings.expandedDimensions(axis: 2),
            to: [batch, length, args.hcMult, args.hiddenSize])
        for (i, layer) in layers.enumerated() {
            if let engram = layer.engram, let memory {
                streams = engram(streams, rows: memory.rows[i]!, keep: memory.keep)
            }
            let shared = args.draftLayers.contains(i) ? share : nil
            streams = layer(
                streams, mask: masks[args.layerTypes[i]] ?? nil, cache: caches[i],
                rotations: rotations, forward: forward,
                share: shared.map { share in { share(i, $0) } })
        }
        return norm(head.collapse(streams))
    }
}

/// Tencent's Hy4-flash and Hy4.1-flash for text.
///
/// The Engram tables stay in the checkpoint files, which must not change while the model is in
/// use.
public final class HyV4FlashModel: Module, LLMModel, KVCacheDimensionProvider,
    BatchDecodableModel, ResumablePrefillModel, CheckpointSidecarLoading
{
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }
    let configuration: HyV4FlashConfiguration
    @ModuleInfo(key: "model") private var model: HyV4FlashBackbone
    @ModuleInfo(key: "lm_head") private var lmHead: Linear

    public var loraLayers: [Module] { model.layers }

    public var toolCallFormat: ToolCallFormat? { .hyV4 }

    /// The template sets thinking with `reasoning_effort`, `high` or `no_think`, and ignores
    /// `enable_thinking`.
    public var reasoningConfig: ReasoningConfig? {
        ReasoningConfig(
            startDelimiter: "<think:opensource>", endDelimiter: "</think:opensource>",
            promptStrategy: .none, isSpecialToken: true,
            implicitEndDelimiters: ["<tool_calls:opensource>"])
    }

    let expertPages: HyV4FlashExpertPages?

    public convenience init(_ args: HyV4FlashConfiguration) {
        self.init(args, expertPages: nil)
    }

    init(_ args: HyV4FlashConfiguration, expertPages: HyV4FlashExpertPages?) {
        self.expertPages = expertPages
        configuration = args
        vocabularySize = args.vocabSize
        kvHeads = Array(repeating: 1, count: args.numHiddenLayers)
        _model.wrappedValue = HyV4FlashBackbone(args, pages: expertPages)
        _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        if let cache, cache.first is IndependentAttentionCache {
            let layers = cache.map { ($0 as! IndependentAttentionCache).rows }
            let rows = 0 ..< inputs.dim(0)
            let caches: [[KVCache]] = rows.map { row in layers.map { $0[row] } }
            if rows.count == 1 { return logits(model(inputs, cache: caches[0])) }
            let eightRowDecode =
                rows.count == 8 && inputs.dim(1) == 1 && expertPages?.worldSize == 1
            return HyV4FlashExact.$eightRowDecode.withValue(eightRowDecode) {
                let hidden = model.grouped(rows.map { inputs[$0 ..< $0 + 1] }, caches: caches)
                if inputs.dim(1) == 1 {
                    return HyV4FlashExact.$isOn.withValue(true) { logits(concatenated(hidden)) }
                }
                return concatenated(hidden.map { logits($0) })
            }
        }
        return logits(model(inputs, cache: cache))
    }

    package var embeddingWidth: Int { configuration.hiddenSize }

    package var mediaFeatureWidth: Int? {
        guard configuration.hasVisionRoPE, configuration.sparseHeads.rope == 64,
            configuration.slidingHeads.rope == 64, configuration.imageTokenId == 120120,
            configuration.videoTokenId == 120124, configuration.vocabSize > 120124
        else { return nil }
        return configuration.hiddenSize
    }

    /// Keep the placeholder IDs for Engram, even where vision replaces the input embeddings.
    package func mediaLogits(
        _ tokens: MLXArray, media: TensorParallelImageInput?, positions: MLXArray, cache: [KVCache],
        lastOnly: Bool
    ) -> MLXArray {
        let hidden = model(tokens, cache: cache, media: media, positions: positions)
        return logits(lastOnly ? hidden[0..., (-1)...] : hidden)
    }

    /// Also emits what ``HyV4FlashDFlyDraftModel`` reads, when the iterator asks for it.
    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        guard var state, state[mtpEmitFlagKey] == true else {
            return LMOutput(logits: self(input.tokens, cache: cache))
        }
        var shared = [String: (MLXArray, MLXArray)]()
        var sources = [String: Int]()
        var picked = Set<String>()
        let exact = checksDrafts(input.tokens, cache: cache, state: state)
        return HyV4FlashExact.$isOn.withValue(exact) {
            let hidden = model(input.tokens, cache: cache) { layer, history in
                let names = self.configuration.draftEntries(layer)
                shared[names.keys] = (history.latent, history.rope)
                sources[names.keys] = layer
                if let picks = history.picks {
                    shared[names.picks] = (picks, picks)
                    sources[names.picks] = layer
                    picked.insert(names.picks)
                }
            }
            state[mtpLastHiddenStatesKey] = hidden
            state[mtpSharedKVStatesKey] = shared
            state[mtpSharedKVSourceIndicesKey] = sources
            state[mtpSharedQueryRowsKey] = picked
            return LMOutput(logits: logits(hidden), state: state)
        }
    }

    /// Whether a pass checks drafts of a request that must get the same text without them.
    func checksDrafts(
        _ tokens: MLXArray, cache: [KVCache]?, state: LMOutput.State
    ) -> Bool {
        // Hidden rows from an earlier pass mean that this one checks drafts, not a prompt.
        RepeatableDecode.isOn && state[mtpLastHiddenStatesKey] != nil && tokens.dim(0) == 1
            && (2 ... 8).contains(tokens.dim(1))
            && (cache ?? []).allSatisfy {
                let attention = ($0 as? CacheList)?.children.first ?? $0
                return (attention as? any RowOrderedKVCache)?.canOrderRows == true
            }
    }

    func embed(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }

    func logits(_ hidden: MLXArray) -> MLXArray {
        HyV4FlashExact.project(
            lmHead, configuration.lmHeadFloat32 ? hidden.asType(.float32) : hidden)
    }

    /// - Throws: `KVCacheConfigurationError` for a bounded or compressed KV cache: the indexer
    ///   needs every past key, and the attention reads the cached arrays itself.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try validateConfiguration(parameters?.resolvedKVCacheConfiguration())
        return model.newCache()
    }

    private func validateConfiguration(_ configuration: KVCacheConfiguration?) throws {
        if let capacity = configuration?.capacity {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: model.layers.count)
        }
        if let strategy = configuration?.strategy, strategy != .fullPrecision {
            throw KVCacheConfigurationError.noCompatibleLayers(strategy: strategy.identifier)
        }
    }

    /// Give the layers that have scales in `checkpoint` their quantized modules.
    ///
    /// mlx-swift cannot replace modules in a list whose first entry keeps its own, and the first
    /// layer has no routed experts. So each layer is quantized by itself.
    func quantizeLayers(for checkpoint: ModelCheckpoint) {
        guard let settings = checkpoint.perLayerQuantization else { return }
        for (i, layer) in model.layers.enumerated() {
            quantize(model: layer) { path, _ in
                let path = "model.layers.\(i).\(path)"
                guard checkpoint.weights[path + ".scales"] != nil else { return nil }
                return settings.quantization(layer: path)?.asTuple
            }
        }
    }

    package func loadCheckpointSidecars(directory: URL) throws {
        model.tables = try HyV4FlashNgramTable.load(configuration, directory: directory)
    }
}

extension HyV4FlashModel: IndependentAttentionModel, GroupedPrefillModel {
    package var usesIndependentAttention: Bool { expertPages?.worldSize == 1 }

    // The shipped streamed schedule balances the prompt under a 256-token ceiling.
    private static let referenceStep = 256

    public func prefillChunks(for prompt: LMInput.Text, prefill: PrefillParameters) -> [Range<Int>]
    {
        let total = prompt.tokens.size
        let step = prefill.resolvedStepSize()
        guard usesIndependentAttention, prefill.chunking == .balanced, step > Self.referenceStep
        else {
            guard total > step else { return [] }
            return prefill.chunkRanges(
                total: total, reserving: prefill.chunking == .remainder ? step : 1)
        }
        guard total > Self.referenceStep else { return [] }
        return PrefillParameters(stepSize: Self.referenceStep).chunkRanges(total: total)
    }

    package func groupedPrefill(_ prompt: LMInput.Text, prefill: PrefillParameters)
        -> GroupedPrefill?
    {
        let step = min(prefill.resolvedStepSize(), 1024)
        guard usesIndependentAttention, prefill.chunking == .balanced, step > Self.referenceStep
        else { return nil }
        let tiles = prefillChunks(for: prompt, prefill: prefill)
        guard !tiles.isEmpty else { return nil }
        var groups = [Range<Int>]()
        for tile in tiles {
            if let last = groups.last, tile.upperBound - last.lowerBound <= step {
                groups[groups.count - 1] = last.lowerBound ..< tile.upperBound
            } else {
                groups.append(tile)
            }
        }
        // Only this plan combines forwards. A legacy remainder range can have identical bounds.
        let width = tiles[0].count
        return GroupedPrefill(chunks: groups) { [self] range, cache in
            guard range.count > width, !cache.isEmpty else {
                prefillChunk(prompt, range: range, cache: cache)
                return
            }
            let tokens = stride(from: range.lowerBound, to: range.upperBound, by: width).map {
                prompt[.newAxis, $0 ..< min($0 + width, range.upperBound)].tokens
            }
            _ = model.grouped(tokens, caches: Array(repeating: cache, count: tokens.count))
            asyncEval(cache)
        }
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard state == nil, let plan = groupedPrefill(input.text, prefill: prefill)
        else { return try prepareInChunks(input, cache: cache, state: state, prefill: prefill) }
        let prompt = input.text
        let processed = try withPreparedCache(cache, lengths: prompt.sequenceLengths) {
            let count = try prefill.forEachChunk(in: plan.chunks, total: prompt.tokens.size) {
                plan.feed($0, cache)
            }
            eval(cache)
            return count
        }
        return .tokens(prompt[processed...])
    }
}

extension HyV4FlashModel: TensorParallelModel {
    var isSharded: Bool {
        model.layers.contains { ($0.mlp as? HyV4FlashMoE)?.rankGroup != nil }
    }

    /// Split each routed expert's intermediate channels. Keep attention, routing and
    /// Engram on every rank, including the token history used to select table rows.
    public func shard(group: MLXDistributed.Group) throws {
        guard !isSharded else { throw TensorParallelError.alreadySharded }
        try validateShardable(self)
        let layers = model.layers.compactMap { $0.mlp as? HyV4FlashMoE }
        guard !layers.isEmpty else { throw HyV4FlashError("No routed experts to shard") }
        let size = try group.size
        if let pages = expertPages {
            guard size == 2, pages.worldSize == size, try group.rank == pages.rank else {
                throw HyV4FlashError("Expert pages do not match the tensor parallel group")
            }
            // The reader already selects this rank's intermediate channels.
            for layer in layers { layer.rankGroup = group }
            return
        }
        for layer in layers {
            try layer.experts!.validateExpertSharding(size: size)
        }
        for layer in layers {
            try layer.experts!.shardExperts(group: group)
            layer.rankGroup = group
        }
    }
}

extension HyV4FlashModel: CheckedGenerationModel {
    /// Direct callers of the nonthrowing forward must discard output on a read failure.
    public var generationFailure: (any Error)? {
        if expertPages?.readFailed == true {
            return HyV4FlashError("Cannot read the routed experts. Reload the checkpoint.")
        }
        return model.tables.values.contains(where: { $0.readFailed })
            ? HyV4FlashError("Cannot read the Engram table. Reload the checkpoint.") : nil
    }

    package func validateGenerationCache(_ cache: [KVCache], configuration: KVCacheConfiguration?)
        throws
    {
        try validateConfiguration(configuration)
        guard cache.count == model.layers.count else {
            throw HyV4FlashError("Expected one cache per layer")
        }
        for (index, kind) in model.args.layerTypes.enumerated() {
            switch kind {
            case .sliding:
                guard let window = cache[index] as? RotatingKVCache,
                    window.maxSize == model.args.slidingWindow
                else {
                    throw HyV4FlashError("Invalid sliding cache at layer \(index)")
                }
            case .sparse:
                let count = index == 0 && !model.args.engramLayerIds.isEmpty ? 3 : 2
                guard let list = cache[index] as? CacheList, list.children.count == count,
                    list.children.allSatisfy({ $0 is KVCacheSimple })
                else {
                    throw HyV4FlashError("Invalid sparse cache at layer \(index)")
                }
            }
        }
        guard model.tables.count == model.args.engramLayerIds.count else {
            throw HyV4FlashError("Load the Engram tables before generation")
        }
        try checkGeneration()
    }
}
