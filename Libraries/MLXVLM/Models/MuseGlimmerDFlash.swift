// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Muse-Glimmer 1.5 assistant. Reference: mlx-vlm PR 3022,
// mlx_vlm/speculative/drafters/dflash2 (fe418e09).
public struct MuseGlimmerDFlashConfiguration: Decodable, Sendable {
    public struct Draft: Decodable, Sendable {
        public let targetLayerIds: [Int]
        public let blockSize, maskTokenId, convKernelSize, convGroupSize, selectorRank,
            selectorTopK: Int
    }
    struct Rope: Decodable, Sendable {
        let ropeTheta: Float
        let ropeType: String
    }
    fileprivate static let supportedArchitectures = ["DFlash2DraftModel"]
    let architectures, layerTypes: [String]
    let ropeParameters: Rope
    let isCausal, attentionBias: Bool
    let hiddenAct: String
    let rmsNormEps: Float
    public let hiddenSize, intermediateSize, numHiddenLayers, numAttentionHeads, numKeyValueHeads,
        headDim: Int
    public let vocabSize, numTargetLayers, maxPositionEmbeddings, slidingWindow: Int
    public let dflashConfig: Draft

    public static func parse(_ data: Data) throws -> Self {
        let decoder = JSONDecoder.json5()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let c = try decoder.decode(Self.self, from: data)
        let d = c.dflashConfig
        let ids = d.targetLayerIds
        guard c.architectures == supportedArchitectures, !c.isCausal, !c.attentionBias,
            c.hiddenAct == "silu", c.ropeParameters.ropeType == "default",
            c.ropeParameters.ropeTheta > 0, c.rmsNormEps > 0,
            (1 ... 128).contains(c.numHiddenLayers), c.layerTypes.count == c.numHiddenLayers,
            c.layerTypes.allSatisfy({ $0 == "sliding_attention" }),
            (2 ... 65536).contains(c.slidingWindow), c.maxPositionEmbeddings >= c.slidingWindow,
            (1 ... 65536).contains(c.hiddenSize), (1 ... 262144).contains(c.intermediateSize),
            (1 ... 512).contains(c.numAttentionHeads), c.numKeyValueHeads > 0,
            c.numAttentionHeads.isMultiple(of: c.numKeyValueHeads),
            (2 ... 512).contains(c.headDim), c.headDim.isMultiple(of: 2),
            (1 ... 1_048_576).contains(c.vocabSize), (0 ..< c.vocabSize).contains(d.maskTokenId),
            (2 ... 32).contains(d.blockSize), (1 ... d.blockSize).contains(d.convKernelSize),
            d.convGroupSize > 0, c.hiddenSize.isMultiple(of: d.convGroupSize),
            (1 ... c.vocabSize).contains(d.selectorTopK),
            (1 ... c.hiddenSize).contains(d.selectorRank),
            !ids.isEmpty, ids.count <= 128, ids == Set(ids).sorted(),
            ids[0] >= 0, ids[ids.count - 1] < c.numTargetLayers
        else {
            throw ModelFactoryError.invalidConfiguration("Unsupported Muse DFlash-2 configuration")
        }
        return c
    }

    public func matches(_ text: MuseGlimmerTextConfiguration) -> Bool {
        text.hiddenLayers == numTargetLayers && text.hiddenSize == hiddenSize
            && text.vocabularySize == vocabSize
            && text.maxPositionEmbeddings == maxPositionEmbeddings
            && text.slidingWindow == slidingWindow
    }
}

private typealias Config = MuseGlimmerDFlashConfiguration

/// Both convolution stages derive their dynamic weights from the same normalized input.
private final class DynamicConv: Module {
    @ParameterInfo(key: "base_kernel") var base: MLXArray
    @ModuleInfo(key: "kernel_projection") var projection: Linear
    let kernel, group, groups: Int

    init(_ c: Config) {
        kernel = c.dflashConfig.convKernelSize
        group = c.dflashConfig.convGroupSize
        groups = c.hiddenSize / group
        _base.wrappedValue = MLXArray.zeros([2, kernel, c.hiddenSize])
        _projection.wrappedValue = Linear(c.hiddenSize, 2 * kernel * groups, bias: false)
        super.init()
    }

    func callAsFunction(_ input: MLXArray, transform: (MLXArray) -> MLXArray) -> MLXArray {
        let b = input.dim(0)
        let n = input.dim(1)
        let dynamic = projection(input).reshaped(b, n, 2, kernel, groups)
        func convolve(_ x: MLXArray, stage: Int) -> MLXArray {
            let blocks = x.reshaped(b, n, groups, group)
            var y = MLXArray.zeros(like: blocks)
            for i in 0 ..< min(kernel, n) {
                let values =
                    i == 0
                    ? blocks
                    : concatenated(
                        [
                            MLXArray.zeros(like: blocks[0..., ..<i]), blocks[0..., ..<(n - i)],
                        ], axis: 1)
                let fixed = base[stage, i].reshaped(1, 1, groups, group).asType(x.dtype)
                let delta = dynamic[0..., 0..., stage, i, 0...].expandedDimensions(axis: -1)
                y = y + (fixed + delta) * values
            }
            return y.reshaped(x.shape)
        }
        return convolve(transform(convolve(input, stage: 0)), stage: 1)
    }
}

private final class DraftAttention: Module {
    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "o_proj") var output: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
    let rope: RoPE
    let heads, kvHeads, dim: Int
    let scale: Float

    init(_ c: Config) {
        heads = c.numAttentionHeads
        kvHeads = c.numKeyValueHeads
        dim = c.headDim
        scale = pow(Float(dim), -0.5)
        rope = RoPE(dimensions: dim, base: c.ropeParameters.ropeTheta)
        _query.wrappedValue = Linear(c.hiddenSize, heads * dim, bias: false)
        _key.wrappedValue = Linear(c.hiddenSize, kvHeads * dim, bias: false)
        _value.wrappedValue = Linear(c.hiddenSize, kvHeads * dim, bias: false)
        _output.wrappedValue = Linear(heads * dim, c.hiddenSize, bias: false)
        _queryNorm.wrappedValue = RMSNorm(dimensions: dim, eps: c.rmsNormEps)
        _keyNorm.wrappedValue = RMSNorm(dimensions: dim, eps: c.rmsNormEps)
        super.init()
    }

    func project(_ x: MLXArray, position: Int) -> [MLXArray] {
        let shape = [x.dim(0), x.dim(1), kvHeads, dim]
        let k = keyNorm(key(x).reshaped(shape)).transposed(0, 2, 1, 3)
        return [rope(k, offset: position), value(x).reshaped(shape).transposed(0, 2, 1, 3)]
    }

    func callAsFunction(_ x: MLXArray, position: Int, cache: KVCache) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        let q = queryNorm(query(x).reshaped(b, n, heads, dim)).transposed(0, 2, 1, 3)
        // Proposal positions see one another. Only verified context lives in the cache.
        let proposal = project(x, position: position)
        let context = cache.state
        let y = MLXFast.scaledDotProductAttention(
            queries: rope(q, offset: position),
            keys: concatenated([context[0], proposal[0]], axis: 2),
            values: concatenated([context[1], proposal[1]], axis: 2),
            scale: scale, mask: .none)
        return output(y.transposed(0, 2, 1, 3).reshaped(b, n, -1))
    }

    func grouped(_ x: MLXArray, positions: MLXArray, caches: [KVCache]) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        let q = queryNorm(query(x).reshaped(b, n, heads, dim)).transposed(0, 2, 1, 3)
        let k = keyNorm(key(x).reshaped(b, n, kvHeads, dim)).transposed(0, 2, 1, 3)
        let v = value(x).reshaped(b, n, kvHeads, dim).transposed(0, 2, 1, 3)
        let contexts = caches.map { $0.state }
        let longest = contexts.map { $0[0].dim(2) }.max()!
        let pads = contexts.map { longest - $0[0].dim(2) }
        func joined(_ slot: Int, _ proposal: MLXArray) -> MLXArray {
            let pieces = zip(contexts, pads).map { state, pad in
                let t = state[slot]
                guard pad > 0 else { return t }
                return concatenated(
                    [MLXArray.zeros([1, kvHeads, pad, dim], dtype: t.dtype), t], axis: 2)
            }
            return concatenated([concatenated(pieces), proposal], axis: 2)
        }
        // Draft positions are bidirectional. Only the padded history is invisible.
        let y = MLXFast.scaledDotProductAttention(
            queries: rope(q, offset: positions), keys: joined(0, rope(k, offset: positions)),
            values: joined(1, v), scale: scale, leftPadding: MLXArray(pads.map(Int32.init)))
        return output(y.transposed(0, 2, 1, 3).reshaped(b, n, -1))
    }
}

private final class DraftMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(_ c: Config) {
        _gate.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _up.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _down.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { down(compiledSiluProduct(gate(x), up(x))) }
}

private final class DraftLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: DraftAttention
    @ModuleInfo(key: "attention_conv") var attentionConv: DynamicConv
    @ModuleInfo(key: "mlp_conv") var mlpConv: DynamicConv
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    let mlp: DraftMLP

    init(_ c: Config) {
        _attention.wrappedValue = DraftAttention(c)
        _attentionConv.wrappedValue = DynamicConv(c)
        _mlpConv.wrappedValue = DynamicConv(c)
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        mlp = DraftMLP(c)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, position: Int, cache: KVCache) -> MLXArray {
        let h = x + attentionConv(inputNorm(x)) { attention($0, position: position, cache: cache) }
        return h + mlpConv(postNorm(h)) { mlp($0) }
    }
}

private final class CandidateSelector: Module {
    @ModuleInfo(key: "hidden_projection") var projection: Linear
    @ModuleInfo(key: "predecessor_codebook") var predecessor: Embedding
    @ModuleInfo(key: "successor_codebook") var successor: Embedding
    let topK: Int

    init(_ c: Config) {
        let rank = c.dflashConfig.selectorRank
        topK = c.dflashConfig.selectorTopK
        _projection.wrappedValue = Linear(c.hiddenSize, rank, bias: false)
        _predecessor.wrappedValue = Embedding(embeddingCount: c.vocabSize, dimensions: rank)
        _successor.wrappedValue = Embedding(embeddingCount: c.vocabSize, dimensions: rank)
        super.init()
    }

    /// Each row follows its best path, or draws one when its sampler records proposals.
    func callAsFunction(
        _ hidden: MLXArray, logits: MLXArray, anchor: MLXArray, samplers: [any LogitSampler]
    ) -> MLXArray {
        let drawing = samplers.map { $0 as? DraftProposalSampler }
        let start = logits.dim(-1) - topK
        let candidates = argPartition(logits, kth: start, axis: -1)[.ellipsis, start...]
        let unary = takeAlong(logits, candidates, axis: -1)
        let projected = projection(hidden)
        var previous = anchor.reshaped(-1)
        var path = [MLXArray]()
        for i in 0 ..< hidden.dim(1) {
            let ids = candidates[0..., i]
            let weights = (predecessor(previous) * projected[0..., i]).expandedDimensions(axis: 1)
            let scores = unary[0..., i] + (weights * successor(ids)).sum(axis: -1)
            var next = takeAlong(ids, argMax(scores, axis: -1, keepDims: true), axis: -1)
            if drawing.contains(where: { $0 != nil }) {
                next = concatenated(
                    drawing.enumerated().map { row, sampler in
                        let range = row ..< row + 1
                        return sampler?.sample(
                            candidates: ids[range], scores: scores[range],
                            vocabularySize: logits.dim(-1)) ?? next[range]
                    })
            }
            previous = next.reshaped(-1)
            path.append(previous)
        }
        return stacked(path, axis: 1).asType(anchor.dtype)
    }
}

public final class MuseGlimmerDFlashDraftModel: Module, GroupedWindowDraft, WindowedEditDrafter {
    package var maximumLookupWidth: Int { config.dflashConfig.blockSize }
    public let config: MuseGlimmerDFlashConfiguration
    @ModuleInfo var fc: Linear
    @ModuleInfo(key: "hidden_norm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "candidate_selector") private var selector: CandidateSelector
    private let layers: [DraftLayer]
    let norm: RMSNorm

    public init(configuration data: Data) throws {
        let c = try MuseGlimmerDFlashConfiguration.parse(data)
        config = c
        _fc.wrappedValue = Linear(
            c.hiddenSize * c.dflashConfig.targetLayerIds.count, c.hiddenSize, bias: false)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _selector.wrappedValue = CandidateSelector(c)
        layers = (0 ..< c.numHiddenLayers).map { _ in DraftLayer(c) }
        norm = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        super.init()
    }

    public var maximumBlockSize: Int? { config.dflashConfig.blockSize }
    public var targetLayerIds: [Int]? { config.dflashConfig.targetLayerIds }
    public var requiresSharedTargetKV: Bool { false }
    public var requiresPromptPrefill: Bool { true }
    package var promptWindowSize: Int { config.slidingWindow - 1 }

    public func validateCompatibility(with target: any LanguageModel) throws {
        guard let muse = target as? MuseGlimmer, config.matches(muse.config.textConfiguration)
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Muse DFlash-2",
                expected: "a matching Muse-Glimmer 1.5 decoder",
                actual: String(describing: type(of: target)))
        }
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = sanitize(weights: checkpoint.weights)
        checkpoint = checkpoint.convertingPackedQ4()
        // Match the target's float16, because a mix with bfloat16 computes in float32.
        checkpoint.weights = checkpoint.weights.mapValues {
            $0.dtype == .bfloat16 ? $0.asType(.float16) : $0
        }
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (name, value) in weights {
            var key = name.hasPrefix("model.") ? String(name.dropFirst(6)) : name
            if key == "candidate_selector.predecessor_codebook"
                || key == "candidate_selector.successor_codebook"
            {
                key += ".weight"
            }
            result[key] = value
        }
        return result
    }

    public func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: layers.map { _ in KVCacheSimple() })
    }

    /// Position counts the entire stream even as the window drops older rows.
    private func append(_ hidden: MLXArray, end: Int, state: inout MTPDrafterState) {
        let length = min(hidden.dim(1), promptWindowSize)
        let context = hiddenNorm(fc(hidden[0..., (hidden.dim(1) - length)..., 0...]))
        for (index, layer) in layers.enumerated() {
            let cache = state.cache[index]
            let projected = layer.attention.project(context, position: end - length)
            let previous = cache.state
            let skip = max(0, cache.offset + length - promptWindowSize)
            if previous.isEmpty || length == promptWindowSize {
                state.cache[index].state = projected
            } else {
                state.cache[index].state = zip(previous, projected).map { old, new in
                    concatenated([old[0..., 0..., skip..., 0...], new], axis: 2)
                }
            }
        }
        state.nextPosition = end
    }

    public func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray,
        targetHidden: MLXArray, firstBonus: MLXArray, positionDeltas: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        append(targetHidden, end: promptTokens.size, state: &state)
    }

    public func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray,
        draftTokens: MLXArray, acceptedCount: Int, finalToken: MLXArray,
        positionDeltas: MLXArray?, state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        let committed = acceptedCount + 1
        append(
            targetHidden[0..., ..<committed, 0...], end: state.nextPosition + committed,
            state: &state)
    }

    /// The anchor followed by the masks of the whole trained block. Its positions see one another,
    /// so a narrower block would change every proposal. A shorter round scores fewer positions.
    private func maskedBlock(_ anchor: MLXArray) -> MLXArray {
        let masks = MLXArray.full(
            [anchor.dim(0), config.dflashConfig.blockSize - 1],
            values: MLXArray(config.dflashConfig.maskTokenId).asType(anchor.dtype))
        return concatenated([anchor, masks], axis: 1)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        append(lastHidden, end: queryOffset, state: &state)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden,
            sharedKV: sharedKV, positionDeltas: positionDeltas, queryOffset: queryOffset,
            blockSize: blockSize, state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        guard let muse = target as? MuseGlimmer else {
            preconditionFailure("Expected Muse-Glimmer")
        }
        let anchor = lastToken.reshaped(-1, 1)
        var x = muse.draftEmbedding(maskedBlock(anchor))
        for (layer, cache) in zip(layers, state.cache) {
            x = layer(x, position: state.nextPosition, cache: cache)
        }
        let hidden = norm(x)[0..., 1 ..< blockSize, 0...]
        return selector(
            hidden, logits: muse.draftLogits(hidden), anchor: anchor, samplers: [sampler])
    }

    package func canGroup(target: any LanguageModel) -> Bool {
        guard let muse = target as? MuseGlimmer else { return false }
        return muse.kvHeads.allSatisfy { $0 == muse.config.textConfiguration.kvHeads }
    }

    package func draftRows(
        target: any LanguageModel, anchors: MLXArray, states: [MTPDrafterState], blockSize: Int,
        samplers: [any LogitSampler]
    ) -> MLXArray {
        guard let muse = target as? MuseGlimmer else {
            preconditionFailure("Expected Muse-Glimmer")
        }
        let positions = MLXArray(states.map { Int32($0.nextPosition) })
        var x = muse.draftEmbedding(maskedBlock(anchors))
        for (i, layer) in layers.enumerated() {
            let caches = states.map { $0.cache[i] }
            let h =
                x
                + layer.attentionConv(layer.inputNorm(x)) {
                    layer.attention.grouped($0, positions: positions, caches: caches)
                }
            x = h + layer.mlpConv(layer.postNorm(h)) { layer.mlp($0) }
        }
        let hidden = norm(x)[0..., 1 ..< blockSize, 0...]
        return selector(
            hidden, logits: muse.draftLogits(hidden), anchor: anchors, samplers: samplers)
    }
}

public enum MuseGlimmerDFlashRegistration {
    public static func register() async {
        await register(in: MTPDrafterTypeRegistry.shared)
    }

    package static func register(in registry: ModelTypeRegistry<any MTPDrafterModel>) async {
        // LFM2 DSpark also uses qwen3. Select the architecture before decoding
        // fields specific to the Muse assistant.
        await registry.registerModelType(
            "qwen3",
            matches: { data in
                let object =
                    try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)
                    as? [String: Any]
                return object?["architectures"] as? [String] == Config.supportedArchitectures
            },
            creator: { data in try MuseGlimmerDFlashDraftModel(configuration: data) })
    }
}
