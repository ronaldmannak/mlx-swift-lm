// Copyright © 2026 Apple Inc.
//
// Qwen4 MoE with image and video input: the Qwen4Exp language model (MLXLMCommon
// `Models/Qwen4Exp.swift`) with the Qwen3.5 vision tower, as in transformers'
// `Qwen4ExpForConditionalGeneration` and ml-explore/mlx-lm#2141 (9e1accb7).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4MoEConfiguration: Decodable, Sendable {
    let text: Qwen4ExpConfiguration
    let vision: Qwen3VLConfiguration.VisionConfiguration
    var imageTokenId: Int { text.imageTokenId }
    let videoTokenId: Int
    let visionStartTokenId: Int

    enum CodingKeys: String, CodingKey {
        case vision = "vision_config"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try Qwen4ExpConfiguration(from: decoder)
        vision = try c.decode(Qwen3VLConfiguration.VisionConfiguration.self, forKey: .vision)
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId =
            try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
    }
}

extension Qwen4MoEConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try text.validateModelConfiguration()
        let vocabulary = text.text.vocabularySize
        guard vision.outHiddenSize == text.text.hiddenSize,
            vision.deepstackVisualIndexes.isEmpty,
            [imageTokenId, videoTokenId, visionStartTokenId].allSatisfy({
                (0 ..< vocabulary).contains($0)
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: the vision tower must output hidden_size rows without deepstack "
                    + "features, and the media tokens must be in the vocabulary")
        }
    }
}

/// The vision tower at the path it has in ``Qwen4MoE`` when it loads separately.
private final class Qwen4MoEVision: Module {
    @ModuleInfo(key: "vision_tower") var model: Qwen3VLVision.VisionModel

    init(_ config: Qwen4MoEConfiguration) {
        _model.wrappedValue = Qwen3VLVision.VisionModel(config.vision)
        super.init()
    }
}

extension Qwen4MoE: Qwen4GroupedPrefillModel {
    package func acceptsGroupedText(_ tokens: [Int]) -> Bool {
        !tokens.contains { $0 == config.imageTokenId || $0 == config.videoTokenId }
    }

    package var qwen4Backbone: Qwen4ExpModelInner { model }
}

public final class Qwen4MoE: Module, VLMModel, KVCacheDimensionProvider, Qwen4ChunkedPrefill {
    @ModuleInfo(key: "vision_tower") private var visionModel: Qwen3VLVision.VisionModel?
    @ModuleInfo(key: "model") var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    let config: Qwen4MoEConfiguration
    private let onDemandVision: OnDemandComponent<Qwen4MoEVision>
    private let expertNamespaces: [String]

    public let vocabularySize: Int
    public let kvHeads: [Int]

    public convenience init(_ config: Qwen4MoEConfiguration) {
        self.init(config, pages: nil)
    }

    package init(_ config: Qwen4MoEConfiguration, pages: Qwen4ExpertPages?) {
        self.config = config
        expertNamespaces = pages?.namespaces ?? []
        let text = config.text.text
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _visionModel.wrappedValue = Qwen3VLVision.VisionModel(config.vision)
        _model.wrappedValue = Qwen4ExpModelInner(text, pages: pages)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        onDemandVision = OnDemandComponent(.vision) { Qwen4MoEVision(config) }
        super.init()
    }

    public var loraLayers: [Module] { model.decoderLayers }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys
    /// and positions. Linear layers keep the deltanet and n-gram states.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try model.prepareFusedProjections()
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Text continues one past the last position the cache keeps, so decoding needs no state.
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs.ndim == 1 ? expandedDimensions(inputs, axis: 0) : inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let tokens = input.tokens
        let hidden = model(
            tokens.ndim == 1 ? expandedDimensions(tokens, axis: 0) : tokens, cache: cache)
        let projection: Module = lmHead ?? model.embedTokens
        return .init(
            logits: logits(quantizedVocabularyProjectionInput(hidden, projection: projection)))
    }

    private func vision() throws -> Qwen3VLVision.VisionModel {
        if let visionModel { return visionModel }
        return try onDemandVision.load().model
    }

    private func mediaFeatures(pixels: MLXArray, frames: [THW], count: Int, dtype: DType) throws
        -> MLXArray
    {
        let vision = try vision()
        let (features, _) = vision(
            pixels.asType(vision.patchEmbed.proj.weight.dtype), gridTHW: frames)
        guard count == features.dim(0) else {
            throw VLMError.processing(
                "Qwen4 MoE prompt has \(count) media tokens for \(features.dim(0)) media features")
        }
        return features.asType(dtype)
    }

    private func mediaPositions(_ input: LMInput, tokens: MLXArray, offset: Int) -> MLXArray {
        let (positionIds, _) = Qwen3VLLanguage.getRopeIndex(
            inputIds: tokens,
            imageGridTHW: input.image?.frames,
            videoGridTHW: input.video?.frames,
            spatialMergeSize: config.vision.spatialMergeSize,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            visionStartTokenId: config.visionStartTokenId,
            positionOffset: offset)
        return positionIds.transposed(1, 2, 0)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        try prepare(input, cache: cache, state: state, prefill: prefill, didPrefill: { _ in })
    }

    package func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters,
        didPrefill: (Int) -> Void
    ) throws -> PrepareResult {
        guard input.audio == nil else {
            throw VLMError.processing("Qwen4 MoE does not support audio input")
        }
        guard input.image != nil || input.video != nil else {
            let tokens = input.text.tokens
            if any((tokens .== config.imageTokenId) .|| (tokens .== config.videoTokenId))
                .item(Bool.self)
            {
                throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
            }
            // The iterator adds the batch axis to the tokens a text prompt leaves to it.
            var text = input.text
            if text.tokens.ndim == 2, text.tokens.dim(0) == 1 {
                text = LMInput.Text(tokens: text.tokens[0], mask: text.mask?[0])
            }
            return try prepareText(
                text, cache: cache, state: state, prefill: prefill, didPrefill: didPrefill)
        }

        let tokens =
            input.text.tokens.ndim == 1
            ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        guard tokens.dim(0) == 1, tokens.dim(1) > 0, input.text.masksNothing else {
            throw VLMError.processing("Qwen4 MoE takes one unpadded prompt with images or video")
        }

        // Each image and video row replaces one of its placeholder tokens, in order.
        let ids = tokens.asArray(Int.self)
        let embeddings = model.embedTokens(tokens)
        func insert(pixels: MLXArray?, frames: [THW]?, token: Int) throws {
            let indices = ids.indices.filter { ids[$0] == token }
            guard let pixels, let frames else {
                guard indices.isEmpty else {
                    throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
                }
                return
            }
            embeddings[0, MLXArray(indices), 0...] = try mediaFeatures(
                pixels: pixels, frames: frames, count: indices.count, dtype: embeddings.dtype)
        }
        try insert(
            pixels: input.image?.pixels, frames: input.image?.frames, token: config.imageTokenId)
        try insert(
            pixels: input.video?.pixels, frames: input.video?.frames, token: config.videoTokenId)

        // The (t, h, w) positions of the prompt, after the ones the cache holds.
        let positions = mediaPositions(
            input, tokens: tokens, offset: cache.isEmpty ? 0 : model.nextPosition(cache: cache))

        let cache = cache.isEmpty ? nil : cache
        func forward(_ range: Range<Int>) -> MLXArray {
            model(
                tokens[0..., range], embeddings: embeddings[0..., range, 0...], cache: cache,
                positions: positions[0..., range, 0...])
        }
        // Without a cache, chunks would not see each other: one forward takes the prompt.
        let total = tokens.dim(1)
        var consumed = 0
        if let cache {
            consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                _ = forward(range)
                asyncEval(cache)
            }
            if consumed > 0 {
                eval(cache)
            }
        }
        let hidden = forward(consumed ..< total)
        let projection: Module = lmHead ?? model.embedTokens
        let logits = logits(quantizedVocabularyProjectionInput(hidden, projection: projection))
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits[0..., (-1)..., 0...]))
    }

    /// A text prompt, in chunks as an `LLMModel` prefills it.
    private func prepareText(
        _ text: LMInput.Text, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters, didPrefill: (Int) -> Void
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize()
        let total = text.tokens.size
        let continued = Qwen4SharedPrefix.remainingChunks(
            cache: cache, total: total, prefill: prefill)
        guard !cache.isEmpty, total > stepSize || continued != nil else { return .tokens(text) }

        var processed = 0
        try withPreparedCache(cache, lengths: text.sequenceLengths) {
            var state = state
            let ranges =
                continued
                ?? prefill.chunkRanges(
                    total: total, reserving: prefill.chunking == .remainder ? stepSize : 1)
            processed = try prefill.forEachChunk(in: ranges, total: total) { range in
                let output = self(
                    text[.newAxis, range], cache: cache.isEmpty ? nil : cache, state: state)
                state = output.state
                asyncEval(cache)
                didPrefill(range.upperBound)
            }
            if processed > 0 {
                eval(cache)
            }
        }
        return .tokens(text[processed...])
    }

    public var excludedCheckpointNamespaces: [String] { ["mtp", "model.mtp"] + expertNamespaces }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try model.prepareCheckpoint(checkpoint, vision: true)
        // mlx-lm stores the Conv3d patch embedding as a Linear over (C, T, H, W).
        let patch = "vision_tower.patch_embed.proj.weight"
        if let weight = checkpoint.weights[patch], weight.ndim == 2 {
            let v = config.vision
            checkpoint.weights[patch] = weight.reshaped(
                weight.dim(0), v.inChannels, v.temporalPatchSize, v.patchSize, v.patchSize)
        }
        checkpoint.weights = Qwen3VLVision.VisionModel.sanitize(
            weights: checkpoint.weights, config: config.vision)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }
}

extension Qwen4MoEConfiguration {
    /// ESTIMATE, not measured: replace with the encoder's peak on the longest clips.
    private static let visionBlocksInFlight = 2

    /// The tower takes all images in one pass, and all video in another.
    func encodingBytes(images: [THW], video: [THW]) -> Int {
        let patches = [images, video].map { $0.reduce(0) { $0 + $1.product } }
        return visionPassBytes(
            patches: max(patches[0], patches[1]), hidden: vision.hiddenSize,
            intermediate: vision.intermediateSize, blocksInFlight: Self.visionBlocksInFlight)
    }
}

extension Qwen4MoE: TensorParallelImageEncoder {
    public func encodingBytes(images: [THW], video: [THW]) -> Int {
        config.encodingBytes(images: images, video: video)
    }

    public var imageFeatureWidth: Int { config.text.text.hiddenSize }
    public var imagePositionWidth: Int { 3 }
    public var imagePlaceholderID: Int { config.imageTokenId }
    public var videoPlaceholderID: Int? { config.videoTokenId }

    public func shard(group: MLXDistributed.Group) throws {
        try validateShardable(self)
        try model.shardExperts(group: group)
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        let text = input.text
        let tokens = text.tokens.ndim == 1 ? text.tokens.expandedDimensions(axis: 0) : text.tokens
        guard input.audio == nil, input.image != nil || input.video != nil,
            input.image?.frames?.allSatisfy({ $0.t == 1 }) ?? true,
            tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) > 0, text.masksNothing
        else {
            throw VLMError.processing("Qwen4 MoE takes one unpadded prompt with images or video")
        }
        let ids = tokens.asArray(Int.self)
        let dtype = model.embedTokens(tokens[0..., ..<1]).dtype
        let media = try [
            (input.image?.pixels, input.image?.frames, config.imageTokenId),
            (input.video?.pixels, input.video?.frames, config.videoTokenId),
        ].compactMap { pixels, frames, token -> TensorParallelImageInput? in
            let indices = ids.indices.filter { ids[$0] == token }
            guard let pixels else {
                guard indices.isEmpty else {
                    throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
                }
                return nil
            }
            let frames = frames ?? []
            try validateMedia(pixels: pixels, frames: frames, indices: indices)
            let features = try mediaFeatures(
                pixels: pixels, frames: frames, count: indices.count, dtype: dtype)
            return .init(features: features, indices: indices, positions: nil)
        }
        let positions = mediaPositions(input, tokens: tokens, offset: 0)
        return .merging(media, positions: positions[0].asType(.int32))
    }

    /// Each image, and each temporal group of a video, takes one contiguous run of placeholders
    /// when the rotary positions are computed.
    private func validateMedia(pixels: MLXArray, frames: [THW], indices: [Int]) throws {
        let vision = config.vision
        let merge = vision.spatialMergeSize
        let patchWidth =
            vision.inChannels * vision.temporalPatchSize * vision.patchSize * vision.patchSize
        guard merge > 0, patchWidth > 0 else {
            throw VLMError.processing("Qwen4 MoE requires positive patch and merge sizes")
        }
        guard !frames.isEmpty, frames.allSatisfy({ $0.t > 0 && $0.h > 0 && $0.w > 0 }) else {
            throw VLMError.processing("Qwen4 MoE media needs a patch grid")
        }
        var patches = 0
        var row = 0
        for frame in QwenVL.temporalGroups(frames) {
            guard frame.h.isMultiple(of: merge), frame.w.isMultiple(of: merge),
                frame.h <= (pixels.size / patchWidth - patches) / frame.w
            else { throw VLMError.processing("Qwen4 MoE media grid does not match its patches") }
            patches += frame.h * frame.w
            let count = (frame.h / merge) * (frame.w / merge)
            guard count <= indices.count - row,
                indices[row + count - 1] == indices[row] + count - 1
            else { throw VLMError.processing("Qwen4 MoE placeholders do not match the media grid") }
            row += count
        }
        guard patches * patchWidth == pixels.size, row == indices.count else {
            throw VLMError.processing("Qwen4 MoE media grids do not cover the prompt and pixels")
        }
    }

    public func imageLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        logits(model.imageHiddenStates(tokens: tokens, input: input, cache: cache))
    }
}

extension Qwen4MoE: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen4ExpModelInner.components
    }

    public var onDemandComponents: [AnyOnDemandComponent] { [onDemandVision] }
}

extension Qwen4MoE: PreparedInputSplitting {
    /// The vision tower is the Qwen3-VL one, which keeps each image to itself, so the
    /// split is the Qwen VL one over the placeholders the feature merge replaces.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: config.vision.spatialMergeSize)
    }
}

// MARK: - Chat conventions

// The template prompts Qwen3-Coder XML calls inside `<think>` turns. No hard-budget
// transition has been measured for this model.
extension Qwen4MoE {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}
