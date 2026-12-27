// LFM3-VL architecture from LiquidAI/LFM3-VL-2B.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LFM3VLConfiguration: Decodable, Sendable {
    let text: LFM3Configuration
    let vision: LFM3VisionConfiguration
    let imageToken: Int
    let videoToken: Int
    let downsample: Int
    let projectorSize: Int
    let projectorBias: Bool
    let projectorEps: Float

    enum CodingKeys: String, CodingKey {
        case text = "text_config"
        case vision = "vision_config"
        case imageToken = "image_token_id"
        case videoToken = "video_token_id"
        case downsample = "downsample_factor"
        case projectorSize = "projector_hidden_size"
        case projectorBias = "projector_bias"
        case projectorEps = "projector_layer_norm_eps"
        case activation = "projector_hidden_act"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try c.decode(LFM3Configuration.self, forKey: .text)
        vision = try c.decode(LFM3VisionConfiguration.self, forKey: .vision)
        imageToken = try c.decode(Int.self, forKey: .imageToken)
        videoToken = try c.decode(Int.self, forKey: .videoToken)
        downsample = try c.decode(Int.self, forKey: .downsample)
        projectorSize = try c.decode(Int.self, forKey: .projectorSize)
        projectorBias = try c.decode(Bool.self, forKey: .projectorBias)
        projectorEps = try c.decode(Float.self, forKey: .projectorEps)
        let activation = try c.decode(String.self, forKey: .activation)
        guard activation == "gelu", downsample == vision.mergeSize,
            downsample <= Int.max / downsample / vision.hiddenSize,
            projectorSize > 0, projectorEps.isFinite, projectorEps > 0,
            imageToken >= 0, imageToken < text.vocabularySize,
            videoToken >= 0, videoToken < text.vocabularySize, imageToken != videoToken
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Invalid LFM3-VL projector or media token configuration")
        }
    }
}

final class LFM3VisionProjector: Module {
    @ModuleInfo(key: "layer_norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_1") var first: Linear
    @ModuleInfo(key: "linear_2") var second: Linear
    let inputSize: Int

    init(_ c: LFM3VLConfiguration) {
        inputSize = c.vision.hiddenSize * c.downsample * c.downsample
        _norm.wrappedValue = LayerNorm(dimensions: c.vision.hiddenSize, eps: c.projectorEps)
        _first.wrappedValue = Linear(inputSize, c.projectorSize, bias: c.projectorBias)
        _second.wrappedValue = Linear(c.projectorSize, c.text.hiddenSize, bias: c.projectorBias)
    }

    func callAsFunction(_ features: MLXArray) -> MLXArray {
        second(gelu(first(norm(features).reshaped(-1, inputSize))))
    }
}

final class LFM3VLLanguageModel: Module {
    let model: LFM3ModelInner
    @ModuleInfo(key: "lm_head") var head: Linear?

    init(_ c: LFM3Configuration) {
        model = LFM3ModelInner(c)
        if !c.tieWordEmbeddings {
            _head.wrappedValue = Linear(c.hiddenSize, c.vocabularySize, bias: false)
        }
    }

    func logits(_ hidden: MLXArray) -> MLXArray {
        model.projectLogits(hidden, lmHead: head)
    }
}

final class LFM3VLVision: Module {
    @ModuleInfo(key: "vision_tower") var tower: LFM3VisionModel
    @ModuleInfo(key: "multi_modal_projector") var projector: LFM3VisionProjector

    init(_ config: LFM3VLConfiguration) {
        _tower.wrappedValue = LFM3VisionModel(config.vision)
        _projector.wrappedValue = LFM3VisionProjector(config)
    }
}

/// Each image or video prompt prefills its own cache before the iterator merges
/// rows. The shared text decoder gets rotary positions from each row's cache.
public final class LFM3VL: Module, BatchDecodableModel, KVCacheDimensionProvider, LoRAModel {
    let config: LFM3VLConfiguration
    @ModuleInfo(key: "language_model") var languageModel: LFM3VLLanguageModel
    @ModuleInfo(key: "vision_tower") private var vision: LFM3VisionModel?
    @ModuleInfo(key: "multi_modal_projector") private var projector: LFM3VisionProjector?
    private let onDemandVision: OnDemandComponent<LFM3VLVision>
    private let languageOnly: Bool
    private var shardCount: Int?

    public var vocabularySize: Int { config.text.vocabularySize }
    public var kvHeads: [Int] {
        let heads = config.text.kvHeads / (shardCount ?? 1)
        return config.text.layerTypes.map { $0 == .conv ? 0 : heads }
    }
    public var kvCacheStart: KVCacheStart { .deferred }
    public var loraLayers: [Module] { languageModel.model.layers }
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }

    public var excludedCheckpointNamespaces: [String] {
        guard languageOnly else { return [] }
        return ["vision_tower", "multi_modal_projector"].flatMap { [$0, "model." + $0] }
    }

    public convenience init(_ c: LFM3VLConfiguration) {
        self.init(c, languageOnly: false)
    }

    /// A member keeps the same BF16 decoder as the host and receives projected rows.
    public init(_ c: LFM3VLConfiguration, languageOnly: Bool) {
        config = c
        self.languageOnly = languageOnly
        _languageModel.wrappedValue = LFM3VLLanguageModel(c.text)
        let stack = languageOnly ? nil : LFM3VLVision(c)
        _vision.wrappedValue = stack?.tower
        _projector.wrappedValue = stack?.projector
        onDemandVision = OnDemandComponent(.vision) { LFM3VLVision(c) }
    }

    public func validate(tokenizer: any Tokenizer) throws {
        try LFM3ModelInner.validate(tokenizer: tokenizer)
        for (token, id) in [("<|image|>", config.imageToken), ("<|video|>", config.videoToken)] {
            guard tokenizer.convertTokenToId(token) == id,
                tokenizer.encode(text: token, addSpecialTokens: false) == [id]
            else {
                throw VLMError.processing(
                    "LFM3-VL tokenizer does not match the configured media tokens")
            }
        }
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.model.newCache(parameters: parameters)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel.logits(languageModel.model(inputs, cache: cache))
    }

    /// Estimate vision workspace for one prompt, excluding the input pixel buffers.
    /// Both media streams can be live until the decoder consumes their embeddings.
    public func mediaWorkingBytes(_ input: LMInput) throws -> Int {
        let vision = config.vision
        var patches = 0
        for pixels in [input.image?.pixels, input.video?.pixels].compactMap({ $0 }) {
            guard pixels.ndim == 2, pixels.dim(1) == vision.patchDimension else {
                throw VLMError.imageProcessingFailure("Invalid LFM3 patch shape")
            }
            patches += pixels.dim(0)
        }
        return workspace(patches: patches)
    }

    private func workspace(patches: Int) -> Int {
        let vision = config.vision
        let rows = patches / vision.mergeSize / vision.mergeSize
        let tower = visionPassBytes(
            patches: 1, hidden: vision.hiddenSize, intermediate: vision.intermediateSize,
            blocksInFlight: vision.layerTypes.count)
        // Allow FP32 projector intermediates and two copies of the projected rows.
        let projection = (config.projectorSize + 2 * config.text.hiddenSize) * DType.float32.size
        guard patches <= Int.max / tower, rows <= (Int.max - patches * tower) / projection else {
            return Int.max
        }
        return patches * tower + rows * projection
    }

    private func prompt(_ input: LMInput) throws -> (tokens: MLXArray, ids: [Int]) {
        guard input.audio == nil else {
            throw VLMError.processing("LFM3-VL does not support audio input")
        }
        let tokens =
            input.text.tokens.ndim == 1
            ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        guard tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) > 0 else {
            throw VLMError.processing("LFM3-VL expects one nonempty prompt")
        }
        if let mask = input.text.mask {
            guard mask.shape == tokens.shape, all(mask .!= 0).item(Bool.self) else {
                throw VLMError.processing("LFM3-VL requires an unpadded prompt")
            }
        }
        let ids = tokens.asArray(Int.self)
        guard ids.allSatisfy({ $0 >= 0 && $0 < vocabularySize }) else {
            throw VLMError.processing("LFM3-VL token ID is outside the vocabulary")
        }
        return (tokens, ids)
    }

    private func patchCount(_ frames: [THW]) -> Int? {
        let merge = config.vision.mergeSize
        var total = 0
        for frame in frames {
            guard frame.t > 0, frame.h > 0, frame.w > 0,
                frame.h.isMultiple(of: merge), frame.w.isMultiple(of: merge),
                frame.t <= (Int(Int32.max) - total) / frame.h / frame.w
            else { return nil }
            total += frame.product
        }
        return total
    }

    private func projectedMedia(_ input: LMInput, ids: [Int], dtype: DType) throws
        -> TensorParallelImageInput?
    {
        // Validate both media streams before running either tower pass.
        var parts = [(pixels: MLXArray, frames: [THW], indices: [Int])]()
        func append(pixels: MLXArray?, frames: [THW]?, token: Int) throws {
            let indices = ids.indices.filter { ids[$0] == token }
            guard let pixels else {
                guard indices.isEmpty else {
                    throw VLMError.processing("Missing LFM3-VL media for placeholder tokens")
                }
                return
            }
            guard !languageOnly, let frames, let count = patchCount(frames), count > 0,
                pixels.shape == [count, config.vision.patchDimension],
                indices.count == count / config.downsample / config.downsample
            else {
                throw VLMError.processing("Invalid LFM3-VL media grid, patches or placeholders")
            }
            parts.append((pixels, frames, indices))
        }
        try append(
            pixels: input.image?.pixels, frames: input.image?.frames, token: config.imageToken)
        try append(
            pixels: input.video?.pixels, frames: input.video?.frames, token: config.videoToken)
        guard !parts.isEmpty else { return nil }
        let stack: (tower: LFM3VisionModel, projector: LFM3VisionProjector)
        if let vision, let projector {
            stack = (vision, projector)
        } else {
            let loaded = try onDemandVision.load()
            stack = (loaded.tower, loaded.projector)
        }
        let projected = try parts.map { part in
            let features = try stack.projector(stack.tower(part.pixels, frames: part.frames))
            return TensorParallelImageInput(
                features: features.asType(dtype), indices: part.indices, positions: nil)
        }
        return .merging(projected, positions: nil)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard cache.count == config.text.hiddenLayers else {
            throw VLMError.processing("LFM3-VL expects one cache per layer")
        }
        let (tokens, ids) = try prompt(input)
        let embeddings = languageModel.model.embed(tokens)
        try projectedMedia(input, ids: ids, dtype: embeddings.dtype)?.insert(into: embeddings)
        let total = tokens.dim(1)
        let consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
            let hidden = languageModel.model(
                embeddings: embeddings[0..., range, 0...], cache: cache)
            eval(hidden, cache)
        }
        let hidden = languageModel.model(
            embeddings: embeddings[0..., consumed..., 0...], cache: cache)
        let projection: Module = languageModel.head ?? languageModel.model.embedTokens
        let logits = languageModel.logits(
            quantizedVocabularyProjectionInput(hidden, projection: projection))[0..., (-1)..., 0...]
        prefill.progress?(total, total)
        return .logits(.init(logits: logits))
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try checkpoint.mapNames { name in
            var name = name.hasPrefix("model.") ? String(name.dropFirst(6)) : name
            if name.hasPrefix("language_model."), name != "language_model.model",
                name != "language_model.lm_head", !name.hasPrefix("language_model.model."),
                !name.hasPrefix("language_model.lm_head.")
            {
                name = "language_model.model." + name.dropFirst("language_model.".count)
            } else if name == "lm_head" || name.hasPrefix("lm_head.") {
                name = "language_model." + name
            }
            return name
        }
        checkpoint.weights = sanitize(weights: checkpoint.weights)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = weights
        if config.text.tieWordEmbeddings {
            for key in result.keys where key.hasPrefix("language_model.lm_head.") {
                result.removeValue(forKey: key)
            }
        }
        for (key, value) in result {
            if key.hasSuffix("conv.conv.weight"), value.ndim == 3, value.dim(1) == 1 {
                result[key] = value.transposed(0, 2, 1)
            } else if key.hasSuffix("spatial_conv.weight"), value.ndim == 4, value.dim(1) == 1 {
                result[key] = value.transposed(0, 2, 3, 1)
            }
        }
        return result
    }
}

extension LFM3VL: TensorParallelImageEncoder {
    public func shard(group: MLXDistributed.Group) throws {
        guard shardCount == nil else { throw TensorParallelError.alreadySharded }
        try validateShardable(self)
        let size = try group.size
        if !languageOnly {
            guard let vision, let projector,
                vision.parameters().flattened().allSatisfy({ $0.1.dtype == .bfloat16 }),
                projector.parameters().flattened().allSatisfy({ $0.1.dtype == .bfloat16 })
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "LFM3-VL sharding requires a resident BF16 vision tower and projector")
            }
        }
        try languageModel.model.shardText(group: group, forVision: true)
        shardCount = size
    }

    public var imageFeatureWidth: Int { config.text.hiddenSize }
    public var imagePositionWidth: Int { 0 }
    public var imagePlaceholderID: Int { config.imageToken }
    public var videoPlaceholderID: Int? { config.videoToken }

    public func encodingBytes(images: [THW], video: [THW]) -> Int {
        guard let stills = patchCount(images), let clips = patchCount(video) else {
            return Int.max
        }
        return workspace(patches: stills + clips)
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        let (tokens, ids) = try prompt(input)
        let dtype = languageModel.model.embed(tokens[0..., ..<1]).dtype
        guard let media = try projectedMedia(input, ids: ids, dtype: dtype) else {
            throw VLMError.processing("Expected an LFM3-VL image or video")
        }
        return media
    }

    public func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
    {
        let embeddings = languageModel.model.embed(tokens)
        input.insert(into: embeddings)
        let hidden = languageModel.model(embeddings: embeddings, cache: cache)
        return nextTokenVocabularyProjection(
            hidden, head: languageModel.head, embedding: languageModel.model.embedTokens)
    }
}

extension LFM3VL: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        languageOnly ? [:] : [.vision: .modules("vision_tower", "multi_modal_projector")]
    }

    public var onDemandComponents: [AnyOnDemandComponent] { languageOnly ? [] : [onDemandVision] }
}

extension LFM3VL: PreparedInputSplitting {

    /// Keep the images whose placeholders fall in the suffix. The vision tower encodes
    /// each frame on its own, so dropping cached images leaves the rest unchanged.
    /// Positions come from the cache offset, so the suffix continues where the cache ends.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageToken,
            videoTokenId: config.videoToken,
            mergeSize: config.vision.mergeSize)
    }
}
