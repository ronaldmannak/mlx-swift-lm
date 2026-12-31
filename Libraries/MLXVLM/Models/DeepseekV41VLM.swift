// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct DeepseekV41VLMConfiguration: Decodable, Sendable {
    let text: DeepseekV41Configuration
    let vision: DeepseekV41VisionConfiguration

    public init(from decoder: Decoder) throws {
        text = try DeepseekV41Configuration(from: decoder)
        vision = try DeepseekV41VisionConfiguration(from: decoder)
        guard vision.imageTokenId < text.vocabSize else {
            throw VLMError.processing("DeepSeek image token is outside the vocabulary")
        }
    }
}

extension DeepseekV41VisionConfiguration {
    func grid(_ frame: THW) -> (rows: Int, columns: Int) {
        (1 + (frame.h - 1) / downsampleRatio, 1 + (frame.w - 1) / downsampleRatio)
    }

    func tokenCount(_ frame: THW) -> Int {
        let (rows, columns) = grid(frame)
        return 2 + rows * (columns + 1)
    }
}

/// DeepSeek V4.1 runs each image independently and inserts its projected rows into the decoder.
public final class DeepseekV41VLM: Module, VLMModel, KVCacheDimensionProvider,
    CheckpointSidecarLoading
{
    let config: DeepseekV41VLMConfiguration
    let vision: DeepseekV41VisionEncoder
    let aligner: DeepseekV41Aligner
    @ModuleInfo(key: "language_model") var languageModel: DeepseekV41Model
    @ParameterInfo(key: "image_start") var imageStart: MLXArray
    @ParameterInfo(key: "image_end") var imageEnd: MLXArray
    @ParameterInfo(key: "image_newline") var imageNewline: MLXArray

    public var vocabularySize: Int { languageModel.vocabularySize }
    public var toolCallFormat: ToolCallFormat? { languageModel.toolCallFormat }
    public var reasoningConfig: ReasoningConfig? { languageModel.reasoningConfig }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var loraLayers: [Module] { languageModel.loraLayers }

    public convenience init(_ config: DeepseekV41VLMConfiguration) {
        self.init(config, languageModel: DeepseekV41Model(config.text))
    }

    /// Stream routed experts from the same directory passed to loadWeights.
    /// Keep the checkpoint intact while the model is in use.
    public convenience init(
        _ config: DeepseekV41VLMConfiguration, streamingExpertsAt directory: URL,
        expertCacheBytes: Int, prefill: DeepseekV41Model.StreamingPrefill = .serial
    ) throws {
        let decoder = try DeepseekV41Model(
            config.text, streamingExpertsAt: directory, expertCacheBytes: expertCacheBytes,
            prefill: prefill)
        self.init(config, languageModel: decoder)
    }

    public var streamedExpertLookups: (hits: Int, misses: Int)? {
        languageModel.streamedExpertLookups
    }

    private init(_ config: DeepseekV41VLMConfiguration, languageModel: DeepseekV41Model) {
        self.config = config
        _languageModel.wrappedValue = languageModel
        vision = DeepseekV41VisionEncoder(config.vision)
        let width = config.text.hiddenSize
        aligner = DeepseekV41Aligner(config.vision, textHiddenSize: width)
        _imageStart.wrappedValue = .zeros([width])
        _imageEnd.wrappedValue = .zeros([width])
        _imageNewline.wrappedValue = .zeros([width])
        super.init()
    }

    public var excludedCheckpointNamespaces: [String] {
        languageModel.excludedCheckpointNamespaces.filter { name in
            name.contains(".engram.embed") || name.hasSuffix(".ffn.experts")
                || ["mtp", "dspark"].contains(String(name.split(separator: ".").last ?? ""))
        }
    }

    package func loadCheckpointSidecars(directory: URL) throws {
        try languageModel.loadCheckpointSidecars(directory: directory)
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try languageModel.prepareCheckpoint(checkpoint, visionRoot: self)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs.ndim == 1 ? inputs[.newAxis] : inputs, cache: cache)
    }

    private func imageRows(_ pixels: MLXArray, frame: THW) -> MLXArray {
        let features = vision(pixels, height: frame.h, width: frame.w)
        let aligned = aligner(features, height: frame.h, width: frame.w)
        let (rows, columns) = config.vision.grid(frame)
        let width = config.text.hiddenSize
        let newline = broadcast(imageNewline, to: [rows, 1, width])
        let body = concatenated([aligned.reshaped(rows, columns, width), newline], axis: 1)
        return concatenated([imageStart[.newAxis], body.reshaped(-1, width), imageEnd[.newAxis]])
            .asType(languageModel.embeddingDType)
    }

    private func imageLayout(_ input: LMInput) throws -> (
        pixels: MLXArray, frames: [THW], indices: [Int]
    ) {
        let tokens = input.text.tokens
        guard input.audio == nil, input.video == nil, input.text.masksNothing,
            tokens.ndim == 1 || (tokens.ndim == 2 && tokens.dim(0) == 1),
            let image = input.image, let frames = image.frames, !frames.isEmpty
        else { throw VLMError.processing("Expected one unpadded DeepSeek image prompt") }
        let ids = tokens.asArray(Int.self)
        let indices = ids.indices.filter { ids[$0] == config.vision.imageTokenId }
        let width = 3 * config.vision.patchSize * config.vision.patchSize
        let pixels = image.pixels
        guard pixels.ndim == 2, pixels.dim(1) == width else {
            throw VLMError.processing("Invalid DeepSeek patch width")
        }
        var patch = 0
        var next = 0
        for frame in frames {
            guard frame.t == 1, frame.h > 0, frame.w > 0,
                frame.h <= (pixels.dim(0) - patch) / frame.w
            else { throw VLMError.processing("Invalid DeepSeek patch grid") }
            let count = config.vision.tokenCount(frame)
            guard count <= config.vision.maxImageTokens, count <= indices.count - next,
                indices[next + count - 1] == indices[next] + count - 1
            else { throw VLMError.processing("DeepSeek image placeholders do not match the grid") }
            next += count
            patch += frame.product
        }
        guard next == indices.count, patch == pixels.dim(0) else {
            throw VLMError.processing("Unexpected DeepSeek image placeholders or patches")
        }
        return (pixels, frames, indices)
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        let (pixels, frames, indices) = try imageLayout(input)
        var patch = 0
        let spans = frames.map { frame in
            defer { patch += frame.product }
            return imageRows(pixels[patch ..< patch + frame.product], frame: frame)
        }
        return .init(features: concatenated(spans), indices: indices, positions: nil)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let media = try mediaPrefill(input, prefill: prefill) else {
            let tokens = input.text.tokens.reshaped(-1)
            return try languageModel.prepare(
                LMInput(tokens: tokens),
                cache: cache, state: state, prefill: prefill)
        }
        let total = input.text.tokens.size
        var consumed = 0
        if !cache.isEmpty {
            consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                _ = media.forward(range, cache)
                asyncEval(cache)
            }
            if consumed > 0 { eval(cache) }
        }
        let output = media.forward(consumed ..< total, cache)
        prefill.progress?(total, total)
        return .logits(output)
    }
}

extension DeepseekV41VLM: BatchDecodableModel, ResumableMediaPrefillModel {
    public func prefillChunks(for prompt: LMInput.Text, prefill: PrefillParameters) -> [Range<Int>]
    {
        languageModel.prefillChunks(for: prompt, prefill: prefill)
    }

    public func prefillChunk(_ prompt: LMInput.Text, range: Range<Int>, cache: [KVCache]) {
        languageModel.prefillChunk(prompt, range: range, cache: cache)
    }

    package func mediaPrefill(_ input: LMInput, prefill: PrefillParameters) throws
        -> BatchRowPrefill?
    {
        let ids = input.text.tokens
        guard input.audio == nil, input.video == nil, input.text.masksNothing,
            ids.ndim == 1 || (ids.ndim == 2 && ids.dim(0) == 1)
        else { throw VLMError.processing("Expected one unpadded DeepSeek text or image prompt") }
        guard input.image != nil else {
            guard !(ids .== config.vision.imageTokenId).any().item(Bool.self) else {
                throw VLMError.processing("Missing image for DeepSeek image tokens")
            }
            return nil
        }
        let encoded = try encodeImages(input)
        let tokens = ids.reshaped(-1)
        let chunks = prefill.chunkRanges(total: tokens.size, reserving: 1)
        return BatchRowPrefill(chunks: chunks) { [languageModel] range, cache in
            LMOutput(
                logits: languageModel.multimodalLogits(
                    tokens: tokens[.newAxis, range],
                    input: encoded.slice(range), cache: cache.isEmpty ? nil : cache))
        }
    }
}

extension DeepseekV41VLM: PreparedInputSplitting {
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        let tokens = input.text.tokens
        guard (0 ..< tokens.size).contains(prefixTokenCount), input.audio == nil,
            input.video == nil, input.multimodalTokenTypes == nil,
            input.image?.positionIds == nil, input.text.masksNothing,
            tokens.ndim == 1 || (tokens.ndim == 2 && tokens.dim(0) == 1),
            input.text.mask == nil || input.text.mask?.shape == tokens.shape
        else { return nil }
        let text = input.text[.ellipsis, prefixTokenCount...]
        func suffix(_ image: LMInput.ProcessedImage? = nil) -> LMInput {
            var result = LMInput(text: text, image: image)
            result.reasoningPrimed = input.reasoningPrimed
            return result
        }
        if input.image == nil {
            guard !(tokens .== config.vision.imageTokenId).any().item(Bool.self) else { return nil }
            return suffix()
        }
        guard let (pixels, frames, indices) = try? imageLayout(input) else { return nil }
        var next = 0
        var patch = 0
        for (index, frame) in frames.enumerated() {
            if indices[next] >= prefixTokenCount {
                return suffix(.init(pixels: pixels[patch...], frames: Array(frames[index...])))
            }
            next += config.vision.tokenCount(frame)
            guard indices[next - 1] < prefixTokenCount else { return nil }
            patch += frame.product
        }
        return suffix()
    }
}

extension DeepseekV41VLM: TensorParallelImageEncoder {
    public var imageFeatureWidth: Int { languageModel.imageFeatureWidth }
    public var imagePositionWidth: Int { languageModel.imagePositionWidth }
    public var imagePlaceholderID: Int { config.vision.imageTokenId }

    public func shard(group: MLXDistributed.Group) throws {
        try validateShardable(self)
        try languageModel.shard(group: group)
    }

    public func imageLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        languageModel.imageLogits(tokens: tokens, input: input, cache: cache)
    }
}
