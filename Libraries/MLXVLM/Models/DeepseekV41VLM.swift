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
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var loraLayers: [Module] { languageModel.loraLayers }

    public init(_ config: DeepseekV41VLMConfiguration) {
        self.config = config
        _languageModel.wrappedValue = DeepseekV41Model(config.text)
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
            name.contains(".engram.embed")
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

    func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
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
        patch = 0
        let spans = frames.map { frame in
            defer { patch += frame.product }
            return imageRows(pixels[patch ..< patch + frame.product], frame: frame)
        }
        return .init(features: concatenated(spans), indices: indices, positions: nil)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard input.audio == nil, input.video == nil else {
            throw VLMError.processing("DeepSeek V4.1 supports images and text")
        }
        var tokens = input.text.tokens
        if tokens.ndim == 2, tokens.dim(0) == 1 { tokens = tokens[0] }
        guard input.image != nil else {
            guard !(tokens .== config.vision.imageTokenId).any().item(Bool.self) else {
                throw VLMError.processing("Missing image for DeepSeek image tokens")
            }
            return try languageModel.prepare(
                LMInput(tokens: tokens, mask: input.text.mask),
                cache: cache, state: state, prefill: prefill)
        }
        let encoded = try encodeImages(input)
        let total = tokens.size
        func forward(_ range: Range<Int>) -> MLXArray {
            languageModel.multimodalLogits(
                tokens: tokens[.newAxis, range],
                input: encoded.slice(range), cache: cache.isEmpty ? nil : cache)
        }
        var consumed = 0
        if !cache.isEmpty {
            consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                _ = forward(range)
                asyncEval(cache)
            }
            if consumed > 0 { eval(cache) }
        }
        let logits = forward(consumed ..< total)
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits))
    }
}
