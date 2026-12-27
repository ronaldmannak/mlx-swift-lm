// Copyright © 2026 PicoMLX
// Adapted from Tencent's HYV4FlashModel (Transformers #50903, Apache-2.0).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Single-request Hy4.1 media generation. The last cache records rotary positions so each
/// conversation carries its own visual timeline, including across trims, copies and restores.
public final class HyV4FlashVisionModel: Module, LanguageModel, KVCacheDimensionProvider,
    CheckedGenerationModel
{
    private typealias Processor = HyV4FlashProcessor
    private let decoder: HyV4FlashModel
    private let vision: HyV4FlashVision

    init(decoder: HyV4FlashModel, vision: HyV4FlashVision) {
        self.decoder = decoder
        self.vision = vision
        super.init()
        train(false)
    }

    public var toolCallFormat: ToolCallFormat? { decoder.toolCallFormat }
    public var reasoningConfig: ReasoningConfig? { decoder.reasoningConfig }
    public var kvHeads: [Int] { decoder.kvHeads + [1] }
    public var kvCacheStart: KVCacheStart { .deferred }
    package var generationFailure: (any Error)? { decoder.generationFailure }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try decoder.newCache(parameters: parameters) + [KVCacheSimple()]
    }

    package func validateGenerationCache(
        _ cache: [KVCache], configuration: KVCacheConfiguration?
    ) throws {
        let invalid = VLMError.processing("Invalid Hy4 Flash media cache")
        guard cache.count == kvHeads.count, let positions = cache.last as? KVCacheSimple else {
            throw invalid
        }
        try decoder.validateGenerationCache(Array(cache.dropLast()), configuration: configuration)
        guard let first = cache.first as? CacheList, first[0].offset == positions.offset else {
            throw invalid
        }
        if positions.offset > 0 {
            let values = positions.state
            guard values.count == 2,
                values[0].shape == [1, 1, positions.offset, 3],
                values[1].shape == [1, 1, positions.offset, 1],
                values.allSatisfy({ $0.dtype == .int32 })
            else { throw invalid }
        }
    }

    struct Layout {
        var indices = [Int]()
        var positions = [Int32]()
        var frames = [(video: Bool, grid: THW)]()
    }

    /// Each projected row includes a learned newline. Each frame starts a new square of
    /// positions, leaving the next text token immediately after the largest coordinate.
    static func layout(ids: [Int], images: [THW], videos: [THW]) throws -> Layout {
        let invalid = VLMError.processing("Hy4 Flash media grid does not match its placeholders")
        guard !ids.isEmpty, ids.count <= Int(Int32.max) else { throw invalid }
        var result = Layout()
        var imageGrids = images.makeIterator()
        var videoGrids = videos.makeIterator()
        var offset = 0
        var i = 0
        func text() {
            result.positions += repeatElement(Int32(offset), count: 3)
            i += 1
            offset += 1
        }
        while i < ids.count {
            let video = ids[i] == Processor.videoStart
            guard video || ids[i] == Processor.imageStart else {
                guard !(Processor.imageStart ... Processor.videoToken).contains(ids[i]) else {
                    throw invalid
                }
                text()
                continue
            }
            text()
            guard let grid = video ? videoGrids.next() : imageGrids.next() else { throw invalid }
            let count = try Processor.tokenCount(grid, video: video)
            let token = video ? Processor.videoToken : Processor.imageToken
            let end = video ? Processor.videoEnd : Processor.imageEnd
            guard count < ids.count - i, ids[i + count] == end,
                ids[i ..< i + count].allSatisfy({ $0 == token })
            else { throw invalid }
            result.frames.append((video, grid))
            let rows = grid.h / 2
            let columns = grid.w / 2 + 1
            for _ in 0 ..< grid.t {
                for row in 0 ..< rows {
                    for column in 0 ..< columns {
                        result.positions += [
                            Int32(offset), Int32(offset + row), Int32(offset + column),
                        ]
                        result.indices.append(i)
                        i += 1
                    }
                }
                offset += max(rows, columns)
            }
            text()
        }
        guard imageGrids.next() == nil, videoGrids.next() == nil else { throw invalid }
        return result
    }

    private func encode(_ input: LMInput) throws -> TensorParallelImageInput? {
        let ids = input.text.tokens.asArray(Int.self)
        guard ids.allSatisfy({ (0 ..< decoder.vocabularySize).contains($0) }) else {
            throw VLMError.processing("Invalid Hy4 Flash token ID")
        }
        guard input.image != nil || input.video != nil else {
            guard
                !ids.contains(where: {
                    (Processor.imageStart ... Processor.videoToken).contains($0)
                })
            else {
                throw VLMError.processing("Missing Hy4 Flash media")
            }
            return nil
        }
        let invalid = VLMError.processing("Invalid Hy4 Flash patch rows")
        let layout = try Self.layout(
            ids: ids, images: input.image?.frames ?? [],
            videos: input.video?.frames ?? [])
        for video in [false, true] {
            let count = layout.frames.filter { $0.video == video }.reduce(0) {
                $0 + $1.grid.product
            }
            let pixels = video ? input.video?.pixels : input.image?.pixels
            if let pixels {
                guard count > 0, pixels.shape == [count, 3 * 16 * 16] else { throw invalid }
            } else if count != 0 {
                throw invalid
            }
        }

        var imageOffset = 0
        var videoOffset = 0
        var features = [MLXArray]()
        for (video, grid) in layout.frames {
            guard let patches = video ? input.video?.pixels : input.image?.pixels else {
                throw invalid
            }
            var start = video ? videoOffset : imageOffset
            for _ in 0 ..< grid.t {
                try Task.checkCancellation()
                let end = start + grid.h * grid.w
                let frame = vision.encode(patches[start ..< end], frame: THW(1, grid.h, grid.w))
                eval(frame)
                features.append(frame)
                start = end
            }
            if video { videoOffset = start } else { imageOffset = start }
        }
        return .init(
            features: concatenated(features), indices: layout.indices,
            positions: MLXArray(layout.positions).reshaped(-1, 3))
    }

    private func nextPosition(_ history: KVCache) -> MLXArray {
        guard history.offset > 0 else { return MLXArray(Int32(0)) }
        return history.state[1][0, 0, -1, 0]
    }

    private func forward(
        _ tokens: MLXArray, media: TensorParallelImageInput?, positions: MLXArray,
        cache: [KVCache], lastOnly: Bool
    ) -> MLXArray {
        let coordinates = positions.reshaped(1, 1, -1, 3)
        let next = coordinates.max(axis: -1, keepDims: true) + Int32(1)
        let (history, _) = cache[cache.count - 1].update(keys: coordinates, values: next)
        return decoder.mediaLogits(
            tokens, media: media, positions: history[0..., 0], cache: Array(cache.dropLast()),
            lastOnly: lastOnly)
    }

    private func textPositions(_ length: Int) -> MLXArray {
        broadcast(MLXArray(Int32(0) ..< Int32(length))[0..., .newAxis], to: [length, 3])
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        guard let cache, let history = cache.last else { return decoder(inputs, cache: nil) }
        let positions = textPositions(inputs.dim(1)) + nextPosition(history)
        return forward(inputs, media: nil, positions: positions, cache: cache, lastOnly: false)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens
        guard input.audio == nil, input.text.masksNothing, tokens.size > 0,
            tokens.ndim == 1 || (tokens.ndim == 2 && tokens.dim(0) == 1)
        else { throw VLMError.processing("Expected one unpadded Hy4 Flash prompt") }
        let cache = try cache.isEmpty ? newCache(parameters: nil) : cache
        try validateGenerationCache(cache, configuration: nil)
        let media = try encode(input)
        let ids = tokens.reshaped(1, -1)
        let total = ids.size
        let positions =
            (media?.positions ?? textPositions(total)) + nextPosition(cache[cache.count - 1])

        func chunk(_ range: Range<Int>) -> MLXArray {
            forward(
                ids[0..., range], media: media?.slice(range), positions: positions[range],
                cache: cache, lastOnly: true)
        }
        let consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
            _ = chunk(range)
            asyncEval(cache)
        }
        if consumed > 0 { eval(cache) }
        let output = chunk(consumed ..< total)
        try checkGeneration()
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: output))
    }
}

extension ModelContext {
    /// Opt in after loading Tencent's original Hy4.1 Flash checkpoint with LLMModelFactory.
    /// Use this context for single requests, without DFly or row batching.
    public mutating func enableHyV4FlashVision(directory: URL) throws {
        struct Tokens: Decodable {
            let image_start_token_id, image_end_token_id, image_token_id: Int
            let video_start_token_id, video_end_token_id, video_token_id: Int
        }
        let tokens = try JSONDecoder().decode(
            Tokens.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        guard let decoder = model as? HyV4FlashModel, let width = decoder.mediaFeatureWidth,
            tokens.image_start_token_id == HyV4FlashProcessor.imageStart,
            tokens.image_end_token_id == HyV4FlashProcessor.imageEnd,
            tokens.image_token_id == HyV4FlashProcessor.imageToken,
            tokens.video_start_token_id == HyV4FlashProcessor.videoStart,
            tokens.video_end_token_id == HyV4FlashProcessor.videoEnd,
            tokens.video_token_id == HyV4FlashProcessor.videoToken
        else { throw VLMError.processing("Expected a Hy4.1 Flash vision checkpoint") }
        try HyV4FlashProcessor.validate(directory: directory, tokenizer: tokenizer)
        let vision = try HyV4FlashVision(directory: directory, width: width)
        model = HyV4FlashVisionModel(decoder: decoder, vision: vision)
        processor = HyV4FlashProcessor(tokenizer: tokenizer, text: processor)
    }
}
