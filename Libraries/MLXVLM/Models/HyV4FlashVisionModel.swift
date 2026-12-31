// Copyright © 2026 PicoMLX
// Adapted from Tencent's HYV4FlashModel (Transformers #50903, Apache-2.0).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Each Hy4.1 request prefills its own media. The final cache carries its three-axis
/// positions as rows join and leave the shared decode batch.
public final class HyV4FlashVisionModel: Module, BatchDecodableModel, KVCacheDimensionProvider,
    ResumableMediaPrefillModel, CheckedGenerationModel
{
    private typealias Processor = HyV4FlashProcessor
    /// Both ranks check the same decoder for Engram read failures after every pass.
    public let decoder: HyV4FlashModel
    private let vision: HyV4FlashVision?

    init(decoder: HyV4FlashModel, vision: HyV4FlashVision?) {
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
        guard let vision else {
            throw VLMError.processing("Hy4 Flash media requires the host encoder")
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

    /// Batch caches right-align each row. The last value holds that row's next text position,
    /// which can differ from its token count and from every other row in the same batch.
    private func nextPosition(_ history: KVCache, excluding suffix: Int = 0) -> MLXArray {
        let prefix = history.offset - suffix
        guard prefix > 0 else { return MLXArray(Int32(0)) }
        return history.state[1][0..., 0, prefix - 1, 0].reshaped(-1, 1, 1)
    }

    private func forward(
        _ tokens: MLXArray, media: TensorParallelImageInput?, positions: MLXArray,
        cache: [KVCache], lastOnly: Bool
    ) -> MLXArray {
        let coordinates = positions.reshaped(tokens.dim(0), 1, tokens.dim(1), 3)
        let next = coordinates.max(axis: -1, keepDims: true) + Int32(1)
        let (history, _) = cache[cache.count - 1].update(keys: coordinates, values: next)
        return decoder.mediaLogits(
            tokens, media: media, positions: history[0..., 0], cache: Array(cache.dropLast()),
            lastOnly: lastOnly)
    }

    private func textForward(_ tokens: MLXArray, cache: [KVCache], lastOnly: Bool) -> MLXArray {
        let (batch, length) = tokens.shape2
        let steps = MLXArray(Int32(0) ..< Int32(length)).reshaped(1, length, 1)
        let positions = steps + nextPosition(cache[cache.count - 1])
        return forward(
            tokens, media: nil, positions: broadcast(positions, to: [batch, length, 3]),
            cache: cache, lastOnly: lastOnly)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        guard let cache, !cache.isEmpty else { return decoder(inputs, cache: nil) }
        return textForward(inputs, cache: cache, lastOnly: false)
    }

    public func prefillChunks(for prompt: LMInput.Text, prefill: PrefillParameters) -> [Range<Int>]
    {
        prefill.chunkRanges(total: prompt.tokens.size, reserving: 1)
    }

    public func prefillChunk(_ prompt: LMInput.Text, range: Range<Int>, cache: [KVCache]) {
        _ = textForward(prompt.tokens.reshaped(1, -1)[0..., range], cache: cache, lastOnly: true)
    }

    package func mediaPrefill(_ input: LMInput, prefill: PrefillParameters) throws
        -> BatchRowPrefill?
    {
        let tokens = input.text.tokens
        guard input.audio == nil, input.text.masksNothing, tokens.size > 0,
            tokens.ndim == 1 || (tokens.ndim == 2 && tokens.dim(0) == 1)
        else { throw VLMError.processing("Expected one unpadded Hy4 Flash prompt") }
        guard let media = try encode(input), let positions = media.positions else { return nil }
        let ids = tokens.reshaped(1, -1)
        let chunks = prefillChunks(for: input.text, prefill: prefill)
        return BatchRowPrefill(chunks: chunks) { [self] range, cache in
            // The grid already includes preceding chunks. Add only the earlier turn's offset.
            let base = nextPosition(cache[cache.count - 1], excluding: range.lowerBound)
            let logits = forward(
                ids[0..., range], media: media.slice(range), positions: positions[range] + base,
                cache: cache, lastOnly: true)
            return LMOutput(logits: logits)
        }
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let cache = try cache.isEmpty ? newCache(parameters: nil) : cache
        try validateGenerationCache(cache, configuration: nil)
        let media = try mediaPrefill(input, prefill: prefill)
        let ids = input.text.tokens.reshaped(1, -1)
        let total = ids.size
        func chunk(_ range: Range<Int>) -> LMOutput {
            if let media { return media.forward(range, cache) }
            return LMOutput(logits: textForward(ids[0..., range], cache: cache, lastOnly: true))
        }
        let consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
            _ = chunk(range)
            asyncEval(cache)
        }
        if consumed > 0 { eval(cache) }
        let output = chunk(consumed ..< total)
        try checkGeneration()
        prefill.progress?(total, total)
        return .logits(output)
    }
}

extension HyV4FlashVisionModel: TensorParallelImageEncoder {
    public func shard(group: MLXDistributed.Group) throws {
        try decoder.shard(group: group)
    }

    public var imageFeatureWidth: Int { decoder.embeddingWidth }
    public var imagePositionWidth: Int { 3 }
    public var imagePlaceholderID: Int { Processor.imageToken }
    public var videoPlaceholderID: Int? { Processor.videoToken }

    public func encodingBytes(images: [THW], video: [THW]) -> Int {
        // One frame at a time. The caller already counts FP32-sized rows, enough
        // for both BF16 copies while concatenating, and the input pixels.
        1536 << 20
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        let tokens = input.text.tokens
        guard input.audio == nil, input.text.masksNothing, tokens.size > 0,
            tokens.ndim == 1 || (tokens.ndim == 2 && tokens.dim(0) == 1),
            let media = try encode(input)
        else { throw VLMError.processing("Expected one unpadded Hy4 Flash media prompt") }
        return media
    }

    public func imageLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        // The host sends absolute positions for a fresh prompt. The sliced grid
        // already accounts for every earlier chunk, including text-only slices.
        guard let positions = input.positions else {
            preconditionFailure("Hy4 Flash requires three-axis positions")
        }
        return forward(tokens, media: input, positions: positions, cache: cache, lastOnly: true)
    }
}

extension ModelContext {
    /// Opt in after loading Tencent's original Hy4.1 Flash checkpoint with LLMModelFactory.
    /// A language-only member receives projected rows and keeps the same position history
    /// as the host without loading the encoder or replacing its text processor.
    public mutating func enableHyV4FlashVision(directory: URL, languageOnly: Bool = false) throws {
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
        if languageOnly {
            model = HyV4FlashVisionModel(decoder: decoder, vision: nil)
            return
        }
        try HyV4FlashProcessor.validate(directory: directory, tokenizer: tokenizer)
        let vision = try HyV4FlashVision(directory: directory, width: width)
        model = HyV4FlashVisionModel(decoder: decoder, vision: vision)
        processor = HyV4FlashProcessor(tokenizer: tokenizer, text: processor)
    }
}
