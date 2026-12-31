// Copyright © 2026 PicoMLX

import MLX
import MLXLMCommon
import MLXNN

/// The image encoder runs once per prompt. Each request owns its projected rows,
/// including while another request is decoding between prefill chunks.
public final class ProjectedVisionModel<Decoder>: Module, BatchDecodableModel,
    ResumableMediaPrefillModel, TensorParallelImageEncoder, KVCacheDimensionProvider
where
    Decoder: TensorParallelImageModel & BatchDecodableModel & ResumablePrefillModel
        & KVCacheDimensionProvider
{
    private let decoder: Decoder
    // Retain a discoverable child so Module.innerState and memory reports include the tower.
    private let vision: Module
    private let encode: (LMInput) throws -> TensorParallelImageInput

    init(
        _ decoder: Decoder, vision: Module,
        encode: @escaping (LMInput) throws -> TensorParallelImageInput
    ) {
        self.decoder = decoder
        self.vision = vision
        self.encode = encode
        super.init()
        train(false)
    }

    public var kvHeads: [Int] { decoder.kvHeads }
    public var toolCallFormat: ToolCallFormat? { decoder.toolCallFormat }
    public var reasoningConfig: ReasoningConfig? { decoder.reasoningConfig }
    public var imageFeatureWidth: Int { decoder.imageFeatureWidth }
    public var imagePositionWidth: Int { decoder.imagePositionWidth }
    public var imagePlaceholderID: Int { decoder.imagePlaceholderID }
    public func shard(group: MLXDistributed.Group) throws { try decoder.shard(group: group) }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try decoder.newCache(parameters: parameters)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        decoder(inputs, cache: cache)
    }

    public func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        decoder.nextTokenLogits(input, cache: cache, state: state)
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        let ids = input.text.tokens
        guard input.audio == nil, input.video == nil, input.image != nil, input.text.masksNothing,
            ids.size > 0, ids.ndim == 1 || (ids.ndim == 2 && ids.dim(0) == 1)
        else { throw VLMError.processing("Expected one unpadded visual prompt") }
        return try encode(input)
    }

    public func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
    {
        decoder.imageLogits(tokens: tokens, input: input, cache: cache)
    }

    public func prefillChunks(for prompt: LMInput.Text, prefill: PrefillParameters) -> [Range<Int>]
    {
        decoder.prefillChunks(for: prompt, prefill: prefill)
    }

    public func prefillChunk(_ prompt: LMInput.Text, range: Range<Int>, cache: [KVCache]) {
        decoder.prefillChunk(prompt, range: range, cache: cache)
    }

    package func mediaPrefill(_ input: LMInput, prefill: PrefillParameters) throws
        -> BatchRowPrefill?
    {
        guard input.audio == nil, input.video == nil else {
            throw VLMError.processing("Expected images or text")
        }
        guard input.image != nil else { return nil }
        let encoded = try encodeImages(input)
        let tokens = input.text.tokens.reshaped(-1)
        let chunks = prefill.chunkRanges(total: tokens.size, reserving: 1)
        return BatchRowPrefill(chunks: chunks) { [decoder] range, cache in
            let chunk = encoded.slice(range)
            // The original grid already includes this prompt's preceding chunks.
            // Only the portion of the cache predating this prompt is missing.
            let prefix =
                chunk.positions == nil
                ? 0 : max(0, (cache.map { $0.offset }.max() ?? 0) - range.lowerBound)
            return LMOutput(
                logits: decoder.imageLogits(
                    tokens: tokens[.newAxis, range], input: chunk.afterPrefix(prefix), cache: cache)
            )
        }
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let media = try mediaPrefill(input, prefill: prefill) else {
            return try decoder.prepare(input, cache: cache, state: state, prefill: prefill)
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

extension TensorParallelImageInput {
    func afterPrefix(_ prefix: Int) -> Self {
        guard prefix > 0, let positions else { return self }
        return .init(features: features, indices: indices, positions: positions + Int32(prefix))
    }
}
