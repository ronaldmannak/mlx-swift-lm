// Copyright © 2026 Apple Inc.

// Granite Docling V2, following mlx-vlm's granite_docling_mtp drafter.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private final class GraniteDoclingPredictionHead: GraniteDoclingLanguage.TransformerBlock {
    @ModuleInfo(key: "enorm") var embeddingNorm: RMSNorm
    @ModuleInfo(key: "hnorm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "eh_proj") var projection: Linear
    @ModuleInfo(key: "post_norm") var outputNorm: RMSNorm

    override init(_ config: GraniteDoclingConfiguration.TextConfiguration) {
        let width = config.hiddenSize
        _embeddingNorm.wrappedValue = RMSNorm(dimensions: width, eps: config.rmsNormEps)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: width, eps: config.rmsNormEps)
        _projection.wrappedValue = Linear(2 * width, width, bias: false)
        _outputNorm.wrappedValue = RMSNorm(dimensions: width, eps: config.rmsNormEps)
        super.init(config)
    }

    func predict(_ embedding: MLXArray, hidden: MLXArray, cache: KVCache) -> MLXArray {
        let x = projection(concatenated([embeddingNorm(embedding), hiddenNorm(hidden)], axis: -1))
        let mask = createAttentionMask(h: x, cache: cache)
        return outputNorm(self(x, mask: mask, cache: cache))
    }
}

/// The three chained prediction heads in a Granite Docling V2 checkpoint's mtp directory.
/// Load that directory with the shared drafter factory and use a verification block of four.
/// Each iterator owns the head caches and the rows that carry over to the next round.
public final class GraniteDoclingMTPDraftModel: Module, MTPDrafterArchitecture,
    StatefulMTPDrafterModel
{
    public static let modelTypes = ["granite_docling_mtp"]
    public let textConfiguration: GraniteDoclingConfiguration.TextConfiguration
    private let layers: [GraniteDoclingPredictionHead]

    public var maximumBlockSize: Int? { layers.count + 1 }
    public var requiresSharedTargetKV: Bool { false }
    public var requiresPromptPrefill: Bool { true }
    public var requiresGreedySampling: Bool { true }

    private struct Configuration: Decodable {
        let text: GraniteDoclingConfiguration.TextConfiguration

        enum Key: String, CodingKey {
            case type = "model_type"
            case block = "block_size"
            case tied = "tie_word_embeddings"
            case text = "text_config"
            case layers = "num_mtp_layers"
        }

        init(from decoder: Decoder) throws {
            let root = try decoder.container(keyedBy: Key.self)
            let decoder = try root.nestedContainer(keyedBy: Key.self, forKey: .text)
            text = try root.decode(
                GraniteDoclingConfiguration.TextConfiguration.self, forKey: .text)
            guard try root.decode(String.self, forKey: .type) == "granite_docling_mtp",
                try root.decode(Int.self, forKey: .block) == 4,
                try root.decode(Bool.self, forKey: .tied),
                try decoder.decode(String.self, forKey: .type) == "granite_docling_text",
                try decoder.decode(Int.self, forKey: .layers) == 3,
                text.tieWordEmbeddings, !text.attentionBias, !text.mlpBias, text.ropeScaling == nil
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Unsupported Granite Docling MTP configuration")
            }
        }
    }

    public init(modelType: String, configuration: Data) throws {
        guard Self.modelTypes.contains(modelType) else {
            throw ModelFactoryError.unsupportedModelType(modelType)
        }
        let config = try JSONDecoder.json5().decode(Configuration.self, from: configuration)
        textConfiguration = config.text
        layers = (0 ..< 3).map { _ in GraniteDoclingPredictionHead(config.text) }
        super.init()
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        guard let model = target as? GraniteDocling, model.supportsPredictionHeads,
            model.config.textConfiguration == textConfiguration
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Granite Docling MTP",
                expected: "a Granite Docling target with the same text configuration",
                actual: String(describing: type(of: target)))
        }
    }

    public func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: layers.map { _ in KVCacheSimple() })
    }

    public func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus: MLXArray, positionDeltas _: MLXArray?, state: inout MTPDrafterState,
        sampler _: any LogitSampler
    ) {
        // The target's hidden row i predicts the next token, including the first bonus.
        let prompt = normalizedMTPTokenBatch(promptTokens)
        let bonus = normalizedMTPColumn(firstBonus).asType(prompt.dtype)
        let shifted =
            prompt.dim(1) == 1 ? bonus : concatenated([prompt[0..., 1...], bonus], axis: 1)
        let length = shifted.dim(1)
        for start in stride(from: 0, to: length, by: 512) {
            let end = min(start + 512, length)
            consume(
                target, tokens: shifted[0..., start ..< end],
                hidden: targetHidden[0..., start ..< end],
                propose: end == length, state: &state)
            if end < length, let pending = state.seedHidden { eval(state.cache, pending) }
        }
    }

    public func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler _: any LogitSampler
    ) {
        let bonus = normalizedMTPColumn(finalToken)
        let tokens =
            acceptedCount == 0
            ? bonus
            : concatenated(
                [draftTokens.reshaped(1, -1)[0..., ..<acceptedCount].asType(bonus.dtype), bonus],
                axis: 1)
        consume(
            target, tokens: tokens, hidden: targetHidden[0..., ..<(acceptedCount + 1)],
            propose: true, state: &state)
    }

    /// Each head reads the preceding head's rows one token later. Keep its last
    /// verified row for the next call. Head k also writes k provisional positions.
    private func consume(
        _ target: any LanguageModel, tokens: MLXArray, hidden: MLXArray,
        propose: Bool, state: inout MTPDrafterState
    ) {
        guard let model = target as? GraniteDocling else {
            preconditionFailure("Granite Docling MTP requires a Granite Docling target")
        }
        // Even accepted drafts must be rebuilt with the verifier's hidden states.
        if state.proposalAppended > 0 {
            for index in 1 ... state.proposalAppended { _ = state.cache[index].trim(index) }
        }
        let embedding = model.predictionEmbedding
        var verified = embedding(tokens)
        var rows = hidden.asType(verified.dtype)
        var pending = [MLXArray]()
        var proposals = [MLXArray]()
        for (index, head) in layers.enumerated() {
            if index > 0 {
                let count = verified.dim(1)
                guard count > 0 else { break }
                pending.append(rows[0..., (count - 1) ..< count])
                if !propose { rows = rows[0..., ..<(count - 1)] }
                if let previous = state.seedHidden, previous.dim(1) >= index {
                    let carry = previous[0..., (index - 1) ..< index]
                    rows = concatenated([carry, rows], axis: 1)
                } else {
                    verified = verified[0..., 1...]
                }
            }
            var inputs = verified
            if !proposals.isEmpty {
                let draft = embedding(concatenated(proposals, axis: 1))
                inputs = concatenated([inputs, draft], axis: 1)
            }
            rows = head.predict(inputs, hidden: rows, cache: state.cache[index])
            if propose {
                // The heads share the raw embeddings and unscaled vocabulary projection.
                let logits = embedding.asLinear(rows[0..., (-1)...])
                proposals.append(logits.argMax(axis: -1).asType(.int32))
            }
        }
        state.nextPosition += tokens.dim(1)
        state.seedHidden = concatenated(pending, axis: 1)
        state.seedToken = propose ? concatenated(proposals, axis: 1) : nil
        state.proposalAppended = max(0, proposals.count - 1)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden,
            sharedKV: sharedKV, positionDeltas: positionDeltas, queryOffset: queryOffset,
            blockSize: blockSize, state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset _: Int, blockSize: Int, state: inout MTPDrafterState,
        sampler _: any LogitSampler
    ) -> MLXArray {
        if state.seedToken == nil {
            consume(
                target, tokens: normalizedMTPColumn(lastToken), hidden: lastHidden[0..., (-1)...],
                propose: true, state: &state)
        }
        let proposals = state.seedToken!
        state.seedToken = nil
        return proposals[0..., ..<min(blockSize - 1, proposals.dim(1))]
    }
}

// A prompt shorter than the chain can yield fewer than three proposals.
// Multi-row attention and projections can change the target's greedy token.
extension GraniteDoclingMTPDraftModel: VariableMTPDrafter, SingleTokenVerificationDrafter {}
