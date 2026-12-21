// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Opt-in adapter for the causal RadixArk Qwen4 draft. Uses the same block
/// verification and cache commit as the native head.
package final class Qwen4DFlash2: Module, WindowedMTPDrafterModel {
    private struct CausalConfig: Decodable {
        let config: DFlash2Configuration
        init(from decoder: Decoder) throws {
            config = try DFlash2Configuration(from: decoder, causalQwen4: true)
        }
    }

    package let draft: DFlash2DraftModel

    package init(configuration: Data) throws {
        let config = try JSONDecoder().decode(CausalConfig.self, from: configuration).config
        guard config.isDFlash2, config.dflash.blockSize == 8,
            config.dflash.targetLayerIds == [19, 23, 27, 31, 35],
            config.dflash.convGroupSize > 0, config.hiddenSize % config.dflash.convGroupSize == 0
        else { throw ModelFactoryError.invalidConfiguration("Unsupported Qwen4 DFlash2 geometry") }
        draft = DFlash2DraftModel(config)
        super.init()
    }

    package var promptWindowSize: Int { draft.contextWindow }
    package var maximumBlockSize: Int? { draft.blockSize }
    package var targetLayerIds: [Int]? { draft.targetLayerIds }
    package var requiresSharedTargetKV: Bool { false }
    package var requiresPromptPrefill: Bool { true }
    package var requiresGreedySampling: Bool { true }

    package func validateCompatibility(with target: any LanguageModel) throws {
        guard let model = target as? Qwen4ExpModel, model.qwen4Backbone.supportsBlockVerification,
            !draft.training,
            draft.config.hiddenSize == model.configuration.hiddenSize,
            draft.config.vocabularySize == model.vocabularySize,
            draft.targetLayerIds.allSatisfy({ $0 + 1 < model.configuration.hiddenLayers }),
            (0 ..< model.vocabularySize).contains(draft.maskTokenId)
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen4DFlash2", expected: "matching Qwen4 text model in inference mode",
                actual: String(describing: type(of: target)))
        }
    }

    package func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        var state = MTPDrafterState(cache: [])
        state.dflashContext = draft.makeState()
        return state
    }

    package func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus: MLXArray, positionDeltas: MLXArray?, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        let rows = min(promptWindowSize, targetHidden.dim(1))
        state.seedHidden = targetHidden[0..., (-rows)..., 0...]
        state.nextPosition = promptTokens.size
    }

    package func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        state.seedHidden = lastHidden
        state.nextPosition = queryOffset
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, sampler: sampler)
    }

    package func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        let model = target as! Qwen4ExpModel
        let features = state.seedHidden!
        let rows = features.dim(1)
        let mask = MLXArray.full(
            [1, draft.blockSize - 1], values: MLXArray(Int32(draft.maskTokenId)))
        let block = concatenated([lastToken.reshaped(1, 1).asType(.int32), mask], axis: 1)
        let request = DFlash2ProposalRequest(
            block: block, targetHidden: features,
            contextPosition: state.nextPosition - rows, validRows: MLXArray(Int32(rows)),
            temperature: 0)
        let result = draft.propose(
            request, embedding: model.qwen4Backbone.embedTokens,
            state: &state.dflashContext!
        ) { model.mtpProjection($0) }
        for kv in state.dflashContext!.contextCaches { kv.resolve(newest: rows, valid: rows) }
        return result.tokens[0..., ..<(blockSize - 1)]
    }

    package func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, positionDeltas: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        state.seedHidden = targetHidden[0..., ..<(acceptedCount + 1), 0...]
        state.nextPosition += acceptedCount + 1
    }
}
