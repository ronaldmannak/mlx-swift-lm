// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/models/qwen4_exp.py
//
// Qwen3.8-Flash-Next and Qwen4 MoE, text only. The configuration and backbone are in
// MLXLMCommon (`Models/Qwen4Exp.swift`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public typealias Qwen4ExpConfiguration = MLXLMCommon.Qwen4ExpConfiguration

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let imagePlaceholderID: Int

    let configuration: Qwen4ExpTextConfiguration
    @ModuleInfo(key: "model") private var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    private let expertNamespaces: [String]

    public convenience init(_ args: Qwen4ExpConfiguration) {
        self.init(args, pages: nil)
    }

    package init(_ args: Qwen4ExpConfiguration, pages: Qwen4ExpertPages?) {
        expertNamespaces = pages?.namespaces ?? []
        let text = args.text
        configuration = text
        imagePlaceholderID = args.imageTokenId
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _model.wrappedValue = Qwen4ExpModelInner(text, pages: pages)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = model(input.tokens, cache: cache)
        let projection: Module = lmHead ?? model.embedTokens
        return .init(
            logits: logits(quantizedVocabularyProjectionInput(hidden, projection: projection)))
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys.
    /// Linear layers keep the deltanet conv and recurrent state; a PLE layer adds its conv
    /// state and n-gram context.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try model.prepareFusedProjections()
    }

    public var excludedCheckpointNamespaces: [String] { ["mtp", "model.mtp"] + expertNamespaces }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try model.prepareCheckpoint(checkpoint, vision: false)
    }
}

extension Qwen4ExpModel: Qwen4GroupedPrefillModel {
    package func acceptsGroupedText(_ tokens: [Int]) -> Bool { true }
    package var qwen4Backbone: Qwen4ExpModelInner { model }
}

extension Qwen4ExpModel: TensorParallelImageModel {
    public var imageFeatureWidth: Int { configuration.hiddenSize }
    public var imagePositionWidth: Int { 3 }

    public func imageLogits(
        tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache]
    ) -> MLXArray {
        logits(model.imageHiddenStates(tokens: tokens, input: input, cache: cache))
    }

    /// Each rank keeps part of every expert's intermediate width. Attention, recurrent
    /// and n-gram layers, embeddings, the router and the output head are replicated.
    public func shard(group: MLXDistributed.Group) throws {
        try validateShardable(self)
        try model.shardExperts(group: group)
    }
}

// MARK: - LoRA

extension Qwen4ExpModel: LoRAModel {
    public var loraLayers: [Module] {
        model.decoderLayers
    }
}

extension Qwen4ExpModel: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen4ExpModelInner.components
    }
}

// MARK: - Chat conventions

// The checkpoint's template prompts Qwen3-Coder XML calls inside `<think>` turns.
// No hard-budget transition has been measured for this model.
extension Qwen4ExpModel {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

extension Qwen4ExpModel {
    func mtpProjection(_ hidden: MLXArray, lastOnly: Bool = false) -> MLXArray {
        let projection: Module = lmHead ?? model.embedTokens
        return logits(
            lastOnly ? quantizedVocabularyProjectionInput(hidden, projection: projection) : hidden)
    }
}
