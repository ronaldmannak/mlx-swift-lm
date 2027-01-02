// Copyright © 2026 Apple Inc.
//
// DeepSeek-V4.1-Flash DSpark. Reference implementation:
// https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Configuration of a standalone or bundled MLX Community DSpark checkpoint.
public struct DeepseekV41DSparkConfiguration: Decodable, Sendable {
    static let maximumDraftTokens = 5
    let decoder: DeepseekV41Configuration
    let stages: Int
    let blockSize: Int
    let noiseToken: Int
    let markovRank: Int
    let targetLayers: [Int]

    /// Check a companion before allocating its weights alongside the target.
    public func validateCompatibility(with target: any LanguageModel) throws {
        let args = decoder
        guard let target = target as? DeepseekV41Model,
            target.configuration.vocabSize == args.vocabSize,
            target.configuration.hiddenSize == args.hiddenSize,
            target.configuration.numHiddenLayers == args.numHiddenLayers,
            target.configuration.hcMult == args.hcMult,
            target.configuration.slidingWindow == args.slidingWindow,
            target.configuration.ropeTheta == args.ropeTheta
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "DeepseekV41DSparkDraftModel",
                expected: "a matching DeepSeek V4.1 Flash text decoder",
                actual: String(describing: type(of: target)))
        }
    }

    private enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case stages = "n_mtp_layers"
        case nextLayers = "num_nextn_predict_layers"
        case total = "block_size"
        case blockSize = "dspark_block_size"
        case noiseToken = "dspark_noise_token_id"
        case markovRank = "dspark_markov_rank"
        case targetLayers = "dspark_target_layer_ids"
        case experts = "dspark_n_routed_experts"
        case active = "dspark_num_experts_per_tok"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: CodingKeys.self)
        let text =
            try root.contains(.textConfig)
            ? root.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig) : root
        let target = try DeepseekV41Configuration(from: decoder)
        let experts = try text.decode(Int.self, forKey: .experts)
        let active = try text.decode(Int.self, forKey: .active)
        self.decoder = target.draftConfiguration(experts: experts, active: active)
        stages =
            try root.decodeIfPresent(Int.self, forKey: .stages)
            ?? text.decode(Int.self, forKey: .nextLayers)
        blockSize =
            try root.decodeIfPresent(Int.self, forKey: .blockSize)
            ?? text.decode(Int.self, forKey: .blockSize)
        noiseToken =
            try root.decodeIfPresent(Int.self, forKey: .noiseToken)
            ?? text.decode(Int.self, forKey: .noiseToken)
        markovRank =
            try root.decodeIfPresent(Int.self, forKey: .markovRank)
            ?? text.decode(Int.self, forKey: .markovRank)
        targetLayers =
            try root.decodeIfPresent([Int].self, forKey: .targetLayers)
            ?? text.decode([Int].self, forKey: .targetLayers)
        let total = try root.decodeIfPresent(Int.self, forKey: .total)
        guard (1 ... Self.maximumDraftTokens).contains(blockSize),
            total == nil || total == blockSize + 1,
            (1 ... 3).contains(stages), experts > 0, experts <= target.nRoutedExperts, active > 0,
            active <= experts,
            markovRank > 0, markovRank <= target.hiddenSize,
            (0 ..< target.vocabSize).contains(noiseToken), Int32(exactly: noiseToken) != nil,
            !targetLayers.isEmpty, targetLayers == targetLayers.sorted(),
            Set(targetLayers).count == targetLayers.count,
            targetLayers.allSatisfy({ (0 ..< target.numHiddenLayers).contains($0) }),
            target.compressRatios.dropFirst(target.numHiddenLayers).prefix(stages)
                .allSatisfy({ $0 == 0 })
        else { throw DeepseekV41Error("Invalid DSpark block, routing, or feature configuration") }
    }
}

private final class DeepseekV41DraftLayers: Module {
    let layers: [DeepseekV41Layer]

    init(_ configuration: DeepseekV41DSparkConfiguration) {
        let args = configuration.decoder
        layers = (0 ..< configuration.stages).map {
            DeepseekV41Layer(args, layer: args.numHiddenLayers + $0)
        }
    }
}

/// Five parallel noise positions share the target's embedding and vocabulary projection.
/// The iterator owns three sliding windows containing only verified target features.
public final class DeepseekV41DSparkDraftModel: Module, WindowedEditDrafter, VariableMTPDrafter,
    WidePromptLookupDrafter
{
    package static let maximumCopyRows = 512
    package var maximumLookupWidth: Int { configuration.blockSize + 1 }
    public let configuration: DeepseekV41DSparkConfiguration
    public var maximumBlockSize: Int? { configuration.blockSize + 1 }
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    // The Markov head draws every draft through the iterator's proposal sampler.
    public let requiresGreedySampling = false
    public var targetLayerIds: [Int]? { configuration.targetLayers }
    package var promptWindowSize: Int { configuration.decoder.slidingWindow }

    private let model: DeepseekV41DraftLayers
    @ModuleInfo(key: "main_proj") var mainProjection: Linear
    @ModuleInfo(key: "main_norm") var mainNorm: RMSNorm
    let norm: RMSNorm
    @ModuleInfo(key: "markov_embedding") var markovEmbedding: Embedding
    @ModuleInfo(key: "markov_head") var markovHead: Linear
    @ModuleInfo(key: "confidence_head") var confidenceHead: Linear

    public init(_ configuration: DeepseekV41DSparkConfiguration) {
        self.configuration = configuration
        let args = configuration.decoder
        let width = args.hiddenSize
        model = DeepseekV41DraftLayers(configuration)
        _mainProjection.wrappedValue = Linear(
            width * configuration.targetLayers.count, width, bias: false)
        _mainNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        norm = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _markovEmbedding.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: configuration.markovRank)
        _markovHead.wrappedValue = Linear(configuration.markovRank, args.vocabSize, bias: false)
        _confidenceHead.wrappedValue = Linear(width + configuration.markovRank, 1, bias: false)
    }

    /// Load the draft stages packaged with a streamed oQ2e target. Use greedy verification.
    public static func loadBundled(for target: DeepseekV41Model) throws
        -> DeepseekV41DSparkDraftModel
    {
        guard let directory = target.expertDirectory else {
            throw DeepseekV41Error("Bundled DSpark requires a streamed DeepSeek target")
        }
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let configuration = try JSONDecoder().decode(
            DeepseekV41DSparkConfiguration.self, from: data)
        guard configuration.decoder.omlx != nil else {
            throw DeepseekV41Error("Missing oMLX layout for bundled DSpark")
        }
        let draft = DeepseekV41DSparkDraftModel(configuration)
        try draft.validateCompatibility(with: target)
        try loadCheckpointComponent(draft, from: directory, prefix: "language_model.mtp")
        draft.train(false)
        return draft
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        try configuration.validateCompatibility(with: target)
    }

    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: model.layers.indices.map { DeepseekV41BatchCache(layer: $0) })
    }

    private func appendContext(_ features: MLXArray, state: inout MTPDrafterState) {
        let count = features.dim(1)
        precondition(count > 0 && state.cache.count == model.layers.count)
        precondition(
            features.dim(-1) == configuration.decoder.hiddenSize * configuration.targetLayers.count)
        let skip = max(0, count - promptWindowSize)
        let hidden = mainNorm(mainProjection(features[0..., skip...]))
        for (index, layer) in model.layers.enumerated() {
            guard let cache = state.cache[index] as? DeepseekV41BatchCache else {
                preconditionFailure("DSpark needs a private cache per stage")
            }
            let run = cache.runs[0]
            let keys = layer.attention.draftKeys(hidden, offset: state.nextPosition + skip)
            let window = run.window.map { concatenated([$0, keys], axis: 1) } ?? keys
            run.window = window[0..., max(0, window.dim(1) - promptWindowSize)...]
            run.offset = state.nextPosition + count
            run.count = features.dim(0)
            cache.refreshOffset()
        }
        state.nextPosition += count
    }

    public func prepareDrafterState(
        target _: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus _: MLXArray, positionDeltas _: MLXArray?, state: inout MTPDrafterState,
        sampler _: any LogitSampler
    ) {
        state.nextPosition = promptTokens.dim(-1) - targetHidden.dim(1)
        appendContext(targetHidden, state: &state)
    }

    public func commitDrafterState(
        target _: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken _: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler _: any LogitSampler
    ) {
        precondition((0 ..< Self.maximumCopyRows).contains(acceptedCount))
        precondition(acceptedCount <= draftTokens.dim(-1))
        precondition(targetHidden.dim(1) > acceptedCount)
        appendContext(targetHidden[0..., 0 ... acceptedCount], state: &state)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        state.nextPosition = max(0, queryOffset - lastHidden.dim(1))
        appendContext(lastHidden, state: &state)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: [:],
            positionDeltas: nil, queryOffset: state.nextPosition, blockSize: blockSize,
            state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden _: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset: Int, blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        guard let target = target as? DeepseekV41Model else {
            preconditionFailure("DSpark requires the matching DeepSeek V4.1 target")
        }
        precondition((2 ... configuration.blockSize + 1).contains(blockSize))
        precondition(state.nextPosition == queryOffset && state.cache.count == model.layers.count)
        let proposal = propose(
            target: target, lastToken: lastToken, length: blockSize - 1,
            state: state, sampler: sampler)
        guard state.minimumDSparkConfidence != nil else { return proposal.tokens }
        // Use the head as a ranking signal. Its sigmoid is not a calibrated acceptance rate.
        return state.confidentPrefix(proposal.tokens, scores: sigmoid(proposal.confidence))
    }

    func propose(
        target: DeepseekV41Model, lastToken: MLXArray, length: Int,
        state: MTPDrafterState, sampler: any LogitSampler
    ) -> (tokens: MLXArray, confidence: MLXArray) {
        precondition((1 ... configuration.blockSize).contains(length))
        let args = configuration.decoder
        let batch = lastToken.size
        let anchor = lastToken.reshaped(batch, 1).asType(.int32)
        // Short requests still use the trained parallel block. Every noise
        // position participates in attention, including the unused suffix.
        let width = configuration.blockSize
        let input = MLXArray.full(
            [batch, width], values: MLXArray(Int32(configuration.noiseToken)))
        input[0..., 0 ..< 1] = anchor
        var streams = broadcast(
            target.draftEmbedding(input).expandedDimensions(axis: 2),
            to: [batch, width, args.hcMult, args.hiddenSize])
        let initial = MLXArray.zeros([batch, width, args.hcMult])
        initial[.ellipsis, 0] = MLXArray(Float(1))
        var pre = initial
        for (i, layer) in model.layers.enumerated() {
            guard let cache = state.cache[i] as? DeepseekV41BatchCache,
                let context = cache.runs[0].window
            else {
                preconditionFailure("DSpark needs target features before drafting")
            }
            (streams, pre) = layer.forward(streams, pre: pre) { x in
                layer.attention.draft(x, context: context, offset: state.nextPosition)
            }
        }

        let hidden = DeepseekV41HyperConnection.collapse(streams, pre)[0..., ..<length]
        let logits = target.draftLogits(norm(hidden)).asType(.float32)
        var previous = anchor
        var tokens = [MLXArray]()
        var embeddings = [MLXArray]()
        for i in 0 ..< length {
            let embedding = markovEmbedding(previous)
            embeddings.append(embedding)
            let bias = markovHead(embedding).asType(.float32)
            let scores = logits[0..., i, 0...] + bias[0..., 0, 0...]
            previous = sampler.sample(logits: scores).reshaped(batch, 1)
            tokens.append(previous)
        }
        let features = concatenated([hidden, concatenated(embeddings, axis: 1)], axis: -1)
        let confidence = confidenceHead(features.asType(.float32)).squeezed(axis: -1)
        return (concatenated(tokens, axis: 1), confidence)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var source = checkpoint
        let layout = configuration.decoder.omlx
        if let layout {
            let draft = layout.quantizedModules.filter { $0.key.hasPrefix("language_model.mtp.") }
            source.perLayerQuantization = .init(
                perLayerQuantization: draft.mapValues {
                    .quantize(.init(groupSize: $0.groupSize, bits: $0.bits, mode: $0.mode))
                })
        }
        let mapped = try source.mapNames { raw -> String? in
            let name =
                raw.hasPrefix("language_model.mtp.")
                ? String(raw.dropFirst("language_model.".count)) : raw
            let parts = name.split(separator: ".", maxSplits: 2)
            guard parts.count == 3, parts[0] == "stages" || parts[0] == "mtp",
                let stage = Int(parts[1]), (0 ..< configuration.stages).contains(stage)
            else { return name }
            let key = String(parts[2])
            if stage == 0 && (key.hasPrefix("main_proj") || key.hasPrefix("main_norm")) {
                return key
            }
            if stage == configuration.stages - 1 {
                if key.hasPrefix("norm.") { return key }
                for (source, destination) in [
                    ("markov_head.embed", "markov_embedding"),
                    ("markov_head.head", "markov_head"),
                    ("confidence_head.proj", "confidence_head"),
                ] where key == source || key.hasPrefix(source + ".") {
                    return destination + key.dropFirst(source.count)
                }
            }
            return DeepseekV41Model.checkpointName(
                "layers.\(stage).\(key)", imageBias: configuration.decoder.imageTokenId != nil)
        }
        var prepared = try DeepseekV41Model.stackDecoderWeights(
            mapped, configuration: configuration.decoder)
        try DeepseekV41Model.resolveQuantization(
            &prepared, root: self, requireDeclaredLayout: layout != nil)
        return prepared
    }
}

/// Register before loading the standalone drafter with MTPDrafterModelFactory.
public enum DeepseekV41DSparkRegistration {
    public static func register() async {
        await MTPDrafterTypeRegistry.shared.registerModelType("deepseek_v41_dspark") { data in
            DeepseekV41DSparkDraftModel(
                try JSONDecoder.json5().decode(DeepseekV41DSparkConfiguration.self, from: data))
        }
    }
}
