// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// LFM3 generation with Liquid's text-only DFlash2 checkpoint.
public enum LFM3DFlash2Replay {
    private struct LiquidConfiguration: Decodable {
        let architectures: [String]
        let modelType, targetModel, torchDtype: String
        let hiddenSize, intermediateSize, vocabSize, numHiddenLayers: Int
        let numAttentionHeads, numKeyValueHeads, headDim, maxPositionEmbeddings: Int
        let ropeTheta, normEps: Float
        let ropeIsNeoxStyle: Bool
        let targetLayerIds: [Int]
        let convGroupSize, convKernelSize, selectorRank, selectorTopK: Int
        let blockSize, predictionTokens, verifiedAnchorTokens: Int
        let maskTokenId: Int?
    }

    /// Liquid uses the target's <|pad|> token for each unknown block position.
    package static let maskTokenId = 124_893

    static func configuration(_ data: Data) throws -> DFlash2Configuration {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let source = try decoder.decode(LiquidConfiguration.self, from: data)
        guard source.architectures == ["DFlash2DraftLfm3"],
            source.modelType == "lfm3_dflash2_draft", source.targetModel == "LiquidAI/LFM3-1.7B",
            source.torchDtype == "bfloat16", source.maskTokenId ?? maskTokenId == maskTokenId
        else {
            throw ModelFactoryError.invalidConfiguration("Expected LiquidAI/LFM3-1.7B-DFlash2")
        }
        guard source.hiddenSize == 2048, source.intermediateSize == 6144,
            source.vocabSize == 128_000, source.numHiddenLayers == 5,
            source.numAttentionHeads == 16, source.numKeyValueHeads == 4, source.headDim == 128,
            source.maxPositionEmbeddings == 128_000, source.ropeTheta == 1_000_000,
            !source.ropeIsNeoxStyle, source.normEps == 1e-5,
            source.targetLayerIds == [2, 6, 10, 18, 22],
            source.blockSize == 16, source.predictionTokens == 15, source.verifiedAnchorTokens == 1,
            source.convKernelSize == 2, source.convGroupSize == 16,
            source.selectorRank == 256, source.selectorTopK == 16
        else {
            throw ModelFactoryError.invalidConfiguration("Unsupported LFM3 DFlash2 geometry")
        }

        var config = DFlash2Configuration()
        config.hiddenSize = source.hiddenSize
        config.hiddenLayers = source.numHiddenLayers
        config.attentionHeads = source.numAttentionHeads
        config.kvHeads = source.numKeyValueHeads
        config.headDim = source.headDim
        config.intermediateSize = source.intermediateSize
        config.vocabularySize = source.vocabSize
        config.rmsNormEps = source.normEps
        config.maxPositionEmbeddings = source.maxPositionEmbeddings
        config.ropeTheta = source.ropeTheta
        config.interleavedRoPE = !source.ropeIsNeoxStyle
        config.layerTypes = Array(repeating: "full_attention", count: source.numHiddenLayers)
        config.isCausal = false
        config.numTargetLayers = 24
        config.dflash.describesDFlash2 = true
        config.dflash.maskTokenId = maskTokenId
        config.dflash.targetLayerIds = source.targetLayerIds
        config.dflash.blockSize = source.blockSize
        config.dflash.convGroupSize = source.convGroupSize
        config.dflash.convKernelSize = source.convKernelSize
        config.dflash.selectorRank = source.selectorRank
        config.dflash.selectorTopK = source.selectorTopK
        return config
    }

    static func remap(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        let suffixes = [
            "self_attn.q_layernorm.weight": "self_attn.q_norm.weight",
            "self_attn.k_layernorm.weight": "self_attn.k_norm.weight",
            "self_attn.out_proj.weight": "self_attn.o_proj.weight",
            "mlp.w1.weight": "mlp.gate_proj.weight",
            "mlp.w2.weight": "mlp.down_proj.weight",
            "mlp.w3.weight": "mlp.up_proj.weight",
        ]
        var result = [String: MLXArray]()
        for (key, value) in weights {
            var mapped = key
            if key == "candidate_selector.predecessor_codebook"
                || key == "candidate_selector.successor_codebook"
            {
                mapped += ".weight"
            } else if key.hasPrefix("layers.") {
                let parts = key.split(separator: ".", maxSplits: 2)
                if parts.count == 3, let suffix = suffixes[String(parts[2])] {
                    mapped = "layers.\(parts[1]).\(suffix)"
                }
            }
            guard result.updateValue(value, forKey: mapped) == nil else {
                throw ModelFactoryError.invalidConfiguration("Duplicate draft tensor \(mapped)")
            }
        }
        return result
    }

    /// Keep the last convolution window for each speculative write.
    package static func liveCache(_ target: LFM3Model, parameters: GenerateParameters?) throws
        -> [KVCache]
    {
        try target.validateDraftTarget()
        return try target.newCache(parameters: parameters).map { cache in
            guard cache is MambaCache else { return cache }
            return ConvolutionStatesCache(
                slots: 1, stateLength: target.configuration.convLCache - 1, maximumRewind: 16)
        }
    }

    package static func load(
        directory: URL, bits: Int?, target: LFM3Model
    ) throws -> DFlash2DraftModel {
        try target.validateDraftTarget()
        let draft = try load(directory: directory, bits: bits)
        let config = draft.config
        let text = target.configuration
        guard text.modelType == "lfm3", text.tieWordEmbeddings,
            text.vocabularySize == config.vocabularySize, text.hiddenSize == config.hiddenSize,
            text.hiddenLayers == config.numTargetLayers, text.layerTypes.count == text.hiddenLayers,
            text.attentionHeads == config.attentionHeads, text.kvHeads == config.kvHeads,
            text.headDim == config.headDim, text.intermediateSize == 7680,
            text.slidingWindow == 256, text.convLCache == 7,
            config.dflash.targetLayerIds.allSatisfy({ text.layerTypes[$0] == .fullAttention })
        else {
            throw ModelFactoryError.invalidConfiguration("Expected tied LFM3-1.7B text target")
        }
        return draft
    }

    /// The drafter for LFM3-1.7B, with its linear layers quantized to `bits`.
    public static func load(directory: URL, bits: Int?) throws -> DFlash2DraftModel {
        guard bits == nil || bits == 8 || bits == 4 else {
            throw ModelFactoryError.invalidConfiguration("Expected BF16, 8-bit or 4-bit draft")
        }
        let config = try configuration(
            Data(contentsOf: directory.appendingPathComponent("config.json")))
        var weights = try remap(
            MLX.loadArrays(url: directory.appendingPathComponent("model.safetensors")))
        guard weights.count == 81, weights.values.allSatisfy({ $0.dtype == .bfloat16 }) else {
            throw ModelFactoryError.invalidConfiguration("Expected 81 BF16 Liquid draft tensors")
        }
        // Match the target, which runs in float16. Mixing the two types computes in float32.
        weights = weights.mapValues { $0.asType(.float16) }
        let draft = DFlash2DraftModel(config)
        try draft.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        if let bits {
            // Keep both selector codebooks and the target's shared embedding unchanged.
            quantize(
                model: draft, groupSize: 64, bits: bits, filter: { _, layer in layer is Linear })
        }
        draft.train(false)
        eval(draft)
        return draft
    }
}
