// Copyright © 2026 Apple Inc.
//
// Text configuration for DeepSeek-V4.1-Flash. The original config nests the
// decoder in text_config. MLX Community also publishes a flat version.

import Foundation
import MLX

struct DeepseekV41Error: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = "DeepSeek V4.1: " + message }
}

/// Per-module packing in version 1 of the oMLX DeepSeek checkpoint format.
/// Keys use the original checkpoint paths, including the language_model prefix.
public struct DeepseekV41OMLXConfiguration: Codable, Sendable {
    public struct Projection: Codable, Sendable {
        public let bits: Int
        public let groupSize: Int
        public let mode: QuantizationMode
        private let quantizeInput: Bool?
        var roundsInput: Bool { quantizeInput ?? true }

        private enum CodingKeys: String, CodingKey {
            case bits, mode
            case quantizeInput = "quantize_input"
            case groupSize = "group_size"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            mode = try c.decode(QuantizationMode.self, forKey: .mode)
            quantizeInput = try c.decodeIfPresent(Bool.self, forKey: .quantizeInput)
            bits = try c.decode(Int.self, forKey: .bits)
            // oMLX omits group_size for MX formats, whose blocks always span 32 values.
            groupSize =
                try c.decodeIfPresent(Int.self, forKey: .groupSize) ?? (mode == .affine ? 0 : 32)
            switch mode {
            case .affine
            where [2, 3, 4, 5, 6, 8].contains(bits) && [32, 64, 128].contains(groupSize):
                break
            case .mxfp4 where bits == 4, .mxfp8 where bits == 8:
                guard groupSize == 32 else {
                    throw DeepseekV41Error("Invalid MX block size")
                }
            default:
                throw DeepseekV41Error("Unsupported oMLX projection format")
            }
        }
    }

    private let version: Int
    public let quantizedModules: [String: Projection]

    private enum CodingKeys: String, CodingKey {
        case version
        case quantizedModules = "quantized_modules"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decode(Int.self, forKey: .version)
        guard version == 1 else { throw DeepseekV41Error("Unsupported oMLX checkpoint version") }
        quantizedModules = try c.decode([String: Projection].self, forKey: .quantizedModules)
        // The released layout shares a rounded input across Q/KV and the two expert
        // branches. Compressor and index scoring projections keep full precision.
        for (path, projection) in quantizedModules where path.contains(".layers.") {
            let fullPrecision =
                path.contains(".attn.compressor.")
                || path.hasSuffix(".indexer.weights_proj") || path.hasSuffix(".indexer.wk")
            guard projection.roundsInput == !fullPrecision else {
                throw DeepseekV41Error("Unsupported oMLX activation precision at \(path)")
            }
        }
    }
}

public struct DeepseekV41Configuration: Codable, Sendable {
    struct RopeScaling: Codable, Sendable {
        let originalMaxPositionEmbeddings: Int
        let factor: Float
        let betaFast: Float
        let betaSlow: Float

        enum CodingKeys: String, CodingKey {
            case originalMaxPositionEmbeddings = "original_max_position_embeddings"
            case factor
            case betaFast = "beta_fast"
            case betaSlow = "beta_slow"
        }
    }

    public let omlx: DeepseekV41OMLXConfiguration?
    package let vocabSize: Int
    package let hiddenSize: Int
    package let imageTokenId: Int?
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let headDim: Int
    let qLoraRank: Int
    let qkRopeHeadDim: Int
    let oGroups: Int
    let oLoraRank: Int
    let moeIntermediateSize: Int
    private(set) var nRoutedExperts: Int
    private(set) var numExpertsPerTok: Int
    let scoringFunc: String
    let gateTemp: Float
    let normTopkProb: Bool
    let routedScalingFactor: Float
    let swigluLimit: Float
    let rmsNormEps: Float
    let slidingWindow: Int
    let compressRatios: [Int]
    let kvSourceLayerIds: [Int]
    let indexSourceLayerIds: [Int]
    let compressRopeTheta: Float
    let candidateSourceLayerId: Int
    let candidateTopkBlocks: Int
    let candidateBlockSize: Int
    let indexNHeads: Int
    let indexHeadDim: Int
    let indexTopk: Int
    let ropeTheta: Float
    let maxPositionEmbeddings: Int
    let ropeScaling: RopeScaling?
    let hcMult: Int
    let hcSinkhornIters: Int
    let hcEps: Float
    let engramLayerIds: [Int]
    let engramNumEmbeddings: [Int]
    let engramMaxNgramSize: Int
    let engramVocabSize: Int
    let engramNHeads: Int
    let engramHeadDim: Int
    let engramPadTokenId: Int
    let engramCompressedVocabSize: Int

    enum CodingKeys: String, CodingKey {
        case omlx = "omlx_deepseek_v41"
        case vocabSize = "vocab_size"
        case imageTokenId = "image_token_id"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case qLoraRank = "q_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case oGroups = "o_groups"
        case oLoraRank = "o_lora_rank"
        case moeIntermediateSize = "moe_intermediate_size"
        case nRoutedExperts = "n_routed_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case scoringFunc = "scoring_func"
        case gateTemp = "gate_temp"
        case normTopkProb = "norm_topk_prob"
        case routedScalingFactor = "routed_scaling_factor"
        case swigluLimit = "swiglu_limit"
        case rmsNormEps = "rms_norm_eps"
        case slidingWindow = "sliding_window"
        case compressRatios = "compress_ratios"
        case kvSourceLayerIds = "kv_source_layer_ids"
        case indexSourceLayerIds = "index_source_layer_ids"
        case compressRopeTheta = "compress_rope_theta"
        case candidateSourceLayerId = "candidate_source_layer_id"
        case candidateTopkBlocks = "candidate_topk_blocks"
        case candidateBlockSize = "candidate_block_size"
        case indexNHeads = "index_n_heads"
        case indexHeadDim = "index_head_dim"
        case indexTopk = "index_topk"
        case ropeTheta = "rope_theta"
        case maxPositionEmbeddings = "max_position_embeddings"
        case ropeScaling = "rope_scaling"
        case hcMult = "hc_mult"
        case hcSinkhornIters = "hc_sinkhorn_iters"
        case hcEps = "hc_eps"
        case engramLayerIds = "engram_layer_ids"
        case engramNumEmbeddings = "engram_num_embeddings"
        case engramMaxNgramSize = "engram_max_ngram_size"
        case engramVocabSize = "engram_vocab_size"
        case engramNHeads = "engram_n_heads"
        case engramHeadDim = "engram_head_dim"
        case engramPadTokenId = "engram_pad_token_id"
        case engramCompressedVocabSize = "engram_compressed_vocab_size"
    }
    func draftConfiguration(experts: Int, active: Int) -> Self {
        var draft = self
        draft.nRoutedExperts = experts
        draft.numExpertsPerTok = active
        return draft
    }

    private enum Wrapper: String, CodingKey {
        case textConfig = "text_config"
        case omlx = "omlx_deepseek_v41"
        case imageTokenId = "image_token_id"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: Wrapper.self)
        omlx = try root.decodeIfPresent(DeepseekV41OMLXConfiguration.self, forKey: .omlx)
        imageTokenId = try root.decodeIfPresent(Int.self, forKey: .imageTokenId)
        let c =
            try root.contains(.textConfig)
            ? root.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)
            : decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        guard numHiddenLayers > 0 else {
            throw DeepseekV41Error("Expected at least one decoder layer")
        }
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        qLoraRank = try c.decode(Int.self, forKey: .qLoraRank)
        qkRopeHeadDim = try c.decode(Int.self, forKey: .qkRopeHeadDim)
        oGroups = try c.decode(Int.self, forKey: .oGroups)
        oLoraRank = try c.decode(Int.self, forKey: .oLoraRank)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        nRoutedExperts = try c.decode(Int.self, forKey: .nRoutedExperts)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        scoringFunc = try c.decodeIfPresent(String.self, forKey: .scoringFunc) ?? "sqrtsoftplus"
        gateTemp = try c.decodeIfPresent(Float.self, forKey: .gateTemp) ?? 1
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.5
        swigluLimit = try c.decodeIfPresent(Float.self, forKey: .swigluLimit) ?? 10
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-20
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 128
        compressRatios =
            try c.decodeIfPresent([Int].self, forKey: .compressRatios)
            ?? Array(repeating: 0, count: numHiddenLayers)
        kvSourceLayerIds = try c.decodeIfPresent([Int].self, forKey: .kvSourceLayerIds) ?? []
        indexSourceLayerIds = try c.decodeIfPresent([Int].self, forKey: .indexSourceLayerIds) ?? []
        compressRopeTheta = try c.decodeIfPresent(Float.self, forKey: .compressRopeTheta) ?? 160_000
        candidateSourceLayerId =
            try c.decodeIfPresent(Int.self, forKey: .candidateSourceLayerId) ?? -1
        candidateTopkBlocks = try c.decodeIfPresent(Int.self, forKey: .candidateTopkBlocks) ?? 2048
        candidateBlockSize = try c.decodeIfPresent(Int.self, forKey: .candidateBlockSize) ?? 8
        indexNHeads = try c.decodeIfPresent(Int.self, forKey: .indexNHeads) ?? 32
        indexHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
        indexTopk = try c.decodeIfPresent(Int.self, forKey: .indexTopk) ?? 512
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        maxPositionEmbeddings =
            try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        // The flat Flash conversion omits YaRN. Its compressed layers still
        // use the released 16x scaling from the original text_config.
        let flash = numHiddenLayers == 40 && headDim == 512 && maxPositionEmbeddings == 1_048_576
        ropeScaling =
            try c.decodeIfPresent(RopeScaling.self, forKey: .ropeScaling)
            ?? (flash
                ? RopeScaling(
                    originalMaxPositionEmbeddings: 65_536, factor: 16,
                    betaFast: 32, betaSlow: 1) : nil)
        hcMult = try c.decodeIfPresent(Int.self, forKey: .hcMult) ?? 4
        hcSinkhornIters = try c.decodeIfPresent(Int.self, forKey: .hcSinkhornIters) ?? 20
        hcEps = try c.decodeIfPresent(Float.self, forKey: .hcEps) ?? 1e-6
        engramLayerIds = try c.decodeIfPresent([Int].self, forKey: .engramLayerIds) ?? []
        engramNumEmbeddings = try c.decodeIfPresent([Int].self, forKey: .engramNumEmbeddings) ?? []
        engramMaxNgramSize = try c.decodeIfPresent(Int.self, forKey: .engramMaxNgramSize) ?? 4
        engramVocabSize = try c.decodeIfPresent(Int.self, forKey: .engramVocabSize) ?? 16_000_000
        engramNHeads = try c.decodeIfPresent(Int.self, forKey: .engramNHeads) ?? 8
        engramHeadDim = try c.decodeIfPresent(Int.self, forKey: .engramHeadDim) ?? 256
        engramPadTokenId = try c.decodeIfPresent(Int.self, forKey: .engramPadTokenId) ?? 2
        engramCompressedVocabSize =
            try c.decodeIfPresent(Int.self, forKey: .engramCompressedVocabSize) ?? 99_092
        try validate()
    }

    private func validate() throws {
        guard
            [
                vocabSize, hiddenSize, numHiddenLayers, numAttentionHeads, headDim, qLoraRank,
                oGroups, oLoraRank, moeIntermediateSize, nRoutedExperts, numExpertsPerTok,
                slidingWindow, indexNHeads, indexHeadDim, indexTopk, candidateBlockSize, hcMult,
                hcSinkhornIters,
            ].allSatisfy({ $0 > 0 }),
            numAttentionHeads.isMultiple(of: oGroups), numExpertsPerTok <= nRoutedExperts,
            (0 ... min(headDim, indexHeadDim)).contains(qkRopeHeadDim),
            qkRopeHeadDim.isMultiple(of: 2),
            ["sigmoid", "softmax", "sqrtsoftplus"].contains(scoringFunc),
            gateTemp > 0, rmsNormEps > 0, hcEps > 0, ropeTheta > 1, compressRopeTheta > 1,
            maxPositionEmbeddings > 0
        else { throw DeepseekV41Error("Invalid decoder dimensions or routing settings") }
        if let scaling = ropeScaling {
            guard scaling.factor > 0, scaling.betaFast > 0, scaling.betaSlow > 0,
                scaling.originalMaxPositionEmbeddings > 0
            else { throw DeepseekV41Error("Invalid YaRN scaling") }
        }

        let layers = 0 ..< numHiddenLayers
        let kv = Set(kvSourceLayerIds)
        let index = Set(indexSourceLayerIds)
        guard compressRatios.count >= numHiddenLayers,
            compressRatios.prefix(numHiddenLayers).allSatisfy({ $0 >= 0 }),
            kv.isSubset(of: index),
            index.allSatisfy({ layers.contains($0) && compressRatios[$0] > 0 }),
            candidateSourceLayerId == -1 || index.contains(candidateSourceLayerId),
            candidateTopkBlocks >= 0,
            candidateSourceLayerId < 0 || candidateTopkBlocks == 0
                || kv.allSatisfy({ $0 <= candidateSourceLayerId })
        else { throw DeepseekV41Error("Invalid compressed attention sources") }
        var sourceRatio: Int?
        for i in layers where compressRatios[i] > 0 {
            if kv.contains(i) { sourceRatio = compressRatios[i] }
            guard sourceRatio == compressRatios[i] else {
                throw DeepseekV41Error("Missing matching KV source for layer \(i)")
            }
        }
        guard engramLayerIds.count == engramNumEmbeddings.count,
            Set(engramLayerIds).count == engramLayerIds.count,
            engramLayerIds.allSatisfy(layers.contains),
            engramNumEmbeddings.allSatisfy({ $0 > 0 }),
            engramLayerIds.isEmpty
                || (engramMaxNgramSize >= 2 && engramHeadDim > 0
                    && engramNHeads > 0 && engramVocabSize > 0 && engramCompressedVocabSize > 0
                    && (0 ..< vocabSize).contains(engramPadTokenId))
        else { throw DeepseekV41Error("Invalid Engram configuration") }
    }
}
