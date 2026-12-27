// Copyright © 2026 Apple Inc.
//
// Text configuration for Tencent's Hy4-flash and Hy4.1-flash. Only the drafters of the two
// releases differ.

import Foundation

struct HyV4FlashError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = "Hy4 Flash: " + message }
}

public struct HyV4FlashConfiguration: Decodable, Sendable {
    enum AttentionKind: String, Decodable, Sendable {
        case sparse = "deepseek_sparse_attention"
        case sliding = "sliding_attention"
    }

    struct Heads: Sendable {
        let count: Int
        let nope: Int
        let rope: Int
        let value: Int
    }

    private struct RoPEParameters: Decodable {
        let ropeTheta: Float
        let ropeType: String?
        let sections: [Int]?
        let interleaved: Bool?

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case ropeType = "rope_type"
            case sections = "mrope_section"
            case interleaved = "mrope_interleaved"
        }
    }

    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let moeIntermediateSize: Int
    let routedExpertHiddenSize: Int
    let nRoutedExperts: Int
    let nSharedExperts: Int
    let numExpertsPerTok: Int
    let routedScalingFactor: Float
    let normTopkProb: Bool
    let swigluLimit: Float
    let numHiddenLayers: Int
    let firstKDenseReplace: Int
    let layerTypes: [AttentionKind]
    let sparseHeads: Heads
    let slidingHeads: Heads
    let sparseRopeTheta: Float
    let slidingRopeTheta: Float
    let hasVisionRoPE: Bool
    let slidingWindow: Int
    let qLoraRank: Int
    let kvLoraRank: Int
    let indexHeads: Int
    let indexHeadDim: Int
    let indexTopk: Int
    let indexRatio: Int
    let hcMult: Int
    let hcEps: Float
    let hcMagnitude: Float
    let rmsNormEps: Float
    let lmHeadFloat32: Bool
    let maxPositionEmbeddings: Int
    /// One-based layer numbers, as in the checkpoint's hash seeds.
    let engramLayerIds: [Int]
    /// Rows per n-gram order and head, by layer number.
    let engramHeadSizes: [Int: [[Int]]]
    let engramHeadDim: Int
    let engramPadId: Int
    /// The sparse layers whose cached keys the bundled drafter reads.
    let draftLayers: [Int]
    let imageTokenId: Int
    let videoTokenId: Int

    /// The table heads of one Engram layer: bigram heads, then trigram heads.
    var engramHeads: Int { engramHeadSizes.values.first?.reduce(0) { $0 + $1.count } ?? 0 }

    func heads(_ kind: AttentionKind) -> Heads { kind == .sparse ? sparseHeads : slidingHeads }

    func engramLayer(at index: Int) -> Int? {
        engramLayerIds.contains(index + 1) ? index + 1 : nil
    }

    private enum RootKeys: String, CodingKey {
        case draftLayers = "dfly_target_kv_layers"
        case textConfig = "text_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
    }

    private enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case routedExpertHiddenSize = "routed_expert_hidden_size"
        case nRoutedExperts = "n_routed_experts"
        case nSharedExperts = "n_shared_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case routedScalingFactor = "routed_scaling_factor"
        case normTopkProb = "norm_topk_prob"
        case nGroup = "n_group"
        case swigluLimit = "swiglu_limit"
        case numHiddenLayers = "num_hidden_layers"
        case firstKDenseReplace = "first_k_dense_replace"
        case layerTypes = "layer_types"
        case numAttentionHeads = "num_attention_heads"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case swaNumAttentionHeads = "swa_num_attention_heads"
        case swaQkNopeHeadDim = "swa_qk_nope_head_dim"
        case swaQkRopeHeadDim = "swa_qk_rope_head_dim"
        case swaVHeadDim = "swa_v_head_dim"
        case ropeParameters = "rope_parameters"
        case slidingWindow = "sliding_window"
        case qLoraRank = "q_lora_rank"
        case kvLoraRank = "kv_lora_rank"
        case indexHeads = "compressed_indexer_num_attention_heads"
        case indexHeadDim = "compressed_indexer_head_dim"
        case indexTopk = "index_topk"
        case indexRatio = "compressed_indexer_compress_ratio"
        case enableIHC = "enable_ihc"
        case hcMult = "hc_mult"
        case hcEps = "hc_eps"
        case hcMagnitude = "hc_magnitude"
        case rmsNormEps = "rms_norm_eps"
        case attentionBias = "attention_bias"
        case tieWordEmbeddings = "tie_word_embeddings"
        case lmHeadFloat32 = "enable_lm_head_fp32"
        case maxPositionEmbeddings = "max_position_embeddings"
        case engramLayerIds = "engram_layer_ids"
        case engramHeadSizes = "engram_layer_head_vocab_sizes"
        case engramMaxNgramSize = "engram_max_ngram_size"
        case engramHeadsPerNgram = "engram_n_head_per_ngram"
        case engramEmbedPerNgram = "engram_n_embed_per_ngram"
        case engramPadId = "engram_pad_id"
        case engramSeed = "engram_seed"
        case engramFP8 = "engram_fp8_embedding"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: RootKeys.self)
        draftLayers = try root.decodeIfPresent([Int].self, forKey: .draftLayers) ?? []
        imageTokenId = try root.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 120120
        videoTokenId = try root.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 120124
        let c =
            root.contains(.textConfig)
            ? try root.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)
            : try decoder.container(keyedBy: CodingKeys.self)
        func int(_ key: CodingKeys, _ fallback: Int? = nil) throws -> Int {
            guard let fallback else { return try c.decode(Int.self, forKey: key) }
            return try c.decodeIfPresent(Int.self, forKey: key) ?? fallback
        }
        func float(_ key: CodingKeys, _ fallback: Float) throws -> Float {
            try c.decodeIfPresent(Float.self, forKey: key) ?? fallback
        }
        func flag(_ key: CodingKeys, _ fallback: Bool) throws -> Bool {
            try c.decodeIfPresent(Bool.self, forKey: key) ?? fallback
        }

        vocabSize = try int(.vocabSize)
        hiddenSize = try int(.hiddenSize)
        intermediateSize = try int(.intermediateSize)
        moeIntermediateSize = try int(.moeIntermediateSize)
        routedExpertHiddenSize = try int(.routedExpertHiddenSize)
        nRoutedExperts = try int(.nRoutedExperts)
        nSharedExperts = try int(.nSharedExperts, 1)
        numExpertsPerTok = try int(.numExpertsPerTok)
        routedScalingFactor = try float(.routedScalingFactor, 1)
        normTopkProb = try flag(.normTopkProb, true)
        swigluLimit = try float(.swigluLimit, 0)
        numHiddenLayers = try int(.numHiddenLayers)
        firstKDenseReplace = try int(.firstKDenseReplace, 1)
        layerTypes = try c.decode([AttentionKind].self, forKey: .layerTypes)

        sparseHeads = Heads(
            count: try int(.numAttentionHeads), nope: try int(.qkNopeHeadDim),
            rope: try int(.qkRopeHeadDim), value: try int(.vHeadDim))
        slidingHeads = Heads(
            count: try int(.swaNumAttentionHeads, sparseHeads.count),
            nope: try int(.swaQkNopeHeadDim, sparseHeads.nope),
            rope: try int(.swaQkRopeHeadDim, sparseHeads.rope),
            value: try int(.swaVHeadDim, sparseHeads.value))
        let rope =
            try c.decodeIfPresent([String: RoPEParameters].self, forKey: .ropeParameters) ?? [:]
        sparseRopeTheta = rope[AttentionKind.sparse.rawValue]?.ropeTheta ?? 1e7
        slidingRopeTheta = rope[AttentionKind.sliding.rawValue]?.ropeTheta ?? 1e4
        hasVisionRoPE = [AttentionKind.sparse, .sliding].allSatisfy {
            let parameters = rope[$0.rawValue]
            return parameters?.interleaved == true && parameters?.sections == [12, 10, 10]
        }
        slidingWindow = try int(.slidingWindow)
        qLoraRank = try int(.qLoraRank)
        kvLoraRank = try int(.kvLoraRank)
        indexHeads = try int(.indexHeads)
        indexHeadDim = try int(.indexHeadDim)
        indexTopk = try int(.indexTopk)
        indexRatio = try int(.indexRatio)
        hcMult = try int(.hcMult)
        hcEps = try float(.hcEps, 1e-6)
        hcMagnitude = try float(.hcMagnitude, 2)
        rmsNormEps = try float(.rmsNormEps, 1e-5)
        lmHeadFloat32 = try flag(.lmHeadFloat32, true)
        maxPositionEmbeddings = try int(.maxPositionEmbeddings, 1_048_576)

        engramLayerIds = try c.decodeIfPresent([Int].self, forKey: .engramLayerIds) ?? []
        let sizes =
            try c.decodeIfPresent([String: [[Int]]].self, forKey: .engramHeadSizes) ?? [:]
        let layers = engramLayerIds
        engramHeadSizes = Dictionary(
            uniqueKeysWithValues: layers.compactMap { id in sizes[String(id)].map { (id, $0) } })
        let headsPerNgram = try int(.engramHeadsPerNgram, 8)
        engramHeadDim = try int(.engramEmbedPerNgram, 768) / max(headsPerNgram, 1)
        engramPadId = try int(.engramPadId, 120002)

        let orders = try int(.engramMaxNgramSize, 3) - 1
        let supported = [
            "attention types": layerTypes.count == numHiddenLayers
                && layerTypes.first == .sparse,
            "RoPE scaling": rope.values.allSatisfy { ($0.ropeType ?? "default") == "default" },
            "hyper-connections": try flag(.enableIHC, true) && hcMult > 0,
            "expert groups": try int(.nGroup, 1) == 1,
            "expert routing": (1 ... nRoutedExperts).contains(numExpertsPerTok),
            "attention bias": try !flag(.attentionBias, false),
            "tied embeddings": try !flag(.tieWordEmbeddings, false),
            "index groups": indexRatio > 0 && indexTopk > indexRatio
                && indexTopk.isMultiple(of: indexRatio),
            "index head size": indexHeadDim >= sparseHeads.rope,
            // Tables are rounded to FP8 unless the configuration says otherwise.
            "Engram rounding": try engramLayerIds.isEmpty || !flag(.engramFP8, true),
            "Engram seed": try int(.engramSeed, 0) == 0,
            "Engram heads": engramHeadSizes.count == engramLayerIds.count
                && engramHeadSizes.values.allSatisfy {
                    $0.count == orders
                        && $0.allSatisfy { $0.count == headsPerNgram && $0.allSatisfy { $0 > 0 } }
                },
        ]
        if let name = supported.filter({ !$0.value }).keys.min() {
            throw HyV4FlashError("Unsupported \(name) in config.json")
        }
    }
}
