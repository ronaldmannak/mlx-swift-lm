// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon

/// MLX Community exports. M3 packs the shared expert at row 128. Flash
/// keeps it separate and supplies one NVFP4 absolute maximum per routed row.
public struct MiniMaxM3Configuration: Decodable, Sendable {
    public static let type = "minimax_m3_vl"
    struct Text: Decodable, Sendable {
        let hiddenSize, intermediateSize, numHiddenLayers, numAttentionHeads: Int
        let numKeyValueHeads, headDim, vocabSize, rotaryDim: Int
        let denseIntermediateSize, sharedIntermediateSize, numLocalExperts: Int
        let numExpertsPerTok, nSharedExperts: Int
        let ropeTheta, rmsNormEps, swigluAlpha, swigluLimit, routedScalingFactor: Float
        let useGemmaNorm, useQkNorm, useRoutingBias, attentionOutputGate: Bool
        let hiddenAct, scoringFunc, qkNormType: String
        let moeLayerFreq: [Int]
        let sparseAttentionConfig: Sparse

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case vocabSize = "vocab_size"
            case rotaryDim = "rotary_dim"
            case denseIntermediateSize = "dense_intermediate_size"
            case sharedIntermediateSize = "shared_intermediate_size"
            case numLocalExperts = "num_local_experts"
            case numExpertsPerTok = "num_experts_per_tok"
            case nSharedExperts = "n_shared_experts"
            case ropeTheta = "rope_theta"
            case rmsNormEps = "rms_norm_eps"
            case swigluAlpha = "swiglu_alpha"
            case swigluLimit = "swiglu_limit"
            case routedScalingFactor = "routed_scaling_factor"
            case useGemmaNorm = "use_gemma_norm"
            case useQkNorm = "use_qk_norm"
            case useRoutingBias = "use_routing_bias"
            case attentionOutputGate = "attention_output_gate"
            case hiddenAct = "hidden_act"
            case scoringFunc = "scoring_func"
            case qkNormType = "qk_norm_type"
            case moeLayerFreq = "moe_layer_freq"
            case sparseAttentionConfig = "sparse_attention_config"
        }
    }
    struct Sparse: Decodable, Sendable {
        let sparseIndexDim, sparseNumIndexHeads, sparseTopkBlocks, sparseBlockSize: Int
        let sparseInitBlock, sparseLocalBlock: Int
        let sparseAttentionFreq, sparseDisableIndexValue: [Int]
        let sparseScoreType: String
        let useSparseAttention: Bool

        enum CodingKeys: String, CodingKey {
            case sparseIndexDim = "sparse_index_dim"
            case sparseNumIndexHeads = "sparse_num_index_heads"
            case sparseTopkBlocks = "sparse_topk_blocks"
            case sparseBlockSize = "sparse_block_size"
            case sparseInitBlock = "sparse_init_block"
            case sparseLocalBlock = "sparse_local_block"
            case sparseAttentionFreq = "sparse_attention_freq"
            case sparseDisableIndexValue = "sparse_disable_index_value"
            case sparseScoreType = "sparse_score_type"
            case useSparseAttention = "use_sparse_attention"
        }
    }
    struct Vision: Decodable, Sendable {
        let hiddenSize, numAttentionHeads, numHiddenLayers, intermediateSize, patchSize: Int
        let ropeTheta, layerNormEps: Float
        let hiddenAct: String
        let visionSegmentMaxFrames: Int
        let imgTokenCompressionConfig: Compression

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case numAttentionHeads = "num_attention_heads"
            case numHiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size"
            case patchSize = "patch_size"
            case ropeTheta = "rope_theta"
            case layerNormEps = "layer_norm_eps"
            case hiddenAct = "hidden_act"
            case visionSegmentMaxFrames = "vision_segment_max_frames"
            case imgTokenCompressionConfig = "img_token_compression_config"
        }
        struct Compression: Decodable, Sendable {
            let temporalPatchSize, spatialMergeSize: Int

            enum CodingKeys: String, CodingKey {
                case temporalPatchSize = "temporal_patch_size"
                case spatialMergeSize = "spatial_merge_size"
            }
        }
    }
    let modelType: String
    let textConfig: Text
    let visionConfig: Vision?
    let imageTokenIndex, videoTokenIndex, eosTokenID: Int
    let visionFeatureSelectStrategy, projectorHiddenAct: String
    let visionFeatureLayer: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case imageTokenIndex = "image_token_index"
        case videoTokenIndex = "video_token_index"
        case eosTokenID = "eos_token_id"
        case visionFeatureSelectStrategy = "vision_feature_select_strategy"
        case projectorHiddenAct = "projector_hidden_act"
        case visionFeatureLayer = "vision_feature_layer"
    }

    var packed: Bool { textConfig.sparseAttentionConfig.sparseAttentionFreq.first == 0 }

    public var hasVisionConfiguration: Bool { visionConfig != nil }
    public var layerCount: Int { textConfig.numHiddenLayers }
    public var attentionHeads: Int { textConfig.numAttentionHeads }
    public var keyValueHeads: Int { textConfig.numKeyValueHeads }
    public var headDimension: Int { textConfig.headDim }
    public var indexKeyLayers: Int {
        textConfig.sparseAttentionConfig.sparseAttentionFreq.reduce(0, +)
    }

    public static func decode(_ data: Data) throws -> Self {
        let c = try JSONDecoder().decode(Self.self, from: data)
        let t = c.textConfig
        let s = t.sparseAttentionConfig
        let schedule = [0, 0, 0] + Array(repeating: 1, count: 57)
        guard c.modelType == type, t.hiddenSize == 6144, t.numHiddenLayers == 60,
            t.vocabSize == 200064, t.numAttentionHeads == 64, t.numKeyValueHeads == 4,
            t.headDim == 128, t.rotaryDim == 64, t.ropeTheta > 0, t.rmsNormEps > 0,
            t.intermediateSize == 3072, t.denseIntermediateSize == 12288,
            t.sharedIntermediateSize == 3072, t.numLocalExperts == 128,
            t.numExpertsPerTok == 4, t.nSharedExperts == 1, t.moeLayerFreq == schedule,
            t.useGemmaNorm, t.useQkNorm, !t.attentionOutputGate, t.useRoutingBias,
            t.hiddenAct == "swigluoai", t.scoringFunc == "sigmoid", t.qkNormType == "per_head",
            s.useSparseAttention, s.sparseIndexDim == 128, s.sparseNumIndexHeads == 4,
            s.sparseTopkBlocks == 16, s.sparseBlockSize == 128, s.sparseScoreType == "max",
            s.sparseInitBlock == 0, s.sparseLocalBlock == 1,
            s.sparseAttentionFreq == (c.packed ? schedule : Array(repeating: 1, count: 60)),
            s.sparseDisableIndexValue == s.sparseAttentionFreq,
            c.imageTokenIndex == 200025, c.videoTokenIndex == 200026
        else { throw ModelFactoryError.invalidConfiguration("Unsupported MiniMax M3 decoder") }
        if let v = c.visionConfig {
            guard v.hiddenSize == 1280, v.numAttentionHeads == 16, v.numHiddenLayers == 32,
                v.intermediateSize == 5120, v.patchSize == 14, v.visionSegmentMaxFrames == 4,
                v.hiddenAct == "gelu", v.ropeTheta > 0, v.layerNormEps > 0,
                v.imgTokenCompressionConfig.temporalPatchSize == 2,
                v.imgTokenCompressionConfig.spatialMergeSize == 2,
                c.visionFeatureLayer == -1, c.visionFeatureSelectStrategy == "full",
                c.projectorHiddenAct == "gelu"
            else {
                throw ModelFactoryError.invalidConfiguration("Unsupported MiniMax vision tower")
            }
        }
        return c
    }
}

/// One layout drives both admission and reads. Each Mac owns a contiguous
/// interval of routed experts. Attention, the router and shared MLP are replicated.
public struct MiniMaxM3Checkpoint: Sendable {
    struct Tensor: Sendable {
        let file: URL
        let offset: Int
        let bytes: Int
        let shape: [Int]
        let dtype: DType
        var rowBytes: Int { bytes / shape[0] }
    }

    struct Quant: Sendable {
        let bits, group: Int
        let mode: QuantizationMode
    }

    let config: MiniMaxM3Configuration
    let vision: Bool
    public let rows: Range<Int>
    let tensors: [String: Tensor]
    let formats: [String: Quant]
    private let directory: URL
    private let configurationData: Data
    let fixedBytes: Int
    public let expertBytes: Int
    static var incomplete: ModelFactoryError {
        .invalidConfiguration("Incomplete MiniMax M3 checkpoint")
    }
    public var residentBytes: Int { fixedBytes + rows.count * expertBytes * 57 }
    // A streamed prefill may select every local expert. Allow both the
    // immutable row copies and the contiguous bank built from them.
    public var streamedBytes: Int { fixedBytes + 2 * rows.count * expertBytes }

    static func partition(rank: Int, count: Int) throws -> Range<Int> {
        guard [1, 2].contains(count), (0 ..< count).contains(rank) else {
            throw ModelFactoryError.invalidConfiguration("MiniMax requires one or two ranks")
        }
        return (rank * (128 / count)) ..< ((rank + 1) * (128 / count))
    }

    /// Keep small grants spread out. Above half capacity, fill early
    /// layers first while leaving at least half the rows in every other layer.
    static func capacities(slots: Int, rows: Int, layers: Int = 57) -> [Int] {
        let budget = min(max(0, slots), rows * layers)
        let base = min(rows / 2, budget / layers)
        let extra = budget - base * layers
        return (0 ..< layers).map { i in
            if base < rows / 2 { return base + (i < extra ? 1 : 0) }
            return base + min(rows - base, max(0, extra - i * (rows - base)))
        }
    }

    /// With nil vision, discover the tower from the weights. Text-only exports can
    /// still include a vision configuration. Only rank zero runs the tower.
    public init(directory: URL, vision: Bool? = nil, rank: Int = 0, count: Int = 1) throws {
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        try self.init(directory: directory, data: data, vision: vision, rank: rank, count: count)
    }

    private init(directory: URL, data: Data, vision: Bool?, rank: Int, count: Int) throws {
        self.directory = directory
        configurationData = data
        let inspectVision = rank == 0 && vision != false
        let c = try MiniMaxM3Configuration.decode(data)
        config = c
        rows = try Self.partition(rank: rank, count: count)
        let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard let quant = root?["quantization"] as? [String: Any],
            vision != true || (rank == 0 && c.visionConfig != nil)
        else {
            throw ModelFactoryError.invalidConfiguration("Expected quantized MiniMax MLX weights")
        }
        var table = [String: Tensor]()
        for file in try safetensorWeightURLs(in: directory) {
            guard
                file.standardizedFileURL.deletingLastPathComponent().path
                    == directory.standardizedFileURL.path,
                file.pathExtension == "safetensors",
                let length = try file.resolvingSymlinksInPath().resourceValues(forKeys: [
                    .fileSizeKey
                ]).fileSize
            else { throw Self.incomplete }
            let header = try safetensorHeader(url: file, limit: 100_000_000)
            for (key, value) in header.entries {
                guard key.hasPrefix("language_model.") || (inspectVision && Self.isVision(key))
                else { continue }
                guard let entry = value as? [String: Any], let dtype = entry["dtype"] as? String,
                    let type = Self.types[dtype], let shape = entry["shape"] as? [Int],
                    !shape.isEmpty, shape.allSatisfy({ $0 > 0 && $0 <= 1_000_000 }),
                    let bounds = entry["data_offsets"] as? [Int], bounds.count == 2,
                    bounds[0] >= 0, bounds[0] < bounds[1], bounds[1] <= length - header.dataStart,
                    table[key] == nil
                else { throw Self.incomplete }
                let bytes = bounds[1] - bounds[0]
                var size = type.size
                for d in shape {
                    guard size <= bytes / d else { throw Self.incomplete }
                    size *= d
                }
                guard size == bytes else { throw Self.incomplete }
                table[key] = Tensor(
                    file: file, offset: header.dataStart + bounds[0], bytes: bytes,
                    shape: shape, dtype: type)
            }
        }
        var formats = [String: Quant]()
        var used = Set<String>()
        var expertRowBytes = 0
        func require(
            _ name: String, _ shape: [Int], _ types: [DType] = [.bfloat16, .float16, .float32]
        ) throws {
            guard let tensor = table[name], tensor.shape == shape, types.contains(tensor.dtype)
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Invalid or missing MiniMax tensor \(name)")
            }
            if used.insert(name).inserted, name.contains(".switch_mlp.") {
                expertRowBytes += tensor.rowBytes
            }
        }
        func linear(
            _ name: String, _ input: Int, _ output: Int, bias: Bool = false, experts: Int? = nil
        ) throws {
            let shape = (experts.map { [$0] } ?? []) + [output]
            if bias { try require(name + ".bias", [output]) }
            guard table[name + ".scales"] != nil else {
                guard experts == nil else { throw Self.incomplete }
                return try require(name + ".weight", shape + [input])
            }
            let q = quant[name] as? [String: Any] ?? quant
            guard let bits = q["bits"] as? Int, let group = q["group_size"] as? Int,
                let mode = QuantizationMode(rawValue: q["mode"] as? String ?? "affine"),
                (mode == .affine && [2, 3, 4, 5, 6, 8].contains(bits)
                    && [32, 64, 128].contains(group))
                    || (mode == .mxfp8 && bits == 8 && group == 32)
                    || (mode == .nvfp4 && bits == 4 && group == 16 && experts != nil),
                input % group == 0
            else { throw Self.incomplete }
            try require(name + ".weight", shape + [input * bits / 32], [.uint32])
            try require(
                name + ".scales", shape + [input / group],
                mode == .affine ? [.bfloat16, .float16, .float32] : [.uint8])
            if mode == .affine { try require(name + ".biases", shape + [input / group]) }
            if let experts, mode == .nvfp4 {
                try require(name + ".global_scale", [experts], [.float32])
            }
            formats[name] = .init(bits: bits, group: group, mode: mode)
        }
        func mlp(_ name: String, _ width: Int, experts: Int? = nil) throws {
            try linear(name + ".gate_proj", 6144, width, experts: experts)
            try linear(name + ".up_proj", 6144, width, experts: experts)
            try linear(name + ".down_proj", width, 6144, experts: experts)
        }
        let base = "language_model.model."
        try linear(base + "embed_tokens", 6144, 200064)
        try linear("language_model.lm_head", 6144, 200064)
        try require(base + "norm.weight", [6144])
        var rowBytes: Int?
        for i in 0 ..< 60 {
            let layer = base + "layers.\(i)."
            try require(layer + "input_layernorm.weight", [6144])
            try require(layer + "post_attention_layernorm.weight", [6144])
            let a = layer + "self_attn."
            for (name, width) in [
                ("q", 8192), ("k", 512), ("v", 512), ("index_q", 512), ("index_k", 128),
            ] {
                if name.hasPrefix("index"),
                    c.textConfig.sparseAttentionConfig.sparseAttentionFreq[i] == 0
                {
                    continue
                }
                try linear(a + name + "_proj", 6144, width)
                if name != "v" { try require(a + name + "_norm.weight", [128]) }
            }
            try linear(a + "o_proj", 8192, 6144)
            if i < 3 {
                try mlp(layer + "mlp", 12288)
                continue
            }
            let m = layer + "block_sparse_moe."
            try linear(m + "gate", 6144, 128)
            try require(m + "e_score_correction_bias", [128])
            let bank = m + "switch_mlp"
            expertRowBytes = 0
            if c.packed {
                try linear(bank + ".gate_up_proj", 6144, 6144, experts: 129)
                try linear(bank + ".down_proj", 3072, 6144, experts: 129)
            } else {
                try mlp(m + "shared_experts", 3072)
                try mlp(bank, 3072, experts: 128)
            }
            let bytes = expertRowBytes
            guard rowBytes == nil || rowBytes == bytes else { throw Self.incomplete }
            rowBytes = bytes
        }
        self.vision = vision ?? table.keys.contains(where: Self.isVision)
        if self.vision {
            guard c.visionConfig != nil else { throw Self.incomplete }
            let tower = "vision_tower.vision_model."
            try require(tower + "embeddings.patch_embedding.weight", [1280, 3, 2, 14, 14])
            func norm(_ path: String) throws {
                try require(path + ".weight", [1280])
                try require(path + ".bias", [1280])
            }
            try norm(tower + "pre_layrnorm")
            for i in 0 ..< 32 {
                let p = tower + "encoder.layers.\(i)."
                try norm(p + "layer_norm1")
                try norm(p + "layer_norm2")
                for name in ["q", "k", "v", "out"] {
                    try linear(p + "self_attn." + name + "_proj", 1280, 1280, bias: true)
                }
                try linear(p + "mlp.fc1", 1280, 5120, bias: true)
                try linear(p + "mlp.fc2", 5120, 1280, bias: true)
            }
            for (name, input) in [("multi_modal_projector", 1280), ("patch_merge_mlp", 24576)] {
                try linear(name + ".linear_1", input, 6144, bias: true)
                try linear(name + ".linear_2", 6144, 6144, bias: true)
            }
        }
        guard used.count == table.count, let rowBytes else { throw Self.incomplete }
        tensors = table
        self.formats = formats
        expertBytes = rowBytes
        let total = table.reduce(0) { bytes, entry in
            bytes
                + (Self.isDecoderNorm(entry.key)
                    ? entry.value.shape[0] * DType.float32.size : entry.value.bytes)
        }
        fixedBytes = total - 128 * 57 * rowBytes
    }

    static func resolve(
        _ configuration: ResolvedModelConfiguration, data: Data, admitted: Self?
    ) throws -> Self {
        guard configuration.inkling2ExpertPlan == nil, configuration.qwen4ExpertPlan == nil,
            configuration.weightFileSelection == .automatic
        else {
            throw ModelFactoryError.invalidConfiguration("Incompatible MiniMax weight selection")
        }
        let rank = try configuration.tensorParallelGroup?.rank ?? 0
        let count = try configuration.tensorParallelGroup?.size ?? 1
        let excludeVision = configuration.excludedComponents.contains(.vision)
        let directory = configuration.modelDirectory
        guard let admitted else {
            return try Self(
                directory: directory, data: data, vision: excludeVision ? false : nil,
                rank: rank, count: count)
        }
        guard try admitted.rows == partition(rank: rank, count: count),
            admitted.directory.standardizedFileURL == directory.standardizedFileURL,
            admitted.configurationData == data, !excludeVision || !admitted.vision
        else { throw ModelFactoryError.invalidConfiguration("Mismatched MiniMax checkpoint") }
        return admitted
    }

    func validate(tokenizer: any Tokenizer) throws {
        guard vision else { return }
        guard tokenizer.convertTokenToId("]<]image[>[") == config.imageTokenIndex,
            tokenizer.convertTokenToId("]<]video[>[") == config.videoTokenIndex
        else { throw ModelFactoryError.invalidConfiguration("Missing MiniMax vision markers") }
    }

    static func isDecoderNorm(_ name: String) -> Bool {
        name.hasPrefix("language_model.") && name.hasSuffix("norm.weight")
    }

    static func isVision(_ name: String) -> Bool {
        name.hasPrefix("vision_tower.") || name.hasPrefix("multi_modal_projector.")
            || name.hasPrefix("patch_merge_mlp.")
    }

    private static let types: [String: DType] = [
        "U32": .uint32, "U8": .uint8, "BF16": .bfloat16, "F16": .float16, "F32": .float32,
    ]
}
