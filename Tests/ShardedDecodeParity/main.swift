// Copyright © 2026 Apple Inc.

// One rank of `ShardedDecodeParityTests`. Two of these, started with MLX_RANK 0 and 1 and
// the same MLX_HOSTFILE, form a group over MLX's ring backend. Each decodes the same seeded
// Qwen 3.5 and DeepSeek V4.1 models, whole and sharded, and prints its results as JSON.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--muse-checkpoint" {
    try await reportMuseCheckpoint(at: URL(fileURLWithPath: CommandLine.arguments[2]))
    exit(0)
}

if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--qwen4-checkpoint" {
    try await reportQwen4Checkpoint(at: URL(fileURLWithPath: CommandLine.arguments[2]))
    exit(0)
}

let group = try MLXDistributed.initialize(backend: .ring, strict: true)

func makeModel(experts: Int, quantized: Bool, sharded: Bool) throws -> Qwen35TextModel {
    MLXRandom.seed(11)
    let model = Qwen35TextModel(
        try JSONDecoder().decode(
            Qwen35TextConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4,
                    "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 16, "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                    "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4, "vocab_size": 64, "full_attention_interval": 2,
                    "num_experts": \(experts), "num_experts_per_tok": \(min(experts, 2)),
                    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64
                }
                """.utf8)))
    if quantized {
        // Small enough groups for each rank's half of the sharded-to-all projections.
        quantize(model: model, groupSize: 32, bits: 4)
    }
    eval(model)
    if sharded {
        try model.shard(group: group)
        eval(model)
    }
    return model
}

/// Prefill separately, then feed the argmax back for eight steps. Two rows close their
/// compressed groups on alternate steps, exercising sharding and batching together.
func decode(_ model: any LanguageModel, batched: Bool) throws -> [MLXArray] {
    var prompts: [[Int32]] = [[3, 17, 42, 8, 29, 51]]
    if batched { prompts.append([7, 18, 32]) }
    let rows = try prompts.map { _ in try model.newCache(parameters: nil) }
    var outputs = zip(prompts, rows).map { tokens, row in
        model(MLXArray(tokens).reshaped(1, -1), cache: row)[0, -1].asType(.float32)
    }
    eval(outputs)
    let cache: [KVCache] =
        batched
        ? try rows[0].indices.map { i in try mergeCaches(rows.map { $0[i] }) }
        : rows[0]
    for _ in 0 ..< 8 {
        let next = outputs.suffix(prompts.count).map { Int32(argMax($0).item(Int.self)) }
        let logits = model(MLXArray(next).reshaped(-1, 1), cache: cache).asType(.float32)
        eval(logits)
        outputs += prompts.indices.map { logits[$0, -1] }
    }
    return outputs
}

func parityReport(whole: [MLXArray], sharded: [MLXArray], gateRows: Int) -> [String: Any] {
    // Split matmuls sum in another order, so compare relative to the logits' scale.
    let scale = whole.map { abs($0).max().item(Float.self) }.max() ?? 1
    let difference =
        zip(sharded, whole).map { abs($0 - $1).max().item(Float.self) }.max() ?? .infinity
    return [
        "relativeDifference": difference / scale,
        "tokens": sharded.map { argMax($0).item(Int.self) },
        "wholeTokens": whole.map { argMax($0).item(Int.self) },
        "gateRows": gateRows,
    ]
}

func makeNoema(packed: Bool, split: Bool) async throws -> SabiNoemaModel {
    MLXRandom.seed(11)
    let config = """
        {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
        "hidden_size":64,"num_hidden_layers":64,"vocab_size":128,"intermediate_size":128,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
        "linear_value_head_dim":16,"linear_conv_kernel_dim":4,"full_attention_interval":4,
        "tie_word_embeddings":false},
        "loopres_config":{"num_loops":2,"max_loops":3,"state_policy":"A_FULL",
        "mixer_type":"loopres","loop_start":16,"loop_end":48,"lora_rank":0,
        "loopres_include_prelude":true,"loopres_exit_attn":true,"loopres_window":2,
        "loopres_query_rank":128,"loopres_num_heads":8,"loopres_granularity":"superblock"}}
        """
    let model =
        try await LLMTypeRegistry.shared.createModel(
            configuration: Data(config.utf8), modelType: "qwen3_5") as! SabiNoemaModel
    model.train(false)
    if packed { quantize(model: model, groupSize: 32, bits: 4) }
    eval(model)
    if split { try model.shard(group: group) }
    return model
}

/// Keep the image tower local to the host's forward pass. The member receives
/// only the merged row and both ranks resume ordinary text decoding afterward.
func museParity(group: MLXDistributed.Group, quantized: Bool) throws -> [String: Any] {
    let json = """
        {"model_type":"muse_glimmer","image_token_id":7,"video_token_id":8,
         "out_hidden_size":128,"projector_hidden_size":32,
         "text_config":{"hidden_size":64,"num_hidden_layers":5,"num_attention_heads":4,
          "num_key_value_heads":2,"head_dim":16,"intermediate_size":128,
          "sliding_window":8,"vocab_size":64},
         "vision_config":{"hidden_size":32,"intermediate_size":64,"num_attention_heads":2,
          "num_hidden_layers":2,"patch_size":14,"patch_temporal":2,"merge_size":2,
          "video_compression_ratio":4,
          "pos_emb_height":32,"pos_emb_width":32}}
        """
    let config = try JSONDecoder().decode(MuseGlimmerConfiguration.self, from: Data(json.utf8))
    func make(member: Bool = false) -> MuseGlimmer {
        MLXRandom.seed(17)
        let model = MuseGlimmer(config, languageOnly: member)
        if quantized {
            quantize(
                model: model, groupSize: 32, bits: 4, mode: .affine,
                filter: { path, module in
                    path.hasPrefix("language_model.") && module is Linear
                })
        }
        eval(model)
        return model
    }
    let reference = make()
    let model = try make(member: group.rank != 0)
    try model.shard(group: group)
    // A clip with two different temporal groups on either side of an image.
    let tokens = MLXArray([Int32(1), 8, 7, 8, 4]).reshaped(1, -1)
    let input = LMInput(
        text: .init(tokens: tokens),
        image: .init(
            pixels: .ones([4, 2 * 3 * 14 * 14]), frames: [THW(1, 2, 2)]),
        video: .init(
            pixels: MLXRandom.normal([32, 2 * 3 * 14 * 14], key: MLXRandom.key(3)),
            frames: [THW(2, 4, 4)]))
    let cache = try reference.newCache(parameters: nil)
    guard
        case .logits(let result) = try reference.prepare(
            input, cache: cache, state: nil,
            prefill: PrefillParameters(stepSize: 2))
    else {
        throw ModelFactoryError.invalidConfiguration("Expected Muse image logits")
    }
    let local = try group.rank == 0 ? model.encodeImages(input).features : MLXArray.zeros([3, 64])
    let features = MLXDistributed.allSum(local, group: group)
    let image = TensorParallelImageInput(features: features, indices: [1, 2, 3], positions: nil)
    let shardCache = try model.newCache(parameters: nil)
    var whole = [result.logits[0, -1]]
    var sharded = [MLXArray]()
    for range in [0 ..< 2, 2 ..< 4, 4 ..< 5] {
        let logits = model.imageLogits(
            tokens: tokens[0..., range], input: image.slice(range), cache: shardCache)
        eval(shardCache)
        if range.upperBound == 5 { sharded.append(logits[0, -1]) }
    }
    for i in 0 ..< 8 {
        let next = MLXArray([Int32(i + 9)]).reshaped(1, 1)
        whole.append(reference(next, cache: cache)[0, -1])
        sharded.append(model(next, cache: shardCache)[0, -1])
        eval(whole, sharded)
    }
    let key = "language_model.model.layers.0.self_attn.gate_proj.weight"
    let rows = model.parameters().flattened().first { $0.0 == key }?.1.dim(0) ?? 0
    return parityReport(whole: whole, sharded: sharded, gateRows: rows)
}

/// Mix full and sliding attention with short convolutions, including a sliding-window rollover.
func lfm3Parity(group: MLXDistributed.Group, packed: Bool) throws -> [String: Any] {
    let args = try JSONDecoder().decode(
        LFM3Configuration.self,
        from: Data(
            """
            {"model_type":"lfm3","vocab_size":128,"hidden_size":128,"intermediate_size":256,
             "num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,
             "conv_L_cache":7,"sliding_window":8,"tie_word_embeddings":true,
             "layer_types":["conv","sliding_attention","conv","full_attention"]}
            """.utf8))
    MLXRandom.seed(17)
    let model = LFM3Model(args)
    model.train(false)
    if packed {
        // OptiQ uses affine groups of 64 and an 8-bit tied embedding.
        quantize(model: model) { path, layer in
            let wide = layer is Embedding || path.hasSuffix(".w2") || path.hasSuffix(".o_proj")
            return (64, wide ? 8 : 4, .affine)
        }
    }
    eval(model)
    let whole = try decode(model, batched: false)
    let original = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    try model.shard(group: group)
    let shard = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    guard model.kvHeads == [0, 1, 0, 1], shard.count == original.count else {
        throw ModelFactoryError.invalidConfiguration("Unexpected LFM3 shard layout")
    }
    for (name, weight) in original {
        let split =
            name.contains(".feed_forward.")
            || (name.contains(".self_attn.") && name.contains("_proj."))
        guard shard[name]?.nbytes == weight.nbytes / (split ? 2 : 1) else {
            throw ModelFactoryError.invalidConfiguration("Unexpected LFM3 shard size for \(name)")
        }
    }
    let rows = shard["model.layers.0.feed_forward.w1.weight"]?.dim(0) ?? 0
    return try parityReport(whole: whole, sharded: decode(model, batched: false), gateRows: rows)
}

func runParity() async throws {
    var report: [String: Any] = try ["rank": group.rank, "size": group.size]
    for bits: Int? in [nil, 4, 8] {
        let precision = bits.map { "\($0)-bit" } ?? "float"
        report["ricursive, \(precision)"] = try await ricursiveParity(group: group, bits: bits)
    }
    for packed in [false, true] {
        report["lfm3, \(packed ? "mixed 4/8-bit" : "float")"] = try lfm3Parity(
            group: group, packed: packed)
        let whole = try await decode(makeNoema(packed: packed, split: false), batched: true)
        let sharded = try await makeNoema(packed: packed, split: true)
        let key = "language_model.model.layers.0.mlp.gate_proj.weight"
        let rows = sharded.parameters().flattened().first { $0.0 == key }?.1.dim(0) ?? 0
        report["noema, \(packed ? "4-bit" : "float")"] = try parityReport(
            whole: whole, sharded: decode(sharded, batched: true), gateRows: rows)
    }
    for packed in [false, true] {
        func cascade(_ split: Bool) throws -> NemotronHModel {
            MLXRandom.seed(11)
            let args = try JSONDecoder().decode(
                NemotronHConfiguration.self,
                from: Data(
                    """
                    {"model_type":"nemotron_h","vocab_size":128,"hidden_size":64,
                     "num_attention_heads":4,"num_key_value_heads":1,"head_dim":16,
                     "hybrid_override_pattern":"ME*E","mamba_num_heads":4,"mamba_head_dim":16,
                     "ssm_state_size":16,"conv_kernel":4,"n_groups":2,
                     "moe_intermediate_size":96,"moe_shared_expert_intermediate_size":64,
                     "n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1}
                    """.utf8))
            let model = NemotronHModel(args)
            if packed {
                // Like Cascade, quantize every block so MLXNN receives a dense layer array.
                quantize(model: model, groupSize: 32, bits: 4)
            }
            eval(model)
            if split { try model.shard(group: group) }
            return model
        }
        let whole = try decode(cascade(false), batched: false)
        let sharded = try cascade(true)
        let key = "backbone.layers.1.mixer.switch_mlp.fc1.weight"
        let rows = sharded.parameters().flattened().first { $0.0 == key }?.1.dim(1) ?? 0
        report["cascade, \(packed ? "4-bit" : "float")"] = try parityReport(
            whole: whole, sharded: decode(sharded, batched: false), gateRows: rows)
    }
    for architecture in ["dense", "moe", "deepseek_v41"] {
        let deepseek = architecture == "deepseek_v41"
        let dense = architecture == "dense"
        let precisions: [FixturePrecision] =
            deepseek ? [.float, .fourBit, .mixed, .omlx] : [.float, .fourBit]
        for precision in precisions {
            func make(sharded: Bool) async throws -> any LanguageModel {
                if deepseek {
                    return try await makeDeepseek(
                        precision: precision, group: sharded ? group : nil)
                }
                return try makeModel(
                    experts: dense ? 0 : 4, quantized: precision == .fourBit, sharded: sharded)
            }
            let whole = try await decode(make(sharded: false), batched: deepseek)
            let shardedModel = try await make(sharded: true)
            let sharded = try decode(shardedModel, batched: deepseek)
            // This rank's rows of the first layer's gate projection: half of the whole.
            let prefix = dense ? "" : deepseek ? "experts.switch_mlp." : "switch_mlp."
            let gateKey = "model.layers.0.mlp.\(prefix)gate_proj.weight"
            let gateRows =
                shardedModel.parameters().flattened().first { $0.0 == gateKey }?
                .1.dim(dense ? 0 : 1) ?? 0
            report["\(architecture), \(precision.rawValue)"] = parityReport(
                whole: whole, sharded: sharded, gateRows: gateRows)
        }
    }

    for packed in [false, true] {
        func nano(_ split: Bool) throws -> NemoChonkModel {
            MLXRandom.seed(11)
            let args = try JSONDecoder().decode(
                NemoChonkConfiguration.self,
                from: Data(
                    """
                    {"model_type": "nemochonk", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
                    "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 1,
                    "head_dim": 32, "rms_norm_eps": 1e-05,
                    "hybrid_layer_pattern": "M-*EME", "squared_relu_tanh_clamp_scale": 16.0,
                    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 32,
                    "conv_kernel_size": 4, "num_householder": 3},
                    "dsa": {"topk": 4, "n_heads": 2,
                    "head_dim": 32, "norm_eps": 1e-06},
                    "moe": {"num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16,
                    "expert_hidden_dim": 64, "expert_latent_dim": 32,
                    "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
                    "residual": {"wide_residual": {"num_residuals": 3}}}
                    """.utf8))
            let model = NemoChonkModel(args)
            if packed { quantize(model: model, groupSize: 32, bits: 4) }
            if split { try model.shard(group: group) }
            model.train(false)
            return model
        }
        let whole = try decode(nano(false), batched: true)
        let sharded = try nano(true)
        let key = "model.layers.1.mlp.switch_mlp.w1.weight"
        let rows = sharded.parameters().flattened().first { $0.0 == key }?.1.dim(1) ?? 0
        report["nano, \(packed ? "4-bit" : "float")"] = try parityReport(
            whole: whole, sharded: decode(sharded, batched: true), gateRows: rows)
    }
    report["deepseek_v41, image"] = try await deepseekImageParity(group: group)
    report["muse_glimmer, float"] = try museParity(group: group, quantized: false)
    report["muse_glimmer, 4-bit"] = try museParity(group: group, quantized: true)
    let json = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
    print(String(decoding: json, as: UTF8.self))
}

try await runParity()
