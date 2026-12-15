// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

enum FixturePrecision: String {
    case float
    case fourBit = "4-bit"
    case mixed = "mixed 4/8-bit"
}

let deepseekFixtureText = """
    {
        "model_type": "deepseek_v41", "vocab_size": 128, "hidden_size": 64,
        "num_hidden_layers": 3, "num_attention_heads": 4, "head_dim": 32,
        "q_lora_rank": 32, "qk_rope_head_dim": 8, "o_groups": 2, "o_lora_rank": 32,
        "moe_intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2,
        "sliding_window": 4, "compress_ratios": [0, 2, 2], "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1, 2], "index_n_heads": 4, "index_head_dim": 32,
        "index_topk": 3
    }
    """

func initializeDeepseekWeights(_ model: Module) throws {
    // Checkpoint placeholders default to zero, which would always select the same experts.
    var updates: [String: MLXArray] = [:]
    for (key, value) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 })
    where key.hasSuffix("mlp.gate.weight") || key.hasSuffix("_hc.fn")
        || key.hasSuffix("mlp.gate.bias_vl") || key.hasPrefix("image_")
    {
        updates[key] = MLXRandom.uniform(low: -0.03, high: 0.03, value.shape)
    }
    try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
}

func makeDeepseek(precision: FixturePrecision, group: MLXDistributed.Group?) async throws
    -> DeepseekV41Model
{
    MLXRandom.seed(41)
    let config = try JSONDecoder().decode(
        DeepseekV41Configuration.self, from: Data(deepseekFixtureText.utf8))
    var model = DeepseekV41Model(config)
    model.train(false)
    try initializeDeepseekWeights(model)
    switch precision {
    case .float: break
    case .fourBit:
        quantize(model: model, groupSize: 32, bits: 4)
    case .mixed:
        quantize(model: model) { path, _ in
            guard path.hasSuffix("_proj") else { return nil }
            return (32, path.contains(".switch_mlp.") ? 4 : 8, .affine)
        }
    }
    eval(model)
    if let group {
        let before = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        if precision == .mixed {
            guard let path = ProcessInfo.processInfo.environment["MLX_TEST_CHECKPOINT_DIR"] else {
                throw ModelFactoryError.invalidConfiguration(
                    "Run the test using Tests/ShardedDecodeParity/run.sh")
            }
            let directory = URL(fileURLWithPath: path)
            if try group.rank == 0 {
                try writeMixedCheckpoint(model, to: directory)
            }
            // Both ranks read a single checkpoint once rank 0 has finished writing it.
            eval(MLXDistributed.allSum(MLXArray(Int32(1)), group: group))
            model = DeepseekV41Model(config)
            try await loadShardedWeights(
                modelDirectory: directory, model: model, group: group,
                quantization: .init(groupSize: 32, bits: 4))
            model.train(false)
            eval(MLXDistributed.allSum(MLXArray(Int32(1)), group: group))
        } else {
            try model.shard(group: group)
            eval(model)
        }
        let after = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        let splitAxes = [
            "self_attn.q_b_proj.weight": 0, "self_attn.sinks": 0,
            "self_attn.o_a_proj.weight": 0, "self_attn.o_b_proj.weight": 1,
            "mlp.experts.switch_mlp.gate_proj.weight": 1,
            "mlp.experts.switch_mlp.down_proj.weight": 2,
            "mlp.shared_experts.gate_proj.weight": 0,
            "mlp.shared_experts.down_proj.weight": 1,
        ]
        for layer in 0 ..< 3 {
            for (suffix, axis) in splitAxes {
                let path = "model.layers.\(layer).\(suffix)"
                guard var expected = before[path], axis < expected.count else {
                    throw ModelFactoryError.invalidConfiguration("Missing projection \(path)")
                }
                expected[axis] /= try group.size
                guard after[path] == expected else {
                    throw ModelFactoryError.invalidConfiguration(
                        "Expected \(path) shape \(expected)")
                }
            }
        }
    }
    return model
}

/// Exercise the community checkpoint's individual experts and flattened output groups.
/// The 4-bit global default must be overridden for each 8-bit projection on load.
private func writeMixedCheckpoint(_ model: DeepseekV41Model, to directory: URL) throws {
    var weights: [String: MLXArray] = [:]
    let projections = ["gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"]
    for (name, tensor) in model.parameters().flattened() {
        if name.contains(".mlp.experts.switch_mlp.") {
            let path = name.components(separatedBy: ".")
            guard path.count == 8, let projection = projections[path[6]] else {
                throw ModelFactoryError.invalidConfiguration("Unexpected expert parameter \(name)")
            }
            for expert in 0 ..< tensor.dim(0) {
                let key = "layers.\(path[2]).ffn.experts.\(expert).\(projection).\(path[7])"
                weights[key] = tensor[expert]
            }
        } else if name.contains(".self_attn.o_a_proj.") {
            let key = name.replacingOccurrences(of: "model.layers.", with: "layers.")
                .replacingOccurrences(of: ".self_attn.o_a_proj.", with: ".attn.wo_a.")
            weights[key] = tensor.reshaped(-1, tensor.dim(-1))
        } else {
            weights[name] = tensor
        }
    }
    try save(arrays: weights, url: directory.appending(component: "model.safetensors"))
}
