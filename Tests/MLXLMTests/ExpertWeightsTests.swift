import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

struct ExpertWeightsTests {
    enum Family: String, CaseIterable, Sendable {
        case deepseekV2, deepseekV3, mimo, glm, glmLite, olmo, afMoE, qwen3, qwen3Next, mixtral, phi

        var sparse: Bool { self == .mixtral || self == .phi }
        var prefix: String { "model.layers.1." + (sparse ? "block_sparse_moe" : "mlp") }
        var output: String { prefix + (self == .afMoE ? ".experts" : ".switch_mlp") + ".gate_proj" }

        func key(_ index: Int, _ component: String) -> String {
            "\(prefix).experts.\(index)." + (sparse ? "w1" : "gate_proj") + ".\(component)"
        }

        func model() throws -> any LanguageModel {
            // Two tiny layers with four experts. MiMo uses a per-layer routing schedule.
            let data = Data(
                """
                {
                    "model_type": "\(rawValue)", "vocab_size": 32, "hidden_size": 8,
                    "intermediate_size": 16, "moe_intermediate_size": 8, "num_hidden_layers": 2,
                    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
                    "num_local_experts": 4, "num_experts": 4, "n_routed_experts": 4,
                    "n_shared_experts": 1, "num_experts_per_tok": 2, "num_dense_layers": 1,
                    "n_group": 2, "topk_group": 1, "norm_topk_prob": true, "routed_scaling_factor": 1,
                    "topk_method": "noaux_tc", "scoring_func": "softmax", "first_k_dense_replace": 1,
                    "moe_layer_freq": \(self == .mimo ? "[0, 1]" : "1"),
                    "q_lora_rank": 4, "kv_lora_rank": 4, "qk_rope_head_dim": 2,
                    "qk_nope_head_dim": 2, "v_head_dim": 4, "rms_norm_eps": 1e-6,
                    "rope_theta": 10000, "max_position_embeddings": 128, "attention_bias": false,
                    "original_max_position_embeddings": 128, "partial_rotary_factor": 1,
                    "hybrid_layer_pattern": [1, 0], "layer_types": ["full_attention", "full_attention"],
                    "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": true,
                    "sliding_window_size": 8, "layernorm_epsilon": 1e-6, "swa_rope_theta": 10000,
                    "swa_num_attention_heads": 2, "swa_num_key_value_heads": 1, "swa_head_dim": 4,
                    "swa_v_head_dim": 4, "linear_num_value_heads": 2, "linear_num_key_heads": 1,
                    "linear_key_head_dim": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
                    "decoder_sparse_step": 1, "shared_expert_intermediate_size": 8,
                    "mlp_only_layers": [], "full_attention_interval": 2, "tie_word_embeddings": false, "use_qk_norm": false
                }
                """.utf8)
            func config<T: Decodable>() throws -> T { try JSONDecoder().decode(T.self, from: data) }
            switch self {
            case .deepseekV2: return DeepseekV2Model(try config())
            case .deepseekV3: return DeepseekV3Model(try config())
            case .mimo: return MiMoV2FlashModel(try config())
            case .glm: return GLM4MoEModel(try config())
            case .glmLite: return GLM4MoELiteModel(try config())
            case .olmo: return OlmoEModel(try config())
            case .afMoE: return AfMoEModel(try config())
            case .qwen3: return Qwen3MoEModel(try config())
            case .qwen3Next: return Qwen3NextModel(try config())
            case .mixtral: return MixtralModel(try config())
            case .phi: return PhiMoEModel(try config())
            }
        }
    }

    @Test(arguments: Family.allCases)
    func partialGroupsThrowBeforeStacking(family: Family) throws {
        let model = try family.model()
        func prepared(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
            try model.prepareCheckpoint(ModelCheckpoint(weights: weights)).weights
        }
        for component in ["weight", "scales", "biases"] {
            var weights = [String: MLXArray]()
            for i in [2, 0, 3, 1] {
                weights[family.key(i, component)] = MLXArray([Float(i)]).reshaped(1, 1)
            }
            let output = "\(family.output).\(component)"
            let stacked = try prepared(weights)
            #expect(stacked[output]?.asArray(Float.self) == [0, 1, 2, 3])
            #expect(try prepared(stacked)[output]?.shape == [4, 1, 1])
            for index in [0, 2, 3] {
                var partial = weights
                let key = family.key(index, component)
                partial[key] = nil
                do {
                    _ = try prepared(partial)
                    Issue.record("Loaded without \(key)")
                } catch ModelFactoryError.invalidConfiguration(let message) {
                    #expect(message.contains(key))
                }
            }
            let key = family.key(3, component)
            weights[key] = MLXArray.zeros([1, 1], dtype: .uint32)
            #expect(throws: ModelFactoryError.self) { try prepared(weights) }
            weights[key] = MLXArray.zeros([1, 2])
            #expect(throws: ModelFactoryError.self) { try prepared(weights) }
        }
    }

    @Test(arguments: [Family.deepseekV3, .mimo])
    func invalidExpertScalesThrowBeforeFP8Decoding(family: Family) throws {
        let model = try family.model()
        let key = family.key(0, "weight")
        let scale = key + "_scale_inv"
        var weights = [scale: MLXArray.ones([1, 1])]
        #expect(throws: ModelFactoryError.self) {
            try model.prepareCheckpoint(ModelCheckpoint(weights: weights))
        }
        weights[key] = toFP8(MLXArray.ones([129, 2]))
        do {
            _ = try model.prepareCheckpoint(ModelCheckpoint(weights: weights))
            Issue.record("Loaded with an undersized FP8 scale")
        } catch ModelFactoryError.invalidConfiguration(let message) {
            #expect(message.contains(scale))
        }
    }

    @Test(arguments: [Family.deepseekV3, .mimo])
    func incompleteFileFailsAndValidRetryLoads(family: Family) throws {
        let model = try family.model()
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let removed = weights.removeValue(forKey: family.output + ".weight")
        let gate = try #require(removed)
        for i in 0 ..< 3 { weights[family.key(i, "weight")] = gate[i] }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("model.safetensors")
        try save(arrays: weights, url: url)
        let missing = family.key(3, "weight")
        do {
            try loadWeights(modelDirectory: dir, model: model)
            Issue.record("Loaded without \(missing)")
        } catch ModelFactoryError.invalidConfiguration(let message) {
            #expect(message.contains(missing))
        }

        weights[missing] = gate[3]
        try FileManager.default.removeItem(at: url)
        try save(arrays: weights, url: url)
        try loadWeights(modelDirectory: dir, model: model)
    }
}
