// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Testing

@testable import MLXLLM

struct LFM3DFlash2ReplayTests {
    // Top-level configuration at LiquidAI/LFM3-1.7B-DFlash2@2e542886.
    private func checkpoint(_ changes: [String: Any] = [:]) throws -> Data {
        var fields: [String: Any] = [
            "architectures": ["DFlash2DraftLfm3"], "model_type": "lfm3_dflash2_draft",
            "target_model": "LiquidAI/LFM3-1.7B", "torch_dtype": "bfloat16",
            "hidden_size": 2048, "intermediate_size": 6144, "vocab_size": 128000,
            "num_hidden_layers": 5, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "max_position_embeddings": 128000, "rope_theta": 1_000_000,
            "norm_eps": 1e-5, "rope_is_neox_style": false, "target_layer_ids": [2, 6, 10, 18, 22],
            "conv_group_size": 16, "conv_kernel_size": 2, "selector_rank": 256,
            "selector_top_k": 16, "block_size": 16, "prediction_tokens": 15,
            "verified_anchor_tokens": 1,
        ]
        fields.merge(changes) { _, new in new }
        return try JSONSerialization.data(withJSONObject: fields)
    }

    @Test func textConfiguration() throws {
        let data = try checkpoint()
        let config = try LFM3DFlash2Replay.configuration(data)
        #expect(config.interleavedRoPE)
        #expect(config.ropeTheta == 1_000_000)
        #expect(config.rmsNormEps == 1e-5)
        #expect(config.isDFlash2)
        #expect(config.numTargetLayers == 24)
        #expect(config.dflash.targetLayerIds == [2, 6, 10, 18, 22])
        #expect(config.dflash.maskTokenId == 124893)
        #expect(config.layerTypes == Array(repeating: "full_attention", count: 5))
        for layer in 0 ..< config.hiddenLayers {
            #expect(config.contextWindow(forLayer: layer) == Int.max)
            #expect(!config.attendsCausally(layer: layer))
        }
        #expect(!DFlash2Configuration().interleavedRoPE)
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(DFlash2Configuration.self, from: data)
        }
    }

    @Test func incompatibleDrafts() throws {
        let mismatches: [String: Any] = [
            "target_model": "LiquidAI/LFM3-VL-2B", "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3", "vocab_size": 49152, "hidden_size": 1024,
            "target_layer_ids": [2, 6, 10, 14, 22], "mask_token_id": 0, "selector_top_k": 32,
            "rope_is_neox_style": true, "prediction_tokens": 16, "torch_dtype": "float16",
        ]
        for (field, value) in mismatches {
            let data = try checkpoint([field: value])
            #expect(throws: (any Error).self, "Expected rejection when changing \(field)") {
                try LFM3DFlash2Replay.configuration(data)
            }
        }
    }

    @Test func nativeNames() throws {
        let cases = [
            ("layers.0.self_attn.q_layernorm.weight", "layers.0.self_attn.q_norm.weight"),
            ("layers.1.self_attn.k_layernorm.weight", "layers.1.self_attn.k_norm.weight"),
            ("layers.2.self_attn.out_proj.weight", "layers.2.self_attn.o_proj.weight"),
            ("layers.3.mlp.w1.weight", "layers.3.mlp.gate_proj.weight"),
            ("layers.3.mlp.w2.weight", "layers.3.mlp.down_proj.weight"),
            ("layers.3.mlp.w3.weight", "layers.3.mlp.up_proj.weight"),
            (
                "candidate_selector.predecessor_codebook",
                "candidate_selector.predecessor_codebook.weight"
            ),
            (
                "candidate_selector.successor_codebook",
                "candidate_selector.successor_codebook.weight"
            ),
            ("layers.4.mlp_conv.base_kernel", "layers.4.mlp_conv.base_kernel"),
        ]
        let weights = Dictionary(
            uniqueKeysWithValues: cases.enumerated().map { ($1.0, MLXArray($0)) })
        let result = try LFM3DFlash2Replay.remap(weights)
        #expect(result.count == cases.count)
        for (index, pair) in cases.enumerated() {
            #expect(result[pair.1]?.item(Int.self) == index)
        }
        #expect(throws: (any Error).self) {
            try LFM3DFlash2Replay.remap([
                "layers.0.mlp.gate_proj.weight": MLXArray(0),
                "layers.0.mlp.w1.weight": MLXArray(1),
            ])
        }
    }
}
