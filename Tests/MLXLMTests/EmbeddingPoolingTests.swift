import Foundation
import MLX
import Testing

@testable import MLXEmbedders

struct EmbeddingPoolingTests {
    @Test("SPECTER3-small loads bare Gemma3TextModel weights")
    func specter3Backbone() throws {
        let json = """
            {
                "model_type": "gemma3_text", "vocab_size": 32, "hidden_size": 16,
                "num_hidden_layers": 1, "intermediate_size": 32, "sliding_window_pattern": 1,
                "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8
            }
            """
        let config = try JSONDecoder().decode(Gemma3Configuration.self, from: Data(json.utf8))
        let model = EmbeddingGemma(config)

        // One layer from allenai/specter3-small with reduced tensor dimensions.
        let shapes = [
            "embed_tokens.weight": [32, 16],
            "layers.0.input_layernorm.weight": [16],
            "layers.0.mlp.down_proj.weight": [16, 32],
            "layers.0.mlp.gate_proj.weight": [32, 16],
            "layers.0.mlp.up_proj.weight": [32, 16],
            "layers.0.post_attention_layernorm.weight": [16],
            "layers.0.post_feedforward_layernorm.weight": [16],
            "layers.0.pre_feedforward_layernorm.weight": [16],
            "layers.0.self_attn.k_norm.weight": [8],
            "layers.0.self_attn.k_proj.weight": [8, 16],
            "layers.0.self_attn.o_proj.weight": [16, 32],
            "layers.0.self_attn.q_norm.weight": [8],
            "layers.0.self_attn.q_proj.weight": [32, 16],
            "layers.0.self_attn.v_proj.weight": [8, 16],
            "norm.weight": [16],
        ]
        let weights = shapes.mapValues { MLXArray.zeros($0, dtype: .bfloat16) }
        let sanitized = model.sanitize(weights: weights)
        #expect(Set(sanitized.keys) == Set(weights.keys.map { "model." + $0 }))
        try model.update(parameters: .unflattened(sanitized), verify: .all)
    }

    @Test("Last-token pooling selects the final nonzero entry in a 1-D mask")
    func lastTokenWithOneDimensionalMask() {
        let states = MLXArray([Float(1), 2, 3, 4, 5, 6]).reshaped(1, 3, 2)
        let output = EmbeddingModelOutput(hiddenStates: states, pooledOutput: nil)
        let pooled = Pooling(strategy: .last)(output, mask: MLXArray([Float(1), 0.5, 0]))
        #expect(pooled.shape == [1, 2])
        #expect(pooled.asArray(Float.self) == [3, 4])
    }

    @Test func compactLastToken() throws {
        let data = Data(#"{"embedding_dimension":1,"pooling_mode":"lasttoken"}"#.utf8)
        let pooling = Pooling(
            config: try JSONDecoder().decode(PoolingConfiguration.self, from: data))
        let h = MLXArray([Float(1), 2, 3, 4, 5, 6]).reshaped(3, 2, 1)
        let mask = MLXArray([0, 1, 1, 0, 0, 0]).reshaped(3, 2)
        let v = pooling(EmbeddingModelOutput(hiddenStates: h, pooledOutput: nil), mask: mask)
        #expect(v.asArray(Float.self) == [2, 3, 0])
    }

    @Test("Last-token pooling uses the final non-padding token")
    func testLastPoolingRespectsMask() {
        let hiddenStates = MLXArray([
            1.0 as Float, 2.0,
            3.0, 4.0,
            5.0, 6.0,
            10.0, 20.0,
            30.0, 40.0,
            50.0, 60.0,
        ]).reshaped(2, 3, 2)
        let mask =
            MLXArray([
                1 as Int32, 1, 0,
                1, 1, 1,
            ]).reshaped(2, 3) .== MLXArray(Int32(1))

        let pooled = Pooling(strategy: .last)(
            EmbeddingModelOutput(hiddenStates: hiddenStates, pooledOutput: nil),
            mask: mask
        )
        pooled.eval()

        #expect(pooled.shape == [2, 2])
        #expect(pooled[0].asArray(Float.self) == [3.0, 4.0])
        #expect(pooled[1].asArray(Float.self) == [50.0, 60.0])
    }

    @Test("Qwen3 falls back to model-defined pooling when 1_Pooling metadata is missing")
    func testQwen3FallbackPoolingStrategy() throws {
        let config = try JSONDecoder().decode(
            Qwen3Configuration.self,
            from: Data(
                """
                {
                  "hidden_size": 1024,
                  "num_hidden_layers": 1,
                  "intermediate_size": 1536,
                  "num_attention_heads": 16,
                  "rms_norm_eps": 0.000001,
                  "vocab_size": 1024,
                  "num_key_value_heads": 8,
                  "head_dim": 64
                }
                """.utf8))
        let model = Qwen3Model(config)
        let modelDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(
            at: modelDirectory, withIntermediateDirectories: true)

        let pooling = loadPooling(modelDirectory: modelDirectory, model: model)

        #expect(pooling.strategy == .last)
        #expect(pooling.dimension == nil)
    }

    @Test("PoolingConfiguration decodes when optional pooling_mode flags are missing")
    func testPoolingConfigurationDecodesWithMissingFlags() throws {
        // all-MiniLM-L6-v2 shape: `pooling_mode_lasttoken` is absent from the config.
        let config = try JSONDecoder().decode(
            PoolingConfiguration.self,
            from: Data(
                """
                {
                  "word_embedding_dimension": 384,
                  "pooling_mode_cls_token": false,
                  "pooling_mode_mean_tokens": true,
                  "pooling_mode_max_tokens": false
                }
                """.utf8))

        #expect(config.dimension == 384)
        #expect(config.poolingModeLastToken == false)

        let pooling = Pooling(config: config)
        #expect(pooling.strategy == .mean)
        #expect(pooling.dimension == 384)
    }
}
