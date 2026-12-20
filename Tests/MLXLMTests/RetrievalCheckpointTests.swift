import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXEmbedders

struct RetrievalCheckpointTests {
    @Test func youtuMixedPrecision() async throws {
        let config = """
            {"model_type":"utu","hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,
            "vocab_size":24,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,
            "rms_norm_eps":1e-8,"rope_theta":1600000}
            """
        let model = try await EmbedderTypeRegistry.shared.createModel(
            configuration: Data(config.utf8), modelType: "utu")
        try verifyMapping(model, from: "", to: "model.")
        try verifyMapping(model, from: "model.", to: "model.")
    }

    @Test func mixedPrecisionPaths() throws {
        let clipstral = ClipstralTextEncoder(
            ClipstralConfig(
                text_dim: 16, text_head_dim: 8, text_intermediate_size: 32,
                text_num_attention_heads: 2,
                text_num_hidden_layers: 1, text_vocab_size: 16, projection_dim: 8, eos_token_id: 2,
                text_norm_eps: 1e-5, text_rope_theta: 10000))
        let nemotron = try NemotronEncoder(
            data: Data(
                """
                {"model_type":"ministral3","is_causal":false,"hidden_size":32,"intermediate_size":64,
                "num_hidden_layers":1,"vocab_size":24,"num_attention_heads":2,"rms_norm_eps":0.00001}
                """.utf8))
        let weMM = try WeMMEncoder(
            data: Data(
                """
                {"embedding_token_id":15,"pooling_type":"LAST","text_config":{"vocab_size":16,
                "hidden_size":32,"intermediate_size":64,"num_attention_heads":2,
                "num_key_value_heads":1,"num_hidden_layers":1,"layer_types":["full_attention"]}}
                """.utf8))
        try verifyMapping(clipstral, from: "text_model.", to: "")
        try verifyMapping(clipstral, from: "", to: "")
        let standalone = try clipstral.prepareCheckpoint(
            .init(weights: [
                "embed_tokens.weight": MLXArray.ones([16, 16]),
                "vision_model.weight": MLXArray.ones([1]),
            ]))
        #expect(Set(standalone.weights.keys) == ["embed_tokens.weight"])
        try verifyMapping(nemotron, from: "", to: "model.")
        try verifyMapping(weMM, from: "model.language_model.", to: "model.")
    }

    private func verifyMapping(_ model: any EmbeddingModel, from source: String, to target: String)
        throws
    {
        let layer = "layers.0.self_attn.q_proj"
        let original = source + layer
        let mapped = target + layer
        let checkpoint = ModelCheckpoint(
            weights: [
                original + ".weight": MLXArray.zeros([32, 8], dtype: .uint32),
                original + ".scales": MLXArray.ones([32, 1]),
            ],
            weightMetadata: [original + ".weight": ["from": "shard"]],
            perLayerQuantization: .init(
                quantization: .init(groupSize: 32, bits: 4),
                perLayerQuantization: [
                    original: .quantize(.init(groupSize: 32, bits: 8)),
                    source + "norm": .skip,
                ]))
        let result = try model.prepareCheckpoint(checkpoint)
        #expect(result.weights[mapped + ".scales"] != nil)
        #expect(result.metadata(forWeight: mapped + ".weight")["from"] == "shard")
        #expect(result.perLayerQuantization?.quantization(layer: mapped)?.bits == 8)
        #expect(result.perLayerQuantization?.quantization(layer: target + "norm") == nil)
        #expect(result.perLayerQuantization?.quantization(layer: target + "other")?.bits == 4)
    }

    @Test(arguments: ["", "language_model.", "model."])
    func quantizedGemmaEmbedding(_ prefix: String) throws {
        let json = """
            {"model_type":"gemma3_text","vocab_size":32,"hidden_size":64,
            "num_hidden_layers":1,"intermediate_size":128,"sliding_window_pattern":1,
            "num_attention_heads":4,"num_key_value_heads":1,"head_dim":16}
            """
        let model = EmbeddingGemma(
            try JSONDecoder().decode(Gemma3Configuration.self, from: Data(json.utf8)))
        let path = prefix + "embed_tokens"
        let checkpoint = ModelCheckpoint(
            weights: [
                path + ".weight": MLXArray.zeros([40, 16], dtype: .uint32),
                path + ".scales": MLXArray.ones([40, 2]),
                path + ".biases": MLXArray.zeros([40, 2]),
            ],
            weightMetadata: [path + ".scales": ["source": "fixture"]],
            perLayerQuantization: .init(
                quantization: .init(groupSize: 32, bits: 4),
                perLayerQuantization: [path: .quantize(.init(groupSize: 32, bits: 8))]))
        let mapped = try model.prepareCheckpoint(checkpoint)
        #expect(mapped.weights["model.embed_tokens.weight"]?.shape == [32, 16])
        #expect(mapped.weights["model.embed_tokens.scales"]?.shape == [32, 2])
        #expect(mapped.weights["model.embed_tokens.biases"]?.shape == [32, 2])
        #expect(mapped.metadata(forWeight: "model.embed_tokens.scales")["source"] == "fixture")
        #expect(mapped.perLayerQuantization?.quantization(layer: "model.embed_tokens")?.bits == 8)
    }
}
