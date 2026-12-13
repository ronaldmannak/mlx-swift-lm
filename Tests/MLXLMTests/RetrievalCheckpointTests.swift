import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXEmbedders

struct RetrievalCheckpointTests {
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
