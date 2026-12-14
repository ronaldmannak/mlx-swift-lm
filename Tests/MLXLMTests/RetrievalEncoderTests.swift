import Foundation
import MLX
import Testing

@testable import MLXEmbedders

struct RetrievalEncoderTests {
    private func decoder(_ type: String) async throws -> any EmbeddingModel {
        let config = """
            {"model_type":"\(type)","hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,
            "vocab_size":24,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,
            "rms_norm_eps":1e-8,"rope_theta":1600000}
            """
        return try await EmbedderTypeRegistry.shared.createModel(
            configuration: Data(config.utf8), modelType: type)
    }

    @Test func qwen3RegistryKeepsLastTokenPooling() async throws {
        #expect(EmbedderRegistry.shared.contains(id: "microsoft/harrier-oss-v1-0.6b"))
        let model = try await decoder("qwen3")
        let checkpoint = try model.sanitize(weights: [
            "embed_tokens.weight": MLXArray.zeros([24, 16])
        ])
        #expect(checkpoint["model.embed_tokens.weight"]?.shape == [24, 16])
        #expect(model.poolingStrategy == .last)
    }

    @Test func youtuUsesMeanAfterPrompt() async throws {
        let model = try await decoder("utu")
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let pooling = loadPooling(modelDirectory: directory, model: model)
        #expect(pooling.strategy == .mean)

        // A padded document excludes BOS. Queries exclude BOS and the instruction.
        let input = MLXArray([
            1, 2, 3, 0,
            1, 5, 2, 3,
            1, 6, 2, 3,
            1, 5, 2, 4,
        ]).reshaped(4, 4)
        let positions = MLXArray(0 ..< 4)
        let mask = positions .< MLXArray([3, 4, 4, 4]).reshaped(4, 1)
        let output = model(input, positionIds: nil, tokenTypeIds: nil, attentionMask: mask)
        let h = try #require(output.hiddenStates)
        let excluded = MLXArray([1, 2, 2, 2]).reshaped(4, 1)
        let vectors = pooling(output, mask: mask .&& (positions .>= excluded))
        #expect(allClose(vectors[0], (h[0, 1] + h[0, 2]) / 2).item(Bool.self))
        #expect(allClose(vectors[1], (h[1, 2] + h[1, 3]) / 2).item(Bool.self))

        // The first content token sees the instruction but cannot see the next token.
        #expect(!allClose(h[1, 2], h[2, 2]).item(Bool.self))
        #expect(allClose(h[1, 2], h[3, 2]).item(Bool.self))
    }

    @Test func clipstralFirstEOS() throws {
        let c = ClipstralConfig(
            text_dim: 16, text_head_dim: 8, text_intermediate_size: 32, text_num_attention_heads: 2,
            text_num_hidden_layers: 1, text_vocab_size: 16, projection_dim: 8, eos_token_id: 2,
            text_norm_eps: 1e-5, text_rope_theta: 10000)
        let encoder = ClipstralTextEncoder(c)
        let tokens = MLXArray([1, 4, 2, 3, 1, 4, 2, 2, 1, 4, 2, 2]).reshaped(3, 4)
        let mask = MLXArray([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0]).reshaped(3, 4)
        let pooled = try #require(encoder(tokens, attentionMask: mask).pooledOutput)
        #expect(pooled.shape == [3, 8])
        #expect(allClose(pooled[0], pooled[1]).item(Bool.self))
        #expect(pooled[2].asArray(Float.self) == Array(repeating: 0, count: 8))
    }

    @Test func bidirectionalPadding() throws {
        let config = """
            {"model_type":"ministral3","is_causal":false,"hidden_size":32,"intermediate_size":64,
            "num_hidden_layers":1,"vocab_size":24,"num_attention_heads":2,"rms_norm_eps":0.00001}
            """
        let encoder = try NemotronEncoder(data: Data(config.utf8))
        let inputs = MLXArray([1, 4, 5, 1, 4, 6, 1, 4, 5]).reshaped(3, 3)
        let mask = MLXArray([1, 1, 0, 1, 1, 0, 1, 1, 1]).reshaped(3, 3)
        let h = try #require(encoder(inputs, attentionMask: mask).hiddenStates)
        #expect(allClose(h[0, 0], h[1, 0]).item(Bool.self))
        #expect(!allClose(h[0, 0], h[2, 0]).item(Bool.self))
        #expect(throws: DecodingError.self) {
            try NemotronEncoder(
                data: Data(config.replacingOccurrences(of: "false", with: "true").utf8))
        }
    }

    @Test func weMMRejectsGenericChatCheckpoint() {
        #expect(throws: DecodingError.self) {
            try WeMMEncoder(data: Data(#"{"model_type":"qwen3_5","text_config":{}}"#.utf8))
        }
    }
}
