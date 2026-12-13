import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXEmbedders

struct RetrievalPortTests {
    private func weMMConfig(marker: Int) -> Data {
        let json = """
            {"embedding_token_id":\(marker),"pooling_type":"LAST",
             "text_config":{"vocab_size":16,"hidden_size":32,"intermediate_size":64,
             "num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":1,
             "layer_types":["full_attention"]}}
            """
        return Data(json.utf8)
    }

    @Test(arguments: [-1, 16])
    func weMMRejectsInvalidMarker(_ marker: Int) {
        #expect(throws: DecodingError.self) {
            try WeMMEncoder(data: weMMConfig(marker: marker))
        }
    }

    @Test func weMMPoolsLastUnmaskedMarker() throws {
        let encoder = try withRandomState(MLXRandom.RandomState(seed: 7)) {
            try WeMMEncoder(data: weMMConfig(marker: 15))
        }
        let tokens = MLXArray([1, 15, 15, 3, 1, 15, 15, 3, 1, 2, 15, 15]).reshaped(3, 4)
        let mask = MLXArray([1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0]).reshaped(3, 4)
        let pooled = try #require(encoder(tokens, attentionMask: mask).pooledOutput)
        let hidden = encoder.model(tokens).asType(.bfloat16)
        let norm = MLXLinalg.norm(hidden, ord: 2, axis: -1, keepDims: true)
        let states = hidden.asType(.float32) / norm.asType(.float32)
        #expect(encoder.poolingStrategy == Pooling.Strategy.none)
        #expect(pooled.shape == [3, 32])
        #expect(allClose(pooled[0], states[0, 2]).item(Bool.self))
        #expect(allClose(pooled[1], states[1, 1]).item(Bool.self))
        #expect(pooled[2].asArray(Float.self) == Array(repeating: 0, count: 32))
    }

    @Test func nemotronUsesBackboneConfiguration() throws {
        func config(causal: Bool) -> Data {
            let json = """
                {"vocab_size":48,"is_causal":false,
                 "text_config":{"vocab_size":16,"is_causal":\(causal),"hidden_size":32,
                 "intermediate_size":64,"num_attention_heads":2,"num_hidden_layers":1,
                 "rms_norm_eps":0.00001}}
                """
            return Data(json.utf8)
        }
        let encoder = try NemotronEncoder(data: config(causal: false))
        #expect(encoder.vocabularySize == 16)
        #expect(throws: DecodingError.self) {
            try NemotronEncoder(data: config(causal: true))
        }
    }

    @Test func internalProjectionsIgnoreExternalPooling() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let folder = root.appending(path: "1_Pooling")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = #"{"word_embedding_dimension":32,"pooling_mode_mean_tokens":true}"#
        try Data(config.utf8).write(to: folder.appending(path: "config.json"))
        let weMM = try WeMMEncoder(data: weMMConfig(marker: 15))
        for model in [weMM, clipstral()] as [any EmbeddingModel] {
            let pooling = loadPooling(modelDirectory: root, model: model)
            #expect(pooling.strategy == .none)
            #expect(pooling.dimension == nil)
        }
    }

    private func clipstral() -> ClipstralTextEncoder {
        let config = ClipstralConfig(
            text_dim: 16, text_head_dim: 8, text_intermediate_size: 32, text_num_attention_heads: 2,
            text_num_hidden_layers: 1, text_vocab_size: 16, projection_dim: 8, eos_token_id: 2,
            text_norm_eps: 1e-5, text_rope_theta: 10000)
        return ClipstralTextEncoder(config)
    }

    @Test func clipstralPreservesSavedTextWeights() {
        let encoder = clipstral()
        #expect(encoder.poolingStrategy == Pooling.Strategy.none)
        let weights = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        var wrapped = Dictionary(
            uniqueKeysWithValues: weights.map { ("text_model." + $0.key, $0.value) })
        wrapped["vision_model.norm.weight"] = MLXArray.ones([16])
        let text = encoder.sanitize(weights: wrapped)
        #expect(Set(text.keys) == Set(weights.keys))
        #expect(Set(encoder.sanitize(weights: text).keys) == Set(weights.keys))
    }
}
