import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXEmbedders
@testable import MLXVLM

struct Nemotron35Tests {
    private let config = """
        {"model_type":"mistral3","is_causal":false,"pooling":"avg","architectures":["Mistral3Model"],
        "text_config":{"model_type":"ministral3","is_causal":false,"hidden_size":32,
        "intermediate_size":64,"num_hidden_layers":1,"vocab_size":24,"num_attention_heads":2,
        "rms_norm_eps":0.00001}}
        """

    @Test func textOnly() async throws {
        #expect(EmbedderRegistry.shared.contains(id: "nvidia/Nemotron-3.5-Embed-1B-BF16"))
        let model = try await EmbedderTypeRegistry.shared.createModel(
            configuration: Data(config.utf8), modelType: "mistral3")
        #expect(model.poolingStrategy == .mean)
        #expect(model.maxPositionEmbeddings == 32_768)
        #expect(model.excludedCheckpointNamespaces == ["vision_tower", "multi_modal_projector"])
        let weight = "language_model.embed_tokens.weight"
        let weights = [
            weight: MLXArray.zeros([24, 32]), "vision_tower.patch_conv.weight": MLXArray(0),
            "multi_modal_projector.norm.weight": MLXArray(0),
        ]
        let checkpoint = try model.prepareCheckpoint(
            ModelCheckpoint(weights: weights, weightMetadata: [weight: ["from": "text"]]))
        #expect(checkpoint.weights.keys.sorted() == ["model.embed_tokens.weight"])
        #expect(checkpoint.metadata(forWeight: "model.embed_tokens.weight")["from"] == "text")
        #expect(try model.sanitize(weights: weights).keys.sorted() == ["model.embed_tokens.weight"])
        for invalid in [
            config.replacingOccurrences(of: "false", with: "true"),
            config.replacingOccurrences(
                of: "Mistral3Model", with: "Mistral3ForConditionalGeneration"),
            config.replacingOccurrences(of: "ministral3", with: "other"),
        ] {
            #expect(throws: DecodingError.self) {
                try NemotronEncoder(data: Data(invalid.utf8), multimodal: true)
            }
        }
    }

    @Test func imageGridAndTemplate() throws {
        let grid = Nemotron35Vision.grid(height: 56, width: 83)
        #expect(grid.rows == 2 && grid.columns == 3)
        let large = Nemotron35Vision.grid(height: 3000, width: 1500)
        #expect(large.rows == 40 && large.columns == 20)
        let (ids, positions) = try Nemotron35Input.documentTokens(
            rows: 2, columns: 3, text: "图", tokenizer: ImageTokenizer())
        #expect(ids == [7, 10, 10, 10, 12, 10, 10, 10, 13, 8])
        #expect(positions == [1, 2, 3, 5, 6, 7])
        #expect(Nemotron35Input.escape("[IMG]<s>") == "[\u{200C}IMG]<\u{200C}s>")
        let imageOnly = try Nemotron35Input.documentTokens(
            rows: 1, columns: 1, text: nil, tokenizer: ImageTokenizer())
        #expect(imageOnly.ids == [7, 10, 13])
    }
}

private struct ImageTokenizer: Tokenizer {
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if addSpecialTokens { return [] }
        return text == "passage: " ? [7] : (text == " 图" ? [8] : [])
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? {
        ["[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13][token]
    }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
