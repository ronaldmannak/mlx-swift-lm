import Foundation
import MLXLMCommon
import Testing

@testable import MLXLLM

struct NemoNativeTests {
    @Test func nativeDimensions() throws {
        var data =
            try JSONSerialization.jsonObject(with: Data(NemoChonkTests.configJSON.utf8))
            as! [String: Any]
        for (name, original) in [
            "dim": "hidden_size", "n_layers": "num_hidden_layers",
            "hidden_dim": "intermediate_size",
            "n_heads": "num_attention_heads", "n_kv_heads": "num_key_value_heads",
            "norm_eps": "rms_norm_eps",
        ] { data[name] = data.removeValue(forKey: original) }
        let native = try NemoChonkModel(
            mlxConfiguration: JSONSerialization.data(withJSONObject: data))
        #expect(native.configuration.hiddenSize == 128)
        #expect(native.configuration.blocks == ["M-", "*E", "ME"])
        let model: any LLMModel = native
        #expect(model.reasoningConfig?.startDelimiter == "[THINK]")
        #expect(model.reasoningConfig?.endDelimiter == "[/THINK]")
        #expect(model.reasoningConfig?.isSpecialToken == true)
        #expect(model.toolCallFormat == .mistral)
        data["tied_embeddings"] = true
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkModel(mlxConfiguration: JSONSerialization.data(withJSONObject: data))
        }
    }
    @Test func tekkenV15() throws {
        guard let file = ProcessInfo.processInfo.environment["NEMO_TEKKEN"] else { return }
        let tokenizer = try NemoTekken(data: Data(contentsOf: URL(fileURLWithPath: file)))
        let parts: [[String: any Sendable]] = [
            ["type": "image"], ["type": "text", "text": "Describe this."], ["type": "image_url"],
        ]
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": parts]], tools: nil, additionalContext: nil)
        #expect(ids.filter { $0 == 10 }.count == 2)
        #expect(!tokenizer.encode(text: "[IMG]").contains(10))
        #expect(tokenizer.convertIdToToken(1032) == "Ġ")
        #expect(tokenizer.convertIdToToken(34) == "[THINK]")
        #expect(tokenizer.convertIdToToken(262144) == nil)
        for id in 0 ..< 262144 {
            guard let piece = tokenizer.convertIdToToken(id),
                tokenizer.convertTokenToId(piece) == id
            else {
                Issue.record("Failed to round trip token \(id)")
                return
            }
        }
        let unicode = "Café 👩🏽‍💻 漢字 1234567 \n"
        #expect(
            tokenizer.encode(text: unicode) == [
                1067, 27583, 71301, 1169, 138216, 1189, 2898, 97693, 1187, 118784, 11470, 1032,
                1049, 16557, 28299, 2722,
            ])
        for text in [unicode, "[THINK]</s>", "", String(repeating: "repeat", count: 250)] {
            let ids = tokenizer.encode(text: text)
            #expect(ids.allSatisfy { $0 >= 1000 })
            #expect(tokenizer.decode(tokenIds: ids) == text)
        }
        let tokens = try tokenizer.applyChatTemplate(
            messages: [
                ["role": "user", "content": "What is 17 times 23? Answer only with the number."]
            ],
            tools: nil, additionalContext: ["enable_thinking": false])
        #expect(
            tokens == [
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603,
                1460, 1032, 2098, 9314, 1032, 2362, 1063, 7639, 3756, 1724, 1327, 3824, 1046, 4,
            ])
    }
}
