import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

@Suite(.serialized)
struct LFM3VLBatchTests {
    @Test("LFM3-VL merges separate media prefills and keeps the remaining rows after a departure")
    func mixedRows() throws {
        try Device.withDefaultDevice(.cpu) {
            let config = try JSONDecoder().decode(
                LFM3VLConfiguration.self,
                from: Data(
                    """
                    {"model_type":"lfm3_vl",
                     "text_config":{"model_type":"lfm3","vocab_size":64,
                      "hidden_size":32,"num_hidden_layers":4,"num_attention_heads":4,
                      "num_key_value_heads":2,"head_dim":8,"intermediate_size":48,
                      "conv_L_cache":3,"sliding_window":8,"tie_word_embeddings":true,
                      "layer_types":["conv","full_attention","conv","sliding_attention"]},
                     "vision_config":{"hidden_size":16,"intermediate_size":24,
                      "num_attention_heads":2,"num_key_value_heads":1,"patch_size":2,
                      "temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,
                      "conv_kernel_size":3,"norm_eps":0.00001,"num_hidden_layers":2,
                      "layer_types":["conv","full_attention"],
                      "rope_parameters":{"rope_type":"axial","rope_theta":1000000}},
                     "image_token_id":10,"video_token_id":11,"downsample_factor":2,
                     "projector_hidden_size":64,"projector_bias":true,
                     "projector_layer_norm_eps":0.00001,"projector_hidden_act":"gelu"}
                    """.utf8))
            let model: any BatchDecodableModel = withRandomState(MLXRandom.RandomState(seed: 503)) {
                let model = LFM3VL(config)
                model.train(false)
                eval(model)
                return model
            }
            let image = LMInput.ProcessedImage(
                pixels: MLXRandom.normal([4, 24], key: MLXRandom.key(1)), frames: [THW(1, 2, 2)])
            let clip = LMInput.ProcessedVideo(
                pixels: MLXRandom.normal([8, 24], key: MLXRandom.key(2)), frames: [THW(2, 2, 2)])
            let inputs = [
                LMInput(tokens: MLXArray([1, 2, 3])),
                LMInput(text: .init(tokens: MLXArray([1, 2, 3, 10])), image: image),
                LMInput(text: .init(tokens: MLXArray([4, 11, 5, 11, 6])), video: clip),
                LMInput(
                    text: .init(
                        tokens: MLXArray([1, 10, 4, 11, 5, 11, 7, 8, 9, 3]).reshaped(1, -1)),
                    image: image, video: clip),
            ]
            let limits = [12, 4, 10, 6]
            let prefill = PrefillParameters(stepSize: 4)
            let expected = try zip(inputs, limits).map { input, limit in
                var solo = try TokenIterator(
                    input: input, model: model,
                    parameters: .init(maxTokens: limit, temperature: 0, prefill: prefill))
                defer { solo.synchronizeGeneration() }
                var tokens = [Int]()
                while let token = solo.next() { tokens.append(token) }
                return tokens
            }
            var iterator = BatchTokenIterator(model: model, prefill: prefill)
            defer { iterator.synchronizeGeneration() }
            let ids = iterator.insert(inputs: inputs, maxTokens: limits)
            var output = [Int: [Int]]()
            var peak = 0
            while let events = try iterator.next() {
                var active = 0
                for event in events {
                    switch event {
                    case .failed(_, let error): throw error
                    case .token(let id, let token):
                        active += 1
                        output[id, default: []].append(token)
                    case .finished(_, let reason, _): #expect(reason == .length)
                    case .prefill: break
                    }
                }
                peak = max(peak, active)
            }
            #expect(peak == inputs.count)
            for (index, id) in ids.enumerated() {
                #expect(expected[index].count == limits[index])
                #expect(output[id] == expected[index])
            }
        }
    }
}
