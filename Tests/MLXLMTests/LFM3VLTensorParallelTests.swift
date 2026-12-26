import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite(.serialized)
struct LFM3VLTensorParallelTests {
    private func configuration() throws -> LFM3VLConfiguration {
        try JSONDecoder().decode(
            LFM3VLConfiguration.self,
            from: Data(
                """
                {"model_type":"lfm3_vl",
                 "text_config":{"model_type":"lfm3","vocab_size":64,
                  "hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,
                  "num_key_value_heads":2,"head_dim":32,"intermediate_size":256,
                  "conv_L_cache":3,"sliding_window":8,"tie_word_embeddings":true,
                  "layer_types":["conv","full_attention","conv","sliding_attention"]},
                 "vision_config":{"hidden_size":16,"intermediate_size":24,
                  "num_attention_heads":2,"num_key_value_heads":1,"patch_size":2,
                  "temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,
                  "conv_kernel_size":3,"norm_eps":0.00001,"num_hidden_layers":2,
                  "layer_types":["conv","full_attention"],
                  "rope_parameters":{"rope_type":"axial","rope_theta":1000000}},
                 "image_token_id":10,"video_token_id":11,"downsample_factor":2,
                 "projector_hidden_size":128,"projector_bias":true,
                 "projector_layer_norm_eps":0.00001,"projector_hidden_act":"gelu"}
                """.utf8))
    }

    private func fixture(_ config: LFM3VLConfiguration, bits: Int) -> LFM3VL {
        withRandomState(MLXRandom.RandomState(seed: 504)) {
            let model = LFM3VL(config)
            model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
            if bits != 16 {
                quantize(model: model.languageModel.model) { path, _ in
                    (bits == 4 ? 32 : 64, path == "embed_tokens" ? 8 : bits, .affine)
                }
            }
            model.train(false)
            eval(model)
            return model
        }
    }

    private func mixedPrompt() -> LMInput {
        let ids = [1, 11, 7, 5, 10, 3, 4, 9, 2, 4, 11]
        return LMInput(
            text: .init(tokens: MLXArray(ids).reshaped(1, -1)),
            image: .init(
                pixels: MLXRandom.normal([4, 24], key: MLXRandom.key(1)), frames: [THW(1, 2, 2)]),
            video: .init(
                pixels: MLXRandom.normal([8, 24], key: MLXRandom.key(2)), frames: [THW(2, 2, 2)]))
    }

    @Test(
        "Host and member load the same decoder and prefill interleaved media in chunks",
        arguments: [4, 8, 16])
    func projectedParity(bits: Int) async throws {
        let config = try configuration()
        let source = fixture(config, bits: bits)
        try source.languageModel.model.validateSharding(size: 2, forVision: true)
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        try MLX.save(arrays: weights, url: directory.appending(component: "model.safetensors"))
        let precision: BaseConfiguration.PerLayerQuantization? =
            switch bits {
            case 4:
                .init(
                    quantization: .init(groupSize: 32, bits: 4),
                    perLayerQuantization: [
                        "language_model.model.embed_tokens": .quantize(
                            .init(groupSize: 32, bits: 8))
                    ])
            case 8: .init(quantization: .init(groupSize: 64, bits: 8), perLayerQuantization: [:])
            default: nil
            }

        let input = mixedPrompt()
        let prefill = PrefillParameters(stepSize: 4)
        let cache = try source.newCache(parameters: nil)
        guard
            case .logits(let output) = try source.prepare(
                input, cache: cache, state: nil, prefill: prefill)
        else { throw VLMError.processing("Expected LFM3-VL logits") }
        let next = MLXArray([7]).reshaped(1, 1)
        let reference = stacked([output.logits[0, -1], source(next, cache: cache)[0, -1]])
        eval(reference)

        // A group of one exercises the real shard loader for each role in one process.
        let group = try MLXDistributed.initialize()
        let size = try group.size
        try #require(size == 1)
        let host = LFM3VL(config)
        let member = LFM3VL(config, languageOnly: true)
        for model in [host, member] {
            try await loadShardedWeights(
                modelDirectory: directory, model: model, group: group,
                perLayerQuantization: precision)
            #expect(throws: TensorParallelError.alreadySharded) { try model.shard(group: group) }
            #expect(model.kvHeads == [0, 2, 0, 2])
        }
        #expect(member.onDemandComponents.isEmpty)
        #expect(member.parameters().flattened().allSatisfy { $0.0.hasPrefix("language_model.") })
        #expect(throws: VLMError.self) { _ = try member.encodeImages(input) }
        let rows = try host.encodeImages(input)
        #expect(rows.indices == [1, 4, 10])
        #expect(rows.positions == nil)
        #expect(rows.features.shape == [3, 128])
        #expect(rows.features.dtype == .bfloat16)
        let image = try host.encodeImages(
            LMInput(text: .init(tokens: MLXArray([10])), image: input.image))
        let video = try host.encodeImages(
            LMInput(text: .init(tokens: MLXArray([11, 5, 11])), video: input.video))
        #expect(arrayEqual(rows.features[1], image.features[0]).item(Bool.self))
        #expect(arrayEqual(rows.features[MLXArray([0, 2])], video.features).item(Bool.self))
        let workspace = try host.mediaWorkingBytes(input)
        #expect(host.encodingBytes(images: [THW(1, 2, 2)], video: [THW(2, 2, 2)]) == workspace)
        for model in [host, member] {
            let local = try model.newCache(parameters: nil)
            let tokens = input.text.tokens
            func forward(_ range: Range<Int>) -> MLXArray {
                model.imageLogits(
                    tokens: tokens[0..., range], input: rows.slice(range), cache: local)
            }
            let consumed = try prefill.forEachChunk(total: tokens.size) { range in
                _ = forward(range)
                eval(local)
            }
            let logits = forward(consumed ..< tokens.size)
            let actual = stacked([logits[0, -1], model(next, cache: local)[0, -1]])
            #expect(arrayEqual(actual, reference).item(Bool.self))
        }
    }

    @Test("Only the supported LFM3-VL layouts may split, without relaxing LFM3 text")
    func supportedLayouts() throws {
        let config = try configuration()
        let four = fixture(config, bits: 4).languageModel.model
        try four.validateSharding(size: 2, forVision: true)
        #expect(throws: ModelFactoryError.self) { try four.validateSharding(size: 2) }
        #expect(throws: ModelFactoryError.self) {
            try four.validateSharding(size: 3, forVision: true)
        }
        for bits in [5, 6] {
            let decoder = fixture(config, bits: bits).languageModel.model
            #expect(throws: ModelFactoryError.self) {
                try decoder.validateSharding(size: 2, forVision: true)
            }
        }
        let wrongTable = fixture(config, bits: 16).languageModel.model
        quantize(model: wrongTable, groupSize: 32, bits: 4)
        #expect(throws: ModelFactoryError.self) {
            try wrongTable.validateSharding(size: 2, forVision: true)
        }
        let fp32 = LFM3VL(config).languageModel.model
        #expect(throws: ModelFactoryError.self) {
            try fp32.validateSharding(size: 2, forVision: true)
        }
    }

    @Test("Invalid LFM3-VL media must fail on the host before the peer wakes")
    func malformedMedia() throws {
        let host = try LFM3VL(configuration())
        let prompt = mixedPrompt()
        let malformed = LMInput.ProcessedVideo(
            pixels: MLXArray.zeros([8, 24]), frames: [THW(2, Int.max, 2)])
        #expect(host.encodingBytes(images: [], video: [THW(2, Int.max, 2)]) == Int.max)
        for invalid in [
            LMInput(tokens: MLXArray([1, 2])),
            LMInput(text: prompt.text, image: prompt.image),
            LMInput(text: prompt.text, image: prompt.image, video: malformed),
            LMInput(text: .init(tokens: MLXArray([11])), video: prompt.video),
            LMInput(text: .init(tokens: MLXArray([10, 10]).reshaped(2, 1)), image: prompt.image),
        ] {
            #expect(throws: VLMError.self) { _ = try host.encodeImages(invalid) }
        }
    }
}
