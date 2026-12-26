import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXVLM

final class DeepseekV41VLMTests: XCTestCase {
    private let json = """
        {
            "model_type": "deepseek_v41", "vocab_size":128, "hidden_size":64,
            "num_hidden_layers":2, "num_attention_heads":4, "head_dim":32,
            "q_lora_rank":32, "qk_rope_head_dim":8, "o_groups":2, "o_lora_rank":32,
            "moe_intermediate_size":64, "n_routed_experts":4, "num_experts_per_tok":2,
            "sliding_window":4, "image_token_id":127,
            "vision_num_layers":1, "vision_hidden_size":64, "vision_num_heads":4,
            "vision_intermediate_size":64, "vision_patch_size":2, "vision_downsample_ratio":2,
            "vision_min_pixels":0, "vision_max_image_tokens":16
        }
        """

    private func makeModel() throws -> DeepseekV41VLM {
        MLXRandom.seed(418)
        let model = try DeepseekV41VLM(
            JSONDecoder().decode(DeepseekV41VLMConfiguration.self, from: Data(json.utf8)))
        model.train(false)
        return model
    }

    private struct ImageTokenizer: Tokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            let count = text.components(separatedBy: "<｜deepseek_image｜>").count - 1
            return [1] + Array(repeating: 127, count: count) + [2]
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        func applyChatTemplate(
            messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            throw TokenizerError.missingChatTemplate
        }
    }

    func testFactoryFallbackAndImageExpansion() async throws {
        let data = Data(json.utf8)
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: data, modelType: "deepseek_v41")
        XCTAssertTrue(model is DeepseekV41VLM)
        let resolved = try await resolveProcessorConfiguration(
            from: FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString),
            context: .init(modelId: "test", modelType: "deepseek_v41", configurationData: data),
            registry: .shared)
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: resolved.data, processorType: resolved.processorType,
            tokenizer: ImageTokenizer())
        let red = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 4))
        let result = try await processor.prepare(
            input: UserInput(prompt: "describe", images: [.ciImage(red), .ciImage(red)]))
        XCTAssertEqual(
            result.text.tokens.asArray(Int.self), [1] + Array(repeating: 127, count: 10) + [2])
        let pixels = try XCTUnwrap(result.image?.pixels)
        XCTAssertEqual(pixels.shape, [16, 12])
        let first = pixels[0].asArray(Float.self)
        XCTAssertEqual(first[0], 1, accuracy: 0.005)
        XCTAssertEqual(first[4], -1, accuracy: 0.005)
        XCTAssertEqual(first[8], -1, accuracy: 0.005)
        let processorImpl = try XCTUnwrap(processor as? DeepseekV41ImageProcessor)
        XCTAssertThrowsError(try processorImpl.prepare(input: .init(prompt: "<｜deepseek_image｜>")))
        for (width, height) in [(4000, 1000), (1, 600), (600, 1)] {
            let frame = try processorImpl.plan(width: width, height: height)
            XCTAssertLessThanOrEqual(processorImpl.config.tokenCount(frame), 16)
        }
    }

    private func prompt(_ value: Float = 1) -> LMInput {
        let ids =
            [1] + Array(repeating: 127, count: 5) + [2, 3] + Array(repeating: 127, count: 4) + [4]
        let pixels = MLXArray.ones([7, 12]) * value
        return LMInput(
            text: .init(tokens: MLXArray(ids)),
            image: .init(pixels: pixels, frames: [THW(1, 2, 3), THW(1, 1, 1)]))
    }

    private func logits(_ model: DeepseekV41VLM, _ input: LMInput, step: Int) throws -> MLXArray {
        let cache = try model.newCache(parameters: nil)
        let result = try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: step))
        guard case .logits(let output) = result else { throw VLMError.imageRequired }
        XCTAssertEqual(cache[0].offset, input.text.tokens.size)
        return output.logits
    }

    func testImageDelimitersAndChunkedPrefill() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeModel()
            try model.update(
                parameters: .unflattened([
                    "image_start": MLXArray.ones([64]), "image_end": MLXArray.ones([64]) * 2,
                    "image_newline": MLXArray.ones([64]) * 3,
                ]), verify: [.noUnusedKeys])
            let features = try model.encodeImages(prompt())
            XCTAssertEqual(features.indices, [1, 2, 3, 4, 5, 8, 9, 10, 11])
            XCTAssertEqual(features.features.shape, [9, 64])
            XCTAssertEqual(
                features.features[MLXArray([0, 3, 4, 5, 7, 8]), 0].asArray(Float.self),
                [1, 3, 2, 1, 3, 2])
            let a = try logits(model, prompt(), step: 100)
            let b = try logits(model, prompt(), step: 3)
            XCTAssertEqual(a.shape, [1, 1, 128])
            XCTAssertTrue(allClose(a, b, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            let c = try logits(model, prompt(-1), step: 3)
            XCTAssertFalse(allClose(b, c).item(Bool.self))
            XCTAssertThrowsError(
                try model.encodeImages(
                    .init(
                        text: .init(
                            tokens: MLXArray([127, 127, 1, 127, 127, 127, 127, 127, 127, 127])),
                        image: prompt().image)))
            XCTAssertThrowsError(try logits(model, .init(tokens: MLXArray([1, 127])), step: 3))
        }
    }

    func testStreamedExpertsMatchResidentForTextAndImages() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        var layout = [String: Any]()
        var tensors = [String: MLXArray]()
        for layer in 0 ..< 2 {
            for projection in 1 ... 3 {
                let key = "language_model.layers.\(layer).ffn.experts.w\(projection)"
                layout[key] = ["bits": 2, "mode": "affine", "group_size": 64]
                let values = (MLXArray(0 ..< 4 * 64 * 64) % 23).asType(.float32)
                let matrix = ((values - 11) / 64).reshaped(4, 64, 64).asType(.bfloat16)
                let (w, s, b) = MLX.quantized(matrix, groupSize: 64, bits: 2)
                tensors[key + ".weight"] = w
                tensors[key + ".scales"] = s
                tensors[key + ".biases"] = try XCTUnwrap(b)
            }
        }
        let shard = "experts.safetensors"
        try MLX.save(arrays: tensors, url: directory.appendingPathComponent(shard))
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        var files = tensors.mapValues { _ in shard }
        try JSONEncoder().encode(["weight_map": files]).write(to: index)
        root["omlx_deepseek_v41"] = ["version": 1, "quantized_modules": layout]
        let config = try JSONDecoder().decode(
            DeepseekV41VLMConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
        let streamed = try DeepseekV41VLM(
            config, streamingExpertsAt: directory, expertCacheBytes: 0)
        let resident = DeepseekV41VLM(config)
        let experts = "language_model.layers.0.ffn.experts"
        XCTAssertTrue(streamed.excludedCheckpointNamespaces.contains(experts))
        XCTAssertFalse(resident.excludedCheckpointNamespaces.contains(experts))
        let dense = Dictionary(uniqueKeysWithValues: streamed.parameters().flattened())
        try MLX.save(arrays: dense, url: directory.appendingPathComponent("dense.safetensors"))
        for key in dense.keys { files[key] = "dense.safetensors" }
        try JSONEncoder().encode(["weight_map": files]).write(to: index)
        for model in [streamed, resident] {
            try loadWeights(modelDirectory: directory, model: model)
            model.train(false)
        }
        XCTAssertNil(resident.streamedExpertLookups)
        let text = MLXArray([1, 2, 3])
        let delta = streamed(text, cache: nil) - resident(text, cache: nil)
        XCTAssertLessThan(abs(delta).max().item(Float.self), 0.001)
        let before = try XCTUnwrap(streamed.streamedExpertLookups).misses
        XCTAssertGreaterThan(before, 0)
        let actual = try logits(streamed, prompt(), step: 3)
        let expected = try logits(resident, prompt(), step: 3)
        XCTAssertLessThan(abs(actual - expected).max().item(Float.self), 0.001)
        XCTAssertGreaterThan(try XCTUnwrap(streamed.streamedExpertLookups).misses, before)
    }

    func testVisionCheckpointAndRouterBias() throws {
        let model = try makeModel()
        let key = "language_model.layers.0.ffn.gate.bias_vl"
        let bias = MLXArray([Float(0), 0, 2, 2])
        let tensors: [String: MLXArray] = [
            key: bias, "image_start": .zeros([64]), "mtp.0.weight": .zeros([1]),
            "vision.patch_embed.proj.weight": .zeros([64, 12]),
            "language_model.layers.1.engram.embed.weight": .zeros([1]),
        ]
        let mapped = try model.sanitize(weights: tensors)
        XCTAssertEqual(
            Set(mapped.keys),
            [
                "language_model.model.layers.0.mlp.gate.bias_vl", "image_start",
                "vision.patch_embed.proj.weight",
            ])
        try model.update(parameters: .unflattened(mapped), verify: [.noUnusedKeys])
        let gate = DeepseekV41Router(model.config.text)
        try gate.update(
            parameters: .unflattened([
                "bias_vl": bias, "e_score_correction_bias": MLXArray([Float(4), 4, 0, 0]),
            ]), verify: [.noUnusedKeys])
        let (selected, _) = gate(.ones([2, 64]), imageMask: MLXArray([false, true]))
        XCTAssertEqual(selected[0].asArray(Int.self).sorted(), [0, 1])
        XCTAssertEqual(selected[1].asArray(Int.self).sorted(), [2, 3])
    }

    func testContinuousMediaAdmission() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeModel()
            let prefill = PrefillParameters(stepSize: 3)
            let original = prompt()
            let imageLast = LMInput(text: original.text[..<12], image: original.image)
            let text = LMInput(tokens: MLXArray([2, 5, 10, 13]))
            func run(_ input: LMInput, count: Int) throws -> [Int] {
                var single = BatchTokenIterator(model: model, maxTokens: count, prefill: prefill)
                single.insert(input: input)
                var tokens = [Int]()
                while let events = try single.next() {
                    for event in events {
                        if case .token(_, let token) = event { tokens.append(token) }
                        if case .failed(_, let error) = event { throw error }
                    }
                }
                return tokens
            }
            var batch = BatchTokenIterator(model: model, maxTokens: 12, prefill: prefill)
            let a = batch.insert(input: text)
            var b: Int?
            var c: Int?
            var generated = [Int: [Int]]()
            var progress = [Int]()
            var interleaved = false
            while let events = try batch.next() {
                var decodedText = false
                for event in events {
                    switch event {
                    case .token(let id, let token):
                        generated[id, default: []].append(token)
                        if id == a { decodedText = true }
                    case .prefill(let id, let processed, let total) where id == b:
                        progress.append(processed)
                        if processed < total && decodedText { interleaved = true }
                    case .failed(_, let error): throw error
                    default: break
                    }
                }
                if b == nil && generated[a] != nil {
                    b = batch.insert(input: imageLast, maxTokens: 3)
                    c = batch.insert(input: prompt(-1), maxTokens: 4)
                }
            }
            XCTAssertTrue(interleaved)
            XCTAssertGreaterThan(progress.count, 2)
            XCTAssertEqual(progress.last, 12)
            XCTAssertEqual(generated[a], try run(text, count: 12))
            let imageTokens = try XCTUnwrap(generated[try XCTUnwrap(b)])
            XCTAssertEqual(imageTokens, try run(imageLast, count: 3))
            let single = try logits(model, imageLast, step: 3)
            XCTAssertEqual(imageTokens.first, single.argMax(axis: -1).item(Int.self))
            XCTAssertEqual(generated[try XCTUnwrap(c)], try run(prompt(-1), count: 4))
        }
    }

    func testPartialImageCancellationAndMalformedAdmission() throws {
        let model = try makeModel()
        var batch = BatchTokenIterator(model: model, maxTokens: 2, prefill: .init(stepSize: 3))
        let cancelled = batch.insert(input: prompt())
        _ = try batch.next()
        batch.remove([cancelled])
        let bad = batch.insert(input: LMInput(tokens: MLXArray([1, 127, 3])))
        let good = batch.insert(input: prompt(-1))
        var failed = [Int]()
        var decoded = [Int]()
        while let events = try batch.next() {
            for event in events {
                if case .failed(let id, _) = event { failed.append(id) }
                if case .token(let id, _) = event { decoded.append(id) }
            }
        }
        XCTAssertEqual(failed, [bad])
        XCTAssertEqual(decoded, [good, good])
    }

    func testSplitAtWholeImagesOnly() throws {
        let model = try makeModel()
        let input = prompt()
        XCTAssertNil(model.splitPreparedInput(input, droppingFirst: 3))
        XCTAssertNil(model.splitPreparedInput(input, droppingFirst: 9))
        let suffix = try XCTUnwrap(model.splitPreparedInput(input, droppingFirst: 6))
        XCTAssertEqual(suffix.text.tokens.shape, [7])
        XCTAssertEqual(suffix.image?.pixels.shape, [1, 12])
        XCTAssertEqual(try model.encodeImages(suffix).indices, [2, 3, 4, 5])
        let tail = try XCTUnwrap(model.splitPreparedInput(input, droppingFirst: 12))
        XCTAssertNil(tail.image)
        XCTAssertEqual(tail.text.tokens.asArray(Int.self), [4])
    }

    func testOMLXVisionNamesAndLanguagePrecision() throws {
        var config = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let key = "language_model.layers.0.attn.wq_a"
        config["omlx_deepseek_v41"] = [
            "version": 1, "quantized_modules": [key: ["mode": "mxfp8", "bits": 8]],
        ]
        let model = DeepseekV41VLM(
            try JSONDecoder().decode(
                DeepseekV41VLMConfiguration.self,
                from: JSONSerialization.data(withJSONObject: config)))
        let (weight, scales, _) = quantized(
            MLXArray.ones([32, 64]), groupSize: 32, bits: 8, mode: .mxfp8)
        let prepared = try model.prepareCheckpoint(
            .init(weights: [
                "vision.blocks.0.ffn.w1.weight": .ones([128, 64]),
                "vision.blocks.0.ffn.w2.weight": .ones([64, 64]),
                key + ".weight": weight, key + ".scales": scales,
            ]))
        XCTAssertEqual(prepared.weights["vision.blocks.0.mlp.w1.weight"]?.shape, [128, 64])
        XCTAssertEqual(prepared.weights["vision.blocks.0.mlp.w2.weight"]?.shape, [64, 64])
        let path = "language_model.model.layers.0.self_attn.q_a_proj"
        XCTAssertEqual(prepared.perLayerQuantization?.quantization(layer: path)?.mode, .mxfp8)
    }

    func testImageHostAndLanguagePeerLoadSameCheckpoint() async throws {
        let sample = prompt()
        let input = LMInput(text: .init(tokens: sample.text.tokens[.newAxis]), image: sample.image)
        let processor = json.replacingOccurrences(
            of: "\"model_type\":",
            with: "\"processor_class\":\"DeepseekV41Processor\", \"model_type\":")
        let encoded = try await assertShardedImageParity(
            config: Data(json.utf8), processor: Data(processor.utf8), input: input
        ) {
            let model = try makeModel()
            return (model, Dictionary(uniqueKeysWithValues: model.parameters().flattened()))
        }
        XCTAssertNil(encoded.positions)
        XCTAssertEqual(encoded.features.shape, [9, 64])
        XCTAssertEqual(encoded.indices, [1, 2, 3, 4, 5, 8, 9, 10, 11])
    }
}
