// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen4MoETests: XCTestCase {

    // MARK: - Helpers

    private var configurationData: Data { Data(Qwen4MoEReferenceValues.configuration.utf8) }

    private func configuration() throws -> Qwen4MoEConfiguration {
        let configuration = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: configurationData)
        try configuration.validateModelConfiguration()
        return configuration
    }

    /// The Python model's checkpoint, weights in sorted name order as in
    /// tools/qwen4-moe-reference.py.
    private func referenceCheckpoint() -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (i, (name, shape)) in Qwen4MoEReferenceValues.parameters.enumerated() {
            let indices = MLXArray(Int32(0) ..< Int32(shape.reduce(1, *)))
            var values = ((indices * 7 + Int32(i * 13)) % 97 - 48).asType(.float32) / 256
            if shape.count == 1 && name.hasSuffix(".weight") {
                values = values + 1
            }
            weights[name] = values.reshaped(shape)
        }
        return weights
    }

    private func load(_ model: Module, _ weights: [String: MLXArray]) throws {
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
    }

    private func referenceModel() throws -> Qwen4MoE {
        let model = Qwen4MoE(try configuration())
        try load(model, try model.sanitize(weights: referenceCheckpoint()))
        return model
    }

    private var tokens: MLXArray {
        MLXArray(Qwen4MoEReferenceValues.tokens).reshaped(1, -1)
    }

    /// The reference image as the processor's patch rows, and its grid.
    private var image: LMInput.ProcessedImage {
        let shape = Qwen4MoEReferenceValues.imageShape
        let indices = MLXArray(Int32(0) ..< Int32(shape.reduce(1, *)))
        let pixels = (((indices * 13) % 101 - 50).asType(.float32) / 64).reshaped(shape)
        let (c, p, m, t) = (shape[0], 16, 2, 2)
        let (gh, gw) = (shape[1] / p, shape[2] / p)
        var x = pixels.reshaped(c, gh / m, m, p, gw / m, m, p).transposed(1, 4, 2, 5, 0, 3, 6)
        x = broadcast(expandedDimensions(x, axis: 5), to: [gh / m, gw / m, m, m, c, t, p, p])
        return .init(pixels: x.reshaped(gh * gw, -1), frames: [THW(1, gh, gw)])
    }

    /// The last logits `[1, V]` of a prefill of the first `length` tokens, with the image
    /// once its tokens are all in.
    private func prefill(
        _ model: Qwen4MoE, length: Int, cache: [KVCache], stepSize: Int = 4
    ) throws -> MLXArray {
        let input = LMInput(
            text: .init(tokens: tokens[0..., ..<length]), image: length > 3 ? image : nil)
        switch try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: stepSize))
        {
        case .logits(let output):
            return output.logits[0..., -1]
        case .tokens(let rest):
            return model(rest, cache: cache, state: nil).logits[0..., -1]
        }
    }

    private func decode(_ model: Qwen4MoE, token: Int32, cache: [KVCache]) -> MLXArray {
        model(LMInput.Text(tokens: MLXArray([token]).reshaped(1, 1)), cache: cache, state: nil)
            .logits[0..., -1]
    }

    private func assertMatchesReference(
        _ logits: MLXArray, _ label: String, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let actual = [
            "logits": logits[.ellipsis, ..<Qwen4MoEReferenceValues.vocabularySlice],
            "logsumexp": logits.logSumExp(axis: -1),
        ]
        for (key, array) in actual {
            let values = try XCTUnwrap(Qwen4MoEReferenceValues.outputs[key], key)
            XCTAssertEqual(array.size, values.count, key, file: file, line: line)
            let difference = abs(array - MLXArray(values, array.shape)).max().item(Float.self)
            XCTAssertLessThan(difference, 1e-4, "\(label) \(key)", file: file, line: line)
        }
    }

    // MARK: - Configuration and registries

    func testRouteObserverSeesEachDecodeLayerEveryStep() throws {
        let config = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: configurationData)
        let model = Qwen4ExpModel(config)
        try load(model, try model.sanitize(weights: referenceCheckpoint()))
        model.train(false)
        var observed = [Int]()
        model.qwen4Backbone.observeExpertRoutes { index, routes in
            observed.append(index)
            XCTAssertEqual(routes.size, config.text.numExpertsPerTok)
            XCTAssertTrue(
                routes.asArray(Int32.self).allSatisfy {
                    (0 ..< config.text.numExperts).contains(Int($0))
                })
        }
        let cache = try model.newCache(parameters: nil)
        for token in [1, 2, 3] {
            eval(model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache))
        }
        XCTAssertEqual(
            observed,
            Array(repeating: Array(0 ..< config.text.hiddenLayers), count: 3).flatMap { $0 })
    }

    func testRegistriesCreateBothModels() async throws {
        let vlm = try await VLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(vlm is Qwen4MoE)
        XCTAssertEqual(vlm.toolCallFormat, .xmlFunction)
        XCTAssertEqual(vlm.reasoningConfig, QwenReasoningProtocol.tagged)

        let llm = try await LLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(llm is Qwen4ExpModel)

        // transformers saves the text-only model without `text_config`.
        let root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: configurationData) as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        text["model_type"] = "qwen4_moe_text"
        let textOnly = try await LLMTypeRegistry.shared.createModel(
            configuration: try JSONSerialization.data(withJSONObject: text),
            modelType: "qwen4_moe_text")
        XCTAssertTrue(textOnly is Qwen4ExpModel)
    }

    func testProcessorResolvesToQwen3VL() throws {
        let processorType = try VLMProcessorLoadingRegistry.shared.processorType(
            for: VLMProcessorLoadingContext(
                modelId: "mlx-community/Qwen4-35B-A3B-4bit", modelType: "qwen4_moe",
                configurationData: configurationData),
            declaredProcessorType: nil)
        XCTAssertEqual(processorType, "Qwen3VLProcessor")
    }

    func testReleasedConfigurationDecodes() throws {
        // Qwen/Qwen4-35B-A3B config.json; `layer_types` repeats 3 linear + 1 full.
        let layerTypes = Array(
            Array(
                repeating: [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                ], count: 10
            ).joined())
        let layerTypesJSON = layerTypes.map { "\"\($0)\"" }.joined(separator: ",")
        let json = """
            {
              "architectures": ["Qwen4MoeForConditionalGeneration"],
              "image_token_id": 248056, "language_model_only": false, "model_type": "qwen4_moe",
              "tie_word_embeddings": false, "video_token_id": 248057,
              "vision_end_token_id": 248054, "vision_start_token_id": 248053,
              "text_config": {
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 248044,
                "dtype": "bfloat16", "eos_token_id": 248044, "full_attention_interval": 4,
                "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8,
                "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
                "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
                "indexer_n_heads": 4, "initializer_range": 0.02,
                "layer_types": [\(layerTypesJSON)],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
                "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
                "mtp": {
                  "hybrid": true, "layer_types": ["full_attention"],
                  "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
                  "rope_theta": 10000000
                },
                "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
                "ngram_size": 3, "ngram_vocab_size_base": 10000000, "num_attention_heads": 16,
                "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
                "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                "output_router_logits": false, "pad_token_id": null,
                "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048,
                "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
                "rope_parameters": {
                  "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
                },
                "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128, "tie_word_embeddings": false, "use_cache": true,
                "vocab_size": 248320
              },
              "vision_config": {
                "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152, "in_channels": 3, "initializer_range": 0.02,
                "intermediate_size": 4304, "model_type": "qwen4_moe_vision", "num_heads": 16,
                "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2
              }
            }
            """
        let configuration = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(json.utf8))
        try configuration.validateModelConfiguration()
        let text = configuration.text.text
        XCTAssertEqual(text.layerTypes, layerTypes)
        XCTAssertEqual(text.eosTokenId, 248044)
        XCTAssertEqual(text.mropeSection, [11, 11, 10])
        XCTAssertEqual(text.partialRotaryFactor, 0.25)
        XCTAssertEqual(text.numExperts, 256)
        XCTAssertEqual(configuration.vision.depth, 27)
        XCTAssertEqual(configuration.imageTokenId, 248056)
        XCTAssertEqual(configuration.visionStartTokenId, 248053)

        // transformers saves the attention layers as `indexed_attention`.
        let saved = json.replacingOccurrences(
            of: "\"full_attention\"", with: "\"indexed_attention\"")
        let resaved = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(saved.utf8))
        try resaved.validateModelConfiguration()
        XCTAssertEqual(resaved.text.text.layerTypes, layerTypes)
    }

    // MARK: - Python reference

    func testImagePromptMatchesPythonReference() throws {
        // CPU pins IEEE FP32, as the reference does.
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let ids = Qwen4MoEReferenceValues.tokens
            let prefill = Qwen4MoEReferenceValues.prefill

            // Each position before the decoded tokens is the end of its own prefill.
            var rows = try Qwen4MoEReferenceValues.positions.filter { $0 < prefill - 1 }.map {
                try self.prefill(model, length: $0 + 1, cache: try model.newCache(parameters: nil))
            }
            let cache = try model.newCache(parameters: nil)
            rows.append(try self.prefill(model, length: prefill, cache: cache))
            for i in prefill ..< ids.count {
                rows.append(decode(model, token: ids[i], cache: cache))
            }
            try assertMatchesReference(stacked(rows, axis: 1), "prefill and decode")
        }
    }

    func testVisionTowerMatchesPythonReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let configuration = try configuration()
            let model = Qwen4MoE(configuration)
            let weights = try model.sanitize(weights: referenceCheckpoint())
            let tower = Qwen3VLVision.VisionModel(configuration.vision)
            try load(
                tower,
                weights.filter { $0.key.hasPrefix("vision_tower.") }
                    .reduce(into: [:]) {
                        $0[String($1.key.dropFirst("vision_tower.".count))] = $1.value
                    })
            let (features, _) = tower(image.pixels, gridTHW: try XCTUnwrap(image.frames))
            let expected = try XCTUnwrap(Qwen4MoEReferenceValues.outputs["vision"])
            XCTAssertEqual(features.size, expected.count)
            let difference = abs(features - MLXArray(expected, features.shape)).max()
            XCTAssertLessThan(difference.item(Float.self), 1e-4)
        }
    }

    func testMixedImageAndTextBatchMatchesSoloAcrossRowRemoval() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let imageRow = try model.newCache(parameters: nil)
            let textRow = try model.newCache(parameters: nil)
            _ = try prefill(model, length: Qwen4MoEReferenceValues.prefill, cache: imageRow)
            _ = model(MLXArray([Int32(4), 29, 57]).reshaped(1, -1), cache: textRow)
            let batch = try zip(imageRow, textRow).map { try mergeCaches([$0, $1]) }

            for step in 0 ..< 4 {
                let ids = [Int32(41 + step), Int32(71 - step)]
                let batched = model(MLXArray(ids).reshaped(2, 1), cache: batch)
                for (row, solo) in [imageRow, textRow].enumerated() {
                    let expected = decode(model, token: ids[row], cache: solo)
                    assertClose(
                        batched[row ..< row + 1, -1], expected, atol: 1e-4, reducedAtol: 1e-4,
                        "row \(row), step \(step)")
                }
            }
            // The surviving text row crosses the sparse-attention threshold on its own.
            for cache in batch { cache.filter(batchIndices: MLXArray([Int32(1)])) }
            for token: Int32 in [47, 53, 59] {
                let batched = model(MLXArray([token]).reshaped(1, 1), cache: batch)[0..., -1]
                let expected = decode(model, token: token, cache: textRow)
                assertClose(batched, expected, atol: 1e-4, reducedAtol: 1e-4)
            }
        }
    }

    func testQuantizedSparseBatchKeepsPhysicalColumnsAfterRaggedSuffix() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            func quantizedRow(_ count: Int) throws -> [KVCache] {
                let cache = try model.newCache(parameters: nil)
                eval(
                    model(MLXArray(Int32(3) ..< Int32(3 + count)).reshaped(1, count), cache: cache))
                return try cache.map { layer in
                    guard let list = layer as? CacheList else { return layer }
                    let keys = try XCTUnwrap(list[0] as? KVCacheSimple)
                    return CacheList(try keys.toQuantized(groupSize: 32, bits: 4), list[1])
                }
            }
            let first = try quantizedRow(12)
            let second = try quantizedRow(6)
            let batch = try zip(first, second).map { try mergeCaches([$0, $1]) }
            let attention = try XCTUnwrap(
                batch.compactMap { ($0 as? CacheList)?[0] as? BatchQuantizedKVCache }.first)

            // Both rows have physical padding after the shorter history takes a longer suffix.
            for layer in batch { layer.prepare(lengths: [1, 3]) }
            eval(model(MLXArray([Int32(40), 0, 0, 25, 26, 27]).reshaped(2, 3), cache: batch))
            for layer in batch { layer.finalize() }
            eval(model(MLXArray([Int32(40)]).reshaped(1, 1), cache: first))
            eval(model(MLXArray([Int32(25), 26, 27]).reshaped(1, 3), cache: second))
            XCTAssertEqual(attention.leftPadding.asArray(Int32.self), [2, 6])

            let ids = MLXArray([Int32(41), 28]).reshaped(2, 1)
            let batched = model(ids, cache: batch)
            assertClose(
                batched[0 ..< 1, -1], decode(model, token: 41, cache: first), atol: 1e-4,
                reducedAtol: 1e-4)
            assertClose(
                batched[1 ..< 2, -1], decode(model, token: 28, cache: second), atol: 1e-4,
                reducedAtol: 1e-4)

            for layer in batch { layer.filter(batchIndices: MLXArray([Int32(1)])) }
            XCTAssertEqual(attention.leftPadding.asArray(Int32.self), [0])
            assertClose(
                decode(model, token: 29, cache: batch), decode(model, token: 29, cache: second),
                atol: 1e-4, reducedAtol: 1e-4)
        }
    }

    /// A text prefix prefilled first, then the image and the rest, matches one prefill:
    /// the image positions continue from the cache.
    func testWarmImagePromptMatchesCold() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let length = Qwen4MoEReferenceValues.prefill
            let cold = try prefill(
                model, length: length, cache: try model.newCache(parameters: nil))

            let cache = try model.newCache(parameters: nil)
            eval(model(tokens[0..., ..<2], cache: cache))
            let input = LMInput(text: .init(tokens: tokens[0..., 2 ..< length]), image: image)
            guard
                case .logits(let output) = try model.prepare(
                    input, cache: cache, state: nil, prefill: .init(stepSize: 4))
            else {
                return XCTFail("An image prompt returns logits")
            }
            assertClose(
                output.logits[0..., -1], cold, atol: 1e-4, reducedAtol: 1e-4, "warm image prompt")
        }
    }

    func testMediaTokensWithoutMediaAreRejected() throws {
        let model = Qwen4MoE(try configuration())
        XCTAssertThrowsError(
            try model.prepare(
                LMInput(tokens: tokens[0..., ..<5]), cache: try model.newCache(parameters: nil),
                state: nil, prefill: .init()))
    }

    /// The token iterator takes the processor's `[1, L]` prompts, with and without an
    /// image, and decodes as the model does step by step.
    func testTokenIteratorDecodesProcessorPrompts() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let parameters = GenerateParameters(maxTokens: 4, temperature: 0)
            for length in [3, Qwen4MoEReferenceValues.prefill] {
                let input = LMInput(
                    text: .init(tokens: tokens[0..., ..<length]), image: length > 3 ? image : nil)
                var iterator = try TokenIterator(input: input, model: model, parameters: parameters)
                var generated: [Int] = []
                while let token = iterator.next() {
                    generated.append(token)
                }

                let cache = try model.newCache(parameters: nil)
                var logits = try prefill(model, length: length, cache: cache)
                var expected: [Int] = []
                for _ in 0 ..< 4 {
                    let token = argMax(logits, axis: -1).item(Int32.self)
                    expected.append(Int(token))
                    logits = decode(model, token: token, cache: cache)
                }
                XCTAssertEqual(generated, expected, "\(length) tokens")
            }
        }
    }

    /// The indexer caches keep the image positions in a saved prompt cache, and text
    /// continues from them after a reload.
    func testPromptCacheKeepsImagePositions() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let ids = Qwen4MoEReferenceValues.tokens
            let prefill = Qwen4MoEReferenceValues.prefill
            let cache = try model.newCache(parameters: nil)
            _ = try self.prefill(model, length: prefill, cache: cache)

            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("qwen4-moe-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("image.safetensors")
            try savePromptCache(url: url, cache: cache)
            let (restored, _) = try loadPromptCache(url: url)
            XCTAssertEqual((restored[3] as? CacheList)?[1].state.count, 2)

            var expected: [MLXArray] = []
            var actual: [MLXArray] = []
            for i in prefill ..< ids.count {
                expected.append(decode(model, token: ids[i], cache: cache))
                actual.append(decode(model, token: ids[i], cache: restored))
            }
            assertClose(
                stacked(actual), stacked(expected), atol: 1e-5, reducedAtol: 1e-5,
                "restored cache")
        }
    }

    // MARK: - Checkpoints

    #if canImport(Darwin)
    /// Write the reference model with only its n-gram tables quantized. The sharded
    /// layout crosses head boundaries and includes padding after the last head.
    private func nGramCheckpoint(sharded: Bool, missingBias: Bool = false) throws -> (
        directory: URL, settings: BaseConfiguration.PerLayerQuantization, bytes: Int
    ) {
        var weights = referenceCheckpoint()
        var quantization: [String: Any] = ["group_size": sharded ? 64 : 32, "bits": 4]
        for layer in 0 ..< 2 {
            let prefix = "model.layers.\(layer).ple.ple_embedding.ngram_embedding."
            var tables = try (0 ..< 4).map {
                try XCTUnwrap(weights.removeValue(forKey: "\(prefix)\($0).weight"))
            }
            if sharded {
                // The MLX oQ4e checkpoint stores one shared scale beside the shards.
                if layer == 0 {
                    weights["language_model.\(prefix)weight_scale"] = MLXArray([Float(0.375)])
                }
                let padded = concatenated(tables + [MLXArray.zeros([4, 32])])
                tables = MLX.split(padded, parts: 8, axis: 0)
            }
            for (i, table) in tables.enumerated() {
                let path = sharded ? "language_model.\(prefix)shards.\(i)" : "\(prefix)\(i)"
                if sharded { quantization[path] = ["group_size": 32, "bits": 4] }
                let (packed, scales, biases) = quantized(table, groupSize: 32, bits: 4)
                weights["\(path).weight"] = packed
                weights["\(path).scales"] = scales
                weights["\(path).biases"] = biases
            }
        }
        if missingBias {
            weights["model.layers.0.ple.ple_embedding.ngram_embedding.0.biases"] = nil
        }

        var config = try XCTUnwrap(
            JSONSerialization.jsonObject(with: configurationData) as? [String: Any])
        config["quantization"] = quantization
        let data = try JSONSerialization.data(withJSONObject: config)
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        try data.write(to: directory.appending(component: "config.json"))
        let bytes = weights.filter { $0.key.contains(".ngram_embedding.") }
            .values.reduce(0) { $0 + $1.nbytes }
        if sharded {
            let scales = weights.filter { $0.key.hasSuffix(".scales") }
            try MLX.save(
                arrays: scales, url: directory.appending(component: "model-scales.safetensors"))
            weights = weights.filter { !$0.key.hasSuffix(".scales") }
        }
        try MLX.save(arrays: weights, url: directory.appending(component: "model.safetensors"))
        return (directory, try XCTUnwrap(base.perLayerQuantization), bytes)
    }

    private func nGramModels<Model: BaseLanguageModel>(
        sharded: Bool, create: () throws -> Model
    ) throws -> (Model, Model) {
        let checkpoint = try nGramCheckpoint(sharded: sharded)
        let plan = try XCTUnwrap(Qwen4NGramPlan.prepare(in: checkpoint.directory))
        XCTAssertEqual(plan.byteCount, checkpoint.bytes)
        XCTAssertEqual(plan.reassemblyBytes, sharded ? checkpoint.bytes : 0)
        let peak = checkpoint.bytes + plan.reassemblyBytes
        XCTAssertFalse(plan.needsOffload(residentBytes: checkpoint.bytes, availableBytes: peak))
        XCTAssertTrue(plan.needsOffload(residentBytes: checkpoint.bytes, availableBytes: peak - 1))
        XCTAssertTrue(
            plan.needsOffload(
                residentBytes: checkpoint.bytes, availableBytes: peak,
                generationBytes: plan.reassemblyBytes + 1))
        let resident = try create()
        let backed = try create()
        try loadWeights(
            modelDirectory: checkpoint.directory, model: resident,
            perLayerQuantization: checkpoint.settings, qwen4NGramPolicy: .resident)
        try loadWeights(
            modelDirectory: checkpoint.directory, model: backed,
            perLayerQuantization: checkpoint.settings, qwen4NGramPolicy: .fileBacked(plan))
        resident.train(false)
        backed.train(false)
        func hasTables(_ model: Model) -> Bool {
            model.parameters().flattened().contains { $0.0.contains(".ngram_embedding.") }
        }
        XCTAssertTrue(hasTables(resident))
        XCTAssertFalse(hasTables(backed))
        return (resident, backed)
    }

    func testExpertStreamingRequiresSupportedLayoutAndBudget() throws {
        let directory = try nGramCheckpoint(sharded: false).directory
        XCTAssertNil(ModelConfiguration(directory: directory).qwen4ExpertPlan)
        XCTAssertNotNil(try Qwen4NGramPlan.prepare(in: directory))
        for budget in [-1, 0, 2160 << 20, (2160 << 20) + 1] {
            XCTAssertThrowsError(try Qwen4ExpertPlan.prepare(in: directory, cacheBytes: budget))
        }
    }

    func testNGramPolicySurvivesConfigurationResolution() throws {
        let checkpoint = try nGramCheckpoint(sharded: false)
        let directory = checkpoint.directory
        var configuration = ModelConfiguration(directory: directory)
        let original = configuration
        XCTAssertEqual(configuration.qwen4NGramPolicy, .automatic)
        let plan = try XCTUnwrap(Qwen4NGramPlan.prepare(in: directory))
        for policy in [Qwen4NGramPolicy.resident, .fileBacked(plan)] {
            configuration.qwen4NGramPolicy = policy
            XCTAssertNotEqual(configuration, original)
            XCTAssertEqual(
                configuration.resolved(modelDirectory: directory, tokenizerDirectory: directory)
                    .qwen4NGramPolicy, policy)
        }
        XCTAssertNil(try Qwen4NGramPlan.prepare(in: directory, weightFileSelection: .none))
    }

    func testFileBackedNGramsMatchImagePrefillAndCachedDecode() throws {
        try Device.withDefaultDevice(.cpu) {
            let (resident, backed) = try nGramModels(sharded: false) {
                Qwen4MoE(try configuration())
            }
            func scores(_ model: Qwen4MoE) throws -> [MLXArray] {
                let cache = try model.newCache(parameters: nil)
                let prompt = try prefill(
                    model, length: Qwen4MoEReferenceValues.prefill, cache: cache)
                return [prompt]
                    + [Int32(1), 7, 7, 19].map { decode(model, token: $0, cache: cache) }
            }
            assertBitIdentical(try scores(backed), try scores(resident), "image and EOS")
        }
    }

    func testFileBackedNGramShardsMatchBatchedText() throws {
        try Device.withDefaultDevice(.cpu) {
            let (resident, backed) = try nGramModels(sharded: true) {
                Qwen4ExpModel(try configuration().text)
            }
            func scores(_ model: Qwen4ExpModel) throws -> [MLXArray] {
                let first = try model.newCache(parameters: nil)
                let second = try model.newCache(parameters: nil)
                let a = model(MLXArray([Int32(5), 7, 1, 11]).reshaped(1, -1), cache: first)
                let b = model(MLXArray([Int32(5), 7]).reshaped(1, -1), cache: second)
                let batch = try zip(first, second).map { try mergeCaches([$0, $1]) }
                let step = model(MLXArray([Int32(11), 1]).reshaped(2, 1), cache: batch)
                let next = model(MLXArray([Int32(7), 7]).reshaped(2, 1), cache: batch)
                return [a, b, step, next]
            }
            assertBitIdentical(try scores(backed), try scores(resident), "padded shards and EOS")
        }
    }

    func testFileBackedNGramPlanRejectsMissingBias() throws {
        try Device.withDefaultDevice(.cpu) {
            let checkpoint = try nGramCheckpoint(sharded: false, missingBias: true)
            XCTAssertThrowsError(try Qwen4NGramPlan.prepare(in: checkpoint.directory))
        }
    }

    func testFileBackedNGramPlanRejectsReplacedCheckpoint() throws {
        try Device.withDefaultDevice(.cpu) {
            let checkpoint = try nGramCheckpoint(sharded: false)
            let plan = try XCTUnwrap(Qwen4NGramPlan.prepare(in: checkpoint.directory))
            let url = checkpoint.directory.appending(component: "model.safetensors")
            try Data(contentsOf: url).write(to: url, options: .atomic)
            let model = Qwen4ExpModel(try configuration().text)
            XCTAssertThrowsError(
                try loadWeights(
                    modelDirectory: checkpoint.directory, model: model,
                    perLayerQuantization: checkpoint.settings, qwen4NGramPolicy: .fileBacked(plan)))
        }
    }
    #endif

    /// transformers' `model.visual` with a Conv3d patch embedding and mlx-vlm's
    /// `vision_tower` with its MLX layout load as mlx-lm's Linear does.
    func testVisionCheckpointLayouts() throws {
        let model = Qwen4MoE(try configuration())
        let checkpoint = referenceCheckpoint()
        let expected = try model.sanitize(weights: checkpoint)
        let patch = "model.vision_tower.patch_embed.proj.weight"
        let linear = try XCTUnwrap(checkpoint[patch])
        let conv = linear.reshaped(linear.dim(0), 3, 2, 16, 16)

        func layout(prefix: String, patch value: MLXArray) -> [String: MLXArray] {
            var weights = checkpoint.filter { !$0.key.hasPrefix("model.vision_tower.") }
            for (key, value) in checkpoint where key.hasPrefix("model.vision_tower.") {
                weights[prefix + key.dropFirst("model.vision_tower.".count)] = value
            }
            weights[prefix + "patch_embed.proj.weight"] = value
            return weights
        }
        for (label, weights) in [
            ("transformers", layout(prefix: "model.visual.", patch: conv)),
            ("mlx-vlm", layout(prefix: "vision_tower.", patch: conv.transposed(0, 2, 3, 4, 1))),
        ] {
            let actual = try model.sanitize(weights: weights)
            XCTAssertEqual(Set(actual.keys), Set(expected.keys), label)
            for (key, value) in expected {
                XCTAssertTrue(
                    arrayEqual(try XCTUnwrap(actual[key]), value).item(Bool.self), "\(label) \(key)"
                )
            }
        }
    }

    /// The text model reads the same checkpoint and drops the vision tower.
    func testTextModelLoadsTheImageCheckpoint() throws {
        try Device.withDefaultDevice(.cpu) {
            let configuration = try configuration()
            let text = Qwen4ExpModel(configuration.text)
            let weights = try text.sanitize(weights: referenceCheckpoint())
            XCTAssertFalse(weights.keys.contains { $0.contains("vision") })
            try load(text, weights)

            let model = try referenceModel()
            let prompt = tokens[0..., ..<3]
            assertClose(
                text(prompt, cache: nil),
                model(prompt, cache: try model.newCache(parameters: nil)), atol: 1e-5,
                reducedAtol: 1e-5, "text prompt")
        }
    }

    func testShardedImagePrefillMatchesStandalone() async throws {
        try await Device.withDefaultDevice(.cpu) {
            let processor = Qwen3VLProcessorConfiguration(
                qwen35VisionConfiguration: try configuration().vision)
            let length = Qwen4MoEReferenceValues.prefill
            let input = LMInput(text: .init(tokens: tokens[0..., ..<length]), image: image)
            let encoded = try await assertShardedImageParity(
                config: configurationData, processor: JSONEncoder().encode(processor), input: input
            ) {
                (try referenceModel(), referenceCheckpoint())
            }
            XCTAssertEqual(encoded.indices, Array(3 ..< 9))
            XCTAssertEqual(encoded.features.shape, [6, 64])
            let positions = try XCTUnwrap(encoded.positions)
            XCTAssertEqual(positions.dtype, .int32)
            XCTAssertEqual(positions.shape, [length, 3])
            // Six image rows occupy a 2x3 grid. Text resumes past its highest coordinate.
            let tail = encoded.slice(9 ..< 11)
            XCTAssertTrue(tail.indices.isEmpty)
            XCTAssertEqual(tail.positions?.asArray(Int32.self), [6, 6, 6, 7, 7, 7])
        }
    }

    /// An image between two clips. The first clip has two temporal groups, each in its own run
    /// of placeholders.
    private func mixedMediaInput() -> LMInput {
        let ids: [Int32] = [
            5, 98, 96, 96, 97, 6, 98, 96, 96, 97, 98, 99, 99, 99, 99, 99, 99, 97, 98, 96, 97, 4,
        ]
        MLXRandom.seed(23)
        return LMInput(
            text: .init(tokens: MLXArray(ids).reshaped(1, -1)), image: image,
            video: .init(
                pixels: MLXRandom.normal([20, 3 * 2 * 16 * 16]),
                frames: [THW(2, 2, 4), THW(1, 2, 2)]))
    }

    func testShardedVideoPrefillMatchesStandalone() async throws {
        try await Device.withDefaultDevice(.cpu) {
            let processor = Qwen3VLProcessorConfiguration(
                qwen35VisionConfiguration: try configuration().vision)
            let input = mixedMediaInput()
            let encoded = try await assertShardedImageParity(
                config: configurationData, processor: JSONEncoder().encode(processor),
                input: input, videoToken: 96
            ) {
                (try referenceModel(), referenceCheckpoint())
            }
            XCTAssertEqual(encoded.indices, [2, 3, 7, 8] + Array(11 ..< 17) + [19])
            XCTAssertEqual(encoded.features.shape, [11, 64])
            XCTAssertEqual(encoded.positions?.shape, [22, 3])
        }
    }

    func testEncodingBytesGrowWithTheClip() throws {
        let configuration = try configuration()
        let clip = configuration.encodingBytes(images: [], video: [THW(1, 48, 64)])
        XCTAssertGreaterThan(clip, 0)
        // The tower takes a whole clip in one pass, and images in a pass of their own.
        XCTAssertEqual(
            configuration.encodingBytes(images: [THW(1, 48, 64)], video: [THW(16, 48, 64)]),
            16 * clip)
        XCTAssertEqual(configuration.encodingBytes(images: [], video: []), 0)
    }

    func testDistributedVideoRejectsAMismatchedGrid() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let input = mixedMediaInput()
            let video = try XCTUnwrap(input.video)
            func encode(_ frames: [THW]?) throws {
                _ = try model.encodeImages(
                    LMInput(
                        text: input.text, image: input.image,
                        video: frames.map { .init(pixels: video.pixels, frames: $0) }))
            }
            // The placeholders are split between the two groups, the pixels run out, and a grid
            // without time or without video at all.
            for frames in [
                [THW(1, 2, 8), THW(1, 2, 2)], [THW(3, 2, 4), THW(1, 2, 2)],
                [THW(0, 2, 4), THW(1, 2, 2)], nil,
            ] {
                XCTAssertThrowsError(try encode(frames))
            }
        }
    }

    func testExpertShardingMatchesWholeModelInFloatAndFourBit() throws {
        try assertShardingKeepsTheModel { quantized in
            let model = Qwen4ExpModel(try self.configuration().text)
            try self.load(model, try model.sanitize(weights: self.referenceCheckpoint()))
            if quantized { self.quantizeProjections(model) }
            try model.prepare()
            return model
        }
    }

    func testExpertShardingKeepsQuantizationGroupsIntact() throws {
        let backbone = Qwen4ExpModelInner(try configuration().text.text)
        quantizeProjections(backbone)
        // Down projections keep all 32 inputs, even with only 16 gate rows per rank.
        try backbone.validateExpertSharding(size: 2)
        XCTAssertThrowsError(try backbone.validateExpertSharding(size: 3))
    }

    func testExpertShardsJoinFeaturesWithinEachRoute() {
        let rows = MLXArray(0 ..< 48).reshaped(2, 3, 1, 8)
        let shards = stacked([rows[.ellipsis, ..<4], rows[.ellipsis, 4...]])
        XCTAssertTrue(arrayEqual(qwen4JoinedFeatures(shards), rows).item(Bool.self))
    }

    // MARK: - Decoding speed paths

    /// The reference model with its projections quantized, as published checkpoints are.
    private func quantizedModel() throws -> Qwen4MoE {
        let model = try referenceModel()
        quantizeProjections(model)
        model.train(false)
        return model
    }

    private func quantizeProjections(_ model: Module) {
        quantize(model: model, groupSize: 32, bits: 4) { path, module in
            guard module is Quantizable, !path.hasPrefix("vision_tower"),
                let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })
            else { return false }
            return weight.1.dim(-1) % 32 == 0
        }
        eval(model)
    }

    /// In bfloat16, as published checkpoints are, the prepared model matches the plain one
    /// bit for bit: the float32 router copy and the fused projections, in prefill and decode.
    func testPreparedBFloat16ModelMatchesThePlainOne() throws {
        func model() throws -> Qwen4MoE {
            let model = try quantizedModel()
            model.update(
                parameters: model.mapParameters { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            )
            eval(model)
            return model
        }
        let plain = try model()
        let prepared = try model()
        try prepared.prepare()
        assertBitIdentical(
            try prefillThenDecode(prepared, prefill: 4), try prefillThenDecode(plain, prefill: 4),
            "bfloat16")
    }

    /// A float32 copy of a bfloat16 router gives the logits of the promoted router, at the
    /// released router size, for decode and prefill rows.
    func testFloat32RouterCopyMatchesThePromotedRouter() {
        MLXRandom.seed(11)
        let router = Linear(weight: (MLXRandom.normal([256, 2048]) * 0.02).asType(.bfloat16))
        let copy = Linear(weight: router.weight.asType(.float32))
        for rows in [1, 7, 300] {
            let x = MLXRandom.normal([1, rows, 2048]).asType(.bfloat16).asType(.float32)
            XCTAssertTrue(arrayEqual(copy(x), router(x)).item(Bool.self), "\(rows) rows")
        }
    }

    /// The last prefill chunk projects only the rows the last logits need, in the text
    /// model and in the vision model.
    func testNextTokenLogitsKeepTheLastRowAndTheCache() throws {
        let vlm = try quantizedModel()
        try vlm.prepare()
        let llm = Qwen4ExpModel(
            try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: configurationData))
        try load(llm, try llm.sanitize(weights: referenceCheckpoint()))
        quantizeProjections(llm)
        try llm.prepare()

        let models: [(String, any LanguageModel)] = [("vlm", vlm), ("llm", llm)]
        for (label, model) in models {
            for count in [1, 97, 300, 512, 513] {
                let text = LMInput.Text(
                    tokens: MLXArray((0 ..< count).map { Int32(200 + ($0 * 13 + 7) % 480) })
                        .reshaped(1, count))
                let a = try model.newCache(parameters: nil)
                let b = try model.newCache(parameters: nil)
                let expected = model(text, cache: a, state: nil).logits
                let actual = model.nextTokenLogits(text, cache: b, state: nil).logits
                if (97 ... 512).contains(count) {
                    XCTAssertLessThanOrEqual(actual.dim(1), 96, "\(label) \(count)")
                }
                XCTAssertTrue(
                    arrayEqual(actual[0..., -1, 0...], expected[0..., -1, 0...]).item(Bool.self),
                    "\(label) \(count)")
                let (left, right) = (
                    KVCacheTree.leaves(in: a, includingAuxiliary: true),
                    KVCacheTree.leaves(in: b, includingAuxiliary: true)
                )
                XCTAssertEqual(left.count, right.count)
                for (x, y) in zip(left, right) {
                    XCTAssertEqual(x.cache.state.map(\.dtype), y.cache.state.map(\.dtype))
                    for (u, v) in zip(x.cache.state, y.cache.state) {
                        XCTAssertTrue(
                            arrayEqual(u, v).item(Bool.self), "\(label) \(count) \(x.path)")
                    }
                }
            }
        }
    }

    /// Decoding sampled tokens keeps every cache array in the dtype the prompt gave it.
    func testDecodeKeepsTheCacheDtypes() throws {
        let model = try referenceModel()
        let prompt = MLXArray((0 ..< 9).map { Int32(200 + $0 * 31) })
        let prefilled = try model.newCache(parameters: nil)
        eval(model(prompt.reshaped(1, -1), cache: prefilled))

        var iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model,
            parameters: .init(maxTokens: 4, temperature: 0))
        while iterator.next() != nil {}
        func dtypes(_ cache: [KVCache]) -> [[DType]] {
            KVCacheTree.leaves(in: cache, includingAuxiliary: true).map {
                $0.cache.state.map(\.dtype)
            }
        }
        XCTAssertEqual(dtypes(iterator.cache), dtypes(prefilled))
    }

    /// The hyper-connection kernels against the mlx operations they replace, bit for bit.
    func testHyperConnectionKernelsMatchTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The hyper-connection kernels need a Metal GPU")
        }
        let (streams, d, lowrank) = (4, 256, 64)
        for dtype in [DType.bfloat16, .float16] {
            for groupSize in [32, 64] {
                MLXRandom.seed(UInt64(groupSize))
                let down = Linear(streams * d, lowrank + streams, bias: false)
                let up = Linear(lowrank, streams * d, bias: false)
                for linear in [down, up] {
                    linear.update(parameters: linear.mapParameters { $0.asType(dtype) })
                }
                let quantizedDown = QuantizedLinear(down, groupSize: groupSize, bits: 4)
                let quantizedUp = QuantizedLinear(up, groupSize: groupSize, bits: 4)
                let normWeight = (MLXRandom.uniform(low: 0.5, high: 1.5, [streams * d])).asType(
                    dtype)
                for scale: Float in [0.05, 1, 40] {
                    let hyper = (MLXRandom.normal([1, 1, streams * d]) * scale).asType(dtype)
                    XCTAssertTrue(
                        qwen4ExpSupportsHyperConnection(
                            hyper, normWeight: normWeight, down: quantizedDown, up: quantizedUp,
                            streams: streams, lowrank: lowrank))
                    let (mixed, projected) = qwen4ExpHyperConnection(
                        hyper, normWeight: normWeight, eps: 1e-6, down: quantizedDown,
                        up: quantizedUp, streams: streams, lowrank: lowrank)

                    let grouped = hyper.reshaped(1, 1, streams, d)
                    let normed =
                        MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: 1e-6).reshaped(
                            1, 1, streams * d) * normWeight
                    let expectedDown = quantizedDown(normed)
                    let gate = silu(expectedDown[.ellipsis, ..<lowrank] / Float(streams))
                    let expectedMixed =
                        (sigmoid(quantizedUp(gate)).reshaped(1, 1, streams, d)
                        * normed.reshaped(1, 1, streams, d)).mean(axis: -2)
                    let label = "\(dtype) group \(groupSize) scale \(scale)"
                    XCTAssertTrue(
                        arrayEqual(projected, expectedDown.reshaped(-1)).item(Bool.self), label)
                    XCTAssertTrue(
                        arrayEqual(mixed, expectedMixed.reshaped(-1)).item(Bool.self), label)
                }
            }
        }
    }

    /// The Gated DeltaNet decode kernel against the mlx operations it replaces, bit for bit:
    /// the output and both states.
    func testGatedDeltaNetKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The Gated DeltaNet kernel needs a Metal GPU")
        }
        let (keyHeads, valueHeads, dim, kernelSize) = (16, 32, 128, 4)
        let channels = 2 * keyHeads * dim + valueHeads * dim
        for dtype in [DType.bfloat16, .float16] {
            for scale: Float in [0.3, 3] {
                MLXRandom.seed(7)
                func random(_ shape: [Int], _ s: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape) * s).asType(dtype)
                }
                let qkv = random([1, 1, channels], scale)
                let z = random([1, 1, valueHeads * dim], scale)
                let b = random([1, 1, valueHeads], scale)
                let a = random([1, 1, valueHeads], scale)
                let convState = random([1, kernelSize - 1, channels], scale)
                let convWeight = random([channels, kernelSize, 1], 0.5)
                let aLog = random([valueHeads], 0.5)
                let dtBias = random([valueHeads], 0.5)
                let normWeight = random([dim], 0.2) + 1
                let state = MLXRandom.normal([1, valueHeads, dim, dim]) * 0.1
                XCTAssertTrue(
                    qwen4ExpSupportsGatedDeltaNetDecode(
                        qkv: qkv, convState: convState, state: state, convWeight: convWeight,
                        parameters: [z, b, a, aLog, dtBias, normWeight], keyHeads: keyHeads,
                        valueHeads: valueHeads, keyHeadDim: dim, valueHeadDim: dim,
                        sigmoidGate: true))
                let fused = qwen4ExpGatedDeltaNetDecode(
                    qkv: qkv, z: z, b: b, a: a, convState: convState, convWeight: convWeight,
                    aLog: aLog, dtBias: dtBias, state: state, normWeight: normWeight,
                    keyHeads: keyHeads, valueHeads: valueHeads, keyHeadDim: dim,
                    valueHeadDim: dim, normEps: 1e-6)

                let convInput = concatenated([convState, qkv], axis: 1)
                let convOut = silu(conv1d(convInput, convWeight, groups: channels))
                let parts = MLX.split(
                    convOut, indices: [keyHeads * dim, 2 * keyHeads * dim], axis: -1)
                let invScale = pow(Float(dim), -0.5)
                let eps = 1e-6 * invScale * invScale
                let q =
                    MLXArray(invScale * invScale).asType(dtype)
                    * MLXFast.rmsNorm(
                        parts[0].reshaped(1, 1, keyHeads, dim), weight: .mlxNone, eps: eps)
                let k =
                    MLXArray(invScale).asType(dtype)
                    * MLXFast.rmsNorm(
                        parts[1].reshaped(1, 1, keyHeads, dim), weight: .mlxNone, eps: eps)
                let (out, expectedState) = gatedDeltaUpdate(
                    q: q, k: k, v: parts[2].reshaped(1, 1, valueHeads, dim), a: a, b: b,
                    aLog: aLog, dtBias: dtBias, state: state)
                let normed = MLXFast.rmsNorm(out, weight: normWeight, eps: 1e-6)
                let expected =
                    (normed * sigmoid(z.reshaped(1, 1, valueHeads, dim).asType(.float32)))
                    .asType(dtype)

                let label = "\(dtype) scale \(scale)"
                XCTAssertGreaterThan(abs(fused.y).max().item(Float.self), 0, label)
                XCTAssertTrue(arrayEqual(fused.y, expected.reshaped(-1)).item(Bool.self), label)
                XCTAssertTrue(
                    arrayEqual(fused.convState, convInput[0..., 1...]).item(Bool.self), label)
                XCTAssertTrue(arrayEqual(fused.state, expectedState).item(Bool.self), label)
            }
        }
    }

    /// The MoE combine kernel against the softmax, unsort, weighted sum and shared gate it
    /// replaces, eager and compiled as the model runs them, bit for bit.
    func testMoECombineKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The MoE combine kernel needs a Metal GPU")
        }
        let combine = compile(shapeless: true) {
            (routed: MLXArray, weights: MLXArray, sharedGate: MLXArray, shared: MLXArray) in
            (routed * weights).sum(axis: -2).asType(shared.dtype) + sigmoid(sharedGate) * shared
        }
        // The model's compiled hyper-connection inject, for 4 streams.
        let injectStreams = compile(shapeless: true) {
            (hyper: MLXArray, x: MLXArray, inject: MLXArray) in
            hyper + x * (2 * sigmoid(inject / Float(4)))
        }
        let hidden = 512
        for (dtype, tokens, k, sorts) in [
            (DType.bfloat16, 300, 8, true), (.float16, 300, 8, true), (.bfloat16, 1, 8, false),
            (.bfloat16, 7, 4, true),
        ] {
            MLXRandom.seed(5)
            let sorted = (MLXRandom.normal([tokens * k, 1, hidden]) * 4).asType(dtype)
            let inverse =
                sorts
                ? MLXRandom.permutation(tokens * k).asType(.uint32)
                : MLXArray.arange(0, tokens * k, dtype: .uint32)
            let logits = MLXRandom.normal([1, tokens, k]) * 3
            let sharedGate = MLXRandom.normal([1, tokens, 1]).asType(dtype)
            let shared = MLXRandom.normal([1, tokens, hidden]).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoECombine(
                    sorted: sorted, inverseOrder: inverse, logits: logits,
                    sharedGate: sharedGate, shared: shared))
            let fused = qwen4ExpMoECombine(
                sorted: sorted, inverseOrder: inverse, logits: logits, sharedGate: sharedGate,
                shared: shared)

            let routed = scatterUnsort(x: sorted, invOrder: inverse, shape: [1, tokens, k])
                .squeezed(axis: -2)
            let w = expandedDimensions(softmax(logits, axis: -1), axis: -1)
            let eager =
                (routed * w).sum(axis: -2).asType(dtype) + sigmoid(sharedGate) * shared
            let label = "\(dtype) \(tokens)x\(k)"
            XCTAssertTrue(arrayEqual(fused, eager).item(Bool.self), "\(label) eager")
            XCTAssertTrue(
                arrayEqual(fused, combine(routed, w, sharedGate, shared)).item(Bool.self),
                "\(label) compiled")

            // Injected into 4 hyper-connection streams.
            let streams = 4
            let hyper = MLXRandom.normal([1, tokens, streams * hidden]).asType(dtype)
            let inject = (MLXRandom.normal([1, tokens, streams]) * 3).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoECombineInject(
                    shared: shared, hyper: hyper, inject: inject, streams: streams))
            let injected = qwen4ExpMoECombine(
                sorted: sorted, inverseOrder: inverse, logits: logits, sharedGate: sharedGate,
                shared: shared, residual: (hyper, inject, streams))
            let expected = injectStreams(
                hyper.reshaped(1, tokens, streams, hidden), expandedDimensions(eager, axis: -2),
                expandedDimensions(inject, axis: -1)
            ).reshaped(1, tokens, streams * hidden)
            XCTAssertTrue(arrayEqual(injected, expected).item(Bool.self), "\(label) injected")
        }
    }

    /// Logits of a prefill, then of decoding the rest of `tokens` one at a time.
    private func prefillThenDecode(_ model: Qwen4MoE, prefill: Int) throws -> [MLXArray] {
        let cache = try model.newCache(parameters: nil)
        var logits = [model(tokens[0..., ..<prefill], cache: cache)]
        for i in prefill ..< tokens.dim(1) {
            logits.append(model(tokens[0..., i ..< (i + 1)], cache: cache))
        }
        return logits
    }

    private func assertBitIdentical(
        _ actual: [MLXArray], _ expected: [MLXArray], _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, label, file: file, line: line)
        for (step, (a, e)) in zip(actual, expected).enumerated() {
            XCTAssertTrue(
                arrayEqual(a, e).item(Bool.self), "\(label), step \(step)", file: file,
                line: line)
        }
    }

    /// Decoding reads the projections of one input as one matmul, and compiled traces merge
    /// the elementwise steps. Both match the plain model bit for bit, past the indexer budget.
    func testFusedProjectionsDecodeBitIdentically() throws {
        let plain = try quantizedModel()
        let fused = try quantizedModel()
        try fused.prepare()
        // GDN and attention input projections, shared expert in every layer.
        XCTAssertEqual(fused.model.fusedProjectionCount, 3 + 1 + 4)
        let expected = try prefillThenDecode(plain, prefill: 4)
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), expected, "fused")

        // Updating a fused weight turns its fusion off; preparing again restores it.
        let scales = "model.layers.0.linear_attn.in_proj_z.scales"
        let parameters = Dictionary(uniqueKeysWithValues: plain.parameters().flattened())
        let update = ModuleParameters.unflattened([scales: parameters[scales]! * 2])
        try plain.update(parameters: update, verify: [])
        try fused.update(parameters: update, verify: [])
        XCTAssertEqual(fused.model.fusedProjectionCount, 7)
        let updated = try prefillThenDecode(plain, prefill: 4)
        XCTAssertFalse(arrayEqual(updated[1], expected[1]).item(Bool.self))
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), updated, "updated")
        try fused.prepare()
        XCTAssertEqual(fused.model.fusedProjectionCount, 8)
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), updated, "prepared again")
    }

    /// Updating and immediately rebuilding the same fusions changes the arrays captured
    /// by both the whole decoder layer and the MoE-only trace in a PLE layer.
    func testRebuiltFusionsUseUpdatedWeightsAtDecode() throws {
        let model = try quantizedModel()
        try model.prepare()
        let original = try prefillThenDecode(model, prefill: 4)
        eval(original)

        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let updates = try [
            "model.layers.0.mlp.shared_expert.up_proj.scales",
            "model.layers.2.linear_attn.in_proj_z.scales",
        ].map { key in (key, try XCTUnwrap(parameters[key]) * 2) }
        let updatedWeights = ModuleParameters.unflattened(updates)
        try model.update(parameters: updatedWeights, verify: [])
        try model.prepare()

        let fresh = try quantizedModel()
        try fresh.update(parameters: updatedWeights, verify: [])
        try fresh.prepare()
        let expected = try prefillThenDecode(fresh, prefill: 4)
        XCTAssertFalse(arrayEqual(original[1], expected[1]).item(Bool.self))
        assertBitIdentical(try prefillThenDecode(model, prefill: 4), expected, "rebuilt fusions")
    }

    /// The bf16 model uses a fused combine at this width and route count during inference.
    /// Gradients must still reach the experts and their gate after switching to training.
    func testMoETrainingAfterDecodeProducesGradients() throws {
        var args = try configuration().text
        args.text.hiddenSize = 256
        args.text.vocabularySize = 256
        args.text.numExpertsPerTok = 4
        MLXRandom.seed(23)
        let model = Qwen4ExpModel(args)
        model.update(
            parameters: model.mapParameters { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 })
        model.train(false)
        try model.prepare()
        let token = MLXArray([Int32(3)]).reshaped(1, 1)
        eval(model(token, cache: try model.newCache(parameters: nil)))
        model.train()
        let lossAndGrad = valueAndGrad(model: model) { model, tokens, _ in
            model(tokens, cache: nil).asType(.float32).square().mean()
        }
        for ids: [Int32] in [[3, 4, 5], [3]] {
            let (loss, gradients) = try withError {
                let (loss, gradients) = lossAndGrad(
                    model, MLXArray(ids).reshaped(1, -1), MLXArray(0))
                let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
                eval([loss] + Array(flat.values))
                return (loss, flat)
            }
            XCTAssertTrue(loss.item(Float.self).isFinite)
            for key in [
                "model.layers.0.mlp.gate.weight", "model.layers.0.mlp.switch_mlp.up_proj.weight",
            ] {
                let gradient = try XCTUnwrap(gradients[key])
                XCTAssertTrue(all(isFinite(gradient)).item(Bool.self), key)
                XCTAssertGreaterThan(abs(gradient).max().item(Float.self), 0, key)
            }
        }
    }

    /// The fused sparse attention kernel against softmax attention over the same rows.
    func testSparseAttentionKernelMatchesGatheredAttention() throws {
        let (heads, kvHeads, length, rows, dimensions, picks) = (16, 2, 5, 300, 256, 70)
        guard
            Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: dimensions, dtype: .bfloat16)
        else {
            throw XCTSkip("The sparse attention kernel needs a Metal GPU")
        }
        MLXRandom.seed(3)
        let queries = MLXRandom.normal([heads, length, dimensions]).asType(.bfloat16)
        let keys = MLXRandom.normal([kvHeads, rows, dimensions]).asType(.bfloat16)
        let values = MLXRandom.normal([kvHeads, rows, dimensions]).asType(.bfloat16)
        var indices = MLXRandom.randInt(0 ..< rows, [length, picks]).asType(.int32)
        // Skipped entries: negative, or past the rows.
        indices = MLX.where(
            MLXArray.arange(0, picks, dtype: .int32) % 7 .== 3, MLXArray(Int32(-1)), indices)
        indices[0..., 5] = MLXArray(Int32(rows + 4))
        let scale = 1 / Float(dimensions).squareRoot()

        let actual = Qwen4ExpSparseAttention.attention(
            queries: queries, keys: keys, values: values, indices: indices, scale: scale)

        let valid = (indices .>= 0) .&& (indices .< rows)
        let rowsRead = expandedDimensions(MLX.where(valid, indices, 0), axis: -1)
        let group = heads / kvHeads
        let expected = concatenated(
            (0 ..< kvHeads).map { g -> MLXArray in
                let k = takeAlong(expandedDimensions(keys[g], axis: 0), rowsRead, axis: 1)
                let v = takeAlong(expandedDimensions(values[g], axis: 0), rowsRead, axis: 1)
                let q = queries[(g * group) ..< ((g + 1) * group)].asType(.float32)
                var scores =
                    (expandedDimensions(q, axis: 2)
                    * expandedDimensions(k.asType(.float32), axis: 0)).sum(axis: -1)
                    * scale
                scores = MLX.where(valid, scores, MLXArray(-Float.infinity))
                let p = softmax(scores, axis: -1)
                return
                    (expandedDimensions(p, axis: -1)
                    * expandedDimensions(v.asType(.float32), axis: 0)).sum(axis: -2)
            }, axis: 0)
        let difference = abs(actual.asType(.float32) - expected).max().item(Float.self)
        XCTAssertLessThan(difference, 2e-2)
    }
}
