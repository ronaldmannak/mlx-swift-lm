// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite(.serialized)
struct GraniteDoclingTensorParallelTests {
    private func configuration(kvHeads: Int = 2, width: Int = 256) throws
        -> GraniteDoclingConfiguration
    {
        let json = """
            {"model_type":"granite_docling","image_token_id":9,"density_router_hidden_size":8,
             "text_config":{"hidden_size":128,"intermediate_size":\(width),"num_hidden_layers":3,
              "num_attention_heads":4,"num_key_value_heads":\(kvHeads),"vocab_size":64,
              "embedding_multiplier":2,"residual_multiplier":0.25,"logits_scaling":1,
              "attention_multiplier":0.125,"tie_word_embeddings":true},
             "vision_config":{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":3,
              "num_attention_heads":2,"image_size":16,"patch_size":4,"out_hidden_size":128,
              "scale_factor":2,"deepstack_visual_indexes":[0,1,2],"use_fine_route":true}}
            """
        return try JSONDecoder().decode(GraniteDoclingConfiguration.self, from: Data(json.utf8))
    }

    private func fixture(_ config: GraniteDoclingConfiguration, bits: Int) -> GraniteDocling {
        withRandomState(MLXRandom.RandomState(seed: 507)) {
            let model = GraniteDocling(config)
            model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
            if bits != 16 {
                quantize(model: model) { path, _ -> (Int, Int, QuantizationMode)? in
                    path.hasPrefix("language_model.") ? (64, bits, .affine) : nil
                }
            }
            model.train(false)
            eval(model)
            return model
        }
    }

    private func page(_ grids: [THW]? = [THW(1, 1, 1), THW(1, 1, 1)]) -> LMInput {
        // Coarse and fine runs, with text-only chunks at both ends.
        var ids = [1, 2, 3, 4, 9, 9, 9, 9, 5]
        ids += Array(repeating: 9, count: 16)
        ids += [6, 7, 8, 10]
        return LMInput(
            text: .init(tokens: MLXArray(ids).reshaped(1, -1)),
            image: .init(
                pixels: MLXRandom.normal([2, 16, 16, 3], key: MLXRandom.key(21)), frames: grids))
    }

    @Test(
        "The two roles preserve coarse and fine page logits across tile boundaries",
        arguments: [8, 16])
    func projectedRows(bits: Int) async throws {
        let config = try configuration()
        let source = fixture(config, bits: bits)
        try source.validateSharding(size: 2)
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        try MLX.save(arrays: weights, url: directory.appending(component: "model.safetensors"))
        let precision: BaseConfiguration.PerLayerQuantization? =
            bits == 8
            ? .init(quantization: .init(groupSize: 64, bits: 8), perLayerQuantization: [:]) : nil

        let input = page()
        let prefill = PrefillParameters(stepSize: 4)
        let cache = try source.newCache(parameters: nil)
        guard
            case .logits(let output) = try source.prepare(
                input, cache: cache, state: nil, prefill: prefill)
        else { throw VLMError.processing("Expected Docling image logits") }
        let next = MLXArray([7]).reshaped(1, 1)
        let reference = stacked([output.logits[0, -1], source(next, cache: cache)[0, -1]])
        eval(reference)

        // Exercise both roles through the real loader in a one-process group.
        let group = try MLXDistributed.initialize()
        let ranks = try group.size
        try #require(ranks == 1)
        let host = GraniteDocling(config)
        let member = GraniteDocling(config, languageOnly: true)
        for model in [host, member] {
            try await loadShardedWeights(
                modelDirectory: directory, model: model, group: group,
                perLayerQuantization: precision)
            #expect(throws: TensorParallelError.alreadySharded) { try model.shard(group: group) }
            #expect(model.kvHeads == [2, 2, 2])
            #expect(!model.supportsPredictionHeads)
        }
        #expect(host.hasDensityRouter && !member.hasDensityRouter)
        #expect(member.parameters().flattened().allSatisfy { $0.0.hasPrefix("language_model.") })
        #expect(throws: VLMError.self) { _ = try member.encodeImages(input) }
        let rows = try host.encodeImages(input)
        #expect(rows.indices == Array(4 ..< 8) + Array(9 ..< 25))
        #expect(rows.positions == nil)
        #expect(rows.features.shape == [20, 512])
        #expect(rows.features.dtype == .bfloat16)
        #expect(rows.slice(0 ..< 4).indices.isEmpty)
        #expect(rows.slice(7 ..< 12).indices == [0, 2, 3, 4])
        for model in [host, member] {
            let local = try model.newCache(parameters: nil)
            let tokens = input.text.tokens
            func forward(_ range: Range<Int>) -> MLXArray {
                model.imageLogits(
                    tokens: tokens[0..., range], input: rows.slice(range), cache: local)
            }
            let processed = try prefill.forEachChunk(total: tokens.size) { range in
                _ = forward(range)
                eval(local)
            }
            let last = forward(processed ..< tokens.size)
            let actual = stacked([last[0, -1], model(next, cache: local)[0, -1]])
            #expect(arrayEqual(actual, reference).item(Bool.self))

            // A second, shorter page joins at a different rotary offset.
            let other = try model.newCache(parameters: nil)
            _ = model.imageLogits(
                tokens: tokens[0..., ..<8], input: rows.slice(0 ..< 8), cache: other)
            eval(other)
            let batched = try local.indices.map { try mergeCaches([local[$0], other[$0]]) }
            let pair = MLXArray([11, 14]).reshaped(2, 1)
            let together = model(pair, cache: batched)
            let separate = concatenated([
                model(pair[0 ..< 1], cache: local), model(pair[1 ..< 2], cache: other),
            ])
            #expect(
                arrayEqual(together.argMax(axis: -1), separate.argMax(axis: -1)).item(Bool.self))
        }
    }

    @Test("Member loading excludes the tower, router and optional prediction heads")
    func memberNamespaces() throws {
        let member = GraniteDocling(try configuration(), languageOnly: true)
        let weight = MLXArray.zeros([1])
        let mapped = try member.sanitize(weights: [
            "model.vision_model.foo": weight, "vision_model.bar": weight,
            "model.density_router.foo": weight, "density_router.bar": weight,
            "mtp.layers.1.proj.weight": weight, "model.text_model.norm.weight": weight,
        ])
        #expect(Set(mapped.keys) == ["language_model.model.norm.weight"])
        #expect(
            Set(member.excludedCheckpointNamespaces) == [
                "model.vision_model", "vision_model", "model.density_router", "density_router",
            ])
    }

    @Test("The host rejects malformed grids, missing markers and padded image rows")
    func rejectsInvalidPages() throws {
        let model = try GraniteDocling(configuration())
        for frames in [nil, [THW(2, 1, 2)], [THW(1, 1, 1)], [THW(2, .max, .max)]] {
            #expect(throws: VLMError.self) { _ = try model.encodeImages(page(frames)) }
        }
        let clip = LMInput(
            text: page().text, image: page().image, video: .init(pixels: .zeros([1, 16, 16, 3])))
        #expect(throws: VLMError.self) { _ = try model.encodeImages(clip) }
        let missing = LMInput(text: .init(tokens: MLXArray([1, 9, 2])), image: page().image)
        #expect(throws: VLMError.self) { _ = try model.encodeImages(missing) }
        let tokens = page().text.tokens
        let padded = LMInput(
            text: .init(tokens: tokens, mask: .zeros(tokens.shape)), image: page().image)
        #expect(throws: VLMError.self) { _ = try model.encodeImages(padded) }
    }

    @Test("Reject split heads and partial packed input groups before replacing a layer")
    func unsupportedShards() throws {
        let odd = try GraniteDocling(configuration(kvHeads: 1))
        #expect(throws: ShardingError.indivisible(dimension: "key-value heads", of: 1, across: 2)) {
            try odd.validateSharding(size: 2)
        }
        let packed = fixture(try configuration(width: 192), bits: 8)
        #expect(
            throws: ShardingError.quantizationGroup(inputDimensions: 192, groupSize: 64, across: 2)
        ) {
            try packed.validateSharding(size: 2)
        }
        #expect(packed.kvHeads == [2, 2, 2])
        try packed.validateSharding(size: 1)
        #expect(throws: ModelFactoryError.self) { try packed.validateSharding(size: 3) }
        let unsupported = fixture(try configuration(), bits: 4)
        #expect(throws: ModelFactoryError.self) { try unsupported.validateSharding(size: 2) }
    }
}
