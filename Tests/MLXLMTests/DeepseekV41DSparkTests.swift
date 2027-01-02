// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@_spi(Pico) @testable import MLXLMCommon

final class DeepseekV41DSparkTests: XCTestCase {
    private let config = """
        {
            "model_type":"deepseek_v41_dspark", "n_mtp_layers":3, "block_size":6,
            "dspark_block_size":5, "dspark_noise_token_id":63, "dspark_markov_rank":32,
            "dspark_target_layer_ids":[0,1,2], "text_config":{
                "vocab_size":64, "hidden_size":32, "num_hidden_layers":3,
                "num_attention_heads":2, "head_dim":32, "qk_rope_head_dim":8,
                "q_lora_rank":32, "o_groups":2, "o_lora_rank":32,
                "moe_intermediate_size":32, "n_routed_experts":6, "num_experts_per_tok":2,
                "dspark_n_routed_experts":4, "dspark_num_experts_per_tok":2,
                "sliding_window":4, "compress_ratios":[0,2,1,0,0,0],
                "kv_source_layer_ids":[1,2], "index_source_layer_ids":[1,2],
                "index_n_heads":2, "index_head_dim":32, "index_topk":4, "hc_sinkhorn_iters":2
            }
        }
        """

    private func models() throws -> (DeepseekV41Model, DeepseekV41DSparkDraftModel) {
        MLXRandom.seed(41)
        let data = Data(config.utf8)
        let target = DeepseekV41Model(
            try JSONDecoder().decode(DeepseekV41Configuration.self, from: data))
        let draft = DeepseekV41DSparkDraftModel(
            try JSONDecoder().decode(DeepseekV41DSparkConfiguration.self, from: data))
        target.train(false)
        draft.train(false)
        return (target, draft)
    }

    func testRegistrationAndBounds() async throws {
        await DeepseekV41DSparkRegistration.register()
        let model = try await MTPDrafterTypeRegistry.shared.createModel(
            configuration: Data(config.utf8), modelType: "deepseek_v41_dspark")
        XCTAssertEqual(model.maximumBlockSize, 6)
        XCTAssertFalse(model.requiresGreedySampling)
        XCTAssertFalse(model.requiresSharedTargetKV)
        XCTAssertEqual(model.targetLayerIds, [0, 1, 2])
        for (key, invalid) in [
            (#""block_size":6"#, "7"), (#""dspark_noise_token_id":63"#, "64"),
            (#""dspark_target_layer_ids":[0,1,2]"#, "[0,1,3]"),
            (#""dspark_target_layer_ids":[0,1,2]"#, "[2,0,1]"),
            (#""dspark_num_experts_per_tok":2"#, "5"),
        ] {
            let json = config.replacingOccurrences(
                of: key, with: key.prefix(through: key.firstIndex(of: ":")!) + invalid)
            XCTAssertThrowsError(
                try JSONDecoder().decode(DeepseekV41DSparkConfiguration.self, from: Data(json.utf8))
            )
        }
    }

    func testStandaloneAndEmbeddedCheckpointNames() throws {
        try Device.withDefaultDevice(.cpu) {
            let (_, draft) = try models()
            var input: [String: MLXArray] = [
                "stages.0.main_proj.weight": .ones([32, 96]),
                "stages.0.attn.wo_a.weight": .ones([64, 32]),
                "stages.2.markov_head.embed.weight": .ones([64, 32]),
                "stages.2.markov_head.head.weight": .ones([64, 32]),
                "stages.2.confidence_head.proj.weight": .ones([1, 64]),
                "stages.2.ffn.gate.bias_vl": .ones([4]),
            ]
            for expert in 0 ..< 4 {
                let path = "stages.1.ffn.experts.\(expert).w2"
                let (weight, scales, biases) = quantized(
                    MLXArray.ones([32, 32]), groupSize: 32, bits: 2)
                input[path + ".weight"] = weight
                input[path + ".scales"] = scales
                input[path + ".biases"] = try XCTUnwrap(biases)
            }
            let prepared = try draft.prepareCheckpoint(.init(weights: input))
            let path = "model.layers.1.mlp.experts.switch_mlp.down_proj"
            XCTAssertEqual(prepared.weights[path + ".weight"]?.shape, [4, 32, 2])
            XCTAssertEqual(prepared.perLayerQuantization?.quantization(layer: path)?.bits, 2)
            XCTAssertEqual(
                prepared.weights["model.layers.0.self_attn.o_a_proj.weight"]?.shape, [2, 32, 32])
            XCTAssertEqual(prepared.weights["markov_embedding.weight"]?.shape, [64, 32])
            XCTAssertEqual(prepared.weights["markov_head.weight"]?.shape, [64, 32])
            XCTAssertEqual(prepared.weights["confidence_head.weight"]?.shape, [1, 64])
            let embedded = Dictionary(
                uniqueKeysWithValues: input.map { ("mtp." + $0.key.dropFirst(7), $0.value) })
            XCTAssertEqual(
                Set(try draft.sanitize(weights: embedded).keys), Set(prepared.weights.keys))
            input.removeValue(forKey: "stages.1.ffn.experts.1.w2.weight")
            XCTAssertThrowsError(try draft.sanitize(weights: input))
        }
    }

    func testBundledProjectionLayoutAndMissingScales() throws {
        let (target, _) = try models()
        XCTAssertThrowsError(try DeepseekV41DSparkDraftModel.loadBundled(for: target))
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(config.utf8)) as? [String: Any])
        let key = "language_model.mtp.0.main_proj"
        root["omlx_deepseek_v41"] = [
            "version": 1,
            "quantized_modules": [
                key: ["bits": 8, "mode": "mxfp8"],
                "language_model.layers.0.attn.wq_a": ["bits": 8, "mode": "mxfp8"],
            ],
        ]
        let args = try JSONDecoder().decode(
            DeepseekV41DSparkConfiguration.self,
            from: JSONSerialization.data(withJSONObject: root))
        let draft = DeepseekV41DSparkDraftModel(args)
        let weight = MLXArray.zeros([32, 24], dtype: .uint32)
        var tensors = [key + ".weight": weight]
        XCTAssertThrowsError(try draft.sanitize(weights: tensors))
        tensors[key + ".scales"] = MLXArray.ones([32, 3], dtype: .uint8)
        let prepared = try draft.prepareCheckpoint(.init(weights: tensors))
        XCTAssertEqual(prepared.weights["main_proj.weight"]?.shape, [32, 24])
        XCTAssertEqual(
            prepared.perLayerQuantization?.quantization(layer: "main_proj")?.mode, .mxfp8)
        tensors[key + ".scales"] = MLXArray.ones([32, 3], dtype: .bfloat16)
        XCTAssertThrowsError(try draft.sanitize(weights: tensors))
    }

    func testBundledLoaderReadsOnlyDraftNamespace() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let (_, draft) = try models()
        let file = directory.appendingPathComponent("model.safetensors")
        let other = [
            "language_model.mtp_extra.invalid": MLXArray.ones([1]),
            "language_model.layers.0.invalid": MLXArray.ones([1]),
        ]
        try MLX.save(arrays: other, url: file)
        XCTAssertThrowsError(
            try loadCheckpointComponent(draft, from: directory, prefix: "language_model.mtp"))
        var tensors = other
        for (name, value) in draft.parameters().flattened() {
            let path: String
            if name.hasPrefix("model.layers.") {
                path = String(name.dropFirst("model.layers.".count))
            } else if name.hasPrefix("main_") {
                path = "0." + name
            } else if name.hasPrefix("markov_head.") {
                path = "2.markov_head.head.weight"
            } else {
                path =
                    "2."
                    + name.replacingOccurrences(of: "markov_embedding.", with: "markov_head.embed.")
                    .replacingOccurrences(of: "confidence_head.", with: "confidence_head.proj.")
            }
            tensors["language_model.mtp." + path] = value
        }
        tensors["language_model.mtp.0.main_proj.weight"] = MLXArray.ones([32, 96])
        try MLX.save(arrays: tensors, url: file)
        let (_, loaded) = try models()
        try loadCheckpointComponent(loaded, from: directory, prefix: "language_model.mtp")
        XCTAssertEqual(abs(loaded.mainProjection.weight - 1).max().item(Float.self), 0)
    }

    func testInputTapsMarkovHeadAndVerifiedContext() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            try draft.validateCompatibility(with: target)
            let tokens = MLXArray(Int32(1) ... Int32(7)).reshaped(1, 7)
            var request = LMOutput.State()
            request[mtpEmitFlagKey] = true
            request[mtpTargetLayerIdsKey] = draft.targetLayerIds
            let output = target(LMInput.Text(tokens: tokens), cache: nil, state: request)
            let hidden = try XCTUnwrap(output.state?[mtpLastHiddenStatesKey])
            XCTAssertEqual(hidden.shape, [1, 7, 96])
            let tap = hidden[.ellipsis, ..<32]
            XCTAssertLessThan(abs(tap - target.draftEmbedding(tokens)).max().item(Float.self), 1e-6)

            // Force a known first-order transition 1 -> 2 -> 1 through the Markov head.
            let table = MLXArray.zeros([64, 32])
            table[1, 0] = MLXArray(Float(1))
            table[2, 1] = MLXArray(Float(1))
            let projection = MLXArray.zeros([64, 32])
            projection[2, 0] = MLXArray(Float(1))
            projection[1, 1] = MLXArray(Float(1))
            try target.update(
                parameters: .unflattened(["lm_head.weight": MLXArray.zeros([64, 32])]),
                verify: [.noUnusedKeys])
            try draft.update(
                parameters: .unflattened([
                    "markov_embedding.weight": table, "markov_head.weight": projection,
                ]), verify: [.noUnusedKeys])
            let anchor = MLXArray([Int32(1)])
            var state = draft.makeState(parameters: nil)
            draft.prepareDrafterState(
                target: target, promptTokens: tokens, targetHidden: hidden,
                firstBonus: anchor, positionDeltas: nil, state: &state, sampler: ArgMaxSampler())
            let result = draft.propose(
                target: target, lastToken: anchor, length: 5, state: state, sampler: ArgMaxSampler()
            )
            XCTAssertEqual(result.tokens.asArray(Int32.self), [2, 1, 2, 1, 2])
            XCTAssertEqual(result.confidence.shape, [1, 5])
            XCTAssertTrue(result.confidence.asArray(Float.self).allSatisfy(\.isFinite))
            XCTAssertEqual(state.nextPosition, 7)
            draft.commitDrafterState(
                target: target, targetHidden: hidden, draftTokens: result.tokens, acceptedCount: 1,
                finalToken: anchor, positionDeltas: nil, state: &state, sampler: ArgMaxSampler())
            XCTAssertEqual(state.nextPosition, 9)
            for cache in state.cache {
                XCTAssertEqual(cache.offset, 9)
                XCTAssertEqual(cache.state.first?.shape, [1, 4, 32])
            }
        }
    }

    func testExactPrefixCommitAndFinalizationAcrossCompressionBoundary() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, _) = try models()
            let tokens = MLXArray(Int32(1) ... Int32(14)).reshaped(1, 14)
            let cache = try target.newCache(parameters: nil)
            eval(target(tokens[0..., ..<7], cache: cache))
            let storage = KVCacheStorage(cache, plan: .disabled)
            XCTAssertNil(storage.beginRound(maximumPositions: 513))
            let round = try XCTUnwrap(storage.beginRound(maximumPositions: 6))
            eval(target(tokens[0..., 7 ..< 13], cache: round.caches))
            XCTAssertTrue(cache.allSatisfy { $0.offset == 7 })
            storage.commit(round, retaining: 4)
            for length in [11, 9] {
                if length == 9 { XCTAssertEqual(storage.rewindLastRound(2), 2) }
                XCTAssertTrue(cache.allSatisfy { $0.offset == length })
                let expected = try target.newCache(parameters: nil)
                eval(target(tokens[0..., ..<length], cache: expected))
                for (actual, reference) in zip(cache, expected) {
                    XCTAssertEqual(actual.state.map(\.shape), reference.state.map(\.shape))
                    for (a, b) in zip(actual.state, reference.state) {
                        XCTAssertLessThan(abs(a - b).max().item(Float.self), 1e-4)
                    }
                }
            }
        }
    }

    func testDraftWindowRespectsRequestedPrefillSteps() throws {
        final class Progress: @unchecked Sendable {
            var positions = [Int]()
        }
        try Device.withDefaultDevice(.cpu) {
            let (target, drafter) = try models()
            for step in [2, 32] {
                let progress = Progress()
                let input = LMInput(tokens: MLXArray(Int32(1) ... Int32(11)))
                let parameters = GenerateParameters(
                    maxTokens: 3, temperature: 0,
                    prefill: .init(
                        stepSize: step,
                        progress: { position, total in
                            XCTAssertEqual(total, 11)
                            progress.positions.append(position)
                        }))
                var iterator = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: target,
                    drafter: drafter, parameters: parameters, blockSize: 6)
                XCTAssertEqual(progress.positions, step == 2 ? [2, 4, 6, 8, 10, 11] : [11])
                while iterator.next() != nil {}
                XCTAssertNil(iterator.passthroughReason)
                XCTAssertGreaterThan(iterator.proposedCount, 0)
            }
        }
    }

    func testResumeAcrossCompressionBoundary() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            var p = GenerateParameters(maxTokens: 10, temperature: 0, prefill: .init(stepSize: 3))
            p.usePromptLookup = true
            func start(_ ids: [Int32], _ prefix: VerifiedEditPrompt?) throws
                -> MTPSpeculativeTokenIterator
            {
                try MTPSpeculativeTokenIterator(
                    input: LMInput(tokens: MLXArray(ids)), mainModel: target,
                    drafter: draft, parameters: p, blockSize: 6, editPrefix: prefix,
                    captureEditPrompt: true)
            }
            let ids = (0 ..< 15).map { Int32($0 % 7) }
            var first = try start(ids, nil)
            let checkpoint = try XCTUnwrap(first.editPrompt)
            for _ in 0 ..< 4 { _ = first.next() }
            for more in [ids + [5], ids + ids] {
                var warm = try start(more, checkpoint)
                var cold = try start(more, nil)
                XCTAssertEqual(warm.reusedPromptTokens, ids.count)
                XCTAssertEqual(warm.editPrompt?.tokenCount, more.count)
                for _ in 0 ..< 8 { XCTAssertEqual(warm.next(), cold.next()) }
                XCTAssertNil(warm.passthroughReason)
            }
        }
    }

    func testPromptLookupCommitsOnlyVerifiedContext() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            try target.update(
                parameters: .unflattened(["lm_head.weight": MLXArray.zeros([64, 32])]),
                verify: [.noUnusedKeys])
            let ids: [Int32] = [1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5]
            var p = GenerateParameters(maxTokens: 12, temperature: 0, prefill: .init(stepSize: 3))
            p.usePromptLookup = true
            var it = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(ids)), mainModel: target, drafter: draft,
                parameters: p, blockSize: 6)
            XCTAssertEqual(it.next(), 0)
            XCTAssertEqual(it.next(), 0)
            XCTAssertEqual(it.promptLookupRounds, 1)
            XCTAssertEqual(it.promptLookupAccepted, 1)
            while let token = it.next() { XCTAssertEqual(token, 0) }
            XCTAssertNil(it.passthroughReason)
            p.temperature = 0.6
            var sampled = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(ids)), mainModel: target, drafter: draft,
                parameters: p, blockSize: 6)
            for _ in 0 ..< 12 { XCTAssertNotNil(sampled.next()) }
            XCTAssertNil(sampled.passthroughReason)
            XCTAssertGreaterThan(sampled.proposedCount, 0)
        }
    }

    func testLookupGrowth() throws {
        let source = Array(Int32(0) ..< 1200)
        var lookup = VerifiedPromptLookup(wide: true, toolTokens: source)
        var position = 6
        lookup.append(Array(source[..<position]))
        for width in [7, 15, 63, 255, 511, 9] {
            let copy = try XCTUnwrap(lookup.copied(limit: width == 9 ? 9 : 511))
            XCTAssertEqual(copy, Array(source[position ..< position + width]))
            position += width
            lookup.append(copy + [source[position]], accepted: width)
            position += 1
        }
        XCTAssertEqual(lookup.copyAccepted, 860)
        XCTAssertEqual(lookup.copied(limit: 511)?.count, source.count - position)
        lookup.append([999], accepted: 0)
        lookup.append(Array(source[..<12]))
        XCTAssertEqual(lookup.copied(limit: 511)?.count, 7)
        XCTAssertNil(DeepseekV41Processor.plainSource("let x = 1"))
        XCTAssertEqual(
            DeepseekV41Processor.plainSource(#"{"content":"  7|abc\n8|  def\n9|ghi\n"}"#),
            "abc\n  def\nghi\n")
        XCTAssertEqual(
            DeepseekV41Processor.plainSource("1: one\n2: two\n3: three"), "one\ntwo\nthree")
        XCTAssertNil(DeepseekV41Processor.plainSource("1: one\n3: three\n4: four"))
    }

    func testWideCopy() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            try target.update(
                parameters: .unflattened(["lm_head.weight": MLXArray.zeros([64, 32])]),
                verify: [.noUnusedKeys])
            for temperature: Float in [0, 0.6] {
                var p = GenerateParameters(maxTokens: 857, temperature: temperature, topK: 1)
                p.usePromptLookup = true
                let token = p.sampler().sample(logits: MLXArray.zeros([1, 64])).item(Int32.self)
                let prompt: [Int32] = [1, 2, 3, 4, 5]
                let source = prompt + Array(repeating: token, count: 856)
                var input = LMInput(tokens: MLXArray(prompt))
                input.toolCopySource = { source }
                let cache = try target.newCache(parameters: nil)
                var it = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: target, drafter: draft, mainCache: cache,
                    parameters: p, blockSize: 512)
                XCTAssertEqual(it.blockSize, 6)
                for _ in 0 ..< 10 { XCTAssertEqual(it.next(), Int(token)) }
                XCTAssertEqual(it.promptLookupRounds, 2)
                XCTAssertEqual(it.promptLookupAccepted, 22)
                XCTAssertEqual(it.proposedCount, 22)
                for _ in 10 ..< 346 { XCTAssertEqual(it.next(), Int(token)) }
                if temperature == 0 {
                    XCTAssertEqual(it.promptLookupRounds, 23)
                    XCTAssertEqual(it.promptLookupAccepted, 7 + 22 * 15)
                } else {
                    XCTAssertEqual(it.promptLookupRounds, 5)
                    XCTAssertEqual(it.promptLookupAccepted, 7 + 15 + 63 + 255 + 511)
                }
                XCTAssertNil(it.passthroughReason)
                it.finalizeGeneration()
                XCTAssertTrue(cache.allSatisfy { $0.offset == prompt.count + 346 })
            }
        }
    }

    func testWideCorrection() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            try target.update(
                parameters: .unflattened(["lm_head.weight": MLXArray.zeros([64, 32])]),
                verify: [.noUnusedKeys])
            let prefix: [Int32] = [1, 2, 3, 4, 5]
            // After the first seven copies and bonus, six tokens match and the seventh differs.
            let ids =
                prefix + Array(repeating: Int32(0), count: 15)
                + Array(repeating: Int32(1), count: 9) + prefix
            var p = GenerateParameters(maxTokens: 25, temperature: 0)
            p.usePromptLookup = true
            let cache = try target.newCache(parameters: nil)
            var it = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(ids)), mainModel: target, drafter: draft,
                mainCache: cache, parameters: p, blockSize: 16)
            for _ in 0 ..< 16 { XCTAssertEqual(it.next(), 0) }
            XCTAssertEqual(it.promptLookupAccepted, 13)
            XCTAssertEqual(it.proposedCount, 22)
            XCTAssertTrue(cache.allSatisfy { $0.offset == ids.count + 15 })
            for _ in 16 ..< 25 { XCTAssertEqual(it.next(), 0) }
            XCTAssertNil(it.next())
            XCTAssertNil(it.passthroughReason)
        }
    }

    func testWidePartialCommit() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, _) = try models()
            let tokens = MLXArray((0 ..< 519).map { Int32($0 % 61) }).reshaped(1, 519)
            let cache = try target.newCache(parameters: nil)
            eval(target(tokens[0..., ..<7], cache: cache))
            let storage = KVCacheStorage(cache, plan: .disabled)
            let round = try XCTUnwrap(storage.beginRound(maximumPositions: 512))
            eval(target(tokens[0..., 7...], cache: round.caches))
            storage.commit(round, retaining: 258)
            for length in [265, 10] {
                if length == 10 { XCTAssertEqual(storage.rewindLastRound(255), 255) }
                let reference = try target.newCache(parameters: nil)
                eval(target(tokens[0..., ..<length], cache: reference))
                for (a, b) in zip(cache, reference) {
                    XCTAssertEqual(a.offset, length)
                    XCTAssertEqual(a.state.map(\.shape), b.state.map(\.shape))
                    for (x, y) in zip(a.state, b.state) where x.shape == y.shape {
                        XCTAssertLessThan(abs(x - y).max().item(Float.self), 1e-4)
                    }
                }
            }
        }
    }

    func testConfidenceFloorOnlyShortensGreedyLearnedProposals() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            try draft.update(
                parameters: .unflattened(["confidence_head.weight": MLXArray.zeros([1, 64])]),
                verify: [.noUnusedKeys])
            let input = LMInput(tokens: MLXArray(Int32(1) ... Int32(11)))
            var p = GenerateParameters(maxTokens: 12, temperature: 0, prefill: .init(stepSize: 3))
            var baseline = try TokenIterator(input: input, model: target, parameters: p)
            var expected = [Int]()
            while let token = baseline.next() { expected.append(token) }

            p.usePromptLookup = true
            // A zero head yields a score of exactly 0.5. Test both sides of the cutoff.
            for floor: Float in [0.5, 0.51] {
                p.minimumDSparkConfidence = floor
                var it = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: target, drafter: draft, parameters: p, blockSize: 6)
                var actual = [Int]()
                while let token = it.next() { actual.append(token) }
                XCTAssertEqual(actual, expected)
                XCTAssertNil(it.passthroughReason)
                XCTAssertEqual(it.dsparkEditPlainSteps > 0, floor > 0.5)
                if floor == 0.5 { XCTAssertGreaterThan(it.proposedCount, 0) }
            }
            p.temperature = 0.6
            var sampled = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: draft, parameters: p, blockSize: 6)
            for _ in 0 ..< 12 { XCTAssertNotNil(sampled.next()) }
            XCTAssertNil(sampled.passthroughReason)
            XCTAssertGreaterThan(sampled.proposedCount, 0)
            XCTAssertEqual(sampled.dsparkEditPlainSteps, 0)
            XCTAssertEqual(sampled.dsparkEditShortenedRounds, 0)
        }
    }

    #if os(macOS)
    func testInstalledStreamedDSparkMatchesEveryGreedyToken() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["MLX_TEST_DEEPSEEK_DSPARK"] else {
            throw XCTSkip("Set MLX_TEST_DEEPSEEK_DSPARK to an installed 1214 oQ2e checkpoint")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let config = try JSONDecoder().decode(
            DeepseekV41Configuration.self,
            from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let target = try DeepseekV41Model(
            config, streamingExpertsAt: directory, expertCacheBytes: 8 << 30)
        try loadWeights(modelDirectory: directory, model: target)
        target.train(false)
        let draft = try DeepseekV41DSparkDraftModel.loadBundled(for: target)
        let ids: [Int32]
        if let fixture = environment["PICO_DEEPSEEK_PROMPT_IDS"] {
            ids = try JSONDecoder().decode(
                [Int32].self, from: Data(contentsOf: URL(fileURLWithPath: fixture)))
        } else {
            ids = Array(repeating: 372, count: 127)
        }
        guard !ids.isEmpty, ids.allSatisfy({ (0 ..< target.vocabularySize).contains(Int($0)) })
        else { return XCTFail("Invalid DeepSeek prompt IDs") }
        let input = LMInput(tokens: MLXArray(ids))
        let parameters = GenerateParameters(maxTokens: 64, temperature: 0)
        var plain = try TokenIterator(input: input, model: target, parameters: parameters)
        var expected = [Int]()
        while let token = plain.next() { expected.append(token) }
        plain.synchronizeGeneration()
        XCTAssertEqual(expected.count, 64)

        var speculative = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: draft, parameters: parameters, blockSize: 6)
        var actual = [Int]()
        while let token = speculative.next() { actual.append(token) }
        speculative.synchronizeGeneration()
        XCTAssertNil(speculative.passthroughReason)
        XCTAssertGreaterThan(speculative.proposedCount, 0)
        XCTAssertGreaterThan(speculative.acceptedCount, 0)
        let stats = try XCTUnwrap(speculative.speculativeDecodingTelemetry)
        XCTAssertEqual(stats.targetModelCallCount, stats.targetVerifiedTokenCount)
        XCTAssertGreaterThan(try XCTUnwrap(target.streamedExpertLookups?.misses), 0)
        XCTAssertEqual(actual, expected)
    }
    #endif

    func testIteratorMatchesGreedyWithChunkedPrefillAndRejections() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            quantize(model: draft, groupSize: 32, bits: 2, mode: .affine)
            let input = LMInput(tokens: MLXArray(Int32(1) ... Int32(11)))
            let parameters = GenerateParameters(
                maxTokens: 12, temperature: 0, prefill: .init(stepSize: 3))
            var baseline = try TokenIterator(input: input, model: target, parameters: parameters)
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: draft, parameters: parameters,
                blockSize: 10)
            var expected = [Int]()
            var actual = [Int]()
            while let token = baseline.next() { expected.append(token) }
            while let token = iterator.next() { actual.append(token) }
            XCTAssertEqual(actual, expected)
            XCTAssertEqual(actual.count, 12)
            XCTAssertNil(iterator.passthroughReason)
            XCTAssertGreaterThan(iterator.proposedCount, iterator.acceptedCount)
            let stats = try XCTUnwrap(iterator.speculativeDecodingTelemetry)
            XCTAssertEqual(
                stats.targetModelCallCount + stats.draftTokenCount, stats.targetVerifiedTokenCount)
        }
    }

    func testFinalizingFullyAcceptedRoundDropsUnemittedLookahead() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try models()
            try target.update(
                parameters: .unflattened(["lm_head.weight": MLXArray.zeros([64, 32])]),
                verify: [.noUnusedKeys])
            try draft.update(
                parameters: .unflattened(["markov_head.weight": MLXArray.zeros([64, 32])]),
                verify: [.noUnusedKeys])
            let cache = try target.newCache(parameters: nil)
            var iterator = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray([Int32(1), 2, 3])),
                mainModel: target, drafter: draft, mainCache: cache,
                parameters: GenerateParameters(maxTokens: 15, temperature: 0), blockSize: 6)
            XCTAssertEqual(iterator.next(), 0)
            XCTAssertEqual(iterator.next(), 0)
            XCTAssertEqual(iterator.acceptedCount, 5)
            XCTAssertTrue(cache.allSatisfy { $0.offset == 9 })
            iterator.finalizeGeneration()
            XCTAssertTrue(cache.allSatisfy { $0.offset == 5 })
            let reference = try target.newCache(parameters: nil)
            eval(target(MLXArray([Int32(1), 2, 3, 0, 0])[.newAxis], cache: reference))
            for (actual, expected) in zip(cache, reference) {
                XCTAssertEqual(actual.state.map(\.shape), expected.state.map(\.shape))
                for (a, b) in zip(actual.state, expected.state) {
                    XCTAssertLessThan(abs(a - b).max().item(Float.self), 1e-4)
                }
            }
        }
    }

    func testEngramHistoryRestoresTheVerifiedPrefix() throws {
        let cache = DeepseekV41BatchCache(layer: 0)
        cache.runs[0].history = MLXArray([Int32(1), 2, 3]).reshaped(1, 3)
        cache.runs[0].offset = 3
        cache.refreshOffset()
        let storage = KVCacheStorage([cache], plan: .disabled)
        let round = try XCTUnwrap(storage.beginRound(maximumPositions: 6))
        let pending = try XCTUnwrap(round.caches[0] as? DeepseekV41BatchCache)
        let run = pending.runs[0]
        let all = MLXArray(Int32(1) ... Int32(9)).reshaped(1, 9)
        run.staging?.recordHistory(all, added: 6)
        run.history = all[0..., 6...]
        run.offset += 6
        pending.refreshOffset()
        storage.commit(round, retaining: 4)
        XCTAssertEqual(cache.runs[0].history?.asArray(Int32.self), [5, 6, 7])
        XCTAssertEqual(storage.rewindLastRound(3), 3)
        XCTAssertEqual(cache.runs[0].history?.asArray(Int32.self), [2, 3, 4])
    }

}
