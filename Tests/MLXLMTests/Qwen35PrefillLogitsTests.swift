// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen35PrefillLogitsTests: XCTestCase {
    private func configuration(
        tied: Bool = false, moe: Bool = false, width: Int = 64, vocabulary: Int = 512,
        intermediate: Int = 128, mtpLayers: Int = 0
    ) -> Data {
        Data(
            """
            {
                "model_type": "qwen3_5", "vocab_size": \(vocabulary),
                "image_token_id": 500, "video_token_id": 501,
                "vision_start_token_id": 502, "vision_end_token_id": 503,
                "text_config": {
                    "model_type": "qwen3_5_text", "hidden_size": \(width),
                    "num_hidden_layers": 2, "intermediate_size": \(intermediate),
                    "mtp_num_hidden_layers": \(mtpLayers),
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                    "vocab_size": \(vocabulary), "full_attention_interval": 2,
                    "tie_word_embeddings": \(tied), "linear_num_value_heads": 2,
                    "linear_num_key_heads": 1, "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
                    "num_experts": \(moe ? 4 : 0), "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
                    "max_position_embeddings": 4096,
                    "rope_parameters": {"mrope_section": [8,4,4], "rope_theta": 100000,
                        "partial_rotary_factor": 1.0, "type": "default"}
                },
                "vision_config": {"model_type": "qwen3_vl", "depth": 1,
                    "hidden_size": 32, "intermediate_size": 64, "out_hidden_size": \(width),
                    "num_heads": 2, "patch_size": 16, "spatial_merge_size": 2,
                    "temporal_patch_size": 2, "num_position_embeddings": 64}
            }
            """.utf8)
    }

    private func prepareWeights(_ model: Module, bits: Int? = 4, dtype: DType = .bfloat16) {
        if let bits { quantize(model: model, groupSize: 32, bits: bits) }
        model.apply { $0.dtype == .float32 ? $0.asType(dtype) : $0 }
        eval(model)
    }

    private func text(_ count: Int, batch: Int = 1) -> LMInput.Text {
        .init(
            tokens: MLXArray((0 ..< count * batch).map { ($0 * 13 + 7) % 480 }).reshaped(
                batch, count))
    }

    private func equal(
        _ a: MLXArray, _ b: MLXArray, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        XCTAssertEqual(a.dtype, b.dtype, file: file, line: line)
        XCTAssertTrue(allClose(a, b, rtol: 0, atol: 0).item(Bool.self), file: file, line: line)
    }

    private func equalCache(
        _ a: [KVCache], _ b: [KVCache], file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.count, b.count, file: file, line: line)
        for (x, y) in zip(a, b) {
            XCTAssertEqual(x.offset, y.offset, file: file, line: line)
            XCTAssertEqual(x.state.count, y.state.count, file: file, line: line)
            for (u, v) in zip(x.state, y.state) { equal(u, v, file: file, line: line) }
        }
    }

    func testTextDenseAndMoEPreserveLogitsAndRecurrentCache() throws {
        for tied in [false, true] {
            for moe in [false, true] {
                for dtype: DType in [.float32, .float16, .bfloat16] {
                    let config = try JSONDecoder().decode(
                        MLXLLM.Qwen35Configuration.self, from: configuration(tied: tied, moe: moe))
                    let model = withRandomState(MLXRandom.RandomState(seed: 17)) {
                        Qwen35Model(config)
                    }
                    prepareWeights(model, dtype: dtype)
                    for count in [
                        1, 31, 32, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512,
                        513, 1024, 1025,
                    ] {
                        try autoreleasepool {
                            let a = try model.newCache(parameters: nil)
                            let b = try model.newCache(parameters: nil)
                            let expected = model(text(count), cache: a, state: nil).logits
                            let actual = model.nextTokenLogits(text(count), cache: b, state: nil)
                                .logits
                            XCTAssertEqual(expected.dim(1), count)
                            if count >= 97 && count <= 512 {
                                XCTAssertLessThanOrEqual(actual.dim(1), 96)
                            } else if count == 513 {
                                XCTAssertEqual(actual.dim(1), count)
                            }
                            equal(actual[0..., -1, 0...], expected[0..., -1, 0...])
                            equalCache(a, b)
                        }
                    }
                }
            }
        }
    }

    func testTextWarmContinuationAndMTPState() throws {
        let model = Qwen35Model(
            try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: configuration()))
        prepareWeights(model, bits: 8)
        for parameters in [
            GenerateParameters(), GenerateParameters(maxKVSize: 128),
            GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0),
        ] {
            let prefix = try model.newCache(parameters: parameters)
            eval(model(text(97), cache: prefix, state: nil).logits, prefix)
            let a = prefix.map { $0.copy() }
            let b = prefix.map { $0.copy() }
            for count in [129, 1, 1, 96, 1] {
                let expected = model(text(count), cache: a, state: nil).logits
                let actual = model.nextTokenLogits(text(count), cache: b, state: nil).logits
                equal(actual[0..., -1, 0...], expected[0..., -1, 0...])
                equalCache(a, b)
            }
        }
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let a = try model.newCache(parameters: nil)
        let b = try model.newCache(parameters: nil)
        let expected = model(text(128), cache: a, state: state)
        let actual = model.nextTokenLogits(text(128), cache: b, state: state)
        equal(actual.logits, expected.logits)
        equal(
            try XCTUnwrap(actual.state?[mtpLastHiddenStatesKey]),
            try XCTUnwrap(expected.state?[mtpLastHiddenStatesKey]))
        XCTAssertEqual(actual.state?[mtpSharedKVOffsetsKey], expected.state?[mtpSharedKVOffsetsKey])
        equalCache(a, b)
    }

    private struct ProjectionResult {
        let logits: MLXArray
        let hidden: MLXArray
        let cache: [KVCache]
    }

    private func verifyProjection(
        _ expected: ProjectionResult, _ actual: ProjectionResult, label: String
    ) throws {
        func requireEqual(_ a: MLXArray, _ b: MLXArray, _ label: String) throws {
            guard a.shape == b.shape, a.dtype == b.dtype, arrayEqual(a, b).item(Bool.self)
            else { throw ProjectionProfile.Failure(label) }
        }

        let sampler = ArgMaxSampler()
        let first = sampler.sample(logits: expected.logits).item(
            UInt32.self)
        let second = sampler.sample(logits: actual.logits).item(UInt32.self)
        guard first == second else {
            throw ProjectionProfile.Failure(
                "\(label) token \(first) != \(second)")
        }
        try requireEqual(
            expected.logits, actual.logits, "\(label) last logits")
        try requireEqual(
            expected.hidden, actual.hidden, "\(label) hidden rows")
        guard expected.cache.count == actual.cache.count else {
            throw ProjectionProfile.Failure("\(label) cache count")
        }
        for (a, b) in zip(expected.cache, actual.cache) {
            guard a.offset == b.offset, a.state.count == b.state.count
            else {
                throw ProjectionProfile.Failure("\(label) cache layout")
            }
            for (u, v) in zip(a.state, b.state) {
                try requireEqual(u, v, "\(label) cache contents")
            }
        }
    }

    func testQwen35MTPSeedKeepsExactOutputAndCache() throws {
        for bits in [4, 6, 8] {
            try compareMTPSeed(
                .check, vision: bits == 8, bits: bits, width: 512, count: 1217,
                layers: 2, prefix: bits == 4 ? 0 : 3)
        }
    }

    func testVisionMTPCausalMaskMatchesExplicitPrefillResumeAndDecode() throws {
        // Force the old array mask without changing the predictor or its weights.
        final class ExplicitCache: BaseKVCache {
            let storage = KVCacheSimple()
            var requests = [Bool]()

            override func makeMask(n: Int, windowSize: Int?, returnArray: Bool)
                -> MLXFast.ScaledDotProductAttentionMaskMode
            {
                requests.append(returnArray)
                return storage.makeMask(n: n, windowSize: windowSize, returnArray: true)
            }

            override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
                let result = storage.update(keys: keys, values: values)
                offset = storage.offset
                return result
            }
        }

        let config = try JSONDecoder().decode(
            MLXVLM.Qwen35Configuration.self, from: configuration(mtpLayers: 2))
        let (model, embeds, hidden) = withRandomState(MLXRandom.RandomState(seed: 57)) {
            (
                MLXVLM.Qwen35VLMNextNPredictor(config.textConfiguration),
                MLXRandom.normal([1, 325, 64]).asType(.bfloat16),
                MLXRandom.normal([1, 325, 64]).asType(.bfloat16)
            )
        }
        prepareWeights(model, bits: nil)
        model.train(false)
        let reference = model.layers.map { _ in ExplicitCache() }
        let cache = model.newCache()
        for range in [0 ..< 257, 257 ..< 324, 324 ..< 325] {
            func run(_ storage: [KVCache]) -> MLXArray {
                model(
                    inputsEmbeds: embeds[0..., range, 0...],
                    hiddenStates: hidden[0..., range, 0...], cache: storage,
                    positionOffset: range.lowerBound, positionDeltas: MLXArray([Int32(3)]))
            }
            equal(run(reference), run(cache))
            equalCache(reference.map { $0.storage }, cache)
        }
        for layer in reference {
            XCTAssertEqual(layer.requests, [false, false, false])
        }
    }

    func testQwen35MTPSeedProjectionGuards() {
        let dense = Linear(512, 512, bias: false)
        let packed = QuantizedLinear(dense, groupSize: 64, bits: 4)
        func kept(_ count: Int, batch: Int = 1, down: Linear) -> Int {
            let x = MLXArray.zeros([batch, count, 512], dtype: .bfloat16)
            return qwen35MTPSeedResidual(
                x, attention: x, gate: packed, up: packed, down: down
            ).dim(1)
        }
        XCTAssertEqual(kept(1151, down: packed), 1151)
        XCTAssertEqual(kept(1217, batch: 2, down: packed), 1217)
        XCTAssertEqual(kept(1217, down: dense), 1217)
        let integerOverride = ProcessInfo.processInfo.environment["MLX_ENABLE_INT8_QMM"] != nil
        XCTAssertEqual(kept(1152, down: packed), integerOverride ? 1152 : 1088)
        XCTAssertEqual(kept(1217, down: packed), integerOverride ? 1217 : 1089)
    }

    func testQwen35MTPSeedProfile() throws {
        guard let profile = ProjectionProfile.requested else {
            throw XCTSkip("Set PICO_PROJECTION_PROFILE to check or time")
        }
        for pass in profile.passes {
            for bits in [4, 8] {
                try autoreleasepool {
                    try compareMTPSeed(
                        pass, vision: false, bits: bits, width: 1024, count: 4096,
                        layers: 1, prefix: 0)
                }
            }
        }
    }

    private func compareMTPSeed(
        _ pass: ProjectionProfile, vision: Bool, bits: Int, width: Int, count: Int,
        layers: Int, prefix: Int
    ) throws {
        let data = configuration(width: width, intermediate: width * 3, mtpLayers: layers)
        let (embeds, hidden, head) = withRandomState(MLXRandom.RandomState(seed: 52)) {
            (
                MLXRandom.normal([1, prefix + count, width]).asType(.bfloat16),
                MLXRandom.normal([1, prefix + count, width]).asType(.bfloat16),
                Linear(width, 512, bias: false)
            )
        }
        prepareWeights(head, bits: nil)
        eval(embeds, hidden)

        let predict: (Range<Int>, [KVCache], Bool) -> MLXArray
        let mlp: (Linear, Linear, Linear)
        if vision {
            let config = try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: data)
            let model = withRandomState(MLXRandom.RandomState(seed: 53)) {
                MLXVLM.Qwen35VLMNextNPredictor(config.textConfiguration)
            }
            prepareWeights(model, bits: bits)
            model.train(false)
            let dense = try XCTUnwrap(model.layers.last?.mlp as? MLXVLM.Qwen35Language.MLP)
            mlp = (dense.gateProj, dense.upProj, dense.downProj)
            let deltas = MLXArray([Int32(3)])
            predict = { range, cache, seedOnly in
                model(
                    inputsEmbeds: embeds[0..., range, 0...],
                    hiddenStates: hidden[0..., range, 0...], cache: cache,
                    positionOffset: range.lowerBound, positionDeltas: deltas, seedOnly: seedOnly)
            }
        } else {
            let config = try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: data)
            let model = withRandomState(MLXRandom.RandomState(seed: 53)) {
                MLXLLM.Qwen35MTPPredictor(config.textConfig)
            }
            prepareWeights(model, bits: bits)
            model.train(false)
            let dense = try XCTUnwrap(model.layers.last?.mlp as? MLXLLM.Qwen3NextMLP)
            mlp = (dense.gateProj, dense.upProj, dense.downProj)
            predict = { range, cache, seedOnly in
                model(
                    inputsEmbeds: embeds[0..., range, 0...],
                    hiddenStates: hidden[0..., range, 0...], cache: cache,
                    positionOffset: range.lowerBound, seedOnly: seedOnly)
            }
        }

        let rows = hidden[0..., prefix..., 0...]
        let kept = qwen35MTPSeedResidual(
            rows, attention: rows, gate: mlp.0, up: mlp.1, down: mlp.2
        ).dim(1)
        if ProcessInfo.processInfo.environment["MLX_ENABLE_INT8_QMM"] == nil, kept >= count {
            throw ProjectionProfile.Failure("Expected the predictor to skip MLP rows")
        }
        let prior: [KVCache] = (0 ..< layers).map { _ in KVCacheSimple() }
        if prefix > 0 { eval(predict(0 ..< prefix, prior, false), prior) }
        let label =
            "model=qwen35_seed vision=\(vision) dtype=q\(bits) prompt=\(count) width=\(width) mlp_rows=\(kept)"
        try pass.compare(
            label, reference: "all_hidden", candidate: "seed_only",
            run: { optimized -> ProjectionResult in
                let cache = prior.map { $0.copy() }
                let output = predict(prefix ..< (prefix + count), cache, optimized)
                guard output.shape == [1, optimized ? 1 : count, width],
                    cache.allSatisfy({ $0.offset == prefix + count })
                else { throw ProjectionProfile.Failure("\(label) unexpected predictor output") }
                let seed = output[0..., (-1)..., 0...]
                let logits = head(seed)
                eval(output, logits, cache)
                return ProjectionResult(logits: logits, hidden: seed, cache: cache)
            },
            verify: { try self.verifyProjection($0, $1, label: label) })
    }

    func testQwen35MTPPrefillProfile() throws {
        guard let profile = ProjectionProfile.requested else {
            throw XCTSkip("Set PICO_PROJECTION_PROFILE to check or time")
        }
        // Use the two-layer hybrid fixture with a wider projection and a full vocabulary.
        let width = 512
        let vocabulary = 248_320
        let config = try JSONDecoder().decode(
            MLXLLM.Qwen35Configuration.self,
            from: configuration(width: width, vocabulary: vocabulary))
        for pass in profile.passes {
            for bits in [4, 8] {
                try autoreleasepool {
                    let model = withRandomState(MLXRandom.RandomState(seed: 17)) {
                        Qwen35Model(config)
                    }
                    prepareWeights(model, bits: bits)
                    model.train(false)
                    // Balanced chunking leaves one tail row for the longer prompt (control).
                    for count in [512, 2048] {
                        try compareMTPPrefill(pass, model: model, bits: bits, count: count)
                    }
                }
            }
        }
    }

    private func compareMTPPrefill(
        _ pass: ProjectionProfile, model: Qwen35Model, bits: Int, count: Int
    ) throws {
        let width = model.configuration.hiddenSize
        let vocabulary = model.vocabularySize
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true

        let head = try XCTUnwrap(model.languageModel.lmHead)
        let step = 512
        let tail = count == step ? count : 1
        let probe = MLXArray.zeros([1, tail, width], dtype: .bfloat16)
        let projected = quantizedVocabularyProjectionInput(probe, projection: head)
            .dim(1)
        guard projected == (tail == 1 ? 1 : 64) else {
            throw ProjectionProfile.Failure(
                "Unexpected projection rows: \(projected)")
        }
        let input = LMInput(tokens: text(count).tokens[0])
        eval(input.text.tokens)
        let label =
            "model=qwen35 dtype=q\(bits) prompt=\(count) step=\(step) width=\(width) vocab=\(vocabulary) tail=\(tail) projected=\(projected)"
        try pass.compare(
            label, reference: "all_logits", candidate: "last_logit",
            run: { optimized -> ProjectionResult in
                let cache = try model.newCache(parameters: nil)
                var prefill = PrefillParameters(stepSize: step)
                prefill.mtpLastLogitOnly = optimized
                guard
                    case .logits(let output) = try model.prepare(
                        input, cache: cache, state: state, prefill: prefill),
                    output.logits.shape == [1, optimized ? 1 : tail, vocabulary],
                    let hidden = output.state?[mtpLastHiddenStatesKey],
                    hidden.shape == [1, count, width],
                    output.state?[mtpSharedKVOffsetsKey] == [
                        "full_attention": count
                    ]
                else {
                    throw ProjectionProfile.Failure(
                        "\(label) unexpected MTP output")
                }
                eval(output.logits, hidden, cache)
                return ProjectionResult(
                    logits: output.logits[0..., -1, 0...], hidden: hidden,
                    cache: cache)
            },
            verify: { try self.verifyProjection($0, $1, label: label) })
    }

    func testMTPPrefillKeepsAllHiddenRowsAndOnlyTheLastLogit() throws {
        let fixtures = ContinuationAssertions(imageTokenId: 500, visionStartTokenId: 502)
        for vision in [false, true] {
            let model: any LanguageModel
            let input: LMInput
            if vision {
                model = Qwen35(
                    try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: configuration())
                )
                let tokens = concatenated([fixtures.imageRun(), fixtures.textTokens(123)], axis: 1)
                input = LMInput(text: .init(tokens: tokens), image: fixtures.image())
            } else {
                model = Qwen35Model(
                    try JSONDecoder().decode(
                        MLXLLM.Qwen35Configuration.self, from: configuration(moe: true)))
                input = LMInput(tokens: text(128).tokens[0])
            }
            prepareWeights(model, bits: vision ? 4 : 8)
            model.train(false)
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            for step in [128, 32] {
                let a = try model.newCache(parameters: nil)
                let b = try model.newCache(parameters: nil)
                var prefill = PrefillParameters(stepSize: step)
                guard
                    case .logits(let raw) = try model.prepare(
                        input, cache: a, state: state, prefill: prefill)
                else { return XCTFail("Expected raw MTP logits") }
                prefill.mtpLastLogitOnly = true
                guard
                    case .logits(let result) = try model.prepare(
                        input, cache: b, state: state, prefill: prefill)
                else { return XCTFail("Expected MTP prefill logits") }
                XCTAssertEqual(raw.logits.dim(1), step == 128 ? 128 : 1)
                XCTAssertEqual(result.logits.shape, [1, 1, 512])
                equal(result.logits, raw.logits[0..., (-1)..., 0...])
                let hidden = try XCTUnwrap(result.state?[mtpLastHiddenStatesKey])
                XCTAssertEqual(hidden.shape, [1, 128, 64])
                equal(hidden, try XCTUnwrap(raw.state?[mtpLastHiddenStatesKey]))
                XCTAssertEqual(result.state?[mtpSharedKVOffsetsKey], ["full_attention": 128])
                if vision {
                    equal(
                        try XCTUnwrap(result.state?[mtpPositionDeltasKey]),
                        try XCTUnwrap(raw.state?[mtpPositionDeltasKey]))
                }
                equalCache(a, b)
                let verify = model(text(2), cache: b, state: result.state)
                XCTAssertEqual(verify.logits.shape, [1, 2, 512])
            }
        }
    }

    func testTextFallbacksKeepFullLogits() throws {
        for (bits, batch) in [(nil, 1), (Optional(2), 1), (Optional(4), 2)] {
            let model = Qwen35Model(
                try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: configuration()))
            prepareWeights(model, bits: bits)
            equal(
                model.nextTokenLogits(text(128, batch: batch), cache: nil, state: nil).logits,
                model(text(128, batch: batch), cache: nil, state: nil).logits)
        }
    }

    func testLocalCheckpointTextAndVisionParity() throws {
        guard let path = ProcessInfo.processInfo.environment["MLX_QWEN35_PREFILL_MODEL"],
            !path.isEmpty
        else {
            throw XCTSkip("set MLX_QWEN35_PREFILL_MODEL to validate a local Qwen3.5 checkpoint")
        }
        let directory = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        for vision in [false, true] {
            try autoreleasepool {
                let model: any LanguageModel
                if vision {
                    model = Qwen35(
                        try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: data))
                } else {
                    model = Qwen35Model(
                        try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: data))
                }
                try loadWeights(
                    modelDirectory: directory, model: model,
                    perLayerQuantization: base.perLayerQuantization)
                for count in [128, 512] {
                    let a = try model.newCache(parameters: nil)
                    let b = try model.newCache(parameters: nil)
                    var fullState = LMOutput.State()
                    fullState[mtpEmitFlagKey] = true
                    let expected = withPreparedCache(a, lengths: text(count).sequenceLengths) {
                        model(text(count), cache: a, state: fullState)
                    }
                    let actual: LMOutput
                    if vision {
                        guard
                            case .logits(let output) = try model.prepare(
                                LMInput(text: text(count)), cache: b, state: nil, prefill: .init())
                        else { return XCTFail("Expected prefill logits") }
                        actual = output
                    } else {
                        actual = withPreparedCache(b, lengths: text(count).sequenceLengths) {
                            model.nextTokenLogits(text(count), cache: b, state: nil)
                        }
                    }
                    equal(actual.logits[0..., -1, 0...], expected.logits[0..., -1, 0...])
                    equalCache(a, b)
                    var stateA = expected.state
                    stateA?[mtpEmitFlagKey] = false
                    var stateB = actual.state
                    var token = argMax(expected.logits[0..., -1, 0...], axis: -1).item(Int.self)
                    for _ in 0 ..< 16 {
                        let input = LMInput.Text(tokens: MLXArray([token])[.newAxis])
                        let expected = model(input, cache: a, state: stateA)
                        let actual = model.nextTokenLogits(input, cache: b, state: stateB)
                        equal(actual.logits, expected.logits)
                        token = argMax(expected.logits[0..., -1, 0...], axis: -1).item(Int.self)
                        stateA = expected.state
                        stateB = actual.state
                    }
                    equalCache(a, b)
                }
            }
            Memory.clearCache()
        }
    }

    func testVisionPreparationPreservesImageStateAndContinuation() throws {
        let model = Qwen35(
            try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: configuration()))
        prepareWeights(model)
        let fixtures = ContinuationAssertions(imageTokenId: 500, visionStartTokenId: 502)
        for withImage in [false, true] {
            let tokens =
                withImage
                ? concatenated([fixtures.imageRun(), fixtures.textTokens(123)], axis: 1)
                : fixtures.textTokens(128)
            let input = LMInput(
                text: .init(tokens: tokens), image: withImage ? fixtures.image() : nil)
            let a = try model.newCache(parameters: nil)
            let b = try model.newCache(parameters: nil)
            var fullState = LMOutput.State()
            fullState[mtpEmitFlagKey] = true
            guard
                case .logits(let expected) = try model.prepare(
                    input, cache: a, state: fullState, prefill: .init()),
                case .logits(let actual) = try model.prepare(
                    input, cache: b, state: nil, prefill: .init())
            else {
                return XCTFail("Expected prefill logits")
            }
            XCTAssertEqual(expected.logits.dim(1), 128)
            XCTAssertEqual(actual.logits.dim(1), 64)
            equal(actual.logits[0..., -1, 0...], expected.logits[0..., -1, 0...])
            equalCache(a, b)
            let ropeKey = LMOutput.Key<MLXArray>("qwen35.ropeDeltas")
            equal(try XCTUnwrap(actual.state?[ropeKey]), try XCTUnwrap(expected.state?[ropeKey]))
            var stateA = expected.state
            stateA?[mtpEmitFlagKey] = false
            var stateB = actual.state
            for _ in 0 ..< 4 {
                let expected = model(text(1), cache: a, state: stateA)
                let actual = model(text(1), cache: b, state: stateB)
                equal(actual.logits, expected.logits)
                equalCache(a, b)
                stateA = expected.state
                stateB = actual.state
            }
        }
    }
}
