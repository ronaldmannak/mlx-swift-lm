import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct SabiNoemaTests {
    static let config = """
        {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
        "hidden_size":64,"num_hidden_layers":64,"vocab_size":128,"intermediate_size":128,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
        "linear_value_head_dim":16,"linear_conv_kernel_dim":4,"full_attention_interval":4,
        "tie_word_embeddings":false},
        "loopres_config":{"num_loops":2,"max_loops":3,"state_policy":"A_FULL",
        "mixer_type":"loopres","loop_start":16,"loop_end":48,"lora_rank":0,
        "loopres_include_prelude":true,"loopres_exit_attn":true,"loopres_window":2,
        "loopres_query_rank":128,"loopres_num_heads":8,"loopres_granularity":"superblock"}}
        """

    static func model() throws -> SabiNoemaModel {
        let model = try #require(try makeQwenOrNoema(Data(config.utf8)) as? SabiNoemaModel)
        model.train(false)
        return model
    }

    @Test func dispatchAndSlots() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.config.utf8), modelType: "qwen3_5")
        try #require(model is SabiNoemaModel)
        let target = try #require(model as? any DFlash2TargetModel)
        #expect(
            target.dflash2Geometry
                == DFlash2Geometry(
                    layerCount: 64, hiddenSize: 64, vocabularySize: 128))
        #expect(model.toolCallFormat == .qwen35)
        #expect(model.reasoningConfig == QwenReasoningProtocol.qwen35)
        let cache = try model.newCache(parameters: nil)
        try #require(cache.count == 96)
        #expect(target.dflash2SupportsCache(cache))
        #expect(!target.dflash2SupportsCache(Array(cache.prefix(64))))
        var wrong = cache
        wrong[79] = MambaCache()
        #expect(!target.dflash2SupportsCache(wrong))
        #expect(cache.filter { $0 is MambaCache }.count == 72)
        for i in 16 ..< 48 {
            #expect(
                ObjectIdentifier(cache[i] as AnyObject)
                    != ObjectIdentifier(cache[i + 32] as AnyObject))
        }
        #expect(throws: ModelFactoryError.self) {
            try model.prepareCheckpoint(ModelCheckpoint(weights: [:]))
        }
    }

    @Test func dispatchGuards() async throws {
        let plain = Self.config.replacingOccurrences(of: "loopres_config", with: "other")
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(plain.utf8), modelType: "qwen3_5")
        #expect(model is Qwen35Model)
        let invalid = Self.config.replacingOccurrences(of: "A_FULL", with: "shared")
        #expect(throws: ModelFactoryError.self) { try makeQwenOrNoema(Data(invalid.utf8)) }
    }

    @Test func exitRouter() throws {
        let router = NoemaRouter(width: 64, epsilon: 1e-6)
        let values = (0 ... 16).map { MLXArray.ones([2, 3, 64]) * Float($0) }
        let result = router.route(values, values.map(router.normalized), site: 8)
        #expect(result.shape == [2, 3, 64])
        #expect(abs(result - 8).max().item(Float.self) < 1e-5)
    }

    @Test func priorPassBiasIsIndexedByLag() throws {
        let router = NoemaRouter(width: 64, epsilon: 1e-6)
        let values = (0 ... 16).map { MLXArray.ones([1, 1, 64]) * Float($0) }
        router.bias[0..., 0..., 9] = MLXArray(Float(80))
        for site in 0 ... 8 {
            let bank = Array(values.prefix(9 + site))
            let route = router.route(bank, bank.map(router.normalized), site: site)
            #expect(abs(route - 1).max().item(Float.self) < 1e-5)
        }
    }

    @Test func sidecarRequiresExplicitSupport() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        let adapter = directory.appendingPathComponent("loopres_adapter")
        try FileManager.default.createDirectory(at: adapter, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: ModelFactoryError.self) { try rejectSeparateLoopResAdapter(in: directory) }
    }
}

extension SabiNoemaTests {
    @Test(arguments: [false, true]) func raggedBatchAndExtraction(packed: Bool) throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 11)) {
            try Self.model()
        }
        // Match the conversion's affine 4-bit backbone. The mixer remains FP32.
        if packed { quantize(model: model, groupSize: 32, bits: 4) }
        eval(model)
        let prompts: [[Int32]] = [[3, 17, 42, 8, 29, 51], [7, 18, 32]]
        let rows = try prompts.map { _ in try model.newCache(parameters: nil) }
        for (tokens, cache) in zip(prompts, rows) {
            eval(model(MLXArray(tokens).reshaped(1, -1), cache: cache))
        }
        let merged = try rows[0].indices.map { i in try mergeCaches(rows.map { $0[i] }) }
        let input = MLXArray([Int32(7), 9]).reshaped(2, 1)
        let batched = model(input, cache: merged)
        let solo = concatenated(
            rows.indices.map { i in
                model(input[i ..< i + 1], cache: rows[i])
            })
        func compare(_ actual: MLXArray, _ expected: MLXArray) {
            let scale = abs(expected).max().item(Float.self)
            // Switching from one row to two changes matmul kernels. The
            // unquantized fixture drifts up to 0.78% over the 96 visits.
            let tolerance: Float = packed ? 0.005 : 0.01
            #expect(abs(actual - expected).max().item(Float.self) < scale * tolerance)
            #expect(
                argMax(actual, axis: -1).asArray(Int32.self)
                    == argMax(expected, axis: -1).asArray(Int32.self))
        }
        compare(batched, solo)
        let resumed = merged.map { $0.extract(1) }
        let next = MLXArray([Int32(11)]).reshaped(1, 1)
        compare(model(next, cache: resumed), model(next, cache: rows[1]))
    }
}

extension SabiNoemaTests {
    @Test func dflashCapturesPhysicalLayersOnFinalPass() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 11)) { try Self.model() }
        // Send pass two to the first banked block at site zero, and to
        // the prelude everywhere else, including the exit router.
        model.router.bias[0, 0..., 9] = MLXArray(Float(80))
        model.router.bias[1..., 0..., 0] = MLXArray(Float(80))
        let tokens = MLXArray([Int32(5), 7, 23]).reshaped(1, -1)
        let layers = [61, 19, 47, 5, 33]
        let result = model.dflash2Prefill(
            tokens, cache: try model.newCache(parameters: nil), captureLayers: layers)
        try #require(result.hidden.count == layers.count)

        // Reconstruct the five taps independently in the requested order.
        let backbone = model.languageModel.model
        func run(_ range: ClosedRange<Int>, from x: MLXArray) -> MLXArray {
            range.reduce(x) { value, index in
                let layer = backbone.layers[index]
                return layer(
                    value, attentionMask: layer.isLinear ? .none : .causal, ssmMask: nil, cache: nil
                )
            }
        }
        let early = run(0 ... 5, from: backbone.embedTokens(tokens))
        let prelude = run(6 ... 15, from: early)
        let first = run(16 ... 19, from: prelude)
        let expected = [
            run(48 ... 61, from: prelude), run(16 ... 19, from: first),
            prelude, early, run(32 ... 33, from: prelude),
        ]
        for (tap, reference) in zip(result.hidden, expected) {
            #expect(abs(tap - reference).max().item(Float.self) < MatmulPrecision.splitTolerance)
        }
    }

    @Test func dflashGreedyRowsFollowOrdinaryDecode() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 11)) { try Self.model() }
        quantize(model: model, groupSize: 32, bits: 4)
        try model.prepare()
        eval(model)
        let prompt = MLXArray([Int32(3), 17, 42, 8]).reshaped(1, -1)
        let reference = try model.newCache(parameters: nil)
        let cache = try model.newCache(parameters: nil)
        eval(model(prompt, cache: reference))
        eval(model(prompt, cache: cache))
        let offsets = cache.map(\.offset)
        let recurrent = cache.compactMap { $0 as? MambaCache }
        let states = recurrent.map { $0.state }

        func step(_ token: Int32) -> MLXArray {
            model(MLXArray([token]).reshaped(1, 1), cache: reference)
        }
        let anchor: Int32 = 29
        let first = step(anchor)
        let accepted = argMax(first, axis: -1).item(Int32.self)
        let second = step(accepted)
        let correction = argMax(second, axis: -1).item(Int32.self)
        let rejected = (correction + 1) % 128
        let request = DFlash2VerifyRequest(
            tokens: MLXArray([anchor, accepted, rejected, 7]).reshaped(1, -1),
            position: MLXArray([Int32(prompt.dim(1))]), positionUpperBound: prompt.dim(1) + 2,
            captureLayers: [5, 19, 33, 47, 61])
        let full = model.verifyInOrder(request, cache: cache, stopAtRejection: false)
        #expect(full.logits.shape == [1, 4, 128])
        #expect(full.orderedAcceptance == nil)
        let result = model.verifyInOrder(request, cache: cache, stopAtRejection: true)
        try #require(result.logits.shape == [1, 2, 128])
        let ordered = try #require(result.orderedAcceptance)
        #expect(ordered.tokens == [accepted, correction])
        try #require(ordered.lastRow.count == recurrent.count)
        #expect(result.hidden.count == 5)
        #expect(result.hidden.allSatisfy { $0.shape == [1, 2, 64] })
        #expect(argMax(result.logits, axis: -1).asArray(Int32.self) == [accepted, correction])
        #expect(arrayEqual(result.logits, full.logits[0..., ..<2]).item(Bool.self))
        #expect(cache.map(\.offset) == offsets)
        try #require(result.recurrentCaptures.count == recurrent.count)
        let committed = prompt.dim(1) + 2
        for (i, entry) in recurrent.enumerated() {
            for (a, b) in zip(states[i], entry.state) { #expect(arrayEqual(a, b).item(Bool.self)) }
            let replay = result.recurrentCaptures[i].replay(validCount: MLXArray(Int32(2)))
            let final = ordered.lastRow[i].replayInOrder(count: 1)
            #expect(arrayEqual(final.conv, replay.conv).item(Bool.self))
            #expect(arrayEqual(final.recurrent, replay.recurrent).item(Bool.self))
            entry[0] = final.conv
            entry[1] = final.recurrent
            entry.offset = committed
        }
        for case let attention as KVCacheSimple in cache { attention.commitRows(count: committed) }
        let actual = model(MLXArray([correction]).reshaped(1, 1), cache: cache)
        let expected = step(correction)
        #expect(argMax(actual).item(Int.self) == argMax(expected).item(Int.self))
        #expect(abs(actual - expected).max().item(Float.self) < MatmulPrecision.splitTolerance)
    }

    @Test func pairedDFlashPreservesTheOrdinaryPrefix() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 11)) { try Self.model() }
        quantize(model: model, groupSize: 32, bits: 4)
        try model.prepare()
        eval(model)
        let prompt = MLXArray([Int32(3), 17, 42, 8]).reshaped(1, -1)
        let layers = [5, 19, 33, 47, 61]
        let reference = try model.newCache(parameters: nil)
        eval(model(prompt, cache: reference))
        var inputs: [Int32] = [29]
        var logits = [MLXArray]()
        var taps = layers.map { _ in [MLXArray]() }

        // Reject at either position in the first pair, then accept both and score an odd tail.
        for kept in 1 ... 3 {
            let row = model.dflash2Prefill(
                MLXArray([inputs.last!]).reshaped(1, 1), cache: reference, captureLayers: layers)
            inputs.append(argMax(row.logits, axis: -1).item(Int32.self))
            logits.append(row.logits)
            for index in taps.indices { taps[index].append(row.hidden[index]) }

            var tokens = Array(inputs.prefix(kept))
            if kept < 3 { tokens.append((inputs[kept] + 1) % 128) }
            if kept == 1 { tokens.append(7) }
            let cache = try model.newCache(parameters: nil)
            eval(model(prompt, cache: cache))
            let offsets = cache.map(\.offset)
            var request = DFlash2VerifyRequest(
                tokens: MLXArray(tokens).reshaped(1, -1),
                position: MLXArray([Int32(prompt.dim(1))]), positionUpperBound: prompt.dim(1) + 2,
                captureLayers: layers)
            request.pairedRows = true
            let result = model.verifyInOrder(request, cache: cache, stopAtRejection: true)
            let accepted = try #require(result.orderedAcceptance)
            #expect(accepted.targetModelCalls == (kept + 1) / 2)
            #expect(accepted.verifiedRows == max(2, kept))
            #expect(accepted.tokens == Array(inputs.dropFirst()))
            #expect(cache.map(\.offset) == offsets)
            #expect(arrayEqual(result.logits, concatenated(logits, axis: 1)).item(Bool.self))
            try #require(result.hidden.count == taps.count)
            for (actual, expected) in zip(result.hidden, taps) {
                #expect(arrayEqual(actual, concatenated(expected, axis: 1)).item(Bool.self))
            }

            // Compare the normal fast commit and cancellation replay with ordinary decode.
            let count = prompt.dim(1) + kept
            let recurrent = cache.compactMap { $0 as? MambaCache }
            try #require(result.recurrentCaptures.count == recurrent.count)
            try #require(accepted.lastRow.count == recurrent.count)
            for (i, entry) in recurrent.enumerated() {
                let capture = result.recurrentCaptures[i]
                #expect(capture.q.dim(1) == kept)
                let replay = capture.replay(validCount: MLXArray(Int32(kept)))
                let final = accepted.lastRow[i].replayInOrder(count: 1)
                #expect(arrayEqual(final.conv, replay.conv).item(Bool.self))
                #expect(arrayEqual(final.recurrent, replay.recurrent).item(Bool.self))
                entry[0] = final.conv
                entry[1] = final.recurrent
                entry.offset = count
            }
            for case let entry as KVCacheSimple in cache { entry.commitRows(count: count) }
            for (actual, expected) in zip(cache, reference) {
                #expect(actual.offset == count)
                // Ordinary Mamba.advance only tracks padding. Attention tracks absolute offsets.
                if expected is KVCacheSimple { #expect(actual.offset == expected.offset) }
                try #require(actual.state.count == expected.state.count)
                for (a, b) in zip(actual.state, expected.state) {
                    #expect(arrayEqual(a, b).item(Bool.self))
                }
            }
        }
    }

    @Test func dflashReplaysOnlyTheAcceptedPrefixAcrossBothPasses() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 11)) { try Self.model() }
        quantize(model: model, groupSize: 32, bits: 4)
        try model.prepare()
        eval(model)
        let prompt: [Int32] = [3, 17, 42, 8]
        let block: [Int32] = [29, 51, 7, 18]
        let layers = [5, 19, 33, 47, 61]
        let cache = try model.newCache(parameters: nil)
        _ = model.dflash2Prefill(
            MLXArray(prompt).reshaped(1, -1), cache: cache, captureLayers: layers)
        let offsets = cache.map(\.offset)
        let verified = model.dflash2Verify(
            .init(
                tokens: MLXArray(block).reshaped(1, -1), position: MLXArray([Int32(prompt.count)]),
                positionUpperBound: prompt.count + 2, captureLayers: layers),
            cache: cache)
        #expect(cache.map(\.offset) == offsets)
        try #require(verified.recurrentCaptures.count == 72)
        try #require(verified.hidden.count == layers.count)

        let reference = model.dflash2Prefill(
            MLXArray(prompt + block).reshaped(1, -1), cache: try model.newCache(parameters: nil),
            captureLayers: layers)
        func compare(_ actual: MLXArray, _ expected: MLXArray) {
            let scale = max(1, abs(expected).max().item(Float.self))
            #expect(
                abs(actual - expected).max().item(Float.self) < scale
                    * MatmulPrecision.splitTolerance)
        }
        compare(verified.logits, reference.logits[0..., prompt.count...])
        for (tap, expected) in zip(verified.hidden, reference.hidden) {
            compare(tap, expected[0..., prompt.count...])
        }

        let valid = 2
        let committed = prompt.count + valid
        for (entry, capture) in zip(
            cache.compactMap { $0 as? MambaCache }, verified.recurrentCaptures)
        {
            let replayed = capture.replay(validCount: MLXArray(Int32(valid)))
            entry[0] = replayed.conv
            entry[1] = replayed.recurrent
            entry.offset = committed
        }
        for case let attention as KVCacheSimple in cache {
            attention.commitRows(count: committed)
        }
        let next = model(MLXArray([block[valid]]).reshaped(1, 1), cache: cache)
        compare(next[0, 0], reference.logits[0, committed])
    }
}
