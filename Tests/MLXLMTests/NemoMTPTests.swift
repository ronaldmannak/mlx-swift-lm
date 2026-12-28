import Foundation
import MLX
@_spi(Pico) import MLXLMCommon
import MLXNN
import Testing

@_spi(Pico) @testable import MLXLLM

struct NemoMTPTests {
    @Test(
        "Last-row experts preserve dense and sparse prediction history", arguments: [false, true])
    func lastPredictionRow(shortcut: Bool) throws {
        let target = try NemoChonkTests.makeModel()
        let cfg = target.configuration
        let layer = withRandomState(MLXRandom.RandomState(seed: 14)) {
            NemoPredictionLayer(cfg, dsa: cfg.dsa, shortcut: shortcut)
        }
        layer.train(false)
        let full = layer.newCache()
        let last = layer.newCache()
        var count = 0
        // Start dense, cross the sparse threshold, then decode one more token.
        for length in [cfg.dsa.topK, 3, 1] {
            let input = MLXRandom.normal(
                [2, length, cfg.hiddenSize], key: MLXRandom.key(UInt64(count)))
            let expected = layer(input, cache: full)[0..., (-1)..., 0...]
            let actual = layer(input, cache: last, lastOnly: true)
            count += length
            try #require(actual.shape == [2, 1, cfg.hiddenSize])
            #expect(allClose(actual, expected, rtol: 1e-4, atol: 1e-5).item(Bool.self))
            let reference = argMax(target.lmHead(expected), axis: -1)
            #expect(arrayEqual(argMax(target.lmHead(actual), axis: -1), reference).item(Bool.self))
            if length == 1 { #expect(arrayEqual(actual, expected).item(Bool.self)) }
            for index in 0 ..< 2 {
                #expect(last[index].offset == count)
                try #require(last[index].state.count == full[index].state.count)
                for (a, b) in zip(last[index].state, full[index].state) {
                    #expect(arrayEqual(a, b).item(Bool.self))
                }
            }
        }
    }

    @Test("Deferred Nano proposals match greedy decoding through the first 48 tokens")
    func first48GreedyTokens() throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = withRandomState(MLXRandom.RandomState(seed: 7)) {
            NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        }
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let prompt = [3, 17, 5, 9, 22, 41, 8, 30, 12, 7]
        var ordinary = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: target,
            parameters: GenerateParameters(maxTokens: 48, temperature: 0))
        let eager = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [prompt], policy: .fixed(2), sharedVerification: true,
            promptChunkSize: 512)
        let deferred = try NemoChonkMTPGreedyIterator(
            residentTarget: target, prompt: prompt, policy: .fixed(2), sharedVerification: true,
            promptChunkSize: 512, editPrefix: nil, captureEditPrompt: false
        ) { predictor }
        for _ in 0 ..< 48 {
            let next = ordinary.next()
            let expected = try #require(next)
            #expect(eager.next() == [expected])
            #expect(deferred.next() == [expected])
        }
        #expect(deferred.proposed > 0)
        #expect(deferred.proposed == eager.proposed)
        #expect(deferred.accepted == eager.accepted)
    }

    @Test(
        "Every resident Nano draft policy preserves the target's first 48 IDs",
        arguments: [false, true], [false, true])
    func adaptiveOpening(sustainAcceptance: Bool, lastOnly: Bool) throws {
        let json = NemoChonkTests.configJSON.replacingOccurrences(
            of: "\"residual\":",
            with: """
                "mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,
                "shortcut_moe":true,"dsa":{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-06}},
                "residual":
                """)
        let cfg = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let target = withRandomState(MLXRandom.RandomState(seed: 0)) { NemoChonkModel(cfg) }
        target.train(false)
        let head = withRandomState(MLXRandom.RandomState(seed: 7)) {
            NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        }
        head.train(false)
        let prompt = [3, 17, 5, 9, 22, 41, 8, 30, 12, 7]
        var ordinary = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: target,
            parameters: GenerateParameters(maxTokens: 48, temperature: 0))
        let iterator = try NemoChonkMTPGreedyIterator(
            residentTarget: target, prompt: prompt, policy: .adaptive, sharedVerification: true,
            promptChunkSize: 512, editPrefix: nil, captureEditPrompt: false,
            sustainAcceptance: sustainAcceptance, lastOnly: lastOnly
        ) { NemoChonkPredictor(target: target, head: head) }
        for _ in 0 ..< 48 {
            let next = ordinary.next()
            let expected = try #require(next)
            #expect(iterator.next() == [expected])
        }
        #expect(iterator.roundsByDepth[2] > 0)
    }

    @Test func verifiedEditReusesOnlyTargetPrompt() throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let ids = [1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5]
        func start(_ ids: [Int], _ prefix: VerifiedEditPrompt?) throws -> NemoChonkMTPGreedyIterator
        {
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [ids], policy: .fixed(4),
                promptChunkSize: 4, usePromptLookup: true, editPrefix: prefix,
                captureEditPrompt: true)
        }
        let first = try start(ids, nil)
        let checkpoint = try #require(first.editPrompt)
        for _ in 0 ..< 4 { _ = first.next() }
        let more = ids + [6, 5]
        let warm = try start(more, checkpoint)
        let cold = try start(more, nil)
        #expect(warm.reusedPromptTokens == ids.count)
        for _ in 0 ..< 8 { #expect(warm.next() == cold.next()) }
    }

    @Test(arguments: [1, 2, 3, 4])
    func rollback(kept: Int) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let warm = MLXArray([3, 7, 9, 1, 5]).reshaped(1, -1)
        let batch = MLXArray([8, 5, 9, 6]).reshaped(1, -1)
        let caches = try target.newCache(parameters: nil)
        eval(target(warm, cache: caches))
        let ref = try target.newCache(parameters: nil)
        eval(target(warm, cache: ref))
        let log = NemoVerification()
        let all = target.predictionHidden(batch, cache: caches, verification: log)
        eval(all)
        log.commit(kept, count: 4, cache: caches)
        // The verifier must match the arithmetic of successive decode steps.
        let real = concatenated(
            (0 ..< kept).map { i in
                target.predictionHidden(batch[0..., i ..< (i + 1)], cache: ref)
            }, axis: 1)
        let next = MLXArray([4]).reshaped(1, 1)
        #expect(arrayEqual(all[0..., ..<kept, 0...], real).item(Bool.self))
        for (left, right) in zip(caches, ref) {
            #expect(left.state.count == right.state.count)
            for (a, b) in zip(left.state, right.state) {
                try #require(a.shape == b.shape)
                #expect(arrayEqual(a, b).item(Bool.self))
            }
        }
        let committed = target(next, cache: caches)
        let replay = target(next, cache: ref)
        #expect(arrayEqual(committed, replay).item(Bool.self))
    }

    @Test func savedRecurrentStates() {
        let q = MLXArray(0 ..< 192).asType(.float32).reshaped(2, 3, 1, 32) / 256
        let k = MLXArray(0 ..< 384).asType(.float32).reshaped(2, 6, 1, 32) / 1024
        let v = MLXArray(0 ..< 48).asType(.float32).reshaped(2, 6, 1, 4) / 32
        let state = MLXArray.ones([2, 1, 4, 32])
        func run(_ length: Int, capture: Bool) -> MLXArray {
            nemoDeltaProduct(
                q: q[0..., ..<length], k: k[0..., ..<(2 * length)], v: v[0..., ..<(2 * length)],
                decay: MLXArray.ones([2, length, 1]) * 0.75,
                beta: MLXArray.ones([2, 2 * length, 1]) * 0.5,
                state: state, capture: capture
            ).1
        }
        let saved = run(3, capture: true)
        for length in 1 ... 3 {
            #expect(arrayEqual(saved[length - 1], run(length, capture: false)).item(Bool.self))
        }
    }

    @Test("A chat turn without prompt lookup resumes the previous prompt")
    func chatReusesTargetPrompt() throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        // A sampler this cold always picks the greedy token.
        let sampling = GenerateParameters(maxTokens: 12, temperature: 1e-6)
        func start(_ ids: [Int], sampled: Bool, _ prefix: VerifiedEditPrompt? = nil) throws
            -> NemoChonkMTPGreedyIterator
        {
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [ids], policy: .fixed(2), promptChunkSize: 4,
                samplingParameters: sampled ? sampling : nil, editPrefix: prefix,
                captureEditPrompt: true)
        }
        let ids = [1, 2, 3, 4, 5, 0, 7]
        let checkpoint = try #require(start(ids, sampled: true).editPrompt)
        let more = ids + [6, 5]
        let warm = try start(more, sampled: true, checkpoint)
        let cold = try start(more, sampled: false)
        #expect(warm.reusedPromptTokens == ids.count)
        for _ in 0 ..< 12 { #expect(warm.next() == cold.next()) }
        #expect(warm.promptLookupRounds == 0)
        #expect(warm.proposed > 0)
    }

    @Test("Sampling cannot fold multiple rows into one draw")
    func rejectSampledBatch() throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        for policy in [NemoChonkDraftPolicy.fixed(2), .adaptive] {
            #expect(throws: ModelFactoryError.self) {
                try NemoChonkMTPGreedyIterator(
                    predictor: predictor, prompts: [[1, 2], [2, 1]], policy: policy,
                    samplingParameters: GenerateParameters(temperature: 0.5))
            }
        }
    }

    @Test(
        "Nemo verifies copied spans and resumes ordinary drafting after a rejection",
        arguments: [0, 1, 2, 3, 4])
    func copiedPrefix(accepted: Int) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        target.lmHead.update(
            parameters: ModuleParameters.unflattened([
                ("weight", MLXArray.zeros(like: target.lmHead.weight))
            ]))
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        // A unique six-token suffix repeats after the first greedy token.
        let prefix = [1, 2, 3, 4, 5, 0]
        let source = Array(repeating: 0, count: accepted) + Array(repeating: 1, count: 4 - accepted)
        let prompt = prefix + source + Array(prefix.dropLast())
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [prompt], policy: .fixed(4), usePromptLookup: true)
        #expect(iterator.next() == [0])
        #expect(iterator.next() == [0])
        #expect(iterator.promptLookupRounds == 1)
        #expect(iterator.promptLookupAccepted == accepted)
        for _ in 0 ..< 12 {
            #expect(iterator.next() == [0])
        }
        #expect(
            iterator.roundsByDepth.enumerated().reduce(0) {
                $0 + $1.offset * $1.element
            } == iterator.proposed)
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt, prompt], policy: .fixed(4),
                usePromptLookup: true)
        }
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt], policy: .fixed(1), usePromptLookup: true)
        }
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt, prompt], policy: .adaptive,
                usePromptLookup: true)
        }

        if accepted == 1 {
            var p = GenerateParameters(maxTokens: 12, temperature: 0.65)
            p.topK = 4
            let sampled = try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt], policy: .adaptive, usePromptLookup: true,
                samplingParameters: p)
            for _ in 0 ..< 16 {
                let token = try #require(sampled.next()?.first)
                #expect((0 ..< cfg.vocabSize).contains(token))
            }
            p.seed = 42
            #expect(throws: ModelFactoryError.self) {
                try NemoChonkMTPGreedyIterator(
                    predictor: predictor, prompts: [prompt], policy: .adaptive,
                    usePromptLookup: true,
                    samplingParameters: p)
            }
        }
        // The suffix aligns only after a greedy step. The copy must leave the
        // controller in its initial greedy window even after full acceptance.
        let anchor = [1, 2, 3, 4, 0, 0]
        let adaptive = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [anchor + source + Array(anchor.dropLast(2))],
            policy: .adaptive, usePromptLookup: true)
        for _ in 0 ..< 3 {
            #expect(adaptive.next() == [0])
        }
        #expect(adaptive.roundsByDepth == [1, 0, 0, 0, 1])
        #expect(adaptive.promptLookupProposed == 4)
        #expect(adaptive.promptLookupAccepted == accepted)
        for _ in 0 ..< 16 {
            #expect(adaptive.next() == [0])
        }
    }

    @Test(
        "A resident head opens once, at the first probe, and only commits target IDs",
        arguments: [false, true], [false, true])
    func deferredHead(adaptive: Bool, available: Bool) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let prompt = [3, 17, 5, 9, 22, 41, 8, 30, 12, 7]
        var parameters = GenerateParameters(maxTokens: 24, temperature: 0)
        parameters.prefill = .init(stepSize: 4)
        var ordinary = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: target,
            parameters: parameters)
        var opens = 0
        let iterator = try NemoChonkMTPGreedyIterator(
            residentTarget: target, prompt: prompt, policy: adaptive ? .adaptive : .fixed(2),
            sharedVerification: true, promptChunkSize: 4, editPrefix: nil, captureEditPrompt: true
        ) {
            opens += 1
            guard available else { return nil }
            let cfg = target.configuration
            let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
            head.train(false)
            return NemoChonkPredictor(target: target, head: head)
        }
        #expect(iterator.editPrompt?.tokenCount == prompt.count)
        #expect(opens == 0)
        for index in 0 ..< 24 {
            let next = ordinary.next()
            let expected = try #require(next)
            #expect(iterator.next() == [expected])
            // The adaptive controller starts with a warmup and eight target rows.
            #expect(opens == (index < (adaptive ? 10 : 1) ? 0 : 1))
        }
        #expect((iterator.proposed > 0) == available)
        if !available {
            #expect(iterator.roundsByDepth == [23, 0, 0, 0, 0])
        }
    }

    @Test("Cancellation during a deferred load starts no draft or target step")
    func cancelledDeferredHead() async throws {
        try await Task {
            let target = try NemoChonkTests.makeModel()
            target.train(false)
            let iterator = try NemoChonkMTPGreedyIterator(
                residentTarget: target, prompt: [3, 7], policy: .fixed(2),
                sharedVerification: true, promptChunkSize: 4, editPrefix: nil,
                captureEditPrompt: false
            ) {
                withUnsafeCurrentTask { $0?.cancel() }
                return nil
            }
            #expect(iterator.next() != nil)
            #expect(!Task.isCancelled)
            #expect(iterator.next() == nil)
            #expect(Task.isCancelled)
            #expect(iterator.rounds == 0)
            #expect(iterator.proposed == 0)
        }.value
    }

    @Test("Stopping after 48 tokens releases the private predictor and keeps exact target IDs")
    func stopReleasesPredictor() throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let prompt = [3, 7, 11]
        weak var loaded: NemoChonkPredictor?
        func start() throws -> NemoChonkMTPGreedyIterator {
            let cfg = target.configuration
            let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
            head.train(false)
            let predictor = NemoChonkPredictor(target: target, head: head)
            loaded = predictor
            return try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt], policy: .fixed(2))
        }
        let iterator = try start()
        let cache = try target.newCache(parameters: nil)
        var x = MLXArray(prompt).reshaped(1, -1)
        func compareNext() {
            x = argMax(target(x, cache: cache)[0..., -1, 0...], axis: -1).reshaped(1, 1)
            #expect(iterator.next() == x.asArray(Int.self))
        }
        for _ in 0 ..< 48 { compareNext() }
        try #require(loaded != nil)
        let proposals = iterator.proposed
        let rounds = iterator.rounds
        try #require(proposals > 0)
        iterator.stopDrafting()
        #expect(loaded == nil)
        #expect(iterator.rounds == rounds)
        for _ in 0 ..< 16 { compareNext() }
        #expect(iterator.proposed == proposals)
        // At most two verified tokens were still queued when the peer arrived.
        #expect((14 ... 16).contains(iterator.roundsByDepth[0]))
    }

    @Test("A drained target prefix joins a live peer exactly once", arguments: [false, true])
    func transferBatchCache(acceptAll: Bool) throws {
        let json = NemoChonkTests.configJSON.replacingOccurrences(
            of: "\"topk\": 4", with: "\"topk\": 64")
        let cfg = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let target = withRandomState(MLXRandom.RandomState(seed: 0)) { NemoChonkModel(cfg) }
        let head = withRandomState(MLXRandom.RandomState(seed: 7)) {
            NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        }
        if acceptAll {
            target.lmHead.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", MLXArray.zeros(like: target.lmHead.weight))
                ]))
        }
        target.train(false)
        head.train(false)
        let prompt = [3, 7, 11]
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: NemoChonkPredictor(target: target, head: head),
            prompts: [prompt], policy: .fixed(4))
        let reference = try target.newCache(parameters: nil)
        var input = MLXArray(prompt).reshaped(1, -1)
        func ordinary() -> Int {
            input = argMax(target(input, cache: reference)[0..., -1, 0...], axis: -1).reshaped(1, 1)
            return input.item(Int.self)
        }
        func take(_ count: Int) -> [KVCache]? {
            iterator.takeBatchCache(for: target, prefixCount: count, maximumPositions: 64)
        }
        #expect(iterator.next() == [ordinary()])
        #expect(take(prompt.count) == nil)
        var last = ordinary()
        #expect(iterator.next() == [last])
        try #require((iterator.accepted == 4) == acceptAll)
        iterator.stopDrafting()
        let count = prompt.count + 1 + iterator.accepted
        for _ in 0 ..< iterator.accepted {
            // Even a correct cache offset cannot authorize skipping a verified token.
            #expect(take(count) == nil)
            last = ordinary()
            #expect(iterator.next() == [last])
        }
        #expect(take(count - 1) == nil)
        #expect(
            iterator.takeBatchCache(for: target, prefixCount: count, maximumPositions: 65) == nil)
        let cache = try #require(take(count))
        #expect(take(count) == nil)
        #expect(iterator.next() == nil)
        for (actual, expected) in zip(cache, reference) {
            try #require(actual.state.count == expected.state.count)
            for (a, b) in zip(actual.state, expected.state) {
                #expect(arrayEqual(a, b).item(Bool.self))
            }
        }

        var batch = BatchTokenIterator(model: target)
        defer { batch.synchronizeGeneration() }
        let peer = batch.insert(prompt: [5, 9], maxTokens: 4)
        _ = try #require(try batch.next())
        let id = batch.insert(prompt: [last], maxTokens: 8, cache: cache)
        var tokens = [Int]()
        var finished = Set<Int>()
        while let events = try batch.next() {
            for event in events {
                switch event {
                case .token(let row, let token):
                    if row == id { tokens.append(token) }
                case .finished(let row, let reason, _):
                    #expect(reason == .length)
                    finished.insert(row)
                case .failed(_, let error): throw error
                case .prefill: break
                }
            }
        }
        #expect(finished == Set([peer, id]))
        #expect(tokens == (0 ..< 8).map { _ in ordinary() })
    }

    @Test("A rejected handoff leaves the target able to continue")
    func rejectBatchCache() throws {
        let target = try NemoChonkTests.makeModel()
        let other = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let prompt = [3, 7]
        for iterator in [
            try NemoChonkMTPGreedyIterator(predictor: predictor, prompts: [prompt, prompt]),
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt], policy: .fixed(2),
                samplingParameters: GenerateParameters(temperature: 0.3)),
            try NemoChonkMTPGreedyIterator(
                predictor: predictor, prompts: [prompt], policy: .fixed(2),
                editPrefix: nil, captureEditPrompt: true),
        ] {
            _ = iterator.next()
            iterator.stopDrafting()
            #expect(
                iterator.takeBatchCache(for: target, prefixCount: 2, maximumPositions: 4) == nil)
            #expect(iterator.next() != nil)
        }
        let warm = try NemoChonkMTPGreedyIterator(
            residentTarget: target, prompt: prompt, policy: .adaptive, sharedVerification: true,
            promptChunkSize: 4, editPrefix: nil, captureEditPrompt: false
        ) {
            Issue.record("Stopping before the first proposal must release the loader")
            return nil
        }
        warm.stopDrafting()
        #expect(warm.takeBatchCache(for: target, prefixCount: 2, maximumPositions: 4) == nil)
        #expect(warm.next() != nil)
        #expect(warm.takeBatchCache(for: other, prefixCount: 2, maximumPositions: 4) == nil)
        #expect(warm.takeBatchCache(for: target, prefixCount: 2, maximumPositions: 2) == nil)
        #expect(warm.takeBatchCache(for: target, prefixCount: 2, maximumPositions: 4) != nil)
        #expect(warm.next() == nil)
    }

    @Test("Stopping drains the verified copy and never proposes its repeating suffix again")
    func stopDraftingWithPendingCopy() throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        target.lmHead.update(
            parameters: ModuleParameters.unflattened([
                ("weight", MLXArray.zeros(like: target.lmHead.weight))
            ]))
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let prefix = [1, 2, 3, 4, 5, 0]
        let prompt = prefix + [0, 0, 0, 0] + Array(prefix.dropLast())
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [prompt], policy: .fixed(4), usePromptLookup: true)
        #expect(iterator.next() == [0])
        #expect(iterator.next() == [0])
        try #require(iterator.promptLookupAccepted == 4)
        iterator.stopDrafting()
        // Three more accepted tokens and the target bonus were committed together.
        for _ in 0 ..< 4 {
            #expect(iterator.next() == [0])
            #expect(iterator.rounds == 1)
            iterator.stopDrafting()
        }
        for _ in 0 ..< 16 { #expect(iterator.next() == [0]) }
        #expect(iterator.roundsByDepth == [16, 0, 0, 0, 1])
        #expect(iterator.rounds == 17)
        #expect(iterator.proposed == 4)
        #expect(iterator.accepted == 4)
        #expect(iterator.promptLookupRounds == 1)
        #expect(iterator.promptLookupProposed == 4)
        #expect(iterator.promptLookupAccepted == 4)
    }

    @Test(
        "Stopped turns keep target state through continuation and prompt reuse",
        arguments: [false, true])
    func stopDraftingContinuation(adaptive: Bool) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let prompt = [3, 7, 11]
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [prompt], policy: adaptive ? .adaptive : .fixed(2),
            samplingParameters: adaptive ? GenerateParameters(topK: 1) : nil,
            editPrefix: nil, captureEditPrompt: true)
        let checkpoint = try #require(iterator.editPrompt)
        let cache = try target.newCache(parameters: nil)
        var x = MLXArray(prompt).reshaped(1, -1)
        func compareNext() {
            x = argMax(target(x, cache: cache)[0..., -1, 0...], axis: -1).reshaped(1, 1)
            #expect(iterator.next() == x.asArray(Int.self))
        }
        for _ in 0 ..< 5 { compareNext() }
        // Stop in the adaptive warmup or after fixed verification.
        let proposed = iterator.proposed
        iterator.stopDrafting()
        for _ in 0 ..< 15 { compareNext() }
        #expect(iterator.proposed == proposed)
        if adaptive {
            #expect(iterator.roundsByDepth == [19, 0, 0, 0, 0])
        } else {
            #expect(iterator.proposed > 0)
            #expect(iterator.roundsByDepth[0] >= 13)
        }
        #expect(iterator.editPrompt === checkpoint)
        let more = prompt + [5, 9]
        let warm = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [more], policy: .fixed(1), editPrefix: checkpoint,
            captureEditPrompt: false)
        let cold = try NemoChonkMTPGreedyIterator(predictor: predictor, prompts: [more])
        #expect(warm.reusedPromptTokens == prompt.count)
        warm.stopDrafting()
        for _ in 0 ..< 6 { #expect(warm.next() == cold.next()) }
        #expect(warm.roundsByDepth == [5, 0, 0, 0, 0])
    }

    @Test(arguments: [1, 2], [0, 1, 2, 3, 4])
    func greedy(rows: Int, depth: Int) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let prompts = Array([[3, 7, 11], [5, 9, 17]].prefix(rows))
        let cache = try target.newCache(parameters: nil)
        var x = MLXArray(prompts.flatMap { $0 }).reshaped(rows, -1)
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: prompts, policy: depth == 0 ? .adaptive : .fixed(depth),
            sharedVerification: depth == 0)
        if rows == 2 { iterator.stopDrafting() }  // A shared batch keeps its original policy.
        #expect(iterator.sharedVerificationHead == (rows == 1 && depth == 0))
        #expect(iterator.shareGDPWeights == (rows == 1 && depth == 0))
        for _ in 0 ..< (depth == 0 ? 64 : 9) {
            x = argMax(target(x, cache: cache)[0..., -1, 0...], axis: -1).reshaped(rows, 1)
            #expect(iterator.next() == x.asArray(Int.self))
        }
        if depth == 0 {
            #expect(iterator.roundsByDepth[0] >= 9)
            #expect(iterator.roundsByDepth[1] > 0)
        } else {
            #expect(iterator.roundsByDepth[depth] == iterator.rounds)
        }
        #expect(iterator.roundsByDepth.reduce(0, +) == iterator.rounds)
        let drafted = iterator.roundsByDepth.enumerated().reduce(0) { $0 + $1.offset * $1.element }
        #expect(iterator.proposed == rows * drafted)
        #expect(iterator.proposed > 0)
        #expect(iterator.accepted < iterator.proposed)
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPGreedyIterator(predictor: predictor, prompts: prompts, draftCount: 5)
        }
    }

    @Test func adaptiveDepth() {
        var controller = NemoDraftController(limit: 3)
        func run(_ rounds: Int, kept: Int, cost: UInt64) {
            for _ in 0 ..< rounds {
                controller.observe(kept: kept, nanoseconds: cost)
            }
        }
        run(9, kept: 1, cost: 100)
        #expect(controller.depth == 1)
        // The first probe includes deferred predictor work.
        run(1, kept: 2, cost: 10_000)
        run(8, kept: 2, cost: 160)
        #expect(controller.depth == 2)
        run(8, kept: 3, cost: 210)
        #expect(controller.depth == 3)
        run(8, kept: 4, cost: 320)
        #expect(controller.depth == 2)
        // Even perfect acceptance can't justify slower decode.
        run(8, kept: 3, cost: 330)
        #expect(controller.depth == 0)
        run(31, kept: 1, cost: 100)
        #expect(controller.depth == 0)
        run(1, kept: 1, cost: 100)
        #expect(controller.depth == 1)
    }

    @Test("Promotion to three needs sustained two-draft acceptance")
    func confirmStrongPair() {
        var policy = NemoDraftController(limit: 3, resident: true, confirmPair: true)
        func observe(_ count: Int, kept: Int, cost: UInt64) {
            for _ in 0 ..< count { policy.observe(kept: kept, nanoseconds: cost) }
        }
        observe(9, kept: 1, cost: 100)
        observe(9, kept: 3, cost: 180)
        #expect(policy.depth == 2)
        observe(8, kept: 2, cost: 145)
        observe(8, kept: 3, cost: 180)
        #expect(policy.depth == 2)
        observe(8, kept: 3, cost: 180)
        #expect(policy.depth == 3)
        observe(8, kept: 1, cost: 190)
        #expect(policy.depth == 0)
    }

    @Test("Discard and failure drain a prediction read without reusing its result")
    func discardPredictionRead() throws {
        let target = try NemoChonkTests.makeModel()
        let other = try NemoChonkTests.makeModel()
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        let pending = NemoChonkPredictor.Prefetch(target: target, directory: missing)
        #expect(throws: ModelFactoryError.self) {
            try pending.take(for: other, useQ4Draft: false)
        }
        #expect(throws: CocoaError.self) {
            try pending.take(for: target, useQ4Draft: false)
        }
        pending.discard()
        let stopped = NemoChonkPredictor.Prefetch(target: target, directory: missing)
        stopped.discard()
        #expect(throws: ModelFactoryError.self) {
            try stopped.take(for: target, useQ4Draft: false)
        }
    }

    @Test func residentDraftsBackOffAndRetry() {
        var controller = NemoDraftController(limit: 3, resident: true)
        for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 100) }
        #expect(controller.depth == 2)
        for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 150) }
        #expect(controller.depth == 0)
        for _ in 0 ..< 32 { controller.observe(kept: 1, nanoseconds: 100) }
        #expect(controller.depth == 2)
        for _ in 0 ..< 9 { controller.observe(kept: 3, nanoseconds: 150) }
        #expect(controller.depth == 3)
        for _ in 0 ..< 8 { controller.observe(kept: 4, nanoseconds: 250) }
        #expect(controller.depth == 2)
        for _ in 0 ..< 32 { controller.observe(kept: 2, nanoseconds: 150) }
        #expect(controller.depth == 2)
        for _ in 0 ..< 8 { controller.observe(kept: 1, nanoseconds: 150) }
        #expect(controller.depth == 0)
    }

    @Test func residentTriesShorterDraftBeforePausing() {
        var controller = NemoDraftController(limit: 3, resident: true)
        for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 100) }
        for _ in 0 ..< 9 { controller.observe(kept: 2, nanoseconds: 225) }
        #expect(controller.depth == 1)
        for _ in 0 ..< 8 { controller.observe(kept: 1, nanoseconds: 130) }
        #expect(controller.depth == 0)
    }

    @Test func refreshGreedyCost() {
        var controller = NemoDraftController(limit: 1)
        for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 100) }
        for _ in 0 ..< 33 { controller.observe(kept: 2, nanoseconds: 160) }
        #expect(controller.depth == 0)
        for _ in 0 ..< 8 { controller.observe(kept: 1, nanoseconds: 70) }
        #expect(controller.depth == 1)
        for _ in 0 ..< 9 { controller.observe(kept: 2, nanoseconds: 160) }
        #expect(controller.depth == 0)
    }

    @Test func adaptiveDepthRequiresAcceptanceAndSavings() {
        for limit in [1, 3] {
            var controller = NemoDraftController(limit: limit)
            for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 100) }
            for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 80) }
            #expect(controller.depth == 1)
            for _ in 0 ..< 8 { controller.observe(kept: 2, nanoseconds: 160) }
            #expect(controller.depth == min(2, limit))
            let kept = controller.depth + 1
            for _ in 0 ..< 8 { controller.observe(kept: kept, nanoseconds: UInt64(kept * 98)) }
            #expect(controller.depth == 0)
        }
    }

    @Test(arguments: [4, 6, 8], [1, 2])
    func verificationProjection(bits: Int, rows: Int) {
        let weight = MLXRandom.normal([1024, 2048], key: MLXRandom.key(17)).asType(.bfloat16)
        let layer = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: bits)
        let x = MLXRandom.normal([rows, 5, 2048], key: MLXRandom.key(23)).asType(.bfloat16)
        let expected = concatenated(
            (0 ..< 5).map { i in
                layer(x[0..., i ..< (i + 1), 0...].contiguous())
            }, axis: 1)
        let actual = nemoProject(layer, x, verifying: true)
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }

    @Test(arguments: [1, 2, 3, 4])
    func fusedRollback(kept: Int) throws {
        let json = NemoChonkTests.configJSON
            .replacingOccurrences(of: "\"qk_head_dim\": 32", with: "\"qk_head_dim\": 128")
            .replacingOccurrences(of: "\"v_head_dim\": 32", with: "\"v_head_dim\": 64")
        let cfg = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let layer = withRandomState(MLXRandom.RandomState(seed: 17)) { NemoGDP(cfg) }
        layer.train(false)
        let x = MLXRandom.normal([1, 4, cfg.hiddenSize], key: MLXRandom.key(39))
        let accepted = MambaCache()
        let reference = MambaCache()
        let log = NemoVerification()
        let all = layer(x, cache: accepted, verification: log)
        log.commit(kept, count: 4, cache: [accepted])
        let expected = concatenated(
            (0 ..< kept).map { i in
                layer(x[0..., i ..< (i + 1), 0...], cache: reference)
            }, axis: 1)
        #expect(arrayEqual(all[0..., ..<kept, 0...], expected).item(Bool.self))
        try #require(accepted.state.count == 2 && reference.state.count == 2)
        for (a, b) in zip(accepted.state, reference.state) {
            #expect(arrayEqual(a, b).item(Bool.self))
        }
    }

    @Test func nanoAffineTargetKeepsPredictionOverrides() throws {
        let cfg = try NemoChonkTests.makeModel().configuration
        let root = "language_model.mtp.layers.0."
        let qkv = root + "self_attn.qkv_proj"
        let q8 = BaseConfiguration.Quantization(groupSize: 64, bits: 8)
        let mx = BaseConfiguration.Quantization(groupSize: 32, bits: 4, mode: .mxfp4)
        var quant = BaseConfiguration.PerLayerQuantization(
            quantization: .init(groupSize: 64, bits: 3), perLayerQuantization: [qkv: .quantize(q8)])
        var weights = [qkv + ".scales": MLXArray.zeros([192, 1], dtype: .bfloat16)]
        for part in ["w1", "w2"] {
            let key = root + "mlp.switch_mlp." + part
            quant.perLayerQuantization[key] = .quantize(mx)
            weights[key + ".scales"] = .zeros([1, 1, 1], dtype: .uint8)
        }
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: quant)
        let checkpoint = try head.prepareCheckpoint(.init(weights: weights))
        let mapped = try #require(checkpoint.perLayerQuantization)
        #expect(mapped.quantization?.bits == 3)
        for part in ["w1", "w2"] {
            #expect(mapped.quantization(layer: "layer.mlp.switch_mlp." + part) == mx)
        }
        for part in ["q_proj", "k_proj", "v_proj"] {
            #expect(mapped.quantization(layer: "layer.self_attn." + part) == q8)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["NEMO_NANO_Q3_DIRECTORY"] != nil))
    func streamedNanoAffineGreedy() throws {
        let path = try #require(ProcessInfo.processInfo.environment["NEMO_NANO_Q3_DIRECTORY"])
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let budget = 2 << 30
        let target = try NemoChonkModel.streaming(
            directory: directory, cacheBytes: budget, prefetch: true)
        target.train(false)
        let layers = try #require(target.pages).layers
        #expect(layers.count == 28)
        #expect(layers.values.allSatisfy { $0.format == .affine3 && $0.bytes == 2_752_512 })
        let predictor = try NemoChonkPredictor(target: target, directory: directory)
        let prompt = [1, 3, 7, 11]
        let cache = try target.newCache(parameters: nil)
        var x = MLXArray(prompt).reshaped(1, -1)
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: [prompt], policy: .fixed(3))
        for _ in 0 ..< 8 {
            x = argMax(target(x, cache: cache)[0..., -1, 0...], axis: -1).reshaped(1, 1)
            let expected = x.asArray(Int.self)
            #expect(iterator.next() == expected)
        }
        #expect(iterator.proposed > 0)
        #expect(target.expertStatistics.allocated <= budget)
    }

    @Test func packedProjection() throws {
        let cfg = try NemoChonkTests.makeModel().configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: false, quantization: nil)
        let name = "language_model.mtp.layers.0.self_attn.qkv_proj.weight"
        let ckpt = try head.prepareCheckpoint(
            .init(weights: [name: MLXArray(0 ..< 192).reshaped(192, 1)]))
        #expect(ckpt.weights["layer.self_attn.v_proj.weight"]?.shape == [32, 1])
        #expect(ckpt.weights["layer.self_attn.v_proj.weight"]?[0, 0].item(Int.self) == 160)
        #expect(throws: ModelFactoryError.self) {
            try head.prepareCheckpoint(.init(weights: [name: MLXArray(0)]))
        }
    }
}

extension NemoMTPTests {
    @Test func chunkedDraftProjection() throws {
        let values = MLXRandom.normal([19, 128], key: MLXRandom.key(7)).asType(.bfloat16)
        let target = QuantizedLinear(weight: values, bias: nil, groupSize: 64, bits: 8)
        let inputs = MLXArray.ones([2, 1, 128], dtype: .bfloat16)
        let before = target(inputs)
        eval(before)
        let draft = try NemoChonkPredictor.makeDraftProjection(target, chunkRows: 8)
        let whole = try NemoChonkPredictor.makeDraftProjection(target)
        #expect(draft.bits == 4)
        #expect(target.bits == 8)
        #expect(arrayEqual(before, target(inputs)).item(Bool.self))
        #expect(arrayEqual(draft(inputs), whole(inputs)).item(Bool.self))
        #expect(arrayEqual(draft.weight, whole.weight).item(Bool.self))
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkPredictor.makeDraftProjection(draft)
        }
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkPredictor.makeDraftProjection(Linear(128, 19))
        }
    }
}

extension NemoMTPTests {
    @Test(arguments: [2, 3, 4, 5], [1536, 3072])
    func sharedQ8Projection(rows: Int, width: Int) throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let w = MLXRandom.normal([1024, width], key: MLXRandom.key(71)).asType(.bfloat16)
        let layer = QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 8)
        let x = MLXRandom.normal([1, rows, width], key: MLXRandom.key(11)).asType(.bfloat16)
        let expected = concatenated(
            (0 ..< rows).map { layer(x[0..., $0 ..< ($0 + 1)].contiguous()) }, axis: 1)
        let shared = try #require(nemoSharedVerificationProjection(layer, x))
        #expect(arrayEqual(expected, shared).item(Bool.self))
        #expect(nemoSharedVerificationProjection(layer, x.asType(.float32)) == nil)
        #expect(nemoSharedVerificationProjection(layer, x[0..., ..<1]) == nil)
        #expect(nemoSharedVerificationProjection(layer, concatenated([x, x], axis: 0)) == nil)
        #expect(nemoSharedVerificationProjection(QuantizedLinear(width, 8, bias: false), x) == nil)
    }
}

extension NemoMTPTests {
    @Test func sharedGDPPartialCommit() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let json = NemoChonkTests.configJSON
            .replacingOccurrences(of: "\"hidden_size\": 128", with: "\"hidden_size\": 256")
            .replacingOccurrences(of: "\"n_qk_heads\": 2", with: "\"n_qk_heads\": 8")
            .replacingOccurrences(of: "\"n_v_heads\": 2", with: "\"n_v_heads\": 8")
        let args = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let layer = withRandomState(MLXRandom.RandomState(seed: 19)) { NemoGDP(args) }
        layer.apply { $0.asType(.bfloat16) }
        quantize(model: layer, groupSize: 64, bits: 8)
        layer.train(false)
        let x = MLXRandom.normal([1, 3, args.hiddenSize], key: MLXRandom.key(9)).asType(.bfloat16)
        try #require(nemoSharedVerificationProjection(layer.qProj, x) != nil)
        let ordered = MambaCache()
        let shared = MambaCache()
        let reference = NemoVerification()
        let candidate = NemoVerification(shareGDPWeights: true)
        let a = layer(x, cache: ordered, verification: reference)
        let b = layer(x, cache: shared, verification: candidate)
        #expect(arrayEqual(a, b).item(Bool.self))
        reference.commit(2, count: 3, cache: [ordered])
        candidate.commit(2, count: 3, cache: [shared])
        #expect(ordered.state.count == 2 && shared.state.count == 2)
        for (left, right) in zip(ordered.state, shared.state) {
            #expect(arrayEqual(left, right).item(Bool.self))
        }
        let next = x[0..., 2 ..< 3]
        #expect(arrayEqual(layer(next, cache: ordered), layer(next, cache: shared)).item(Bool.self))
    }
}

extension NemoMTPTests {
    @Test func draftPeak() {
        let w = MLXArray.ones([32, 256], dtype: .bfloat16)
        let head = QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 8)
        #expect(NemoChonkPredictor.q4DraftPeakBytes(for: head) == 32 * (4 * 36 + 256 * 2))
        #expect(NemoChonkPredictor.q4DraftPeakBytes(for: Linear(256, 32)) == nil)
        let q4 = QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 4)
        #expect(NemoChonkPredictor.q4DraftPeakBytes(for: q4) == nil)
    }
}

extension NemoMTPTests {
    @Test(arguments: [1, 3, 4, 10])
    func balancedPrefill(step: Int) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let prompt = [3, 17, 5, 9, 22, 41, 8, 30, 12, 7]
        var params = GenerateParameters(maxTokens: 24, temperature: 0)
        params.prefill = .init(stepSize: step)
        var ordinary = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), model: target,
            parameters: params)
        let adaptive = try NemoChonkMTPGreedyIterator(
            predictor: NemoChonkPredictor(target: target, head: head), prompts: [prompt],
            policy: .adaptive, sharedVerification: true, promptChunkSize: step)
        for _ in 0 ..< 24 {
            let token = ordinary.next()
            let expected = try #require(token)
            #expect(adaptive.next() == [expected])
        }
    }
}
