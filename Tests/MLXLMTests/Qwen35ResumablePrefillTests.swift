import MLX
import MLXNN
import MLXVLM
import Synchronization
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen35ResumablePrefillTests {
    private let prefill = PrefillParameters(stepSize: 8)

    private func run(_ qwen: Qwen35, resumed: Bool, cancel: Bool = false) throws {
        let a = Array(10 ... 15)
        let b = Array(30 ... 62)
        let expectedA = try batchGenerate(
            model: qwen, prompts: [a], maxTokens: 15, prefill: prefill)[0]
        let expectedB = try batchGenerate(
            model: qwen, prompts: [b], maxTokens: 6, prefill: prefill)[0]
        let progress = Mutex<[Int]>([])
        var configured = PrefillParameters(
            stepSize: 8,
            progress: { done, total in
                if total == b.count { progress.withLock { $0.append(done) } }
            })
        configured.interleaveQwen35Text = resumed
        var firstStep: [Int]?
        var iterator = BatchTokenIterator(
            model: qwen, prefill: configured, cacheEvaluationPolicy: .attentionDependencies)
        defer { iterator.synchronizeGeneration() }
        let peer = iterator.insert(prompt: a, maxTokens: 15)
        var tokens = [Int: [Int]]()
        var steps = [Int]()
        var peerCounts = [Int]()
        var waiting: Int?
        var removed: Int?
        for _ in 0 ..< 64 {
            if tokens[peer]?.count == 2 && waiting == nil {
                waiting = iterator.insert(prompt: b, maxTokens: 6)
            }
            guard let events = try iterator.next() else { break }
            if firstStep == nil && waiting != nil {
                firstStep = progress.withLock { $0 }
            }
            for event in events {
                switch event {
                case .failed(_, let error): throw error
                case .finished: break
                case .token(let id, let token):
                    tokens[id, default: []].append(token)
                    iterator.recordEmittedToken(id: id, token: token)
                case .prefill(let id, let processed, let total):
                    if id == waiting {
                        #expect(total == b.count)
                        steps.append(processed)
                        peerCounts.append(tokens[peer]?.count ?? 0)
                    }
                }
            }
            if cancel && steps.count == 1 && removed == nil {
                let id = try #require(waiting)
                iterator.remove([id])
                removed = id
                waiting = iterator.insert(prompt: b, maxTokens: 6)
                steps.removeAll()
                peerCounts.removeAll()
            }
        }
        let last = try #require(waiting)
        #expect(firstStep == (resumed ? [8] : [8, 16, 24, 32, 33]))
        #expect(iterator.ids.isEmpty)
        #expect(tokens[peer] == expectedA)
        #expect(tokens[last] == expectedB)
        #expect(steps == (resumed ? [8, 16, 24, 32, 33] : []))
        let counts = cancel ? [4, 5, 6, 7, 8] : [3, 4, 5, 6, 7]
        #expect(peerCounts == (resumed ? counts : []))
        if cancel {
            let id = try #require(removed)
            #expect(tokens[id] == nil)
        }
    }

    @Test func staggered() throws {
        try withRandomState(MLXRandom.RandomState(seed: 19)) {
            let model = try Qwen35ContinuationTests.makeModel()
            try run(model, resumed: false)
            try run(model, resumed: true)
            try run(model, resumed: true, cancel: true)
        }
    }

    @Test(arguments: [false, true]) func logitsAcrossChunkBoundaries(quantized: Bool) throws {
        let qwen = try Qwen35ContinuationTests.makeModel()
        if quantized {
            quantize(model: qwen, groupSize: 32, bits: 4)
            qwen.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            eval(qwen)
        }
        let helper = ContinuationAssertions(imageTokenId: 500, visionStartTokenId: 502)
        for policy in [PrefillParameters.Chunking.balanced, .remainder, .unchunked] {
            let parameters = PrefillParameters(stepSize: 8, chunking: policy)
            for n in [1, 8, 9, 16, 17, 32, 33, 34] {
                let tokens = helper.textTokens(n)
                let prompt = LMInput.Text(tokens: tokens[0])
                let referenceCache = try qwen.newCache(parameters: nil)
                let (ref, state) = try helper.lastLogits(
                    qwen.prepare(
                        LMInput(text: prompt), cache: referenceCache, state: nil,
                        prefill: parameters))
                let cache = try qwen.newCache(parameters: nil)
                let plan = try qwen.batchTextPrefill(prompt, prefill: parameters)
                let tail = (plan.chunks.last?.upperBound ?? 0) ..< n
                var resumed: LMOutput?
                for range in plan.chunks + [tail] {
                    resumed = plan.forward(range, cache)
                    eval(cache)
                }
                let actual = try #require(resumed)
                let diff = helper.maxAbsDiff(ref, actual.logits[0..., -1, 0...])
                #expect(diff <= MatmulPrecision.splitTolerance)
                let next = LMInput.Text(tokens: MLXArray([Int32(91)])[.newAxis])
                let a = qwen(next, cache: referenceCache, state: state)
                let b = qwen(next, cache: cache, state: actual.state)
                let nextDiff = helper.maxAbsDiff(a.logits, b.logits)
                #expect(nextDiff <= MatmulPrecision.splitTolerance)
            }
        }
    }

    @Test(arguments: [false, true])
    func refill(quantized: Bool) throws {
        let model = try Qwen35ContinuationTests.makeModel()
        if quantized {
            quantize(model: model, groupSize: 32, bits: 4)
            model.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            eval(model)
        }
        var settings = prefill
        settings.interleaveQwen35Text = true
        let prompts = (0 ..< 5).map { row in
            (0 ..< 33).map { position in (position * 13 + 7 + row * 11) % 480 }
        }
        let limits = [24, 36, 36, 36, 6]
        let expected = try prompts.enumerated().map { row, prompt in
            try batchGenerate(
                model: model, prompts: [prompt], maxTokens: limits[row], prefill: prefill)[0]
        }
        var iterator = BatchTokenIterator(
            model: model, prefill: settings, cacheEvaluationPolicy: .attentionDependencies)
        defer { iterator.synchronizeGeneration() }
        var output = [Int: [Int]]()
        var ids = [Int]()
        var activeCounts = [[Int]]()
        var refillSteps = [Int]()
        var retired = false
        for _ in 0 ..< 100 {
            if ids.isEmpty || (ids.count < 4 && output[ids[ids.count - 1]]?.count == 1)
                || (ids.count == 4 && retired)
            {
                let index = ids.count
                ids.append(
                    iterator.insert(prompt: prompts[index], maxTokens: limits[index]))
            }
            guard let events = try iterator.next() else { break }
            var emitted = [Int]()
            for event in events {
                switch event {
                case .failed(_, let error): throw error
                case .finished(let id, _, _):
                    if id == ids[0] { retired = true }
                case .token(let id, let token):
                    output[id, default: []].append(token)
                    emitted.append(id)
                    iterator.recordEmittedToken(id: id, token: token)
                case .prefill(let id, let done, _):
                    if ids.count == 5 && id == ids[4] {
                        #expect(emitted == Array(ids[1 ... 3]))
                        refillSteps.append(done)
                    }
                }
            }
            if emitted.count == 4 && emitted != activeCounts.last { activeCounts.append(emitted) }
        }
        try #require(ids.count == 5)
        #expect(iterator.ids.isEmpty)
        #expect(activeCounts == [Array(ids[0 ... 3]), Array(ids[1 ... 4])])
        #expect(refillSteps == [8, 16, 24, 32, 33])
        let actual = ids.map { output[$0] ?? [] }
        #expect(actual.map(\.count) == limits)
        #expect(actual == expected)
    }

    @Test func ordinaryRowsAndMixedQueue() throws {
        let model = try Qwen35ContinuationTests.makeModel()
        var settings = prefill
        settings.interleaveQwen35Text = true
        let ids = Array(1 ... 17)
        var batch = BatchTokenIterator(model: model, maxTokens: 4, prefill: settings)
        defer { batch.synchronizeGeneration() }
        let short = batch.insert(prompt: Array(ids.prefix(8)))
        let long = batch.insert(prompt: ids)
        let first = try #require(try batch.next())
        #expect(first.map(\.id) == [short])
        #expect(batch.pendingIDs == [long])
        let next = try #require(try batch.next())
        #expect(next.map(\.id) == [short, long])
        guard case .prefill(_, 8, 17) = next.last else {
            Issue.record("Expected a single chunk of the queued prompt")
            return
        }
        while let events = try batch.next() {
            for case .failed(_, let error) in events { throw error }
        }
    }

    @Test func cadenceResetsAfterOrdinaryDecoding() throws {
        let model = try Qwen35ContinuationTests.makeModel()
        var settings = prefill
        settings.interleaveQwen35Text = true
        settings.decodeStepsPerChunk = 3
        var batch = BatchTokenIterator(model: model, maxTokens: 20, prefill: settings)
        defer { batch.synchronizeGeneration() }
        let prompt = Array(1 ... 17)
        let first = batch.insert(prompt: prompt)
        for _ in 0 ..< 3 {
            let events = try #require(try batch.next())
            #expect(events.map(\.id) == [first])
        }
        let token = try #require(try batch.next())
        guard case .token = token.first else {
            Issue.record("Expected ordinary decoding after the first admission")
            return
        }
        let second = batch.insert(prompt: prompt)
        for step in 0 ... 6 {
            let events = try #require(try batch.next())
            #expect(events.map(\.id) == (step % 3 == 0 ? [first, second] : [first]))
        }
        #expect(batch.ids == [first, second])
        batch.remove(batch.ids)
    }

    @Test func excludedInputsKeepWholePromptAdmission() throws {
        let model = try Qwen35ContinuationTests.makeModel()
        let ids = Array(1 ... 17)
        for mode in ["input", "cache", "dynamic", "unchunked"] {
            var settings = prefill
            settings.interleaveQwen35Text = true
            if mode == "unchunked" { settings.chunking = .unchunked }
            var batch = BatchTokenIterator(model: model, maxTokens: 2, prefill: settings)
            defer { batch.synchronizeGeneration() }
            if mode == "dynamic" { batch.prefillStepSize = { 8 } }
            if mode == "input" {
                batch.insert(input: LMInput(tokens: MLXArray(ids.map(Int32.init))))
            } else {
                let cache = mode == "cache" ? try model.newCache(parameters: nil) : nil
                batch.insert(prompt: ids, cache: cache)
            }
            let events = try #require(try batch.next())
            guard case .token = events.first else {
                Issue.record("Unexpected admission in \(mode)")
                continue
            }
            #expect(batch.pendingIDs.isEmpty)
            batch.remove(batch.ids)
        }
    }
}
