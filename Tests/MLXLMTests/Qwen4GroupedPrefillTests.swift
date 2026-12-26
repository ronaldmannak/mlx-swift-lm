// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import Synchronization
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .enabled(if: Qwen4ExpSparseAttention.defaultVariant != nil))
struct Qwen4GroupedPrefillTests {
    private func fixture() throws -> (Qwen4ExpModel, Qwen4SharedPrefix) {
        let text = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 32"#)
            .replacingOccurrences(of: #""vocab_size": 10000"#, with: #""vocab_size": 256"#)
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(text.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 23)) { Qwen4ExpModel(config) }
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(Int32(10) ..< Int32(33)).reshaped(1, -1), cache: cache))
        return (model, try #require(Qwen4SharedPrefix(cache: cache, tokenCount: 23)))
    }

    private func grouped<T>(_ body: () throws -> T) rethrows -> T {
        var options = Qwen4ServingOptions()
        options.groupedPrefill = true
        return try Qwen4ServingOptions.$current.withValue(options, operation: body)
    }

    @Test func raggedRowsReportAndCaptureOnlyRealPositions() throws {
        let (model, prefix) = try fixture()
        let prompts = [[41, 42, 43], [52, 53, 54, 55], [61, 62, 63, 64, 65]]
        func run(_ enabled: Bool) throws -> [[Int]] {
            let prefixes = Mutex<[Int]>([])
            let progress = Mutex<[Int]>([])
            let prefill = PrefillParameters(
                progress: { done, _ in progress.withLock { $0.append(done) } },
                prefix: { n in prefixes.withLock { $0.append(n) } })
            var iterator = BatchTokenIterator(model: model, maxTokens: 4, prefill: prefill)
            let ids = iterator.insert(
                prompts: prompts, caches: prompts.map { _ in prefix.makeCache() })
            var tokens = [[Int]](repeating: [], count: 3)
            var captured = [Int]()
            while let step = try iterator.next(
                capturingPromptCachesFor: Set(ids), finalCachesFor: Set(ids))
            {
                for item in step.promptCaches {
                    let expected = 23 + prompts[item.id].count
                    #expect(item.processedPositionCount == expected)
                    let layer = try #require(item.snapshot.cache[3] as? CacheList)
                    #expect(layer[0].offset == expected)
                    #expect(layer[1].offset == expected)
                    captured.append(item.id)
                }
                for item in step.caches {
                    let expected = 23 + prompts[item.id].count + 4
                    #expect(item.processedPositionCount == expected)
                    let layer = try #require(item.snapshot.cache[3] as? CacheList)
                    #expect(layer[0].offset == expected)
                    #expect(layer[1].offset == expected)
                }
                for event in step.events {
                    switch event {
                    case .token(let id, let token): tokens[id].append(token)
                    case .failed(_, let error): throw error
                    case .finished, .prefill: break
                    }
                }
            }
            iterator.synchronizeGeneration()
            #expect(captured == ids)
            #expect(progress.withLock { $0 } == [3, 4, 5])
            #expect(prefixes.withLock { $0 } == [23, 23, 23])
            #expect(iterator.qwen4GroupedPrefillRows == (enabled ? 3 : 0))
            #expect(tokens.map(\.count) == [4, 4, 4])
            return tokens
        }
        let serial = try run(false)
        let shared = try grouped { try run(true) }
        #expect(shared == serial)
    }

    @Test func boundsLargeGroupsAndKeepsIndependentPrefixesSeparate() throws {
        let (model, prefix) = try fixture()
        let key = try #require(
            Qwen4PrefillGroup.Key(cache: prefix.makeCache(), length: 128, model: model))
        var group = Qwen4PrefillGroup()
        for _ in 0 ..< 65 { _ = group.append(128, key: key) }
        #expect(group.count == 64)
        var long = Qwen4PrefillGroup()
        let longer = try #require(
            Qwen4PrefillGroup.Key(cache: prefix.makeCache(), length: 2048, model: model))
        for _ in 0 ..< 5 { _ = long.append(2048, key: longer) }
        #expect(long.count == 4)

        let (_, other) = try fixture()
        let different = try #require(
            Qwen4PrefillGroup.Key(cache: other.makeCache(), length: 128, model: model))
        var mixed = Qwen4PrefillGroup()
        _ = mixed.append(128, key: key)
        _ = mixed.append(128, key: different)
        _ = mixed.append(2048, key: longer)
        #expect(mixed.count == 1)
    }

    @Test func sixtyFourReadersPrefillTogetherButJoinAtOrdinaryCadence() throws {
        let (model, prefix) = try fixture()
        try grouped {
            var iterator = BatchTokenIterator(model: model, maxTokens: 1)
            let prompts = (0 ..< 65).map { [40 + $0] }
            let ids = iterator.insert(
                prompts: prompts, caches: prompts.map { _ in prefix.makeCache() })
            for i in ids.indices {
                let step = try #require(try iterator.next())
                let completed = step.compactMap { event -> Int? in
                    if case .finished(let id, _, _) = event { return id }
                    return nil
                }
                #expect(completed == (i == 0 ? [] : [ids[i - 1]]))
                #expect(iterator.qwen4GroupedPrefillRows == 64)
                #expect(iterator.pendingIDs == Array(ids.dropFirst(i + 1)))
                #expect(iterator.ids == Array(ids[i...]))
            }
            let last = try #require(try iterator.next())
            #expect(Set(last.map(\.id)) == Set([ids[64]]))
            #expect(iterator.ids.isEmpty)
            iterator.synchronizeGeneration()
        }
    }

    @Test func removalAndLateCaptureWorkForPreparedRows() throws {
        let (model, prefix) = try fixture()
        try grouped {
            var iterator = BatchTokenIterator(model: model, maxTokens: 2)
            let prompts = [[31, 32, 33], [41], [51, 52], [62, 63, 64, 65]]
            let ids = iterator.insert(
                prompts: prompts, caches: prompts.map { _ in prefix.makeCache() })
            let first = try #require(try iterator.next())
            #expect(first.map(\.id) == [ids[0]])
            #expect(iterator.qwen4GroupedPrefillRows == 4)
            let removed = iterator.remove([ids[1]], capturingFinalCachesFor: [ids[1]])
            #expect(removed.isEmpty)
            let step = try #require(
                try iterator.next(
                    capturingPromptCachesFor: [ids[2]], finalCachesFor: []))
            #expect(step.promptCaches.map(\.id) == [ids[2]])
            #expect(step.promptCaches.first?.processedPositionCount == 25)
            #expect(iterator.ids == [ids[0], ids[2], ids[3]])
            #expect(iterator.pendingIDs == [ids[3]])
            iterator.remove(ids)
            iterator.synchronizeGeneration()
        }
    }

    @Test func admissionKeepsLongColdPromptsResumable() throws {
        let (model, _) = try fixture()
        try grouped {
            var iterator = BatchTokenIterator(
                model: model, maxTokens: 1, prefill: .init(stepSize: 8))
            var checks = 0
            iterator.qwen4PrefillAdmission = { _, _ in
                checks += 1
                return true
            }
            let id = iterator.insert(prompt: Array(1 ... 25))
            for count in [8, 16, 24, 25] {
                let step = try #require(try iterator.next())
                guard case .prefill(let row, let processed, 25) = step.first else {
                    Issue.record("Expected a single prompt chunk")
                    return
                }
                #expect(row == id && processed == count)
            }
            #expect(checks == 1)
            iterator.remove([id])
            iterator.synchronizeGeneration()
        }
    }

    @Test func dynamicBudgetControlsWavesAndContinuationBoundaries() throws {
        let (model, prefix) = try fixture()
        try grouped {
            let progress = Mutex<[Int]>([])
            var iterator = BatchTokenIterator(
                model: model, maxTokens: 1,
                prefill: .init(
                    stepSize: 8, progress: { done, _ in progress.withLock { $0.append(done) } }))
            iterator.prefillStepSize = { 4 }
            let prompts = (0 ..< 3).map { row in Array((40 + row) ..< (47 + row)) }
            let ids = iterator.insert(
                prompts: prompts, caches: prompts.map { _ in prefix.makeCache() })
            var captured = [Int]()
            while let step = try iterator.next(
                capturingPromptCachesFor: Set(ids), finalCachesFor: [])
            {
                for case .failed(_, let error) in step.events { throw error }
                for snapshot in step.promptCaches {
                    let saved = try #require(snapshot.qwen4Continuation)
                    #expect(saved.tokenCount == 23 + 6)
                    #expect(saved.continuationWidth == 3)
                    #expect(
                        !saved.canResumeInBatch(
                            promptTokenCount: 23 + 15, prefill: .init(stepSize: 8)))
                    captured.append(snapshot.id)
                }
            }
            iterator.synchronizeGeneration()
            #expect(captured == ids)
            #expect(progress.withLock { $0 } == [3, 6, 7, 3, 6, 7, 3, 6, 7])
        }
    }

    @Test func defaultDoesNotGroupOrUseTheAdmissionCallback() throws {
        let (model, prefix) = try fixture()
        var iterator = BatchTokenIterator(model: model, maxTokens: 1)
        iterator.qwen4PrefillAdmission = { _, _ in false }
        let prompts = [[41], [42], [43]]
        let ids = iterator.insert(
            prompts: prompts, caches: prompts.map { _ in prefix.makeCache() })
        let first = try #require(try iterator.next())
        guard case .prefill(let id, 1, 1) = first.first else {
            Issue.record("Default Qwen4 admission should prefill one row")
            return
        }
        #expect(id == ids[0])
        #expect(iterator.pendingIDs == Array(ids.dropFirst()))
        #expect(iterator.qwen4GroupedPrefillRows == 0)
        iterator.remove(ids)
        iterator.synchronizeGeneration()
    }

    @Test func memoryHoldsRetryWithoutBlockingSmallerPeersOrBreakingCancellation() throws {
        let (model, prefix) = try fixture()
        try grouped {
            var iterator = BatchTokenIterator(model: model, maxTokens: 1)
            let prompts = [[41], [42], [43], [44], [45]]
            let ids = iterator.insert(
                prompts: prompts, caches: prompts.map { _ in prefix.makeCache() })
            iterator.qwen4PrefillAdmission = { id, peers in
                ![ids[1], ids[3]].contains(id) || peers.isEmpty
            }
            let first = try #require(try iterator.next())
            #expect(first.map(\.id) == [ids[0]])
            #expect(iterator.qwen4GroupedPrefillRows == 3)
            #expect(iterator.pendingIDs == [ids[2], ids[4], ids[1], ids[3]])
            iterator.remove([ids[3]])
            var joined = [Int]()
            while let step = try iterator.next() {
                for event in step {
                    if case .prefill(let id, _, _) = event { joined.append(id) }
                    if case .failed(_, let error) = event { throw error }
                }
            }
            #expect(joined == [ids[2], ids[4], ids[1]])
            #expect(iterator.ids.isEmpty)
            iterator.qwen4PrefillAdmission = { _, _ in false }
            let rejected = iterator.insert(prompt: [46], cache: prefix.makeCache())
            let failure = try #require(try iterator.next())
            guard case .failed(let id, _) = failure.first else {
                Issue.record("A request too large to run alone must terminate")
                return
            }
            #expect(id == rejected)
            #expect(iterator.ids.isEmpty)
            iterator.synchronizeGeneration()
        }
    }
}
