// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import MLXVLM
import Testing

@testable import MLXLMCommon

@Suite(.serialized) struct Qwen4SharedPrefixTests {
    private var configurationData: Data {
        let data = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 32"#)
        return Data(data.utf8)
    }

    private func makeModel() throws -> Qwen4ExpModel {
        let model = Qwen4ExpModel(
            try JSONDecoder().decode(
                Qwen4ExpConfiguration.self, from: configurationData))
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        return model
    }

    private func checkpoint(_ model: any LanguageModel, length: Int) throws -> [KVCache] {
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(Int32(10) ..< Int32(length + 10)).reshaped(1, -1), cache: cache))
        return cache
    }

    // Seed a long attention history cheaply. The first real forward fills the
    // recurrent slots and pools complete indexer blocks.
    private func seededAttention(_ model: Qwen4ExpModel, length: Int) throws -> [KVCache] {
        let cache = try model.newCache(parameters: nil)
        let attention = try #require(cache[3] as? CacheList)
        let index = try #require(attention[1] as? Qwen4ExpIndexerKeyCache)
        let kv = MLXArray.zeros([1, 2, length, 64], dtype: .bfloat16)
        _ = attention[0].update(keys: kv, values: kv)
        _ = index.append(MLXArray.zeros([1, length, 32], dtype: .bfloat16), positions: nil)
        return cache
    }

    @Test func servingDefaultsAndScopedOptOut() {
        let defaults = Qwen4ServingOptions()
        #expect(Qwen4ServingOptions.current == defaults)
        #expect(defaults.batchedIndexer)
        #expect(defaults.fastBlockSelection)
        #expect(defaults.gdn)
        #expect(defaults.hyperConnection)
        #expect(defaults.moe)
        #expect(!defaults.rangePrefill)
        #expect(!defaults.groupedPrefill)
        #expect(!defaults.mtpScratch)

        Qwen4ServingOptions.$current.withValue(.disabled) {
            let reference = Qwen4ServingOptions.current
            #expect(!reference.batchedIndexer)
            #expect(!reference.fastBlockSelection)
            #expect(!reference.gdn)
            #expect(!reference.hyperConnection)
            #expect(!reference.moe)
            #expect(!reference.rangePrefill)
            #expect(!reference.groupedPrefill)
            #expect(!reference.mtpScratch)
        }
        #expect(Qwen4ServingOptions.current == defaults)
    }

    @Test(.enabled(if: Device.defaultDevice().deviceType == .gpu))
    func onlyRequestedLongSnapshotsShareByDefault() throws {
        let model = try makeModel()
        let threshold = Qwen4SharedPrefix.recommendedTokenCount

        func run(length: Int, capture: Bool = true, optOut: Bool = false) throws {
            let cache = try seededAttention(model, length: length - 1)

            var iterator = BatchTokenIterator(model: model, maxTokens: 2)
            if optOut { iterator.shareQwen4PromptCaches = false }
            let id = iterator.insert(prompt: [7], cache: cache)
            let share = capture && !optOut && length >= threshold
            var prompts = [BatchRowCacheSnapshot]()
            var finals = [BatchRowCacheSnapshot]()
            while let step = try iterator.next(
                capturingPromptCachesFor: capture ? [id] : [], finalCachesFor: [id])
            {
                for event in step.events {
                    if case .failed(_, let error) = event { throw error }
                }
                prompts += step.promptCaches
                finals += step.caches
            }
            iterator.synchronizeGeneration()
            #expect(prompts.count == (capture ? 1 : 0))
            if let prompt = prompts.first {
                #expect(prompt.processedPositionCount == length)
                #expect(prompt.qwen4Prefix?.tokenCount == (share ? length : nil))
                #expect(prompt.qwen4Continuation == nil)
                let layer = try #require(prompt.snapshot.cache[3] as? CacheList)
                #expect(layer[0] is KVCacheSimple)
            }
            let final = try #require(finals.first)
            let layer = try #require(final.snapshot.cache[3] as? CacheList)
            #expect((layer[0] is Qwen4SplitKV) == share)
        }

        try run(length: threshold)
        try run(length: threshold - 1)
        try run(length: threshold, capture: false)
        try run(length: threshold, optOut: true)
    }

    private final class RecordingSampler: LogitSampler {
        var draws = [MLXArray]()

        func sample(logits: MLXArray) -> MLXArray {
            draws.append(logits)
            return argMax(logits, axis: -1)
        }
    }

    @Test func continuationChecksBothBalancedChunkWidths() throws {
        let model = try makeModel()
        let length = 23
        let root = try #require(
            Qwen4SharedPrefix(cache: checkpoint(model, length: length), tokenCount: length))
        let row = root.makeCache()
        let prefill = PrefillParameters(stepSize: 8)
        // A 21-token suffix runs as 7 + 7 + 6 + 1. Capture only after both sevens.
        func capture(_ processed: Int) -> Qwen4SharedPrefix? {
            Qwen4SharedPrefix.continuation(
                cache: row, start: length, processed: processed, total: 21, prefill: prefill)
        }
        eval(model(MLXArray(Int32(40) ..< Int32(47)).reshaped(1, -1), cache: row))
        #expect(capture(7) == nil)
        eval(model(MLXArray(Int32(47) ..< Int32(54)).reshaped(1, -1), cache: row))
        let saved = try #require(capture(14))
        #expect(saved.tokenCount == length + 14)
        #expect(root.continuationBytes == 0)
        #expect(saved.continuationBytes > 0 && saved.continuationBytes < saved.memoryBytes)
        // Both longer prompts start at width 7. After skipping 14 tokens,
        // the 28-token plan still uses width 7 but the 26-token plan uses 6.
        #expect(saved.canResume(promptTokenCount: length + 28, prefill: prefill))
        #expect(!saved.canResume(promptTokenCount: length + 26, prefill: prefill))
        #expect(saved.canResumeInBatch(promptTokenCount: length + 26, prefill: prefill))
        #expect(!saved.canResumeInBatch(promptTokenCount: length + 24, prefill: prefill))
        #expect(!saved.canResumeInBatch(promptTokenCount: saved.tokenCount, prefill: prefill))
        #expect(
            Qwen4SharedPrefix.remainingChunks(
                cache: saved.makeCache(), total: 12, prefill: prefill) == [0 ..< 7, 7 ..< 11])
        let legacy = PrefillParameters(stepSize: 8, chunking: .remainder)
        #expect(!saved.canResume(promptTokenCount: length + 28, prefill: legacy))
        let layer = try #require(row[3] as? CacheList)
        _ = layer[1].trim(1)
        #expect(capture(14) == nil)
        let restored = try #require(saved.makeCache()[3] as? CacheList)
        #expect(restored[0].offset == length + 14 && restored[1].offset == length + 14)
    }

    @Test(arguments: [false, true])
    func variableTurnsPreserveOriginalForwardBoundaries(vision: Bool) throws {
        let model: any LanguageModel
        if vision {
            let vlm = Qwen4MoE(
                try JSONDecoder().decode(Qwen4MoEConfiguration.self, from: configurationData))
            vlm.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            vlm.train(false)
            model = vlm
        } else {
            model = try makeModel()
        }
        let length = 23
        let root = try #require(
            Qwen4SharedPrefix(cache: checkpoint(model, length: length), tokenCount: length))
        let prefill = PrefillParameters(stepSize: 8)
        func run(_ source: Qwen4SharedPrefix, total: Int, capture: Bool = true)
            throws -> (logits: [Data], saved: Qwen4SharedPrefix?)
        {
            let sampler = RecordingSampler()
            var iterator = BatchTokenIterator(
                model: model, sampler: sampler, maxTokens: 2, prefill: prefill)
            let skipped = source.tokenCount - length
            let prompt = Array((40 + skipped) ..< (40 + total))
            let id = iterator.insert(prompt: prompt, cache: source.makeCache())
            var saved: Qwen4SharedPrefix?
            while let step = try iterator.next(
                capturingPromptCachesFor: capture ? [id] : [], finalCachesFor: [])
            {
                for case .failed(_, let error) in step.events { throw error }
                if let row = step.promptCaches.first { saved = row.qwen4Continuation }
            }
            iterator.synchronizeGeneration()
            try #require(sampler.draws.count == 3)
            return (sampler.draws.map { $0.asData().data }, saved)
        }
        let short = try run(root, total: 4)
        #expect(short.saved == nil)
        let first = try #require(run(root, total: 7).saved)
        #expect(first.tokenCount == length + 7)
        #expect(first.continuationWidth == 7)
        #expect(!first.canResumeInBatch(promptTokenCount: length + 13, prefill: prefill))
        // A 14-token suffix must still end in 6+1, even without a new capture.
        let replay = try run(first, total: 14, capture: false)
        #expect(replay.saved == nil)
        let reference = try run(root, total: 14)
        #expect(replay.logits == reference.logits)
        let second = try #require(run(first, total: 21).saved)
        #expect(second.tokenCount == length + 14)
        // Rebalancing the final 12 would choose 6+5+1. Preserve 7+4+1.
        let resumed = try run(second, total: 26)
        let baseline = try run(root, total: 26)
        #expect(resumed.logits == baseline.logits)
        #expect(resumed.saved?.tokenCount == length + 21)
    }

    @Test func visionModelCapturesTextChunksAndStillRejectsMissingMedia() throws {
        let model = Qwen4MoE(
            try JSONDecoder().decode(Qwen4MoEConfiguration.self, from: configurationData))
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        let root = try #require(
            Qwen4SharedPrefix(cache: checkpoint(model, length: 23), tokenCount: 23))
        var iterator = BatchTokenIterator(model: model, maxTokens: 1, prefill: .init(stepSize: 8))
        let text = iterator.insert(prompt: Array(40 ..< 56), cache: root.makeCache())
        // Token 99 is the fixture's image placeholder.
        let invalid = iterator.insert(prompt: Array(40 ..< 55) + [99], cache: root.makeCache())
        var failures = [Int]()
        var prompts = [BatchRowCacheSnapshot]()
        while let step = try iterator.next(
            capturingPromptCachesFor: [text, invalid], finalCachesFor: [])
        {
            for case .failed(let id, _) in step.events { failures.append(id) }
            prompts += step.promptCaches
        }
        iterator.synchronizeGeneration()
        #expect(failures == [invalid])
        #expect(prompts.map(\.id) == [text])
        let prompt = try #require(prompts.first)
        #expect(prompt.processedPositionCount == 23 + 16)
        #expect(prompt.qwen4Continuation?.tokenCount == 23 + 8)
    }

    @Test(.enabled(if: Device.defaultDevice().deviceType == .gpu))
    func growingPromptReplaysTheFinalBlockWithBitwiseIdenticalLogits() throws {
        let model = try makeModel()
        // The first private pooled block spans both sides of the original split.
        let length = Qwen4SharedPrefix.recommendedTokenCount + 3
        let cache = try seededAttention(model, length: length - 1)
        eval(model(MLXArray([Int32(7)]).reshaped(1, 1), cache: cache))
        let root = try #require(Qwen4SharedPrefix(cache: cache, tokenCount: length))
        let history = Array(100 ..< 1636)

        func run(_ source: Qwen4SharedPrefix, _ suffix: ArraySlice<Int>, share: Bool = true)
            throws -> (snapshot: BatchRowCacheSnapshot, tokens: [Int], logits: [Data])
        {
            let sampler = RecordingSampler()
            var iterator = BatchTokenIterator(model: model, sampler: sampler, maxTokens: 2)
            iterator.shareQwen4PromptCaches = share
            let id = iterator.insert(prompt: Array(suffix), cache: source.makeCache())
            var snapshots = [BatchRowCacheSnapshot]()
            var tokens = [Int]()
            while let step = try iterator.next(capturingPromptCachesFor: [id], finalCachesFor: []) {
                snapshots += step.promptCaches
                for event in step.events {
                    switch event {
                    case .failed(_, let error): throw error
                    case .token(_, let token): tokens.append(token)
                    case .finished, .prefill: break
                    }
                }
            }
            iterator.synchronizeGeneration()
            try #require(snapshots.count == 1 && tokens.count == 2)
            let snapshot = snapshots[0]
            let end = source.tokenCount + suffix.count
            #expect(snapshot.processedPositionCount == end)
            let layer = try #require(snapshot.snapshot.cache[3] as? CacheList)
            #expect(layer[0].offset == end && layer[1].offset == end)
            #expect(sampler.draws.count == tokens.count + 1)
            #expect(sampler.draws.allSatisfy { $0.shape == [1, model.vocabularySize] })
            return (snapshot, tokens, sampler.draws.map { $0.asData().data })
        }

        // A 1,024-token suffix runs as 512 + 511 + 1. Only the first
        // forward is also a complete step in the next turn's 1,536-token suffix.
        let first = try run(root, history.prefix(1024))
        let saved = try #require(first.snapshot.qwen4Continuation)
        let prefill = PrefillParameters()
        #expect(saved.tokenCount == length + 512)
        #expect(saved.rootTokenCount == length)
        #expect(saved.canResume(promptTokenCount: length + 1536, prefill: prefill))
        // A retry would feed the remaining 512 tokens whole. A ragged turn
        // would start with a different balanced chunk size.
        #expect(!saved.canResume(promptTokenCount: length + 1024, prefill: prefill))
        #expect(!saved.canResume(promptTokenCount: length + 1500, prefill: prefill))
        let smaller = PrefillParameters(stepSize: 256)
        #expect(!saved.canResume(promptTokenCount: length + 1536, prefill: smaller))

        // An ordinary end-of-prompt snapshot has an aligned offset, but
        // includes the 511+1 terminal split. It cannot seed another capture.
        let ordinary = first.snapshot.snapshot.cache
        eval(model(MLXArray(history.suffix(512).map(Int32.init)).reshaped(1, -1), cache: ordinary))
        #expect(
            Qwen4SharedPrefix.continuation(
                cache: ordinary, start: length + 1024, processed: 512, total: 1024, prefill: prefill
            ) == nil)

        let reference = try run(root, history[...], share: false)
        #expect(reference.snapshot.qwen4Continuation == nil)
        let resumed = try run(saved, history.dropFirst(512))
        #expect(resumed.tokens == reference.tokens)
        #expect(resumed.logits == reference.logits)
        let next = try #require(resumed.snapshot.qwen4Continuation)
        #expect(next.tokenCount == length + 1024)
        #expect(next.rootTokenCount == length)

        let original = try #require((root.makeCache()[3] as? CacheList)?[0] as? Qwen4SplitKV)
        for (prefix, count) in [(saved, 512), (next, 1024)] {
            let layer = try #require(prefix.makeCache()[3] as? CacheList)
            let kv = try #require(layer[0] as? Qwen4SplitKV)
            let index = try #require(layer[1] as? Qwen4ExpIndexerKeyCache)
            #expect(kv.prefix?.identity === original.prefix?.identity)
            #expect(kv.tail.offset == count)
            #expect(kv.offset == prefix.tokenCount && index.offset == prefix.tokenCount)
            #expect(index.sharedPrefixLength == length)
            let blocks = index.pooledSegments(ratio: 4) { raw, _, _ in
                Issue.record("A resumed checkpoint discarded completed indexer blocks")
                return raw.reshaped(1, -1, 4, 32).mean(axis: 2)
            }
            #expect(blocks.map { $0.dim(1) } == [length / 4, count / 4])
            #expect(blocks.map(\.dtype) == [.float32, .bfloat16])
        }
        #expect(original.tail.offset == 0)
    }

    @Test func continuationMatchesTheOriginalAndCannotMutateItsPeers() throws {
        let model = try makeModel()
        for length in [7, 11, 17, 260] {
            let original = try checkpoint(model, length: length)
            #expect(Qwen4SharedPrefix(cache: original, tokenCount: length + 1) == nil)
            let prefix = try #require(Qwen4SharedPrefix(cache: original, tokenCount: length))
            let a = prefix.makeCache()
            let b = prefix.makeCache()
            let aLayer = try #require((a[3] as? CacheList)?[0] as? Qwen4SplitKV)
            let bLayer = try #require((b[3] as? CacheList)?[0] as? Qwen4SplitKV)
            let prompt = try #require(bLayer.currentKeyValues())
            let expected = original.map { $0.copy() }
            for tokens: [Int32] in [[32, 33, 34, 35], [37], [38]] {
                let input = MLXArray(tokens).reshaped(1, -1)
                let stock = model(input, cache: expected)
                let shared = model(input, cache: a)
                #expect(arrayEqual(stock, shared).item(Bool.self))
            }
            #expect(aLayer.tail.offset == 6)
            #expect(bLayer.offset == length)
            #expect(bLayer.tail.innerState().isEmpty)
            let source = try #require((original[3] as? CacheList)?[0] as? KVCacheSimple)
            let before = prompt.keys.asData().data
            source.trim(length)
            let replacement = MLXArray.zeros(prompt.keys.shape, dtype: .bfloat16)
            _ = source.update(keys: replacement, values: replacement)
            eval(source)
            let current = try #require(bLayer.currentKeyValues())
            #expect(current.keys.asData().data == before)
            for policy: KVCacheEvaluationPolicy in [.allState, .attentionDependencies] {
                let arrays = policy.evaluationState(for: [a[3]])
                #expect(!arrays.contains { $0.ndim == 4 && $0.dim(2) == length + 6 })
            }
        }
    }

    @Test func trimAndExportKeepAttentionAndIndexerInSync() throws {
        let model = try makeModel()
        let cache = try checkpoint(model, length: 19)
        let prefix = try #require(Qwen4SharedPrefix(cache: cache, tokenCount: 19))
        let first = prefix.makeCache()
        eval(model(MLXArray([Int32(77), 78]).reshaped(1, -1), cache: first))
        let layer = try #require(first[3] as? CacheList)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-split-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: first)
        let (loaded, _) = try loadPromptCache(url: url)
        let restored = try #require(loaded[3] as? CacheList)
        let token = MLXArray([Int32(35)]).reshaped(1, 1)
        let reference = model(token, cache: first.map { $0.copy() })
        #expect(
            arrayEqual(model(token, cache: loaded.map { $0.copy() }), reference).item(Bool.self))
        #expect(restored[0] is KVCacheSimple)
        #expect(restored[0].offset == 21 && restored[1].offset == 21)
        #expect(layer.trim(4) == 4)
        #expect(layer[0].offset == 17 && layer[1].offset == 17)
        let batch = try #require(try mergeCaches([layer, prefix.makeCache()[3]]) as? CacheList)
        #expect(batch.trim(20) == 17)
        for i in 0 ..< 2 {
            let row = try #require(batch.extract(i) as? CacheList)
            #expect(row[0].offset == i * 2 && row[1].offset == i * 2)
        }
        #expect((prefix.makeCache()[3] as? CacheList)?[0].offset == 19)
    }

    @Test func packedTailsSurviveReorderAndIndependentPrefixesStaySeparate() throws {
        let model = try makeModel()
        let a = try #require(
            Qwen4SharedPrefix(cache: checkpoint(model, length: 15), tokenCount: 15))
        let other = try model.newCache(parameters: nil)
        eval(model(MLXArray(Int32(51) ..< Int32(66)).reshaped(1, -1), cache: other))
        let b = try #require(Qwen4SharedPrefix(cache: other, tokenCount: 15))
        let readers = [a.makeCache(), a.makeCache(), b.makeCache()]
        for (i, cache) in readers.enumerated() {
            eval(model(MLXArray(Int32(42) ..< Int32(43 + i)).reshaped(1, -1), cache: cache))
        }
        let layers = try readers.map { try #require($0[3] as? CacheList) }
        let batch = try #require(try mergeCaches(Array(layers.prefix(2))) as? CacheList)
        let kv = try #require(batch[0] as? Qwen4SplitBatch)
        let packed = try #require(kv.commonPrefixBatch())
        #expect(packed.tails.leftPadding.asArray(Int.self) == [1, 0])
        batch.filter(batchIndices: MLXArray([Int32(1), 0, 1]))
        let distinct = try mergeCaches([layers[2]])
        try batch.validateExtension(other: distinct)
        batch.extend(other: distinct)
        #expect(kv.commonPrefixBatch() == nil)
        for (i, source) in [1, 0, 1, 2].enumerated() {
            let restored = try #require(batch.extract(i) as? CacheList)
            #expect(restored[0].offset == 16 + source)
            #expect(restored[0].offset == restored[1].offset)
            for (actual, expected) in zip(restored.state, layers[source].state) {
                #expect(arrayEqual(actual, expected).item(Bool.self))
            }
        }
        batch.filter(batchIndices: MLXArray([Int32(0), 1]))
        #expect(kv.commonPrefixBatch() != nil)
        batch.filter(batchIndices: MLXArray([Int32]()))
        #expect(kv.commonPrefixBatch() == nil)
        #expect(kv.offset == 0 && batch[1].offset == 0)
        #expect(batch.innerState().isEmpty)
    }

    @Test func mixedRowsJoinAndLeaveInEitherOrder() throws {
        let model = try makeModel()
        let cache = try checkpoint(model, length: 21)
        let prefix = try #require(Qwen4SharedPrefix(cache: cache, tokenCount: 21))
        func tokens(shared: Bool, warmFirst: Bool) throws -> [[Int]] {
            var iterator = BatchTokenIterator(model: model, maxTokens: 9)
            var rows = [[Int]](repeating: [], count: 3)
            var order = [Int: Int]()
            for i in (warmFirst ? [0, 1, 2] : [1, 0, 2]) {
                let seed: [KVCache]? = i == 1 ? nil : (shared ? prefix.makeCache() : cache)
                let id = iterator.insert(prompt: [60 + i, 77, 90], maxTokens: 6 + i, cache: seed)
                order[id] = i
            }
            while let events = try iterator.next() {
                for event in events {
                    switch event {
                    case .failed(_, let error): throw error
                    case .token(let id, let token): rows[order[id]!].append(token)
                    case .finished, .prefill: break
                    }
                }
            }
            iterator.synchronizeGeneration()
            #expect(rows.map(\.count) == [6, 7, 8])
            return rows
        }
        for warmFirst in [true, false] {
            let stock = try tokens(shared: false, warmFirst: warmFirst)
            let shared = try tokens(shared: true, warmFirst: warmFirst)
            #expect(shared == stock)
        }
    }

    @Test func cancelledReaderLeavesReusableCheckpoint() throws {
        let model = try makeModel()
        let cache = try checkpoint(model, length: 29)
        let prefix = try #require(Qwen4SharedPrefix(cache: cache, tokenCount: 29))
        var iterator = BatchTokenIterator(model: model)
        let id = iterator.insert(prompt: [104, 105], cache: prefix.makeCache())
        _ = try iterator.next()
        _ = try iterator.next()
        let cancelled = try #require(iterator.remove([id], capturingFinalCachesFor: [id]).first)
        let kv = try #require((cancelled.snapshot.cache[3] as? CacheList)?[0] as? Qwen4SplitKV)
        #expect(kv.offset == 32)
        #expect(kv.tail.offset == 3)
        #expect(iterator.ids.isEmpty)
        iterator.synchronizeGeneration()
        let input = MLXArray([Int32(112)]).reshaped(1, 1)
        let expected = model(input, cache: cache)
        let actual = model(input, cache: prefix.makeCache())
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }
}
