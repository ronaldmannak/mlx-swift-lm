// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import Testing

@testable import MLXLMCommon

@Suite(.serialized) struct Qwen4SharedPrefixTests {
    private func makeModel() throws -> Qwen4ExpModel {
        let data = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 32"#)
        let model = Qwen4ExpModel(
            try JSONDecoder().decode(
                Qwen4ExpConfiguration.self, from: Data(data.utf8)))
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        return model
    }

    private func checkpoint(_ model: Qwen4ExpModel, length: Int) throws -> [KVCache] {
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(Int32(10) ..< Int32(length + 10)).reshaped(1, -1), cache: cache))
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
            // Seed the attention history without a full prompt pass.
            let cache = try model.newCache(parameters: nil)
            let attention = try #require(cache[3] as? CacheList)
            let index = try #require(attention[1] as? Qwen4ExpIndexerKeyCache)
            let kv = MLXArray.zeros([1, 2, length - 1, 64], dtype: .bfloat16)
            _ = attention[0].update(keys: kv, values: kv)
            _ = index.append(
                MLXArray.zeros([1, length - 1, 32], dtype: .bfloat16), positions: nil)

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
