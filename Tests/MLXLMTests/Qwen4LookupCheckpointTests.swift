// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import Testing

@testable import MLXLMCommon

struct Qwen4LookupCheckpointTests {
    private typealias Checkpoint = Qwen4LookupCheckpoint

    @Test(arguments: [false, true])
    func restoresAllDecodeSlots(recurrent: Bool) throws {
        let cache = recurrent ? Qwen4RecurrentCache(size: 4) : ArraysCache(size: 4)
        let original: [Int32?] = [0, 1, recurrent ? 2 : nil, 3]
        for (slot, value) in original.enumerated() { cache[slot] = value.map { MLXArray([$0]) } }
        let checkpoint = try #require(Checkpoint(cache, positions: 1))
        for slot in 0 ..< 4 { cache[slot] = MLXArray([Int32(10 + slot)]) }
        checkpoint.restore()
        try #require(cache.slotCount == 4)
        for slot in 0 ..< 4 { #expect(cache[slot]?.item(Int32.self) == original[slot]) }
    }

    @Test func rejectedVerifierCanStageAnotherBlock() throws {
        let live = Qwen4RecurrentCache(size: 4)
        live.state = (0 ..< 4).map { MLXArray([Int32($0)]) }
        let staged = Qwen4VerificationCache(live: live)
        let checkpoint = try #require(Checkpoint(staged, positions: 3))
        let rejected = MLXArray([Int32(99)])
        staged.state = Array(repeating: rejected, count: 4)
        staged.width = 3
        staged.convolution = rejected
        staged.recurrent = { _ in rejected }
        staged.ple = rejected
        staged.history = rejected
        #expect(!Checkpoint.supports(staged, positions: 3))

        checkpoint.restore()
        #expect(staged.width == 0)
        #expect(staged.convolution == nil)
        #expect(staged.recurrent == nil)
        #expect(staged.ple == nil)
        #expect(staged.history == nil)
        #expect(staged.state.map { $0.item(Int32.self) } == [0, 1, 2, 3])
        #expect(live.state.map { $0.item(Int32.self) } == [0, 1, 2, 3])
        #expect(Checkpoint.supports(staged, positions: 3))
    }

    @Test(arguments: [(1, false), (1, true), (3, false), (8, false)])
    func trimsAttentionAndRecomputesTheLastIndexerBlock(positions: Int, batched: Bool) throws {
        let dense: KVCache
        let indexer: Qwen4ExpIndexerKeyCache
        let pair: CacheList
        if batched {
            dense = BatchKVCache(leftPadding: [0])
            let batch = try #require(
                try mergeCaches([Qwen4ExpIndexerKeyCache()]) as? Qwen4ExpBatchIndexerKeyCache)
            indexer = batch.rows[0]
            pair = CacheList(dense, batch)
        } else {
            dense = KVCacheSimple()
            indexer = Qwen4ExpIndexerKeyCache()
            pair = CacheList(dense, indexer)
        }
        func append(_ values: [Int32]) {
            let rows = MLXArray(values)
            let keys = rows.reshaped(1, 1, -1, 1)
            _ = dense.update(keys: keys, values: keys + 10)
            _ = indexer.append(rows.reshaped(1, -1, 1), positions: nil)
        }
        func firstBlock() -> Int32 {
            let pooled = indexer.pooledBlocks(ratio: 4) { keys, _, _ in
                keys.reshaped(1, -1, 4, 1).sum(axis: 2)
            }
            return pooled[0, 0, 0].item(Int32.self)
        }

        append([1, 2, 3])
        if batched { #expect(!Checkpoint.supports(pair, positions: 2)) }
        let checkpoint = try #require(Checkpoint(pair, positions: positions))
        append(Array(repeating: 9, count: positions))
        #expect(firstBlock() == 15)
        checkpoint.restore()
        #expect(dense.offset == 3)
        #expect(indexer.offset == 3)
        append([4])
        #expect(dense.state[0].asArray(Int32.self) == [1, 2, 3, 4])
        #expect(dense.state[1].asArray(Int32.self) == [11, 12, 13, 14])
        #expect(indexer.state[0].asArray(Int32.self) == [1, 2, 3, 4])
        #expect(firstBlock() == 10)
    }

    @Test func declinesIncompatibleCacheStates() {
        let live = Qwen4RecurrentCache(size: 2)
        #expect(!Checkpoint.supports(live, positions: 2))
        #expect(!Checkpoint.supports(Qwen4VerificationCache(live: live), positions: 1))
        let padded = ArraysCache(size: 2, leftPadding: [1])
        #expect(!Checkpoint.supports(padded, positions: 1))
        let prepared = ArraysCache(size: 2)
        prepared.prepare(lengths: [1])
        #expect(!Checkpoint.supports(prepared, positions: 1))
        let multiple = ArraysCache(size: 2)
        multiple[0] = MLXArray.zeros([2, 1])
        #expect(!Checkpoint.supports(multiple, positions: 1))

        let dense = KVCacheSimple()
        let indexer = Qwen4ExpIndexerKeyCache()
        let pair = CacheList(dense, indexer)
        #expect(!Checkpoint.supports(pair, positions: 0))
        #expect(!Checkpoint.supports(pair, positions: 9))
        #expect(!Checkpoint.supports(CacheList(dense, KVCacheSimple()), positions: 1))
        let token = MLXArray.ones([1, 1, 1, 1])
        _ = dense.update(keys: token, values: token)
        #expect(!Checkpoint.supports(pair, positions: 1))
        _ = indexer.append(
            token.reshaped(1, 1, 1), positions: MLXArray.zeros([1, 1, 3], dtype: .int32))
        #expect(!Checkpoint.supports(pair, positions: 1))
    }
}
