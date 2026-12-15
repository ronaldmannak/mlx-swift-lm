// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import Testing

@testable import MLXLMCommon

@Suite struct Qwen4SharedIndexerTests {
    private func append(_ values: [Int32], to row: Qwen4ExpIndexerKeyCache) {
        _ = row.append(MLXArray(values).reshaped(1, -1, 1), positions: nil)
    }

    private func pool(_ keys: MLXArray, _: Int, _: MLXArray?) -> MLXArray {
        keys.reshaped(1, -1, 4, 1).sum(axis: 2)
    }

    @Test func partialBlockIsCompletedByEachReader() throws {
        let source = Qwen4ExpIndexerKeyCache()
        append([1, 2, 3, 4, 5, 6], to: source)
        eval(source.pooledBlocks(ratio: 4, pool: pool))
        let frozen = try #require(source.sharedPrefixCopy())
        #expect(frozen.sharedPrefixLength == 6)
        #expect(frozen.sharedPrefixCopy() == nil)

        // Overwrite a full block and the partial block in the source.
        source.trim(6)
        append([90, 91, 92, 93, 94, 95], to: source)
        eval(source.pooledBlocks(ratio: 4, pool: pool))
        let batch = try #require(
            mergeCaches([frozen, frozen]) as? Qwen4ExpBatchIndexerKeyCache)
        append([7, 8], to: batch.rows[0])
        append([17, 18], to: batch.rows[1])
        for (index, expected) in [26, 46].enumerated() {
            let segments = batch.rows[index].pooledSegments(ratio: 4) { raw, first, starts in
                #expect(first == 1)
                #expect(raw.dim(1) == 4)
                return pool(raw, first, starts)
            }
            #expect(segments.count == 2)
            #expect(segments[0].item(Int.self) == 10)
            #expect(segments[1].item(Int.self) == expected)
        }

        let more = try mergeCaches([frozen])
        try batch.validateExtension(other: more)
        batch.extend(other: more)
        batch.filter(batchIndices: MLXArray([Int32(1), 2, 1]))
        #expect(batch.rows.map(\.sharedPrefixLength) == [6, 6, 6])
        let copy = try #require(batch.extract(0) as? Qwen4ExpIndexerKeyCache)
        #expect(copy.sharedPrefixLength == 6)
        #expect(copy.trim(3) == 3)
        #expect(copy.sharedPrefixLength == 5)
        append([6, 7, 8], to: copy)
        #expect(copy.pooledBlocks(ratio: 4, pool: pool).asArray(Int.self) == [10, 26])
        #expect(batch.rows[2].pooledBlocks(ratio: 4, pool: pool).asArray(Int.self) == [10, 46])
        #expect(frozen.state[0].asArray(Int.self) == [1, 2, 3, 4, 5, 6])
        let restored = try #require(
            Qwen4ExpIndexerKeyCache.restore(state: copy.state, metaState: copy.metaState)
                as? Qwen4ExpIndexerKeyCache)
        #expect(restored.pooledBlocks(ratio: 4, pool: pool).asArray(Int.self) == [10, 26])
    }

    @Test func checkpointBeforePoolingSupportsRewindAndTailGrowth() throws {
        let cache = Qwen4ExpIndexerKeyCache()
        #expect(cache.sharedPrefixCopy() == nil)
        append([1, 2, 3, 4, 5, 6], to: cache)
        let row = try #require(cache.sharedPrefixCopy())
        append([7, 8], to: row)
        #expect(row.pooledBlocks(ratio: 4, pool: pool).asArray(Int.self) == [10, 26])
        #expect(row.trim(3) == 3)
        #expect(row.pooledBlocks(ratio: 4, pool: pool).asArray(Int.self) == [10])
        append(Array(6 ... Int32(520)), to: row)
        let result = row.pooledBlocks(ratio: 4, pool: pool)
        #expect(result.dim(1) == 130)
        #expect(result[0, -1, 0].item(Int.self) == 2074)
        #expect(row.trim(520) == 520)
        #expect(row.sharedPrefixLength == 0)
        append([3, 3, 3, 3], to: row)
        #expect(row.pooledBlocks(ratio: 4, pool: pool).item(Int.self) == 12)
    }

    @Test func checkpointRetainsOneWidenedPooledOperand() throws {
        for dtype in [DType.bfloat16, .float16] {
            let source = Qwen4ExpIndexerKeyCache()
            let keys = MLXArray(Int32(0) ..< Int32(520)).asType(dtype).reshaped(1, 260, 2)
            _ = source.append(keys, positions: nil)
            let pooled = source.pooledBlocks(ratio: 4) { raw, _, _ in
                raw.reshaped(1, -1, 4, 2).mean(axis: 2).asType(dtype)
            }
            #expect(pooled.dtype == dtype)
            #expect(source.bytesPerToken == 6)
            let row = try #require(source.sharedPrefixCopy())
            let blocks = row.innerState()[1]
            #expect(blocks.dtype == .float32)
            #expect(arrayEqual(blocks, pooled.asType(.float32)).item(Bool.self))
            // Raw keys retain allocation slack. The cast only holds complete blocks.
            #expect(row.sharedStorageBytes == 512 * 2 * 2 + 65 * 2 * 4)
            let copy = row.copyRow()
            #expect(copy.trim(4) == 4)
            #expect(copy.sharedStorageBytes == row.sharedStorageBytes)
            #expect(copy.trim(256) == 256)
            #expect(copy.sharedStorageBytes == 0)
        }
    }

    @Test func copiedTailKeepsAllocationChargeUntilEachBufferIsReplaced() throws {
        let cache = Qwen4ExpIndexerKeyCache()
        append(Array(0 ..< Int32(23)), to: cache)
        eval(cache.pooledBlocks(ratio: 4, pool: pool))
        let row = try #require(cache.sharedPrefixCopy())
        append([23, 24], to: row)
        eval(row.pooledBlocks(ratio: 4, pool: pool))
        let saved = row.copyRow().copyRow()
        #expect(saved.privateStorageBytes == (256 + 64) * 4)
        append([25, 26], to: saved)
        // At 27 tokens the partial block is still incomplete. Only keys grew.
        eval(saved.pooledBlocks(ratio: 4, pool: pool))
        #expect(saved.privateStorageBytes == (258 + 64) * 4)
        let advanced = saved.copyRow()
        #expect(advanced.privateStorageBytes == saved.privateStorageBytes)
        append([27], to: advanced)
        eval(advanced.pooledBlocks(ratio: 4, pool: pool))
        #expect(advanced.privateStorageBytes == (260 + 65) * 4)
        _ = advanced.trim(6)
        #expect(advanced.privateStorageBytes == 0)
        #expect(saved.privateStorageBytes == (258 + 64) * 4)
    }

    @Test func shortSuffixOnlyGrowsPrivateBuffers() throws {
        let cache = Qwen4ExpIndexerKeyCache()
        append(Array(0 ..< Int32(4096)), to: cache)
        eval(cache.pooledBlocks(ratio: 4, pool: pool))
        let row = try #require(cache.sharedPrefixCopy())
        append([1, 2, 3, 4], to: row)
        _ = row.pooledSegments(ratio: 4, pool: pool)
        let sizes = row.innerState().map { $0.dim(1) }
        #expect(sizes == [4096, 1024, 256, 64])
        #expect(row.copyRow().innerState().map { $0.dim(1) } == [4096, 1024, 4, 1])
        let image = Qwen4ExpIndexerKeyCache()
        _ = image.append(
            MLXArray.zeros([1, 2, 4]), positions: MLXArray.zeros([1, 2, 3], dtype: .int32))
        #expect(image.sharedPrefixCopy() == nil)
    }

    private func makeModel() throws -> Qwen4ExpModel {
        let data = Data(Qwen4MoEReferenceValues.configuration.utf8)
        let model = Qwen4ExpModel(try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data))
        model.train(false)
        return model
    }

    @Test func splitIndexerKeepsLogitsAcrossTheSparseThresholdAndBlockBoundaries() throws {
        let model = try makeModel()
        for length in [7, 11, 12] {
            let original = try model.newCache(parameters: nil)
            let prompt = MLXArray(Int32(0) ..< Int32(length)).reshaped(1, -1)
            eval(model(prompt, cache: original))
            // Keep attention K/V contiguous to isolate the indexer's global top-k.
            let split = try original.map { layer -> KVCache in
                guard let list = layer as? CacheList else { return layer.copy() }
                let indexer = try #require(list[1] as? Qwen4ExpIndexerKeyCache)
                let shared = try #require(indexer.sharedPrefixCopy())
                return CacheList(list[0].copy(), shared)
            }
            let chunks: [[Int32]] = [[100, 101, 102, 103], [104], [105], [106], [107]]
            for chunk in chunks {
                let input = MLXArray(chunk).reshaped(1, -1)
                let expected = model(input, cache: original)
                let actual = model(input, cache: split)
                #expect(arrayEqual(expected, actual).item(Bool.self))
            }
        }
    }

    @Test(.enabled(if: Device.defaultDevice().deviceType == .gpu))
    func sharedScoreMatchesRaggedRowsAndMixedBanks() throws {
        let text = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 128"#)
            .replacingOccurrences(of: #""indexer_n_heads": 2"#, with: #""indexer_n_heads": 4"#)
            .replacingOccurrences(of: #""indexer_budget": 8"#, with: #""indexer_budget": 2048"#)
        let model = Qwen4ExpModel(
            try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(text.utf8)))
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        let length = 16_385

        // Seed a long attention history without a quadratic prompt pass.
        func checkpoint(_ seed: UInt64) throws -> Qwen4SharedPrefix {
            let cache = try model.newCache(parameters: nil)
            let attn = try #require(cache[3] as? CacheList)
            let index = try #require(attn[1] as? Qwen4ExpIndexerKeyCache)
            func random(_ shape: [Int], _ n: UInt64) -> MLXArray {
                MLXRandom.normal(shape, key: MLXRandom.key(seed + n)).asType(.bfloat16)
            }
            _ = attn[0].update(
                keys: random([1, 2, length - 1, 64], 1),
                values: random([1, 2, length - 1, 64], 2))
            _ = index.append(random([1, length - 1, 128], 3), positions: nil)
            eval(model(MLXArray([Int32(7)]).reshaped(1, 1), cache: cache))
            return try #require(Qwen4SharedPrefix(cache: cache, tokenCount: length))
        }
        let first = try checkpoint(2)
        let other = try checkpoint(12)
        for last in [first, other] {
            let readers = [first.makeCache(), first.makeCache(), last.makeCache()]
            for (i, n) in [0, 2, 9].enumerated() where n > 0 {
                eval(model(MLXArray(Int32(0) ..< Int32(n)).reshaped(1, n), cache: readers[i]))
            }
            func batch() throws -> [KVCache] {
                try readers[0].indices.map { layer in try mergeCaches(readers.map { $0[layer] }) }
            }
            let a = try batch()
            let b = try batch()
            for step in 0 ..< 5 {
                let ids = MLXArray([Int32(step), 27, 94]).reshaped(3, 1)
                let expected = Qwen4ServingOptions.$current.withValue(.disabled) {
                    model(ids, cache: a)
                }
                let actual = model(ids, cache: b)
                #expect(arrayEqual(expected, actual).item(Bool.self))
            }
        }
    }

    @Test func twoTokenProbeAccountsForRawAndPooledKeys() throws {
        let cache = try makeModel().estimator(parameters: nil).cache
        let indexer = try #require(cache.layers.first { $0.path == [3, 1] })
        // One 16-dimensional float32 key and one pooled key for every four tokens.
        #expect(indexer.bytesPerToken == 80)
        #expect(indexer.bytes(tokens: 1024) == 80 * 1024)
    }
}
