// Copyright © 2026 PicoMLX. All rights reserved.

import MLX

/// Only text rows validated by their own model may bypass its single-row prepare.
package protocol Qwen4GroupedPrefillModel: Qwen4NGramModel {
    func acceptsGroupedText(_ tokens: [Int]) -> Bool
}

/// Both the activation budget and the per-row KV allowance must cover any padding.
struct Qwen4PrefillGroup {
    static let minRows = 3
    static let maxRows = 64
    static let maxColdRows = 16
    static let maxSuffix = 2048
    static let maxPositions = 8192

    struct Key: Equatable {
        let layers: [ObjectIdentifier]
        let prefix: Int
        let allocation: Int

        init?(cache: [KVCache]?, length: Int, model: any Qwen4GroupedPrefillModel) {
            let config = model.qwen4Backbone.configuration
            guard let cache, cache.count == config.hiddenLayers,
                (1 ... Qwen4PrefillGroup.maxSuffix).contains(length)
            else { return nil }
            var identities = [ObjectIdentifier]()
            var count: Int?
            var step = 0
            for (index, layer) in cache.enumerated() {
                if config.layerTypes[index] == "linear_attention" {
                    guard type(of: layer) == ArraysCache.self, let state = layer as? ArraysCache,
                        state.lengths == nil, state.leftPadding == nil, state.batchSize == 1
                    else { return nil }
                    continue
                }
                guard let list = layer as? CacheList, list.children.count == 2,
                    let row = list[0] as? Qwen4SplitKV, row.tail.offset == 0,
                    let shared = row.prefix,
                    let keys = list[1] as? Qwen4ExpIndexerKeyCache,
                    keys.offset == row.offset, keys.sharedPrefixLength == row.offset,
                    count == nil || count == row.offset
                else { return nil }
                // Dense fallback would materialize an entire prefix per row.
                if count == nil {
                    step = row.tail.step
                    guard row.offset >= config.indexerBudget, step > 0,
                        Qwen4ExpSparseAttention.supports(
                            heads: config.attentionHeads, kvHeads: config.kvHeads,
                            dimensions: config.headDim, dtype: shared.keys.dtype)
                    else { return nil }
                }
                count = row.offset
                identities.append(ObjectIdentifier(shared.identity))
            }
            guard let count else { return nil }
            self.layers = identities
            self.prefix = count
            self.allocation = (length - 1) / step
        }
    }

    private(set) var key: Key?
    private(set) var width = 0
    private(set) var count = 0
    private var positions = 0

    mutating func append(
        prompt: [Int], cache: [KVCache]?, model: any Qwen4GroupedPrefillModel
    ) -> Bool {
        guard let key = Key(cache: cache, length: prompt.count, model: model),
            model.acceptsGroupedText(prompt)
        else { return false }
        return append(prompt.count, key: key)
    }

    mutating func append(_ length: Int, key: Key) -> Bool {
        let width = max(width, length)
        let padded = width * (count + 1)
        guard self.key == nil || self.key == key, count < Self.maxRows,
            padded <= Self.maxPositions, padded <= 2 * (positions + length)
        else { return false }
        self.key = key
        self.width = width
        count += 1
        positions += length
        return true
    }
}
