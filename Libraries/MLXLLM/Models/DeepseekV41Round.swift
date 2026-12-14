// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Rows otherwise lost to window eviction or pooling during verification.
/// Only the staged cache records these. Ordinary decoding retains no rollback state.
final class DeepseekV41StagedRows {
    private var window: MLXArray?
    private var windowSize = 0
    private var ratio = 0
    private var values: MLXArray?
    private var gates: MLXArray?
    private var history: MLXArray?

    private func append(_ rows: MLXArray, added: Int, to prior: MLXArray?) -> MLXArray {
        guard let prior else { return rows }
        return concatenated([prior, rows[0..., (-added)...]], axis: 1)
    }

    func recordWindow(_ rows: MLXArray, added: Int, limit: Int, ratio: Int) {
        window = append(rows, added: added, to: window)
        windowSize = limit
        self.ratio = ratio
    }

    func recordHistory(_ rows: MLXArray, added: Int) {
        history = append(rows, added: added, to: history)
    }

    func recordPending(_ rows: MLXArray, _ scores: MLXArray, added: Int) {
        values = append(rows, added: added, to: values)
        gates = append(scores, added: added, to: gates)
    }

    func restore(_ live: DeepseekV41Cache, from staged: DeepseekV41Cache, rejecting: Int) {
        live.offset = staged.offset - rejecting
        if let window {
            let end = window.dim(1) - rejecting
            live.window = window[0..., max(0, end - windowSize) ..< end]
        }
        if let history, let width = staged.history?.dim(1) {
            let end = history.dim(1) - rejecting
            live.history = history[0..., (end - width) ..< end]
        }
        guard ratio > 0 else { return }
        let completed = live.offset / ratio
        live.compressKV = completed == 0 ? nil : staged.compressKV?[0..., ..<completed]
        live.indexK = completed == 0 ? nil : staged.indexK?[0..., ..<completed]
        if let values, let gates {
            let end = values.dim(1) - rejecting
            let tail = live.offset % ratio
            live.pendingKV = tail == 0 ? nil : values[0..., (end - tail) ..< end]
            live.pendingGate = tail == 0 ? nil : gates[0..., (end - tail) ..< end]
        }
    }
}

extension DeepseekV41BatchCache: KVCacheRoundProviding {
    func makeRoundStrategy(slot: Int, maximumPositions: Int) -> (any KVCacheRoundStrategy)? {
        let limit = DeepseekV41DSparkConfiguration.maximumDraftTokens + 1
        guard (1 ... limit).contains(maximumPositions), runs.count == 1, runs[0].count == 1,
            runs[0].staging == nil
        else { return nil }
        return DeepseekV41Round(slot: slot, live: self)
    }
}

private final class DeepseekV41Round: KVCacheRoundStrategy {
    let slot: Int
    private let live: DeepseekV41BatchCache
    private let point: DeepseekV41RestorePoint

    init(slot: Int, live: DeepseekV41BatchCache) {
        self.slot = slot
        self.live = live
        let run = DeepseekV41Cache()
        run.offset = live.offset
        run.slots = live.runs[0].slots
        run.staging = DeepseekV41StagedRows()
        point = DeepseekV41RestorePoint(
            staged: DeepseekV41BatchCache(layer: live.layer, runs: [run]),
            start: live.offset, original: run.slots)
    }

    var presented: KVCache { point.staged }
    var writtenPositions: Int { point.staged.offset - point.start }
    var liveOffset: Int { live.offset }
    var attentionBound: Int? { nil }

    func commit(retaining: Int) {
        if retaining > 0 {
            let restored = point.restore(into: live, retaining: retaining)
            precondition(restored, "Incompatible DeepSeek speculative cache")
        }
    }

    func makeRestorePoint(retaining: Int) -> (any KVCacheLeafRestorePoint)? {
        retaining == 0 ? nil : point
    }
}

private struct DeepseekV41RestorePoint: KVCacheLeafRestorePoint {
    let staged: DeepseekV41BatchCache
    let start: Int
    let original: [MLXArray?]

    func canRestore(into leaf: KVCache) -> Bool {
        guard let leaf = leaf as? DeepseekV41BatchCache else { return false }
        return leaf.layer == staged.layer && leaf.runs.count == 1 && leaf.runs[0].count == 1
    }

    func restore(into leaf: KVCache, retaining: Int) -> Bool {
        guard let leaf = leaf as? DeepseekV41BatchCache, canRestore(into: leaf),
            let rows = staged.runs[0].staging, (0 ... staged.offset - start).contains(retaining)
        else { return false }
        let live = leaf.runs[0]
        if retaining == 0 {
            live.slots = original
            live.offset = start
        } else {
            rows.restore(live, from: staged.runs[0], rejecting: staged.offset - start - retaining)
        }
        leaf.refreshOffset()
        return true
    }
}
