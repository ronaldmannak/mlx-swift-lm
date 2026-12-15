// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// State of one layer for rows with a common position and compression phase.
/// Forward passes replace tensors, so a sliced row can advance independently.
final class DeepseekV41Cache {
    var offset = 0
    var window: MLXArray?
    var compressKV: MLXArray?
    var indexK: MLXArray?
    var pendingKV: MLXArray?
    var pendingGate: MLXArray?
    var history: MLXArray?
    var count = 1
    var staging: DeepseekV41StagedRows?

    var slots: [MLXArray?] {
        get { [window, compressKV, indexK, pendingKV, pendingGate, history] }
        set {
            (window, compressKV, indexK) = (newValue[0], newValue[1], newValue[2])
            (pendingKV, pendingGate, history) = (newValue[3], newValue[4], newValue[5])
        }
    }

    func row(_ index: Int) -> DeepseekV41Cache {
        let result = DeepseekV41Cache()
        result.offset = offset
        result.slots = slots.map { $0?[index ..< index + 1] }
        return result
    }

    func append(_ other: DeepseekV41Cache) {
        precondition(offset == other.offset)
        slots = zip(slots, other.slots).map { a, b in
            guard let a, let b else {
                precondition(a == nil && b == nil)
                return nil
            }
            return concatenated([a, b], axis: 0)
        }
        count += other.count
    }
}

/// Equal-length rows run attention together. For a staggered batch, only
/// attention splits into runs. The decoder mixes streams and routes experts
/// across the entire batch. A partial compression group must never be padded.
final class DeepseekV41BatchCache: BaseKVCache, BatchableKVCache {
    let layer: Int
    private(set) var runs: [DeepseekV41Cache]

    init(layer: Int, runs: [DeepseekV41Cache] = [DeepseekV41Cache()]) {
        self.layer = layer
        self.runs = runs
        super.init()
        refreshOffset()
    }

    func refreshOffset() {
        offset = runs.map(\.offset).max() ?? 0
    }

    override var ropeOffset: RoPEOffset {
        if runs.count <= 1 { return .scalar(offset) }
        return .batch(
            MLXArray(runs.flatMap { Array(repeating: Int32($0.offset), count: $0.count) }))
    }

    override func innerState() -> [MLXArray] { runs.flatMap { $0.slots.compactMap { $0 } } }

    override var state: [MLXArray] {
        get { innerState() }
        set {
            var arrays = newValue.makeIterator()
            for run in runs {
                run.slots = run.slots.map { $0 == nil ? nil : arrays.next()! }
            }
            precondition(arrays.next() == nil)
        }
    }

    func setBatchSize(_ count: Int) {
        if runs.count == 1 && offset == 0 { runs[0].count = count }
        precondition(runs.reduce(0) { $0 + $1.count } == count)
    }

    private func row(_ index: Int) -> DeepseekV41Cache {
        var i = index
        for run in runs {
            if i < run.count { return run.row(i) }
            i -= run.count
        }
        preconditionFailure("Invalid DeepSeek batch row")
    }

    private func append(_ run: DeepseekV41Cache) {
        if let last = runs.last, last.offset == run.offset {
            last.append(run)
        } else {
            runs.append(run)
        }
    }

    override func copy() -> any KVCache {
        let copies = runs.map { run in
            let clone = DeepseekV41Cache()
            clone.count = run.count
            clone.offset = run.offset
            clone.slots = run.slots.map { $0?[.ellipsis] }
            return clone
        }
        return DeepseekV41BatchCache(layer: layer, runs: copies)
    }

    func extract(_ index: Int) -> any KVCache {
        DeepseekV41BatchCache(layer: layer, runs: [row(index)])
    }

    func filter(batchIndices: MLXArray) {
        let selected = batchIndices.asType(.int32).asArray(Int32.self).map { row(Int($0)) }
        runs = []
        for run in selected { append(run) }
        refreshOffset()
    }

    func validateExtension(other: any KVCache) throws {
        guard let other = other as? DeepseekV41BatchCache, layer == other.layer else {
            throw DeepseekV41Error("Incompatible batch cache layers")
        }
        guard let a = runs.last, let b = other.runs.first else { return }
        for (left, right) in zip(a.slots, b.slots) {
            if let left, let right {
                guard left.dtype == right.dtype, left.dim(-1) == right.dim(-1),
                    a.offset != b.offset || left.shape.dropFirst() == right.shape.dropFirst()
                else { throw DeepseekV41Error("Incompatible batch tensor layouts") }
            } else if a.offset == b.offset && (left != nil || right != nil) {
                throw DeepseekV41Error("Incompatible compression state")
            }
        }
    }

    func extend(other: any KVCache) {
        guard let other = other.copy() as? DeepseekV41BatchCache else {
            preconditionFailure("Incompatible DeepSeek cache")
        }
        for run in other.runs { append(run) }
        refreshOffset()
    }

    static func merge(_ caches: [any KVCache]) throws -> any BatchableKVCache {
        guard let first = caches.first as? DeepseekV41BatchCache else {
            throw DeepseekV41Error("Missing batch rows")
        }
        let batch = DeepseekV41BatchCache(layer: first.layer, runs: [])
        for cache in caches {
            guard let row = cache as? DeepseekV41BatchCache, row.runs.count == 1,
                row.runs[0].count == 1
            else { throw DeepseekV41Error("Expected single-row caches") }
            try batch.validateExtension(other: row)
            batch.extend(other: row)
        }
        return batch
    }
}
