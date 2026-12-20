// Copyright © 2026 Apple Inc.

import MLX

/// Each sequence pools its own groups of indexer keys starting at token zero. Keeping those
/// histories separate preserves block boundaries when the dense K/V batch pads or reorders rows.
final class Qwen4ExpBatchIndexerKeyCache: BaseKVCache, AuxiliaryKVCache, BatchableKVCache {
    private(set) var rows: [Qwen4ExpIndexerKeyCache]
    private var rightPadding: [Int]?

    private init(rows: [Qwen4ExpIndexerKeyCache]) {
        self.rows = rows
        super.init()
    }

    override var offset: Int {
        get { rows.map(\.offset).max() ?? 0 }
        set { preconditionFailure("Qwen4 indexer positions belong to individual rows") }
    }

    override func innerState() -> [MLXArray] {
        rows.flatMap { $0.innerState() }
    }

    override func copy() -> any KVCache {
        let result = Qwen4ExpBatchIndexerKeyCache(rows: rows.map { $0.copyRow() })
        result.rightPadding = rightPadding
        return result
    }

    override var isTrimmable: Bool { true }
    override var maxTrimCount: Int { rows.map(\.offset).min() ?? 0 }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let count = min(max(n, 0), maxTrimCount)
        for row in rows { row.trim(count) }
        return count
    }

    override func prepare(lengths: [Int]?) {
        guard let lengths, let longest = lengths.max(), lengths.contains(where: { $0 < longest })
        else { return }
        precondition(lengths.count == rows.count)
        rightPadding = lengths.map { longest - $0 }
    }

    override func prepare(lengths: MLXArray?) {
        prepare(lengths: lengths?.asArray(Int.self))
    }

    override func finalize() {
        guard let rightPadding else { return }
        for (row, padding) in zip(rows, rightPadding) {
            row.trim(padding)
        }
        self.rightPadding = nil
    }

    func filter(batchIndices: MLXArray) {
        let indices =
            batchIndices.dtype == .int32
            ? batchIndices.asArray(Int32.self).map(Int.init) : batchIndices.asArray(Int.self)
        guard !indices.isEmpty else {
            rows = []
            rightPadding = nil
            return
        }
        var seen = Set<Int>()
        rows = indices.map { index in
            seen.insert(index).inserted ? rows[index] : rows[index].copyRow()
        }
        rightPadding = rightPadding.map { values in indices.map { values[$0] } }
    }

    func validateExtension(other: any KVCache) throws {
        guard let other = other as? Qwen4ExpBatchIndexerKeyCache else {
            throw KVCacheError(message: "Qwen4 indexer batches can only append Qwen4 indexer rows")
        }
        guard rightPadding == nil, other.rightPadding == nil else {
            throw KVCacheError(message: "Qwen4 indexer batch extension requires finalized rows")
        }
        try Self.validateLayouts(rows + other.rows)
    }

    func extend(other: any KVCache) {
        guard let other = other as? Qwen4ExpBatchIndexerKeyCache else {
            preconditionFailure("Qwen4 indexer batches can only append Qwen4 indexer rows")
        }
        precondition(rightPadding == nil && other.rightPadding == nil)
        rows.append(contentsOf: other.rows.map { $0.copyRow() })
    }

    func extract(_ index: Int) -> any KVCache {
        precondition(rightPadding == nil, "Finalize a ragged prefill before extracting a row")
        return rows[index].copyRow()
    }

    static func merge(_ caches: [any KVCache]) throws -> any BatchableKVCache {
        let rows = try batchRows(caches, of: Qwen4ExpIndexerKeyCache.self)
        try validateLayouts(rows)
        return Qwen4ExpBatchIndexerKeyCache(rows: rows.map { $0.copyRow() })
    }

    private static func validateLayouts(_ rows: [Qwen4ExpIndexerKeyCache]) throws {
        var reference: MLXArray?
        for row in rows {
            guard let keys = row.keyLayout else { continue }
            guard keys.ndim == 3, keys.dim(0) == 1 else {
                throw KVCacheError(message: "Qwen4 indexer keys must hold one sequence per row")
            }
            if let reference, keys.dim(2) != reference.dim(2) || keys.dtype != reference.dtype {
                throw KVCacheError(
                    message: "Qwen4 indexer rows must share a key dimension and dtype")
            }
            reference = keys
        }
    }
}
