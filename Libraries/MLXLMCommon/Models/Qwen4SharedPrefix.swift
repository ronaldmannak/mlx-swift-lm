// Copyright © 2026 PicoMLX. All rights reserved.

import MLX

/// A text-only observer scoped to the synchronous VLM prefill. Media paths
/// never offer checkpoints and the callback cannot escape to another executor.
package protocol Qwen4ChunkedPrefill {
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters,
        didPrefill: (Int) -> Void
    ) throws -> PrepareResult
}

/// An in-memory Qwen4 text checkpoint. Keep this on the model executor.
///
/// Create it at the end of a prompt, before processing any generated tokens. A
/// continuation must use the same model, weights and exact token prefix. The
/// caller is responsible for authorizing access to that prefix.
public final class Qwen4SharedPrefix {
    /// Minimum length for automatic promotion on tensor-ops hardware.
    public static let minimumTokenCount = 4096

    /// Short prefixes may be cheaper to copy on earlier GPUs.
    public static var recommendedTokenCount: Int {
        Qwen4ExpSparseAttention.defaultVariant?.name == Qwen4ExpSparseAttention.tensorOps.name
            ? minimumTokenCount : 12288
    }

    public let tokenCount: Int
    /// Positions in the immutable bank. A continuation retains that same bank.
    public let rootTokenCount: Int
    private let chunkWidth: Int?
    /// Full forward width for this continuation, or nil for the original prompt.
    public var continuationWidth: Int? { chunkWidth }
    /// Private tail and recurrent buffers retained in addition to the root.
    public let continuationBytes: Int
    /// Storage for this checkpoint, including the shared QSA indexer.
    public let memoryBytes: Int
    private let layers: [KVCache]

    /// Accept only an unbatched, full-precision, text-only Qwen4 checkpoint.
    /// The recurrent state can only be continued at the exact capture position.
    public convenience init?(cache: [KVCache], tokenCount: Int) {
        self.init(cache: cache, tokenCount: tokenCount, chunkWidth: nil)
    }

    /// Match the forward shapes of both the skipped chunks and the remaining
    /// input. A short remainder would run in a single forward instead of the
    /// chunked path's separate last token. That can change the recurrent state.
    /// Callers must also match the exact tokens, scope, model and weights.
    public func canResume(promptTokenCount: Int, prefill: PrefillParameters) -> Bool {
        guard promptTokenCount > tokenCount else { return false }
        guard let chunkWidth else { return true }
        let total = promptTokenCount - rootTokenCount
        let remaining = promptTokenCount - tokenCount
        return prefill.chunking == .balanced && remaining > prefill.resolvedStepSize()
            && prefill.chunkLength(forChunking: total - 1) == chunkWidth
            && prefill.chunkLength(forChunking: remaining - 1) == chunkWidth
    }

    /// BatchTokenIterator can preserve the original forward boundaries even
    /// when balancing the remaining input alone would choose a different width.
    public func canResumeInBatch(promptTokenCount: Int, prefill: PrefillParameters) -> Bool {
        guard promptTokenCount > tokenCount else { return false }
        guard let chunkWidth else { return true }
        return Self.balancedWidth(total: promptTokenCount - rootTokenCount, prefill: prefill)
            == chunkWidth
    }

    private static func balancedWidth(total: Int, prefill: PrefillParameters) -> Int? {
        guard prefill.chunking == .balanced, total > prefill.resolvedStepSize() else { return nil }
        return prefill.chunkLength(forChunking: total - 1)
    }

    private static func splitLayer(_ cache: [KVCache]) -> Qwen4SplitKV? {
        for case let list as CacheList in cache where list.children.count == 2 {
            return list[0] as? Qwen4SplitKV
        }
        return nil
    }

    /// The omitted history consists of whole equal-width chunks. Keep the
    /// terminal logits token separate, including for a short remaining input.
    package static func remainingChunks(
        cache: [KVCache], total: Int, prefill: PrefillParameters
    ) -> [Range<Int>]? {
        guard let split = splitLayer(cache), let checkpoint = split.checkpoint,
            checkpoint.positions == split.offset, let width = checkpoint.width,
            balancedWidth(total: split.tail.offset + total, prefill: prefill) == width
        else { return nil }
        return stride(from: 0, to: total - 1, by: width).map { $0 ..< min($0 + width, total - 1) }
    }

    /// Keep the last full forward. A single short forward can itself become
    /// a first chunk when a later prompt grows beyond the step size.
    static func continuation(
        cache: [KVCache], start: Int, processed: Int, total: Int, prefill: PrefillParameters
    ) -> Qwen4SharedPrefix? {
        guard prefill.chunking == .balanced, let split = splitLayer(cache),
            let bank = split.prefix, split.checkpoint?.positions == start
        else { return nil }
        let skipped = start - bank.keys.dim(2)
        let width: Int
        if skipped == 0, total <= prefill.resolvedStepSize() {
            guard total > prefill.resolvedStepSize() / 2, processed == total else { return nil }
            width = total
        } else {
            guard let full = balancedWidth(total: skipped + total, prefill: prefill),
                processed > 0, processed == (total - 1) / full * full
            else { return nil }
            width = full
        }
        return Qwen4SharedPrefix(
            cache: cache, tokenCount: start + processed, chunkWidth: width, start: start)
    }

    private init?(cache: [KVCache], tokenCount: Int, chunkWidth: Int?, start: Int? = nil) {
        guard tokenCount > 0 else { return nil }
        var frozen = [KVCache]()
        var sharedBytes = 0
        var rootCount: Int?
        var privateBytes = 0
        var hasAttention = false
        var hasRecurrent = false
        for layer in cache {
            if let state = layer as? ArraysCache, type(of: state) == ArraysCache.self {
                guard state.lengths == nil, state.leftPadding == nil,
                    state.slotCount == 2 || state.slotCount == 4,
                    state.state.count == state.slotCount,
                    state.state.allSatisfy({ $0.ndim > 0 && $0.dim(0) == 1 })
                else { return nil }
                privateBytes += state.innerState().reduce(0) { $0 + $1.nbytes }
                frozen.append(state.copy())
                hasRecurrent = true
            } else if let chunkWidth {
                // Exporting .state here would concatenate the entire bank.
                guard let list = layer as? CacheList, list.children.count == 2,
                    let split = list[0] as? Qwen4SplitKV, let bank = split.prefix,
                    let indexer = list[1] as? Qwen4ExpIndexerKeyCache, !indexer.hasPositions,
                    let origin = split.checkpoint, origin.positions == start,
                    origin.width == nil || origin.width == chunkWidth,
                    split.offset == tokenCount, indexer.offset == tokenCount,
                    split.tail.offset > 0, split.tail.offset.isMultiple(of: chunkWidth),
                    indexer.sharedPrefixLength == bank.keys.dim(2),
                    rootCount == nil || rootCount == indexer.sharedPrefixLength
                else { return nil }
                rootCount = indexer.sharedPrefixLength
                privateBytes +=
                    split.tail.innerState().reduce(0) { $0 + $1.nbytes }
                    + indexer.privateStorageBytes
                sharedBytes += origin.bankBytes + indexer.sharedStorageBytes
                let saved = split.copyRow()
                saved.checkpoint = (tokenCount, chunkWidth, origin.bankBytes)
                frozen.append(CacheList(saved, indexer.copyRow()))
                hasAttention = true
            } else {
                guard let list = layer as? CacheList, list.children.count == 2,
                    let kv = list[0] as? KVCacheSimple, type(of: kv) == KVCacheSimple.self,
                    kv.offset == tokenCount, let k = kv.keys, let v = kv.values,
                    k.ndim == 4, k.dim(0) == 1, k.dim(2) >= tokenCount, k.shape == v.shape,
                    k.dtype == v.dtype, k.dtype == .float16 || k.dtype == .bfloat16,
                    let indexer = list[1] as? Qwen4ExpIndexerKeyCache,
                    indexer.offset == tokenCount, let shared = indexer.sharedPrefixCopy()
                else { return nil }
                let bankBytes = k.nbytes + v.nbytes
                sharedBytes += bankBytes + shared.sharedStorageBytes
                let prefix = Qwen4KVPrefix(
                    keys: k[.ellipsis, ..<tokenCount, 0...],
                    values: v[.ellipsis, ..<tokenCount, 0...])
                let split = Qwen4SplitKV(prefix: prefix)
                split.checkpoint = (tokenCount, nil, bankBytes)
                frozen.append(CacheList(split, shared))
                hasAttention = true
            }
        }
        guard hasAttention && hasRecurrent else { return nil }
        self.tokenCount = tokenCount
        self.rootTokenCount = rootCount ?? tokenCount
        self.chunkWidth = chunkWidth
        self.continuationBytes = chunkWidth == nil ? 0 : privateBytes
        self.memoryBytes = sharedBytes + privateBytes
        self.layers = frozen
    }

    /// Start an independent continuation. Pass only the uncached suffix as input.
    public func makeCache() -> [KVCache] {
        layers.map { $0.copy() }
    }
}

/// The buffers belong to the prefix. Their row strides may include allocation slack.
struct Qwen4KVPrefix {
    // Only views derived from the same snapshot may use a single batched gather.
    final class Identity {}
    var identity = Identity()
    let keys: MLXArray
    let values: MLXArray

    // A single integer subscript dispatches take in mlx-swift and copies the whole bank.
    var unbatchedKeys: MLXArray { keys.squeezed(axis: 0) }
    var unbatchedValues: MLXArray { values.squeezed(axis: 0) }
}

/// A mixed batch also holds ordinary rows. Their whole history is in the tail.
final class Qwen4SplitKV: BaseKVCache {
    private(set) var prefix: Qwen4KVPrefix?
    let tail: KVCacheSimple
    // Only a row starting at a known boundary may advance again. A complete
    // prompt snapshot can have the same length but a different last forward.
    fileprivate var checkpoint: (positions: Int, width: Int?, bankBytes: Int)?

    init(prefix: Qwen4KVPrefix?, tail: KVCacheSimple = KVCacheSimple()) {
        self.prefix = prefix
        self.tail = tail
        super.init()
    }

    override var offset: Int {
        get { (prefix?.keys.dim(2) ?? 0) + tail.offset }
        set { preconditionFailure("Qwen4 positions follow the stored segments") }
    }

    func copyRow() -> Qwen4SplitKV {
        let handles = prefix.map {
            Qwen4KVPrefix(
                identity: $0.identity, keys: $0.keys[.ellipsis], values: $0.values[.ellipsis])
        }
        let row = Qwen4SplitKV(prefix: handles, tail: tail.copy() as! KVCacheSimple)
        row.checkpoint = checkpoint
        return row
    }

    override func copy() -> any KVCache { copyRow() }

    override func innerState() -> [MLXArray] {
        (prefix.map { [$0.keys, $0.values] } ?? []) + tail.innerState()
    }

    override var isTrimmable: Bool { true }

    /// Shrink only this reader's view when a trim crosses the split.
    @discardableResult
    override func trim(_ n: Int) -> Int {
        let count = min(max(0, n), offset)
        if count > 0 { checkpoint = nil }
        let shared = count - tail.trim(count)
        if shared > 0, let prefix {
            let end = prefix.keys.dim(2) - shared
            self.prefix =
                end == 0
                ? nil
                : Qwen4KVPrefix(
                    keys: prefix.keys[.ellipsis, ..<end, 0...],
                    values: prefix.values[.ellipsis, ..<end, 0...])
        }
        return count
    }

    // An explicit export uses the ordinary dense format. Decode evaluates innerState().
    override class var serializedClassName: String? { KVCacheSimple.serializedClassName }
    override var state: [MLXArray] {
        get { currentKeyValues().map { [$0.keys, $0.values] } ?? [] }
        set {
            prefix = nil
            tail.state = newValue
        }
    }

    /// Only callers explicitly requesting a dense view materialize the prefix.
    override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        guard let prefix else { return tail.currentKeyValues() }
        guard let t = tail.currentKeyValues(), tail.offset > 0 else {
            return (prefix.keys[.ellipsis], prefix.values[.ellipsis])
        }
        return (
            concatenated([prefix.keys, t.keys], axis: 2),
            concatenated([prefix.values, t.values], axis: 2)
        )
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        _ = tail.update(keys: keys, values: values)
        return currentKeyValues()!
    }
}

/// QSA already selects keys in logical row coordinates. Keep those coordinates
/// through batch changes instead of moving complete histories into a padded array.
final class Qwen4SplitBatch: BaseKVCache, BatchableKVCache {
    private var individual: [Qwen4SplitKV]
    private var packed: (prefix: Qwen4KVPrefix, tails: BatchKVCache)?
    private var rightPadding: [Int]?

    // A homogeneous decode batch updates one padded tensor of short tails. Before
    // changing the layout, recover the individual tails without copying the prefix.
    private(set) var rows: [Qwen4SplitKV] {
        get {
            if let packed {
                individual = (0 ..< packed.tails.batchSize).map {
                    Qwen4SplitKV(
                        prefix: packed.prefix, tail: packed.tails.extract($0) as! KVCacheSimple)
                }
                self.packed = nil
            }
            return individual
        }
        set {
            packed = nil
            individual = newValue
        }
    }

    func commonPrefixBatch() -> (prefix: Qwen4KVPrefix, tails: BatchKVCache)? {
        if let packed { return packed }
        guard rightPadding == nil, let prefix = individual.first?.prefix,
            individual.allSatisfy({ $0.prefix?.identity === prefix.identity })
        else { return nil }
        packed = (prefix, KVCacheSimple.merge(individual.map(\.tail)))
        individual = []
        return packed
    }

    private init(rows: [Qwen4SplitKV]) {
        self.individual = rows
        super.init()
    }

    convenience init(promoting batch: BatchKVCache) {
        self.init(
            rows: (0 ..< batch.batchSize).map {
                Qwen4SplitKV(prefix: nil, tail: batch.extract($0) as! KVCacheSimple)
            })
    }

    override var offset: Int {
        get {
            if let packed { return packed.prefix.keys.dim(2) + packed.tails.offset }
            return individual.map(\.offset).max() ?? 0
        }
        set { preconditionFailure("Qwen4 positions belong to individual rows") }
    }

    override var ropeOffset: RoPEOffset {
        if let packed {
            let count = packed.prefix.keys.dim(2)
            switch packed.tails.ropeOffset {
            case .scalar(let n): return .scalar(count + n)
            case .batch(let positions): return .batch(positions + Int32(count))
            }
        }
        if let first = rows.first, rows.allSatisfy({ $0.offset == first.offset }) {
            return .scalar(first.offset)
        }
        return .batch(MLXArray(rows.map { Int32($0.offset) }))
    }

    override func innerState() -> [MLXArray] {
        if let packed {
            return [packed.prefix.keys, packed.prefix.values] + packed.tails.innerState()
        }
        return individual.flatMap { $0.innerState() }
    }

    override func copy() -> any KVCache {
        let copy = Qwen4SplitBatch(rows: rows.map { $0.copyRow() })
        copy.rightPadding = rightPadding
        return copy
    }

    override var isTrimmable: Bool { true }
    override var maxTrimCount: Int { rows.map(\.offset).min() ?? 0 }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let count = min(max(0, n), maxTrimCount)
        for row in rows { row.trim(count) }
        return count
    }

    override func prepare(lengths: [Int]?) {
        guard let lengths, let longest = lengths.max() else { return }
        precondition(lengths.count == rows.count)
        rightPadding = lengths.map { longest - $0 }
    }

    override func prepare(lengths: MLXArray?) {
        prepare(lengths: lengths?.asArray(Int.self))
    }

    override func finalize() {
        guard let rightPadding else { return }
        for (row, count) in zip(rows, rightPadding) { _ = row.trim(count) }
        self.rightPadding = nil
    }

    func filter(batchIndices: MLXArray) {
        if let packed {
            packed.tails.filter(batchIndices: batchIndices)
            if packed.tails.batchSize == 0 { self.packed = nil }
            return
        }
        let indices =
            batchIndices.dtype == .int32
            ? batchIndices.asArray(Int32.self).map(Int.init) : batchIndices.asArray(Int.self)
        guard !indices.isEmpty else {
            individual = []
            rightPadding = nil
            return
        }
        var seen = Set<Int>()
        rows = indices.map { seen.insert($0).inserted ? rows[$0] : rows[$0].copyRow() }
        rightPadding = rightPadding.map { padding in indices.map { padding[$0] } }
    }

    func extract(_ index: Int) -> any KVCache {
        precondition(rightPadding == nil)
        if let packed {
            let tail = packed.tails.extract(index) as! KVCacheSimple
            return Qwen4SplitKV(prefix: packed.prefix, tail: tail).copyRow()
        }
        let row = rows[index]
        return row.prefix == nil ? row.tail.copy() : row.copyRow()
    }

    private static func validate(_ rows: [Qwen4SplitKV], dense: BatchKVCache? = nil) throws {
        var layouts: [(keys: MLXArray?, values: MLXArray?, end: Int)] = []
        for row in rows {
            if let prefix = row.prefix {
                layouts.append((prefix.keys, prefix.values, prefix.keys.dim(2)))
            }
            layouts.append((row.tail.keys, row.tail.values, row.tail.offset))
        }
        try validateBatchKVRows(layouts)
        if let dense, let first = layouts.first(where: { $0.keys != nil }) {
            try validateBatchKVExtension(
                keys: first.keys, values: first.values, batchSize: 1,
                end: first.end, otherKeys: dense.keys, otherValues: dense.values,
                otherBatchSize: dense.batchSize, otherEnd: dense.offset)
        }
    }

    func validateExtension(other: any KVCache) throws {
        guard rightPadding == nil else { throw KVCacheError(message: "Finalize Qwen4 rows first") }
        if let batch = other as? Qwen4SplitBatch, batch.rightPadding == nil {
            try Self.validate(rows + batch.rows)
        } else if let dense = other as? BatchKVCache {
            try dense.validateExtension(other: dense)
            try Self.validate(rows, dense: dense)
        } else {
            throw KVCacheError(message: "Incompatible Qwen4 cache rows")
        }
    }

    func extend(other: any KVCache) {
        if let added = other as? Qwen4SplitBatch {
            rows += added.rows.map { $0.copyRow() }
        } else {
            rows += Qwen4SplitBatch(promoting: other as! BatchKVCache).rows
        }
    }

    static func merge(_ caches: [any KVCache]) throws -> any BatchableKVCache {
        let rows = try caches.map { cache -> Qwen4SplitKV in
            if let row = cache as? Qwen4SplitKV { return row.copyRow() }
            guard type(of: cache) == KVCacheSimple.self, let dense = cache.copy() as? KVCacheSimple
            else { throw KVCacheError(message: "Expected a full-precision Qwen4 row") }
            return Qwen4SplitKV(prefix: nil, tail: dense)
        }
        try validate(rows)
        return Qwen4SplitBatch(rows: rows)
    }
}
