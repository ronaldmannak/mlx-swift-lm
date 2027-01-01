// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

/// What one ``BatchTokenIterator/next()`` call reports for one row.
///
/// Every row ends with exactly one terminal event, `.finished` or `.failed`, placed after its
/// last `.token` in the same array; its id never appears again. A row dropped with
/// ``BatchTokenIterator/remove(_:)`` gets no terminal event.
public enum BatchEvent: Sendable {
    /// Prefill progress for the queued row that got a prefill chunk this step, in prompt
    /// tokens. Emitted once per chunk for resumable rows only; `processed ==
    /// total` marks the final chunk, after which the row joins the batch and its first `.token`
    /// comes with the next step. An earlier `.prefill` means the chunk was submitted to the
    /// GPU, not that it finished; the final one means the row's cache is ready. Other rows
    /// prefill a queued prompt whole within one
    /// ``BatchTokenIterator/next()`` and report no `.prefill`.
    case prefill(id: Int, processed: Int, total: Int)
    /// A generated token. Stop tokens are never reported here.
    case token(id: Int, token: Int)
    /// The row ended normally: `.stop` on a stop token, carried in `stopToken`, or `.length`
    /// after the row's last `.token` within its limit.
    case finished(id: Int, reason: GenerateStopReason, stopToken: Int?)
    /// The row could not join the batch and produced no tokens: its supplied cache does not
    /// match the batch, its prefill failed, or the model's state allows only one row.
    case failed(id: Int, error: any Error)

    /// The row the event is about.
    public var id: Int {
        switch self {
        case .prefill(let id, _, _), .token(let id, _), .finished(let id, _, _),
            .failed(let id, _):
            id
        }
    }
}

/// A row's cache, extracted before the iterator removes that row.
///
/// The snapshot can share native storage with the batch. Use it on the same
/// model executor. The cache may retain less history than the position count,
/// for example when an attention window has wrapped.
public struct BatchRowCacheSnapshot {
    public let id: Int
    public let snapshot: PromptCacheSnapshot

    /// The same immutable prefix backing the active row, if prompt sharing was enabled.
    public fileprivate(set) var qwen4Prefix: Qwen4SharedPrefix?

    /// Earlier checkpoint from a shared text row. Match only its tokenCount
    /// leading tokens and check canResumeInBatch before using it on a later turn.
    public fileprivate(set) var qwen4Continuation: Qwen4SharedPrefix?

    /// Positions fed to the model, including the inferred prefix of a supplied cache.
    /// The prefix uses the smallest attention-cache offset, or the smallest cache offset
    /// when there is no attention cache.
    /// A stop token that reached the model is included. The sampled successor is not.
    public let processedPositionCount: Int
}

/// Tokens for a batch of prompts, decoded together, with rows joining and leaving at any step.
///
/// The batched form of ``TokenIterator``: port of mlx-vlm's `BatchGenerator` and
/// `GenerationBatch` (`mlx_vlm/generate/ar.py` at mlx-vlm dcea787,
/// https://github.com/Blaizzy/mlx-vlm/blob/dcea787/mlx_vlm/generate/ar.py#L1089) and
/// mlx-lm's (`mlx_lm/generate.py`), without their prompt scheduling. Prompts queued with
/// ``insert(prompts:maxTokens:caches:samplers:processors:)`` are prefilled on the next
/// call to ``next()``, one at a time through the model's own
/// prefill, then their caches are merged into the decoding batch. Every ``next()`` decodes
/// one token for every row; a row leaves when it samples a stop token or reaches its limit,
/// or when it is removed.
///
/// Opting into Qwen4 grouped prefill allows one bounded wave per step. Unadmitted
/// rows remain queued while the active batch continues decoding.
///
/// For a ``ResumablePrefillModel`` or a row eligible for
/// ``PrefillParameters/interleaveQwen35Text``, each ``next()`` decodes first and then feeds at
/// most one prefill chunk of the first queued prompt (first in, first out), reporting it as
/// `.prefill`. ``PrefillParameters/decodeStepsPerChunk`` controls how often a step
/// also prefills while rows decode. A step that only prefills returns `[.prefill(…)]`, so it is
/// never mistaken for idle. `PrefillParameters.progress` still reports each chunk.
///
/// The iterator clears MLX's buffer cache after each prefill chunk, as single-row prefill does.
/// Callers can opt in to clearing it after a join or removal rebuilds an active batch,
/// or supply a callback to decide at runtime.
/// The buffer cache is shared by all models in the process.
///
/// ``next()`` returns the step's ``BatchEvent``s, or `nil` when the iterator is idle: no row
/// is decoding or queued. Unlike `IteratorProtocol`, `nil` does not mean exhausted; inserting
/// more prompts makes the next call return events again. Drive it with
/// `while let events = try iterator.next() { … }`.
///
/// The caller decides which tokens reach its consumer and reports each one with
/// ``recordEmittedToken(id:token:)``. A row's processor is finalized once: at the start of the
/// ``next()`` call after the row's terminal event, or when the row is removed.
///
/// One sampler draws the whole `[B, V]` batch when every row shares one; otherwise each row
/// is sampled on its own, so a row with a seeded sampler draws the tokens it would draw
/// alone. Logit processors run per row.
///
/// Supply ``QuantizedKVCache`` rows through `caches` to opt into affine 4-bit or 8-bit
/// batching. Each layer's rows must share their quantization configuration, and the model
/// must support quantized attention. Fresh caches use the model's default layout.
///
/// Model-owned state is carried for a single row, unless the model conforms to
/// ``BatchedGenerationStateProviding``, which merges and selects it row by row. Otherwise
/// multiple rows require nil or empty state: arbitrary per-request state cannot be merged or
/// filtered without a model-specific contract.
public struct BatchTokenIterator {

    public enum StateError: Error, LocalizedError, Equatable {
        case modelStateRequiresSingleRow
        case invalidatedByModelState

        public var errorDescription: String? {
            switch self {
            case .modelStateRequiresSingleRow:
                "Model-owned state requires a single row; this row cannot join the batch."
            case .invalidatedByModelState:
                "The model returned state while decoding multiple rows. Remove all rows before continuing."
            }
        }
    }

    /// A ``GenerateParameters`` setting that batched generation does not support.
    public enum ParameterError: Error, LocalizedError, Equatable {
        /// `maxKVSize` keeps a pinned prefix in its rotating caches.
        case maxKVSize
        /// A `kvCache` capacity with `preservedPrefixTokens` above zero.
        case pinnedPrefix(Int)
        /// A `kvCache` rewind reserve.
        case rewindReserve
        /// A cache strategy other than full precision or affine quantization.
        case strategy(KVCacheStrategyIdentifier)
        /// Affine quantization other than 4 or 8 bits from the first token.
        case affine(bits: Int, compressionStart: Int)
        /// `logProbabilities`.
        case logProbabilities

        public var errorDescription: String? {
            switch self {
            case .maxKVSize:
                "maxKVSize pins a prefix of up to 4 tokens, which batched rotating caches do not support. Use kvCache with a capacity whose preservedPrefixTokens is 0."
            case .pinnedPrefix(let count):
                "Batched rotating caches do not support a pinned prefix; this capacity preserves \(count) tokens. Use preservedPrefixTokens: 0."
            case .rewindReserve:
                "Batched rotating caches do not support a rewind reserve."
            case .strategy(let strategy):
                "Batched generation does not support the \(strategy) KV-cache strategy."
            case .affine(let bits, let compressionStart):
                "Batched affine KV caches take 4 or 8 bits from the first token; this configuration uses \(bits) bits from token \(compressionStart)."
            case .logProbabilities:
                "Batched generation does not report log probabilities."
            }
        }
    }

    private let model: any LanguageModel
    private let resumableModel: (any ResumablePrefillModel)?
    private let textPrefillModel: (any BatchTextPrefillModel)?
    private let sampler: LogitSampler
    private let processor: LogitProcessor?
    private let stopTokens: Set<Int>
    private let maxTokens: Int
    private let prefill: PrefillParameters
    /// Asked for the chunk size as each prompt starts, so a host can follow the memory it has
    /// left. `nil` keeps the size the iterator was created with.
    public var prefillStepSize: (() -> Int)?
    /// The prefill parameters for a prompt that starts now.
    private var rowPrefill: PrefillParameters {
        var parameters = prefill
        if let prefillStepSize { parameters.stepSize = prefillStepSize() }
        return parameters
    }
    /// Share a long Qwen4 text prompt with its requested snapshot as the row joins.
    /// Has no effect when the caller does not request prompt capture for the row.
    public var shareQwen4PromptCaches = true

    /// Optional host memory check for Qwen4 grouped prefill. Given a candidate id and the
    /// ids of its decoding and admitted peers, return whether their reservations fit.
    /// A refused row waits while peers run and fails if it cannot fit by itself.
    public var qwen4PrefillAdmission: ((_ id: Int, _ peers: [Int]) -> Bool)?

    /// Rows prefilled by joint Qwen4 forwards over this iterator's lifetime.
    public private(set) var qwen4GroupedPrefillRows = 0

    /// Rows encoded by a shared vision tower forward over this iterator's lifetime.
    public private(set) var groupedImageRows = 0

    /// Use a supported model's Metal limits only for a single decoding row.
    /// Prefill and multi-row steps always use the regular submission policy.
    public var useModelDecodeCommandBuffers = false

    /// Model limit for the active decoding rows, before checking the device at submission.
    public var decodeBufferOperations: Int32? {
        guard useModelDecodeCommandBuffers, rows.count == 1 else { return nil }
        return (model as? any DecodeCommandBufferProviding)?.decodeBufferOperations
    }

    private let cacheEvaluationPolicy: KVCacheEvaluationPolicy
    private let shouldClearCacheAfterBatchResize: (() -> Bool)?

    private struct Row {
        let id: Int
        var sampler: LogitSampler
        var processor: LogitProcessor?
        let maxTokens: Int
        var promptPositionCount = 0
        var generated = 0
    }

    private struct Pending {
        var row: Row
        let prompt: [Int]
        let cache: [KVCache]?
        /// The row's prefill so far, if it can resume.
        var resume: Resume?
        /// The full model input, such as a prompt with images, when the row was queued with one.
        var input: LMInput? = nil
        var mediaForward: ((Range<Int>, [KVCache]) -> LMOutput)?
        var isText: Bool { input == nil && mediaForward == nil }
        var memoryHeld = false
        /// A grouped forward is ready, but this row hasn't joined or sampled yet.
        var prepared: (cache: [KVCache], logits: MLXArray, prefix: Int)?
    }

    /// A queued row partway through a resumable prefill: its own cache and the chunks left.
    private struct Resume {
        let prefill: PrefillParameters
        let cache: [KVCache]
        let prompt: LMInput.Text
        let chunks: [Range<Int>]
        let plan: BatchRowPrefill?
        let grouped: GroupedPrefill?
        var next = 0
        /// The last chunk's marker, waited on after the next chunk is submitted, so at most two
        /// chunks are in flight. Not the cache arrays themselves: a cache that writes in place
        /// rebinds those objects to the next chunk's result. See `chunkMarker`.
        var submitted: MLXArray?
        var continuation: Qwen4SharedPrefix?
    }

    /// A queued row prefilled into its own cache, ready to join the batch.
    private struct Prefilled {
        let row: Row
        let cache: [KVCache]
        /// The row's cache, layer by layer, as a batch of one.
        let batches: [any BatchableKVCache]
        let logits: MLXArray
        /// The model state its prefill returned, if any.
        let state: LMOutput.State?
        /// A copy of the row's cache at the end of its prompt, when it was asked for.
        let promptSnapshot: BatchRowCacheSnapshot?
    }

    private var pending: [Pending] = []
    private var nextID = 0
    private var decodeOnlyStepsRemaining = 0

    /// The rows being decoded.
    private var rows: [Row] = []
    /// Their caches, one batched cache per layer. Admission merges each layer into one and
    /// throws `KVCacheError` for a layer without a batched form.
    private var cache: [any BatchableKVCache] = []
    private var batchCacheNeedsTrim = false
    /// The tokens the next step feeds: each row's sampled token.
    private var nextTokens: MLXArray?
    /// Covers submitted work even after its rows are removed.
    private var submittedWork: MLXArray?
    private var state: LMOutput.State?
    /// Why the batch is unusable: a step failed after its forward wrote the caches and
    /// `state`. ``next()`` throws it again and removal captures no snapshots until every row
    /// is removed.
    private var invalidation: (any Error)?
    /// `.failed` events from a ``next()`` call that then threw, returned by the next call.
    private var undelivered: [BatchEvent] = []

    /// A row's processor kept after the row ended, until it is finalized.
    private typealias Ended = (id: Int, processor: LogitProcessor)
    /// The processors of the rows whose terminal events the last ``next()`` returned. They are
    /// finalized at the start of the next call, so the caller can first record the tokens it
    /// delivered from that step.
    private var ended: [Ended] = []
    /// The processors of the rows ending in the current ``next()`` call.
    private var ending: [Ended] = []
    /// The processors of the rows in `undelivered`.
    private var undeliveredEnded: [Ended] = []
    /// What ``LanguageModel/newCache(parameters:)`` builds fresh rows' caches from.
    private var cacheParameters: GenerateParameters?
    /// Applied to each row's cache after its prefill: affine quantization, when configured.
    private var cachePlan = KVCachePlan.disabled

    /// - Parameters:
    ///   - model: the model
    ///   - sampler: the sampler for rows inserted without one
    ///   - processor: the processor rows inserted without one get a copy of
    ///   - stopTokens: tokens that end a row
    ///   - maxTokens: the token limit for rows inserted without one
    ///   - prefill: how prompts are prefilled
    ///   - cacheEvaluationPolicy: cache evaluation roots; see ``KVCacheEvaluationPolicy``
    ///   - clearCacheAfterBatchResize: evaluate replacement KV buffers and clear MLX's
    ///     process-wide buffer pool when rows join an active batch or some active rows leave.
    ///     Defaults to `false`.
    ///   - shouldClearCacheAfterBatchResize: a synchronous callback that overrides the
    ///     Boolean when supplied. Called once after a step or removal rebuilds a live
    ///     batch. Return `true` to evaluate its replacement buffers and clear the pool.
    public init(
        model: any LanguageModel, sampler: LogitSampler = ArgMaxSampler(),
        processor: LogitProcessor? = nil, stopTokens: Set<Int> = [], maxTokens: Int = 128,
        prefill: PrefillParameters = .init(),
        cacheEvaluationPolicy: KVCacheEvaluationPolicy = .allState,
        clearCacheAfterBatchResize: Bool = false,
        shouldClearCacheAfterBatchResize: (() -> Bool)? = nil
    ) {
        self.model = model
        self.resumableModel = model as? any ResumablePrefillModel
        if prefill.interleaveQwen35Text, prefill.chunking != .unchunked,
            let textModel = model as? any BatchTextPrefillModel, textModel.supportsBatchTextPrefill
        {
            self.textPrefillModel = textModel
        } else {
            self.textPrefillModel = nil
        }
        self.sampler = sampler
        self.processor = processor
        self.stopTokens = stopTokens
        self.maxTokens = maxTokens
        self.prefill = prefill
        self.cacheEvaluationPolicy = cacheEvaluationPolicy
        self.shouldClearCacheAfterBatchResize =
            shouldClearCacheAfterBatchResize ?? (clearCacheAfterBatchResize ? { true } : nil)
    }

    /// An iterator configured from `parameters`, as ``TokenIterator`` is for one sequence.
    ///
    /// The rows inserted without their own get `parameters`' sampler, a copy of its processor
    /// and its token limit; `maxTokens == nil` means no limit, so a row runs until it samples
    /// a stop token or is removed. Fresh rows' caches come from
    /// ``LanguageModel/newCache(parameters:)``, so a `kvCache` capacity gives every attention
    /// layer a rotating cache of that size. Prompts are prefilled with `parameters.prefill`,
    /// and each step's cache evaluation follows `parameters.cacheEvaluationPolicy`.
    /// With affine 4- or 8-bit quantization from the first token (`kvBits`, an `affine4` or
    /// `affine8` `kvScheme`, or an affine `kvCache` strategy), each row's full-precision
    /// attention layers are quantized after its prefill, as ``TokenIterator`` quantizes them,
    /// and decode in a ``BatchQuantizedKVCache``; the model must support quantized attention.
    /// The resize-clearing callback takes precedence over the Boolean when supplied.
    ///
    /// - Throws: ``ParameterError`` for a setting batched generation does not support:
    ///   `maxKVSize`, a capacity with a pinned prefix, a rewind reserve, affine quantization
    ///   with other bit widths or a later start, another cache strategy, or
    ///   `logProbabilities`; `KVCacheConfigurationError` for an invalid cache configuration.
    public init(
        model: any LanguageModel, parameters: GenerateParameters, stopTokens: Set<Int> = [],
        clearCacheAfterBatchResize: Bool = false,
        shouldClearCacheAfterBatchResize: (() -> Bool)? = nil
    ) throws {
        guard parameters.maxKVSize == nil else { throw ParameterError.maxKVSize }
        guard parameters.logProbabilities == nil else { throw ParameterError.logProbabilities }
        let configuration = try parameters.resolvedKVCacheConfiguration()
        if let configuration {
            if let capacity = configuration.capacity, capacity.preservedPrefixTokens > 0 {
                throw ParameterError.pinnedPrefix(capacity.preservedPrefixTokens)
            }
            guard configuration.rewind == nil else { throw ParameterError.rewindReserve }
            switch configuration.strategy.storage {
            case .fullPrecision:
                break
            case .affine(let affine):
                // Converting rows later, one at a time, would break their compatibility
                // with the rows already batched.
                guard [4, 8].contains(affine.bits), affine.compressionStart == 0 else {
                    throw ParameterError.affine(
                        bits: affine.bits, compressionStart: affine.compressionStart)
                }
            default:
                throw ParameterError.strategy(configuration.strategy.identifier)
            }
        }
        self.init(
            model: model, sampler: parameters.sampler(), processor: parameters.processor(),
            stopTokens: stopTokens, maxTokens: parameters.maxTokens ?? .max,
            prefill: parameters.prefill, cacheEvaluationPolicy: parameters.cacheEvaluationPolicy,
            clearCacheAfterBatchResize: clearCacheAfterBatchResize,
            shouldClearCacheAfterBatchResize: shouldClearCacheAfterBatchResize)
        useModelDecodeCommandBuffers = parameters.useModelDecodeCommandBuffers
        cacheParameters = configuration == nil ? nil : parameters
        cachePlan = KVCachePlan(configuration: configuration)
    }

    /// The ids of the decoding rows followed by the queued rows. Memory holds
    /// may let smaller requests start before an earlier queued row.
    public var ids: [Int] { rows.map(\.id) + pending.map(\.row.id) }

    /// The ids of the queued rows, in the order they are prefilled.
    public var pendingIDs: [Int] { pending.map(\.row.id) }

    /// Queues prompts; they are prefilled on the next ``next()``.
    ///
    /// - Parameters:
    ///   - prompts: the token prompts, each at least one token
    ///   - maxTokens: a token limit per prompt, or the iterator's for all
    ///   - caches: a prompt cache per prompt to continue from, as ``LanguageModel/newCache(parameters:)``
    ///     makes it, or `nil` for a fresh one. The batch works on a copy; the supplied cache
    ///     is not changed.
    ///   - samplers: a sampler per prompt, or the iterator's
    ///   - processors: a processor per prompt, or a copy of the iterator's
    /// - Returns: one id per prompt, in order
    public mutating func insert(
        prompts: [[Int]], maxTokens: [Int]? = nil, caches: [[KVCache]?]? = nil,
        samplers: [LogitSampler?]? = nil, processors: [LogitProcessor?]? = nil
    ) -> [Int] {
        let count = prompts.count
        precondition(maxTokens.map { $0.count == count } ?? true, "one limit per prompt")
        precondition(caches.map { $0.count == count } ?? true, "one cache per prompt")
        precondition(samplers.map { $0.count == count } ?? true, "one sampler per prompt")
        precondition(processors.map { $0.count == count } ?? true, "one processor per prompt")
        var ids: [Int] = []
        for (index, prompt) in prompts.enumerated() {
            precondition(!prompt.isEmpty, "a prompt needs at least one token")
            let limit = maxTokens?[index] ?? self.maxTokens
            precondition(limit > 0, "a row's token limit must be positive")
            var processor = processors?[index] ?? self.processor?.copy()
            processor?.prompt(MLXArray(prompt.map { Int32($0) }))
            let row = Row(
                id: nextID, sampler: samplers?[index] ?? sampler, processor: processor,
                maxTokens: limit)
            pending.append(Pending(row: row, prompt: prompt, cache: caches?[index], resume: nil))
            ids.append(nextID)
            nextID += 1
        }
        return ids
    }

    /// Queues full model inputs, such as prompts with images, into fresh caches.
    /// Models with resumable media prefill advance one chunk per scheduled step.
    ///
    /// The rows of a ``BatchedGenerationStateProviding`` model decode together with the state
    /// their prefill leaves, such as Qwen VL's image positions. For other models a row whose
    /// prefill returns state decodes alone (``StateError/modelStateRequiresSingleRow``).
    ///
    /// - Parameters:
    ///   - inputs: the inputs, each with at least one token
    ///   - maxTokens: a token limit per input, or the iterator's for all
    ///   - samplers: a sampler per input, or the iterator's
    ///   - processors: a processor per input, or a copy of the iterator's
    /// - Returns: one id per input, in order
    public mutating func insert(
        inputs: [LMInput], maxTokens: [Int]? = nil, samplers: [LogitSampler?]? = nil,
        processors: [LogitProcessor?]? = nil
    ) -> [Int] {
        let prompts = inputs.map { $0.text.tokens.reshaped([-1]).asArray(Int32.self).map(Int.init) }
        let ids = insert(
            prompts: prompts, maxTokens: maxTokens, samplers: samplers, processors: processors)
        let first = pending.count - inputs.count
        for (index, input) in inputs.enumerated() {
            pending[first + index].input = input
        }
        return ids
    }

    /// Queues one full model input. The single-row form of
    /// ``insert(inputs:maxTokens:samplers:processors:)``.
    ///
    /// - Returns: the row's id
    @discardableResult
    public mutating func insert(
        input: LMInput, maxTokens: Int? = nil, sampler: LogitSampler? = nil,
        processor: LogitProcessor? = nil
    ) -> Int {
        insert(
            inputs: [input], maxTokens: maxTokens.map { [$0] }, samplers: [sampler],
            processors: [processor])[0]
    }

    /// Queues one prompt; it is prefilled on the next ``next()``. The single-row form of
    /// ``insert(prompts:maxTokens:caches:samplers:processors:)``.
    ///
    /// - Returns: the row's id
    @discardableResult
    public mutating func insert(
        prompt: [Int], maxTokens: Int? = nil, cache: [KVCache]? = nil,
        sampler: LogitSampler? = nil, processor: LogitProcessor? = nil
    ) -> Int {
        insert(
            prompts: [prompt], maxTokens: maxTokens.map { [$0] }, caches: [cache],
            samplers: [sampler], processors: [processor])[0]
    }

    /// Queue a prompt with projected media already on this rank. The row owns
    /// its forward through the last prompt position or until removal.
    @_spi(Pico)
    @discardableResult
    public mutating func insert(
        prompt: [Int], mediaForward: @escaping (Range<Int>, [KVCache]) -> LMOutput,
        maxTokens: Int? = nil, sampler: LogitSampler? = nil, processor: LogitProcessor? = nil
    ) throws -> Int {
        guard resumableModel != nil, !prompt.isEmpty, (maxTokens ?? self.maxTokens) > 0,
            prompt.allSatisfy({ Int32(exactly: $0) != nil })
        else {
            throw KVCacheError(message: "Projected media requires a valid resumable prompt")
        }
        let id = insert(
            prompt: prompt, maxTokens: maxTokens, sampler: sampler, processor: processor)
        pending[pending.count - 1].mediaForward = mediaForward
        return id
    }

    /// Drops rows, queued or decoding, and finalizes their processors now
    /// (`LogitProcessor.finalizeGeneration()`). A removed row gets no terminal event.
    ///
    /// Removing a row that ended in the last step finalizes its processor now instead of at the
    /// next ``next()``. Ids that were never inserted or are already finalized are ignored.
    public mutating func remove(_ ids: [Int]) {
        _ = remove(ids, capturingFinalCachesFor: [])
    }

    /// Drops the indicated rows and captures selected decoding rows before removing them.
    ///
    /// Only IDs in both sets are eligible. Queued, partially prefilled, already ended,
    /// and unknown rows yield no snapshot. Rows in a batch invalidated by a failed step
    /// also yield no snapshot. Removal delivers no terminal event.
    public mutating func remove(
        _ ids: [Int], capturingFinalCachesFor captureIDs: Set<Int>
    ) -> [BatchRowCacheSnapshot] {
        let removed = Set(ids)
        var snapshots: [BatchRowCacheSnapshot] = []
        for item in pending where removed.contains(item.row.id) {
            var processor = item.row.processor
            processor?.finalizeGeneration()
        }
        pending.removeAll { removed.contains($0.row.id) }
        lazy var extractor = BatchRowExtractor(cache)
        for index in rows.indices where removed.contains(rows[index].id) {
            if invalidation == nil && captureIDs.contains(rows[index].id) {
                snapshots.append(captureRow(at: index, using: extractor))
            }
            rows[index].processor?.finalizeGeneration()
        }
        let keep = rows.indices.filter { !removed.contains(rows[$0].id) }
        if keep.count < rows.count {
            autoreleasepool { filter(keeping: keep) }
        }
        func finalizeRemoved(_ list: inout [Ended]) {
            for var entry in list where removed.contains(entry.id) {
                entry.processor.finalizeGeneration()
            }
            list.removeAll { removed.contains($0.id) }
        }
        finalizeRemoved(&ended)
        finalizeRemoved(&undeliveredEnded)
        trimReplacedBatchCache()
        return snapshots
    }

    /// Records that the caller delivered `token` from row `id`: forwards it to the row's
    /// processor (`LogitProcessor.didEmit(token:)`), as ``TokenIterator/recordEmittedToken(_:)``
    /// does for one sequence.
    ///
    /// Call it for every token you deliver, including a stop token you choose to deliver, and
    /// only for those. A row that ended keeps its processor until the next ``next()`` call,
    /// which finalizes it, so record the tokens from one step before asking for the next.
    /// Ids that are neither decoding nor ended in the last step are ignored.
    public mutating func recordEmittedToken(id: Int, token: Int) {
        if let index = rows.firstIndex(where: { $0.id == id }) {
            rows[index].processor?.didEmit(token: token)
        } else if let index = ended.firstIndex(where: { $0.id == id }) {
            ended[index].processor.didEmit(token: token)
        }
    }

    /// Finalizes the processors of the rows that ended in the last step.
    private mutating func finalizeEnded() {
        for var entry in ended {
            entry.processor.finalizeGeneration()
        }
        ended = []
    }

    /// Keeps `row`'s processor, if it has one, until the step reporting its end is handled.
    private mutating func end(_ row: Row) {
        if let processor = row.processor {
            ending.append((row.id, processor))
        }
    }

    /// Prefills the queued prompts and decodes one token for every row.
    ///
    /// A queued row that cannot join the batch ends with a `.failed` event and the other rows
    /// carry on: its supplied cache does not match the batch (`KVCacheError`), its prefill
    /// throws, or the model's state allows one row only (``StateError/modelStateRequiresSingleRow``).
    ///
    /// The processors of rows that ended in the previous step are finalized first
    /// (`LogitProcessor.finalizeGeneration()`), once each; see ``recordEmittedToken(id:token:)``.
    ///
    /// - Returns: the step's events, in batch order and never empty, or `nil` when no row is
    ///   decoding or queued
    /// - Throws: ``StateError/invalidatedByModelState`` when the model returns state while
    ///   decoding several rows. An error from a batched forward invalidates the batch because
    ///   its cache writes cannot be undone; remove all rows before resuming. This includes an
    ///   `MLXError` from submitting the decoding rows' next tokens for evaluation. Until every
    ///   row is removed, `next()` throws the same error again and removal captures no
    ///   snapshots. A queued row whose prefill chunk, prefilled cache or first token fails to
    ///   evaluate ends with a `.failed` event instead, and the decoding rows go on.
    ///   `CancellationError` when a prefill stops because the current task was cancelled:
    ///   admission stops before any sampling or decoding, and the queued rows that have not
    ///   failed stay queued. `.failed` events from a throwing call are returned by the next one.
    public mutating func next() throws -> [BatchEvent]? {
        var snapshots: [BatchRowCacheSnapshot] = []
        var promptSnapshots: [BatchRowCacheSnapshot] = []
        return try next(
            capturingPromptCachesFor: [], into: &promptSnapshots,
            capturingFinalCachesFor: [], into: &snapshots)
    }

    /// Advances the batch and captures selected rows that finish in this step.
    ///
    /// Snapshots are returned in batch order and only for selected `.finished` rows.
    /// Like ``next()``, this returns `nil` when the iterator is idle.
    public mutating func next(
        capturingFinalCachesFor ids: Set<Int>
    ) throws -> (events: [BatchEvent], caches: [BatchRowCacheSnapshot])? {
        guard let step = try next(capturingPromptCachesFor: [], finalCachesFor: ids) else {
            return nil
        }
        return (step.events, step.caches)
    }

    /// Advances the batch and captures selected rows' caches when their prompts end and when
    /// they finish.
    ///
    /// A prompt snapshot covers the row's prompt and no generated token. It is taken after the
    /// row's prefill, as the row joins the batch, and the batch never writes to it. A caller
    /// can keep it for a later prompt that starts with this one but not with the tokens
    /// generated after it. A row that fails to join yields none. Final snapshots are as for
    /// ``next(capturingFinalCachesFor:)``. Both lists are in batch order. Like ``next()``, this
    /// returns `nil` when the iterator is idle.
    /// For Qwen4 continuations include the ID throughout prefill, so the
    /// iterator can save a complete chunk before processing the final split.
    public mutating func next(
        capturingPromptCachesFor promptIDs: Set<Int>, finalCachesFor finalIDs: Set<Int>
    ) throws -> (
        events: [BatchEvent], promptCaches: [BatchRowCacheSnapshot],
        caches: [BatchRowCacheSnapshot]
    )? {
        var snapshots: [BatchRowCacheSnapshot] = []
        var promptSnapshots: [BatchRowCacheSnapshot] = []
        guard
            let events = try next(
                capturingPromptCachesFor: promptIDs, into: &promptSnapshots,
                capturingFinalCachesFor: finalIDs, into: &snapshots)
        else { return nil }
        return (events, promptSnapshots, snapshots)
    }

    /// Waits for the iterator's submitted prefill and decode work before handing off execution.
    ///
    /// This also works after removing every row. It leaves queued prompts and lazy cache
    /// snapshots alone. Call it on the same model executor that drives ``next()``.
    /// Work submitted independently by a model before its `prepare` throws can remain in flight.
    public mutating func synchronizeGeneration() {
        guard let submittedWork else { return }
        eval(submittedWork)
        self.submittedWork = nil
    }

    private mutating func next(
        capturingPromptCachesFor promptIDs: Set<Int>,
        into promptSnapshots: inout [BatchRowCacheSnapshot],
        capturingFinalCachesFor ids: Set<Int>, into snapshots: inout [BatchRowCacheSnapshot]
    ) throws -> [BatchEvent]? {
        // Let the step's temporary buffers go before trimming the allocator pool.
        defer { trimReplacedBatchCache() }
        finalizeEnded()
        // Drain admission and decode temporaries, including rejected admissions.
        return try autoreleasepool {
            if !undelivered.isEmpty {
                let events = undelivered
                ended = undeliveredEnded
                undelivered = []
                undeliveredEnded = []
                return events
            }
            if let invalidation { throw invalidation }
            guard !rows.isEmpty || !pending.isEmpty else { return nil }

            if resumableModel != nil || pending.first.map(interleavesText) == true {
                return try resumableStep(
                    capturingPrompts: promptIDs, into: &promptSnapshots,
                    capturing: ids, into: &snapshots)
            }
            decodeOnlyStepsRemaining = 0
            // A bounded Qwen4 wave may leave later rows queued.
            var events =
                pending.isEmpty
                ? [] : try admit(capturingPrompts: promptIDs, into: &promptSnapshots)
            if !rows.isEmpty {
                do {
                    events += try decode(capturing: ids, into: &snapshots)
                } catch {
                    undelivered = events
                    undeliveredEnded = ending
                    ending = []
                    throw error
                }
            }
            ended = ending
            ending = []
            return events
        }
    }

    // A partially fed row must finish its own plan even if the host changes scheduling.
    private func interleavesText(_ item: Pending) -> Bool {
        guard textPrefillModel != nil else { return false }
        return item.resume != nil
            || (item.isText && item.cache == nil && prefillStepSize == nil
                && item.prompt.count > prefill.resolvedStepSize())
    }

    /// One resumable step, decode first, then prefill at most one chunk
    /// of the first queued row when due. The final chunk is the forward whose logits give the
    /// row's first sample; the row then joins the rows, and its first token comes with the
    /// next step.
    private mutating func resumableStep(
        capturingPrompts promptIDs: Set<Int>,
        into promptSnapshots: inout [BatchRowCacheSnapshot], capturing ids: Set<Int>,
        into snapshots: inout [BatchRowCacheSnapshot]
    ) throws -> [BatchEvent] {
        var events: [BatchEvent] = []
        if !rows.isEmpty {
            do {
                events = try decode(capturing: ids, into: &snapshots)
            } catch {
                undelivered = []
                undeliveredEnded = ending
                ending = []
                throw error
            }
        }
        if pending.isEmpty {
            decodeOnlyStepsRemaining = 0
        } else if Task.isCancelled {
            // Submit no prefill work for a cancelled task; the queued rows stay queued.
            guard !events.isEmpty else { throw CancellationError() }
        } else if !rows.isEmpty && decodeOnlyStepsRemaining > 0 {
            decodeOnlyStepsRemaining -= 1
        } else {
            var progress = [BatchEvent]()
            if rows.count < Qwen4PrefillGroup.maxRows || qwen4GroupingModel == nil {
                if let grouped = qwen4GroupingModel, pending[0].resume == nil,
                    pending[0].prepared == nil, canGroupFirstRows(grouped)
                {
                    let wave = qwen4Wave(grouped, events: &progress)
                    pending.insert(contentsOf: wave, at: 0)
                }
                // Keep ordinary admission timing. Changing the active batch size
                // also changes which quantized and recurrent kernels run.
                if Task.isCancelled {
                    if events.isEmpty && progress.isEmpty { throw CancellationError() }
                } else if !pending.isEmpty {
                    progress += prefillStep(
                        capturingPrompts: promptIDs, into: &promptSnapshots)
                }
            }
            events += progress
            if case .prefill = progress.first, !rows.isEmpty {
                decodeOnlyStepsRemaining = max(1, prefill.decodeStepsPerChunk) - 1
            } else {
                decodeOnlyStepsRemaining = 0
            }
        }
        ended = ending
        ending = []
        return events
    }

    /// Feeds one chunk of the first queued row's prefill. Returns its `.prefill` progress, and
    /// on the final chunk the row joins the rows; or a `.failed` event when it cannot.
    private mutating func prefillStep(
        capturingPrompts promptIDs: Set<Int>,
        into promptSnapshots: inout [BatchRowCacheSnapshot]
    ) -> [BatchEvent] {
        var item = pending[0]
        let id = item.row.id
        let total = item.prompt.count
        do {
            if let prepared = item.prepared {
                let (row, state) = try joinPrepared(
                    item, prepared: prepared, joining: [],
                    capturingPrompt: promptIDs.contains(id))
                pending.removeFirst()
                let joined = join([row], state: state)
                if joined.isEmpty, let snapshot = row.promptSnapshot {
                    promptSnapshots.append(snapshot)
                }
                return [.prefill(id: id, processed: total, total: total)] + joined
            }
            var resume: Resume
            if let started = item.resume {
                resume = started
            } else {
                if let fits = qwen4PrefillAdmission, qwen4GroupingModel != nil,
                    !fits(id, rows.map(\.id))
                {
                    if !rows.isEmpty { return [] }
                    throw KVCacheError(
                        message: "Qwen4 prefill exceeds the memory budget even without peers")
                }
                let rowPrefill = rowPrefill
                let rowCache = try rowCache(for: item, joining: [], admittedState: nil)
                item.row.promptPositionCount = promptPositionCount(for: item, cache: rowCache)
                let prompt = LMInput.Text(tokens: MLXArray(item.prompt.map { Int32($0) }))
                let plan: BatchRowPrefill?
                var grouped: GroupedPrefill?
                let chunks: [Range<Int>]
                if let model = resumableModel {
                    if let forward = item.mediaForward {
                        plan = BatchRowPrefill(
                            chunks: model.prefillChunks(for: prompt, prefill: rowPrefill),
                            forward: forward)
                    } else {
                        plan = try (model as? any ResumableMediaPrefillModel)?.mediaPrefill(
                            item.input ?? LMInput(text: prompt), prefill: rowPrefill)
                    }
                    if plan == nil {
                        grouped = (model as? any GroupedPrefillModel)?.groupedPrefill(
                            prompt, prefill: rowPrefill)
                    }
                    chunks =
                        plan?.chunks
                        ?? grouped?.chunks
                        ?? Qwen4SharedPrefix.remainingChunks(
                            cache: rowCache, total: total, prefill: rowPrefill)
                        ?? model.prefillChunks(for: prompt, prefill: rowPrefill)
                } else if let textPrefillModel {
                    let textPlan = try textPrefillModel.batchTextPrefill(
                        prompt, prefill: rowPrefill)
                    plan = textPlan
                    chunks = textPlan.chunks
                } else {
                    throw KVCacheError(message: "No resumable prefill provider")
                }
                resume = Resume(
                    prefill: rowPrefill, cache: rowCache, prompt: prompt, chunks: chunks,
                    plan: plan, grouped: grouped
                )
                item.input = nil
            }
            if resume.next < resume.chunks.count {
                let range = resume.chunks[resume.next]
                try autoreleasepool {
                    if let plan = resume.plan {
                        _ = plan.forward(range, resume.cache)
                    } else if let grouped = resume.grouped {
                        grouped.feed(range, resume.cache)
                    } else if let resumableModel {
                        resumableModel.prefillChunk(
                            resume.prompt, range: range, cache: resume.cache)
                    }
                    // Submit this chunk, even for a model that leaves its cache writes lazy,
                    // then wait for the previous one: the CPU builds the next chunk's graph
                    // while the GPU evaluates this one, with at most two chunks in flight.
                    let marker = try submit(resume.cache.flatMap { $0.innerState() })
                    if let previous = resume.submitted { eval(previous) }
                    resume.submitted = marker
                    if shareQwen4PromptCaches, item.cache != nil, promptIDs.contains(id) {
                        resume.continuation =
                            Qwen4SharedPrefix.continuation(
                                cache: resume.cache, start: item.row.promptPositionCount - total,
                                processed: range.upperBound, total: total, prefill: resume.prefill)
                            ?? resume.continuation
                    }
                    // As PrefillParameters.forEachChunk does after each chunk.
                    Memory.clearCache()
                }
                resume.next += 1
                prefill.progress?(range.upperBound, total)
                item.resume = resume
                pending[0] = item
                return [.prefill(id: id, processed: range.upperBound, total: total)]
            }
            // The remainder the chunks leave, as the model's `prepare` leaves it.
            let start = resume.chunks.last?.upperBound ?? 0
            let output: LMOutput
            if let plan = resume.plan {
                output = plan.forward(start ..< total, resume.cache)
            } else {
                let remainder = resume.prompt[start...]
                output = model.nextTokenLogits(
                    remainder[text: .newAxis], cache: resume.cache, state: nil)
            }
            prefill.progress?(total, total)
            let (row, rowState) = try joinable(
                item, cache: resume.cache, output: output, joining: [], prefill: resume.prefill,
                capturingPrompt: promptIDs.contains(id), continuation: resume.continuation)
            pending.removeFirst()
            let joined = join([row], state: rowState)
            if joined.isEmpty, let snapshot = row.promptSnapshot {
                promptSnapshots.append(snapshot)
            }
            return [.prefill(id: id, processed: total, total: total)] + joined
        } catch {
            pending.removeFirst()
            end(item.row)
            return [.failed(id: id, error: error)]
        }
    }

    /// Starts evaluating `outputs` and returns a marker that covers them and all work
    /// submitted before.
    ///
    /// - Throws: `MLXError` when MLX cannot submit the evaluation, such as when an
    ///   allocation fails. The submitted work then stays as it was.
    @discardableResult
    private mutating func submit(
        _ outputs: [MLXArray], operations: Int32? = nil, decodeRows: Int = 0
    ) throws -> MLXArray {
        // Give the marker the current stream and its own tiny backing buffer. Include
        // the previous marker so this one still covers work submitted on other streams.
        let placeholder = MLXArray(Int32(0)).expandedDimensions(axis: 0)
        var dependencies = outputs
        if let submittedWork { dependencies.append(submittedWork) }
        let marker =
            dependencies.isEmpty
            ? placeholder : depends(input: placeholder, dependencies: dependencies)
        // A graph that fails to evaluate stays unevaluated. Keeping a marker that depends on
        // it would fail again in every later submission and in `synchronizeGeneration()`.
        try submitTokenEvaluation(
            outputs + [marker], operations: operations, decodeRows: decodeRows)
        submittedWork = marker
        return marker
    }

    /// Feeds every row its next token and reports the tokens, finishing the rows that end.
    private mutating func decode(
        capturing ids: Set<Int>, into snapshots: inout [BatchRowCacheSnapshot]
    ) throws -> [BatchEvent] {
        let tokens = try step()
        var events: [BatchEvent] = []
        var keep: [Int] = []
        lazy var extractor = BatchRowExtractor(cache)
        for (index, token) in tokens.enumerated() {
            let id = rows[index].id
            rows[index].generated += 1
            if stopTokens.contains(token) {
                events.append(.finished(id: id, reason: .stop, stopToken: token))
            } else {
                events.append(.token(id: id, token: token))
                if rows[index].generated < rows[index].maxTokens {
                    keep.append(index)
                    continue
                }
                events.append(.finished(id: id, reason: .length, stopToken: nil))
            }
            if ids.contains(id) {
                snapshots.append(captureRow(at: index, using: extractor))
            }
            end(rows[index])
        }
        if keep.count < rows.count {
            filter(keeping: keep)
        }
        return events
    }

    private func captureRow(at index: Int, using extractor: BatchRowExtractor)
        -> BatchRowCacheSnapshot
    {
        let row = rows[index]
        let rowState: LMOutput.State?
        if rows.count == 1 {
            rowState = state
        } else if let stateModel, let state, !state.isEmpty {
            let selected = stateModel.selectGenerationState(
                state, batchIndices: MLXArray([Int32(index)]))
            rowState = selected.isEmpty ? nil : selected
        } else {
            rowState = nil
        }
        let snapshot = PromptCacheSnapshot(cache: extractor.extract(index), state: rowState)
        return BatchRowCacheSnapshot(
            id: row.id, snapshot: snapshot,
            processedPositionCount: row.promptPositionCount + row.generated)
    }

    private var qwen4GroupingModel: (any Qwen4GroupedPrefillModel)? {
        guard Qwen4ServingOptions.current.groupedPrefill, cachePlan == .disabled,
            let grouped = model as? any Qwen4GroupedPrefillModel,
            !grouped.qwen4Backbone.training
        else { return nil }
        return grouped
    }

    private func canGroupFirstRows(_ model: any Qwen4GroupedPrefillModel) -> Bool {
        // A wave evaluates every suffix in full before the rows start. A dynamic
        // budget must instead be read when each prompt starts, after its peers.
        guard prefillStepSize == nil, pending.count >= Qwen4PrefillGroup.minRows else {
            return false
        }
        var group = Qwen4PrefillGroup()
        return pending.prefix(Qwen4PrefillGroup.minRows).allSatisfy { item in
            item.prepared == nil && item.resume == nil && item.isText
                && item.prompt.count <= prefill.resolvedStepSize()
                && group.append(prompt: item.prompt, cache: item.cache, model: model)
        }
    }

    /// Limit cold waves to 16 and shared waves to 64. After a second memory
    /// hold, drain peers before trying more rows so a large request cannot starve.
    private mutating func qwen4Wave(
        _ model: any Qwen4GroupedPrefillModel,
        events: inout [BatchEvent]
    ) -> [Pending] {
        var group = Qwen4PrefillGroup()
        let queue = pending
        pending = []
        var wave = [Pending]()
        var peers = rows.map(\.id)
        // Keep per-row memory admission even when dynamic sizing prevents grouping.
        var grouping = prefillStepSize == nil
        let limit = min(prefill.resolvedStepSize(), Qwen4PrefillGroup.maxSuffix)
        for (index, item) in queue.enumerated() {
            if index >= Qwen4PrefillGroup.maxRows || peers.count >= Qwen4PrefillGroup.maxRows
                || (!grouping && wave.count >= Qwen4PrefillGroup.maxColdRows)
            {
                pending.append(contentsOf: queue[index...])
                break
            }
            if let fits = qwen4PrefillAdmission, !fits(item.row.id, peers) {
                if peers.isEmpty {
                    events.append(
                        .failed(
                            id: item.row.id,
                            error: KVCacheError(
                                message:
                                    "Qwen4 prefill exceeds the memory budget even without peers")))
                    end(item.row)
                } else if item.memoryHeld {
                    pending.append(contentsOf: queue[index...])
                    break
                } else {
                    var held = item
                    held.memoryHeld = true
                    pending.append(held)
                }
                continue
            }
            if grouping {
                grouping =
                    item.prepared == nil && item.resume == nil && item.isText
                    && item.prompt.count <= limit
                    && group.append(prompt: item.prompt, cache: item.cache, model: model)
                if !grouping, resumableModel != nil || group.count >= Qwen4PrefillGroup.minRows {
                    pending.append(contentsOf: queue[index...])
                    break
                }
            }
            wave.append(item)
            peers.append(item.row.id)
        }
        guard group.count >= Qwen4PrefillGroup.minRows, let key = group.key else { return wave }
        do {
            // Evaluate independent, unpadded suffixes as one graph. A flattened
            // [batch, width] changes split-K tiling and masked GDN arithmetic.
            var caches = [[KVCache]]()
            var logits = [MLXArray]()
            for item in wave {
                try Task.checkCancellation()
                let cache = try rowCache(for: item, joining: [], admittedState: nil)
                let input = MLXArray(item.prompt.map(Int32.init)).reshaped(1, -1)
                let output = self.model.nextTokenLogits(
                    .init(tokens: input), cache: cache, state: nil)
                guard output.state?.isEmpty != false else { return wave }
                caches.append(cache)
                logits.append(output.logits[0..., -1, 0...])
            }
            // Materialize only the last logit row per reader for later sampling.
            let last = concatenated(logits, axis: 0)
            try checkedEval(caches.flatMap { $0.flatMap { $0.innerState() } }, last)
            try Task.checkCancellation()
            for i in wave.indices {
                wave[i].prepared = (caches[i], last[i ..< i + 1, .newAxis, 0...], key.prefix)
            }
            qwen4GroupedPrefillRows += wave.count
        } catch {
            // Private copies only. The normal per-row path can isolate a bad request.
        }
        return wave
    }

    private func joinPrepared(
        _ item: Pending, prepared: (cache: [KVCache], logits: MLXArray, prefix: Int),
        joining admitted: [Prefilled], capturingPrompt: Bool
    ) throws -> (Prefilled, LMOutput.State?) {
        var item = item
        item.row.promptPositionCount = prepared.prefix + item.prompt.count
        prefill.prefix?(prepared.prefix)
        prefill.progress?(item.prompt.count, item.prompt.count)
        return try joinable(
            item, cache: prepared.cache, output: LMOutput(logits: prepared.logits),
            joining: admitted, prefill: prefill, capturingPrompt: capturingPrompt)
    }

    /// Prefills the queued prompts separately, in queue order, and joins the ones that can
    /// to the rows. Returns a `.failed` event for each one that cannot; the active rows and
    /// the other queued rows are unaffected by it.
    private mutating func admit(
        capturingPrompts promptIDs: Set<Int>, into promptSnapshots: inout [BatchRowCacheSnapshot]
    ) throws -> [BatchEvent] {
        let original = pending
        let queued: [Pending]
        var events: [BatchEvent] = []
        if let groupedModel = qwen4GroupingModel {
            queued = qwen4Wave(groupedModel, events: &events)
        } else if textPrefillModel != nil,
            let boundary = original.firstIndex(where: interleavesText)
        {
            // Do not drain a later resumable prompt behind an ordinary short or cached row.
            queued = Array(original[..<boundary])
            pending.removeFirst(boundary)
        } else {
            queued = original
            pending = []
        }
        var admitted: [Prefilled] = []
        var admittedState: LMOutput.State?
        var encoded = [Int: MLXArray]()
        if let vision = model as? any GroupedImageEncoder {
            let media = queued.compactMap { item -> (Int, LMInput)? in
                guard let input = item.input, input.image != nil else { return nil }
                return (item.row.id, input)
            }
            // Fall back to independent preparation on errors so an invalid image
            // cannot fail a neighbour or prevent text rows from making progress.
            if media.count > 1, let features = try? vision.groupedImageFeatures(media.map { $0.1 })
            {
                for (index, value) in features { encoded[media[index].0] = value }
                groupedImageRows += features.count
            }
        }
        for item in queued {
            do {
                if qwen4GroupingModel != nil { try Task.checkCancellation() }
                let (row, rowState) = try prefillRow(
                    item, joining: admitted, admittedState: admittedState,
                    imageFeatures: encoded[item.row.id],
                    capturingPrompt: promptIDs.contains(item.row.id))
                if rowState != nil { admittedState = rowState }
                admitted.append(row)
            } catch is CancellationError where Task.isCancelled {
                // The task was cancelled: stop before sampling or decoding anything. Every row
                // that has not failed goes back to the queue; the failures are returned by the
                // next call.
                let failed = Set(events.map(\.id))
                pending = original.filter { !failed.contains($0.row.id) }
                undelivered = events
                undeliveredEnded = ending
                ending = []
                throw CancellationError()
            } catch {
                events.append(.failed(id: item.row.id, error: error))
                end(item.row)
            }
        }
        guard !admitted.isEmpty else { return events }
        let joined = join(admitted, state: admittedState)
        if joined.isEmpty {
            promptSnapshots += admitted.compactMap(\.promptSnapshot)
        }
        return events + joined
    }

    private func mergeLayer(_ rows: [KVCache]) throws -> any BatchableKVCache {
        if (model as? any IndependentAttentionModel)?.usesIndependentAttention == true {
            return try IndependentAttentionCache.merge(rows)
        }
        return try mergeCaches(rows)
    }

    /// Merges prefilled rows into the batch and samples their first tokens. Returns a
    /// `.failed` event for each when they cannot merge or their first tokens cannot be
    /// submitted, leaving the batch unchanged.
    private mutating func join(_ admitted: [Prefilled], state admittedState: LMOutput.State?)
        -> [BatchEvent]
    {
        // Each row was checked against the active rows and the rows before it; one bulk merge
        // avoids copying KV buffers by extending each prefix repeatedly. No sampling or
        // active-cache changes happen until every layer merges.
        let merged: [any BatchableKVCache]
        do {
            merged = try admitted[0].cache.indices.map { layer in
                let joined =
                    admitted.count == 1
                    ? admitted[0].batches[layer] : try mergeLayer(admitted.map { $0.cache[layer] })
                if !rows.isEmpty {
                    try cache[layer].validateExtension(other: joined)
                }
                return joined
            }
        } catch {
            for row in admitted { end(row.row) }
            return admitted.map { .failed(id: $0.row.id, error: error) }
        }

        // The batch's state after the join: the active rows' and each new row's, in order,
        // for a model that batches it; otherwise the single row's.
        let joinedState: LMOutput.State?
        if let stateModel {
            var parts = admitted.map { $0.state ?? LMOutput.State() }
            var counts = [Int](repeating: 1, count: admitted.count)
            if !rows.isEmpty {
                parts.insert(state ?? LMOutput.State(), at: 0)
                counts.insert(rows.count, at: 0)
            }
            let merged = stateModel.mergeGenerationStates(parts, rowCounts: counts)
            joinedState = merged.isEmpty ? nil : merged
        } else {
            joinedState = rows.isEmpty ? admittedState : state
        }

        return join(
            admitted.map(\.row), cache: merged,
            logits: concatenated(admitted.map(\.logits)), state: joinedState)
    }

    private mutating func join(
        _ ready: [Row], cache merged: [any BatchableKVCache], logits: MLXArray,
        state joinedState: LMOutput.State?
    ) -> [BatchEvent] {
        // The new rows sample their first tokens alone: the decoding rows' next tokens are
        // sampled already.
        var batch = BatchTokenIterator(
            model: model, sampler: sampler, processor: processor, stopTokens: stopTokens,
            maxTokens: maxTokens, prefill: prefill, cacheEvaluationPolicy: cacheEvaluationPolicy)
        batch.rows = ready
        batch.cache = merged
        batch.submittedWork = submittedWork
        let sampled: MLXArray
        do {
            sampled = try batch.sampleNext(logits)
        } catch {
            for row in ready { end(row) }
            return ready.map { .failed(id: $0.id, error: error) }
        }
        submittedWork = batch.submittedWork

        state = joinedState
        if rows.isEmpty {
            rows = batch.rows
            cache = merged
            nextTokens = sampled
        } else {
            for (layer, added) in zip(cache, merged) {
                layer.extend(other: added)
            }
            batchCacheNeedsTrim = shouldClearCacheAfterBatchResize != nil
            rows += batch.rows
            nextTokens = concatenated([nextTokens!, sampled])
        }
        return []
    }

    /// Prefills one queued prompt into its own cache and checks that it can join the active
    /// rows and `admitted`, the rows already prefilled this step.
    ///
    /// - Returns: the prefilled row, and the model state its prefill returned, if any
    private func prefillRow(
        _ item: Pending, joining admitted: [Prefilled], admittedState: LMOutput.State?,
        imageFeatures: MLXArray?, capturingPrompt: Bool
    ) throws -> (Prefilled, LMOutput.State?) {
        if let prepared = item.prepared {
            return try joinPrepared(
                item, prepared: prepared, joining: admitted, capturingPrompt: capturingPrompt)
        }
        let rowCache = try rowCache(for: item, joining: admitted, admittedState: admittedState)

        // The prompt goes into its own cache first, as TokenIterator feeds it: the model's
        // prefill (chunked) and then the remainder it leaves, whose last position's logits
        // give the row's first sample. mlx-vlm's chunked prefill likewise stops short of the
        // last token and feeds it in the step that samples:
        // https://github.com/Blaizzy/mlx-vlm/blob/dcea787/mlx_vlm/generate/ar.py#L2358-L2364 The rows merge after, every one prefilled, so a
        // one-token prompt joins a longer one on any cache type. Rows are not prefilled
        // together right-padded: the recurrent models' scans do not honour the prepared
        // lengths yet.
        let input = item.input ?? LMInput(tokens: MLXArray(item.prompt.map { Int32($0) }))
        let prefill = rowPrefill
        let output: LMOutput
        var item = item
        item.row.promptPositionCount = promptPositionCount(
            for: item, cache: rowCache)
        let prepared: PrepareResult
        var continuation: Qwen4SharedPrefix?
        if shareQwen4PromptCaches, capturingPrompt, item.cache != nil, item.isText,
            let qwen = model as? any Qwen4ChunkedPrefill
        {
            let total = item.prompt.count
            prepared = try qwen.prepare(input, cache: rowCache, state: nil, prefill: prefill) {
                processed in
                continuation =
                    Qwen4SharedPrefix.continuation(
                        cache: rowCache, start: item.row.promptPositionCount - total,
                        processed: processed, total: total, prefill: prefill) ?? continuation
            }
        } else if let imageFeatures, let vision = model as? any GroupedImageEncoder {
            prepared = try vision.prepare(
                input, cache: rowCache, prefill: prefill, imageFeatures: imageFeatures)
        } else {
            prepared = try model.prepare(input, cache: rowCache, state: nil, prefill: prefill)
        }
        switch prepared {
        case .tokens(let remainder):
            output = model.nextTokenLogits(remainder[text: .newAxis], cache: rowCache, state: nil)
            // A `.tokens` prefill reports its own chunks only; the remainder completes
            // the prompt (a `.logits` prefill reports its own terminal).
            let total = item.prompt.count
            prefill.progress?(total, total)
        case .logits(let prepared):
            output = prepared
        }
        return try joinable(
            item, cache: rowCache, output: output, joining: admitted, prefill: prefill,
            capturingPrompt: capturingPrompt, continuation: continuation)
    }

    private func promptPositionCount(for item: Pending, cache: [KVCache])
        -> Int
    {
        // Raw batch admission permits independent layer offsets. Keep the
        // alignment check when the caller requests the existing prefix callback.
        let prefix =
            item.cache != nil || prefill.prefix != nil
            ? KVCacheStorage.inferProcessedTokenCount(
                from: cache, assertAlignedOffsets: prefill.prefix != nil)
            : 0
        prefill.prefix?(prefix)
        return prefix + item.prompt.count
    }

    /// The cache a queued row is prefilled into: a copy of its supplied cache, or a fresh one,
    /// checked against the active rows and `admitted`, the rows already prefilled this step.
    private func rowCache(
        for item: Pending, joining admitted: [Prefilled], admittedState: LMOutput.State?
    ) throws -> [KVCache] {
        // Model state is carried for one row only, unless the model batches it.
        guard stateModel != nil || (state?.isEmpty != false && admittedState == nil) else {
            throw StateError.modelStateRequiresSingleRow
        }
        // Check topology before a model can index a supplied cache during prefill.
        func preservesTypes(_ original: KVCache, _ copy: KVCache) -> Bool {
            guard type(of: original) == type(of: copy) else { return false }
            if let original = original as? CacheList, let copy = copy as? CacheList {
                return original.children.count == copy.children.count
                    && zip(original.children, copy.children).allSatisfy(preservesTypes)
            }
            return true
        }
        let rowCache =
            try item.cache?.map { original in
                let copy = original.copy()
                guard preservesTypes(original, copy) else {
                    throw KVCacheError(message: "A prompt cache copy must preserve its exact types")
                }
                return copy
            } ?? model.newCache(parameters: cacheParameters)
        // A supplied cache with fewer layers than the model would have the model index layers
        // it lacks, so the first row's is checked against a fresh cache; later rows match it.
        if item.cache != nil, rows.isEmpty, admitted.isEmpty,
            rowCache.count < (try model.newCache(parameters: cacheParameters).count)
        {
            throw KVCacheError(message: "A supplied cache needs a layer for every model layer")
        }
        let layerCount = rows.isEmpty ? admitted.first?.cache.count ?? rowCache.count : cache.count
        guard rowCache.count == layerCount else {
            throw KVCacheError(message: "Every row must share the active cache's layer count")
        }
        // The configured capacity, strategy and compatibility policy, as TokenIterator checks
        // them, before the prefill: a row whose cache cannot satisfy them fails alone.
        try (model as? any CheckedGenerationModel)?.validateGenerationCache(
            rowCache, configuration: cachePlan.configuration)
        return try cachePlan.validated(rowCache)
    }

    /// A prefilled row ready to join: `output` is its final prefill forward. Checks every
    /// layer against the active rows and `admitted`, so a row that cannot join fails alone.
    ///
    /// - Returns: the row, and the model state its prefill returned, if any
    private func joinable(
        _ item: Pending, cache rowCache: [KVCache], output: LMOutput, joining admitted: [Prefilled],
        prefill: PrefillParameters, capturingPrompt: Bool, continuation: Qwen4SharedPrefix? = nil
    ) throws -> (Prefilled, LMOutput.State?) {
        try model.checkGeneration()
        let rowState = output.state?.isEmpty == false ? output.state : nil
        if rowState != nil, stateModel == nil, !rows.isEmpty || !admitted.isEmpty {
            throw StateError.modelStateRequiresSingleRow
        }
        let logits = output.logits[0..., -1, 0...]
        // The first logits come from the full-precision prefill; later steps read the cache
        // the configured strategy produces, as in TokenIterator. The prefill has populated the
        // cache, so its layers' shapes are known now: a row they cannot satisfy fails.
        var rowCache = rowCache
        try cachePlan.applyAndValidate(to: &rowCache)
        // Submit all prefill roots together while evaluation failures still affect only this row.
        let stateArrays = rowState.flatMap { stateModel?.generationStateArrays($0) } ?? []
        try checkedEval(rowCache, logits, stateArrays)

        // Capture a reusable, ordinary checkpoint before splitting the active row.
        var promptSnapshot =
            capturingPrompt
            ? BatchRowCacheSnapshot(
                id: item.row.id,
                snapshot: PromptCacheSnapshot(cache: rowCache.map { $0.copy() }, state: rowState),
                processedPositionCount: item.row.promptPositionCount) : nil
        var continuation = continuation
        if continuation == nil, shareQwen4PromptCaches, capturingPrompt, rowState == nil,
            item.cache != nil, item.isText, item.prompt.count <= prefill.resolvedStepSize()
        {
            let total = item.prompt.count
            continuation = Qwen4SharedPrefix.continuation(
                cache: rowCache, start: item.row.promptPositionCount - total,
                processed: total, total: total, prefill: prefill)
        }
        if shareQwen4PromptCaches, capturingPrompt, rowState == nil, item.isText,
            let continuation
        {
            try checkedEval(continuation.makeCache())
            promptSnapshot?.qwen4Continuation = continuation
        } else if shareQwen4PromptCaches, capturingPrompt, rowState == nil, item.isText,
            item.row.promptPositionCount >= Qwen4SharedPrefix.recommendedTokenCount,
            let prefix = Qwen4SharedPrefix(
                cache: rowCache, tokenCount: item.row.promptPositionCount)
        {
            promptSnapshot?.qwen4Prefix = prefix
            rowCache = prefix.makeCache()
        }
        // Check every layer against the active rows and the rows admitted before it, so a
        // row that cannot join fails alone.
        let batches = try rowCache.map { try mergeLayer([$0]) }
        for layer in batches.indices {
            for previous in admitted {
                try previous.batches[layer].validateExtension(other: batches[layer])
            }
            if !rows.isEmpty {
                try cache[layer].validateExtension(other: batches[layer])
            }
        }
        return (
            Prefilled(
                row: item.row, cache: rowCache, batches: batches, logits: logits, state: rowState,
                promptSnapshot: promptSnapshot),
            rowState
        )
    }

    /// Feeds the next tokens, samples their successors and returns the fed tokens.
    private mutating func step() throws -> [Int] {
        let current = nextTokens!
        let output = RepeatableDecode.$isOn.withValue(rows.contains { $0.sampler.repeatsTokens }) {
            model.nextTokenLogits(
                .init(tokens: current[0..., .newAxis]), cache: cache, state: state)
        }
        if output.state?.isEmpty == false, rows.count > 1, stateModel == nil {
            invalidation = StateError.invalidatedByModelState
            throw StateError.invalidatedByModelState
        }
        state = output.state
        do {
            try model.checkGeneration()
            nextTokens = try sampleNext(
                output.logits[0..., -1, 0...], operations: decodeBufferOperations,
                decodeRows: rows.count)
        } catch {
            // The forward has written the caches and `state` already.
            invalidation = error
            throw error
        }
        return current.asArray(Int32.self).map { Int($0) }
    }

    /// Every row's next token from its `[B, V]` logits, through the rows' processors.
    ///
    /// - Throws: `MLXError` when the tokens cannot be submitted for evaluation.
    private mutating func sampleNext(
        _ logits: MLXArray, operations: Int32? = nil, decodeRows: Int = 0
    ) throws -> MLXArray {
        // Preserve the raw graph even when a processor or sampler replaces its input.
        let rawLogits = cacheEvaluationPolicy == .attentionDependencies ? logits[.ellipsis] : nil
        var logits = logits
        if rows.contains(where: { $0.processor != nil }) {
            logits = concatenated(
                rows.indices.map { index in
                    let row = logits[index ..< index + 1]
                    return rows[index].processor?.process(logits: row) ?? row
                })
        }
        // Int32 in the graph, so reading the tokens back next step converts nothing.
        let sampled = sample(logits).asType(.int32)
        for index in rows.indices {
            rows[index].processor?.didSample(token: sampled[index ..< index + 1])
        }
        // Independent cache state stays among the evaluation roots under either policy, and
        // model-owned generation state settles with the token, so an unevaluated chain of
        // updates never keeps earlier steps alive.
        var evaluationState = [sampled] + cacheEvaluationPolicy.evaluationState(for: cache)
        if let rawLogits { evaluationState.append(rawLogits) }
        if let state, let stateModel {
            evaluationState.append(contentsOf: stateModel.generationStateArrays(state))
        }
        try submit(evaluationState, operations: operations, decodeRows: decodeRows)
        return sampled
    }

    /// One batched draw when every row shares one of the library's samplers, which take a
    /// `[B, V]` batch; otherwise one draw per row. A row's `TopPSampler` draws from
    /// log-probabilities normalized once for the batch; any other sampler gets the row's
    /// raw logits, as ``LogitSampler/sample(logits:)`` promises.
    private func sample(_ logits: MLXArray) -> MLXArray {
        let first = rows[0].sampler
        if rows.allSatisfy({ $0.sampler.sharesState(with: first) }) {
            return first.sample(logits: logits)
        }
        var logProbabilities: MLXArray? = nil
        return concatenated(
            rows.indices.map { index -> MLXArray in
                if let sampler = rows[index].sampler as? TopPSampler {
                    let normalized =
                        logProbabilities ?? TopPSampler.normalizedLogProbabilities(logits)
                    logProbabilities = normalized
                    return sampler.sample(logProbabilities: normalized[index ..< index + 1])
                }
                return rows[index].sampler.sample(logits: logits[index ..< index + 1])
                    .reshaped([-1])
            })
    }

    private mutating func filter(keeping keep: [Int]) {
        rows = keep.map { rows[$0] }
        guard !keep.isEmpty else {
            cache = []
            nextTokens = nil
            state = nil
            invalidation = nil
            return
        }
        let indices = MLXArray(keep.map { Int32($0) })
        for layer in cache {
            layer.filter(batchIndices: indices)
        }
        batchCacheNeedsTrim = shouldClearCacheAfterBatchResize != nil
        nextTokens = nextTokens?[indices]
        if let stateModel, let current = state, !current.isEmpty {
            state = stateModel.selectGenerationState(current, batchIndices: indices)
        }
    }

    /// The model, when it batches its decoder state.
    private var stateModel: (any BatchedGenerationStateProviding)? {
        model as? any BatchedGenerationStateProviding
    }

    private mutating func trimReplacedBatchCache() {
        guard batchCacheNeedsTrim else { return }
        batchCacheNeedsTrim = false
        guard invalidation == nil else { return }
        let state = cache.flatMap { $0.innerState() }
        guard !state.isEmpty, shouldClearCacheAfterBatchResize?() == true else { return }
        eval(state)
        Memory.clearCache()
    }
}

extension LogitSampler {
    /// Whether `other` is one of the library's samplers drawing from this sampler's random
    /// state, so one call can sample a batch. Never true for a sampler from outside, whose
    /// handling of a `[B, V]` batch is unknown.
    fileprivate func sharesState(with other: LogitSampler) -> Bool {
        switch (self, other) {
        case (is ArgMaxSampler, is ArgMaxSampler):
            return true
        case (let a as TopPSampler, let b as TopPSampler):
            return a.randomState === b.randomState
        case (let a as CategoricalSampler, let b as CategoricalSampler):
            return a.randomState === b.randomState
        default:
            return false
        }
    }
}

/// Generates up to `maxTokens` tokens for every prompt as one batch. Port of mlx-lm's
/// `batch_generate`: the thin loop over ``BatchTokenIterator``.
///
/// - Parameters:
///   - model: the model
///   - prompts: the token prompts
///   - caches: a prompt cache per prompt to continue from, or `nil`
///   - maxTokens: the token limit per prompt
///   - stopTokens: tokens that end a prompt's generation; a stop token is not returned
///   - sampler: the sampler for every prompt
///   - processor: the processor every prompt gets a copy of
///   - prefill: how prompts are prefilled
///   - cacheEvaluationPolicy: cache evaluation roots; see ``KVCacheEvaluationPolicy``
///   - clearCacheAfterBatchResize: evaluate replacement KV buffers and clear MLX's
///     process-wide buffer pool when rows join an active batch or some active rows leave
/// - Returns: the generated tokens per prompt, in order
/// - Throws: the error of the first prompt that cannot join the batch, or an error from a
///   batched forward
public func batchGenerate(
    model: any LanguageModel, prompts: [[Int]], caches: [[KVCache]?]? = nil,
    maxTokens: Int = 128, stopTokens: Set<Int> = [], sampler: LogitSampler = ArgMaxSampler(),
    processor: LogitProcessor? = nil, prefill: PrefillParameters = .init(),
    cacheEvaluationPolicy: KVCacheEvaluationPolicy = .allState,
    clearCacheAfterBatchResize: Bool = false
) throws -> [[Int]] {
    var iterator = BatchTokenIterator(
        model: model, sampler: sampler, processor: processor, stopTokens: stopTokens,
        maxTokens: maxTokens, prefill: prefill, cacheEvaluationPolicy: cacheEvaluationPolicy,
        clearCacheAfterBatchResize: clearCacheAfterBatchResize)
    let ids = iterator.insert(prompts: prompts, caches: caches)
    // On every exit, including a throw from next(): every row, including the ones that ended
    // in the last step, so each processor is finalized once.
    defer { iterator.remove(ids) }
    var results = [Int: [Int]](uniqueKeysWithValues: ids.map { ($0, []) })
    while let events = try iterator.next() {
        for event in events {
            switch event {
            case .token(let id, let token):
                // Every returned token reaches the row's processor, as emitted.
                iterator.recordEmittedToken(id: id, token: token)
                results[id, default: []].append(token)
            case .failed(_, let error):
                throw error
            case .prefill, .finished:
                break
            }
        }
    }
    return ids.map { results[$0] ?? [] }
}

/// A row can group several reference tiles for shared reads without changing its final forward.
package struct GroupedPrefill {
    package let chunks: [Range<Int>]
    package let feed: (Range<Int>, [KVCache]) -> Void

    package init(chunks: [Range<Int>], feed: @escaping (Range<Int>, [KVCache]) -> Void) {
        self.chunks = chunks
        self.feed = feed
    }
}

package protocol GroupedPrefillModel: ResumablePrefillModel {
    func groupedPrefill(_ prompt: LMInput.Text, prefill: PrefillParameters) -> GroupedPrefill?
}

/// A pending row owns its forward and any position or media state until join or removal.
package struct BatchRowPrefill {
    let chunks: [Range<Int>]
    package let forward: (Range<Int>, [KVCache]) -> LMOutput

    package init(chunks: [Range<Int>], forward: @escaping (Range<Int>, [KVCache]) -> LMOutput) {
        self.chunks = chunks
        self.forward = forward
    }
}

/// Only used by the batch iterator for cold token prompts. Unlike ResumablePrefillModel,
/// a row can carry model state through its final forward without opting into MTP prefill.
package protocol BatchTextPrefillModel: BatchedGenerationStateProviding {
    var supportsBatchTextPrefill: Bool { get }
    func batchTextPrefill(_ prompt: LMInput.Text, prefill: PrefillParameters) throws
        -> BatchRowPrefill
}

package protocol ResumableMediaPrefillModel: ResumablePrefillModel {
    /// Return nil for an ordinary text prompt.
    func mediaPrefill(_ input: LMInput, prefill: PrefillParameters) throws -> BatchRowPrefill?
}

/// The tower can share a forward. Text caches and placeholder validation stay per row.
package protocol GroupedImageEncoder: LanguageModel {
    /// Keys are input indices. Omitted rows use the ordinary prepare path.
    func groupedImageFeatures(_ inputs: [LMInput]) throws -> [Int: MLXArray]
    func prepare(
        _ input: LMInput, cache: [KVCache], prefill: PrefillParameters,
        imageFeatures: MLXArray
    ) throws -> PrepareResult
}
