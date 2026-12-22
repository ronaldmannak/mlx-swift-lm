// Copyright © 2026 PicoMLX

import Foundation
import MLX

/// Only drafters with independent sliding contexts and no shared target K/V opt in.
package protocol GroupedWindowDraft: WindowedMTPDrafterModel {
    func canGroup(target: any LanguageModel) -> Bool
    func draftRows(
        target: any LanguageModel, anchors: MLXArray, states: [MTPDrafterState], blockSize: Int,
        samplers: [any LogitSampler]
    ) -> MLXArray
}

/// A group of independently admitted streams. Each caller owns its own sampling,
/// termination, rewind and telemetry. A ready stream can verify ready peers with it.
@_spi(Pico) public final class WindowedMTPBatch: @unchecked Sendable {
    private let lock = NSLock()
    private final class Entry {
        weak var row: Row?
        init(_ row: Row) { self.row = row }
    }
    private var entries = [Entry]()
    private var peak = 0
    private var grouped = 0
    public var peakVerificationRows: Int { lock.withLock { peak } }
    public var groupedRounds: Int { lock.withLock { grouped } }

    /// The maximum number of rows per forward, independent of the number of waiting streams.
    public static let width = 8
    /// Bound transient copies of full-attention histories. Longer histories continue solo.
    public static let contextLimit = 2048
    /// A padded row can need at most this much additional KV storage per layer.
    public static let maximumPadding = 256

    public init() {}

    /// Transfer an iterator to the group. Callers must not retain a second working copy.
    public func insert(_ iterator: consuming MTPSpeculativeTokenIterator)
        -> any TokenIteratorProtocol
    {
        let row = Row(group: self, iterator: iterator)
        lock.withLock {
            entries.removeAll { $0.row == nil }
            entries.append(Entry(row))
        }
        return row
    }

    private func step(_ first: Row) -> Int? {
        guard !first.ended, !first.stopping else { return nil }
        if first.staged == nil, let width = first.base.readyWidth {
            var rows = [first]
            for entry in entries where rows.count < Self.width {
                guard let row = entry.row, row !== first, !row.ended, !row.stopping,
                    row.staged == nil,
                    row.base.mainModel === first.base.mainModel,
                    row.base.drafter === first.base.drafter,
                    abs(
                        row.base.mainCacheStorage.processedTokenCount
                            - first.base.mainCacheStorage.processedTokenCount) <= Self
                        .maximumPadding / 2,
                    row.base.readyWidth == width
                else { continue }
                rows.append(row)
            }
            if rows.count > 1,
                let results = MTPSpeculativeTokenIterator.verifyRows(
                    rows.map { $0.base }, width: width)
            {
                peak = max(peak, rows.count)
                grouped += 1
                for (row, result) in zip(rows, results) {
                    row.staged = result
                }
            }
        }
        // A peer may still be deciding whether its last bonus was EOS. Only its
        // own next() authorizes committing that anchor and advancing its sampler.
        if let verified = first.staged {
            first.staged = nil
            first.base.enqueueVerified(verified)
        }
        return first.base.next()
    }

    private final class Row: GenerationFinalizingTokenIterator, MTPStatsCollecting {
        let group: WindowedMTPBatch
        var base: MTPSpeculativeTokenIterator
        var staged: VerifiedWindowRow?
        var stopping = false
        var ended = false
        let maxTokens: Int?
        let promptPrefillTime: TimeInterval

        init(group: WindowedMTPBatch, iterator: MTPSpeculativeTokenIterator) {
            self.group = group
            base = iterator
            maxTokens = iterator.maxTokens
            promptPrefillTime = iterator.promptPrefillTime
        }

        var tokenCount: Int { group.lock.withLock { base.tokenCount } }
        var reasoningTokenCount: Int? { group.lock.withLock { base.reasoningTokenCount } }
        var state: LMOutput.State? { group.lock.withLock { base.state } }
        var lastLogProbabilities: DeferredTokenLogProbabilities? {
            group.lock.withLock { base.lastLogProbabilities }
        }
        var evictedTokenCount: Int { group.lock.withLock { base.evictedTokenCount } }
        var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
            group.lock.withLock { base.speculativeDecodingTelemetry }
        }
        var proposedDraftTokens: Int { group.lock.withLock { base.proposedDraftTokens } }
        var acceptedDraftTokens: Int { group.lock.withLock { base.acceptedDraftTokens } }
        var passthroughReason: String? { group.lock.withLock { base.passthroughReason } }

        func next() -> Int? {
            group.lock.withLock { autoreleasepool { group.step(self) } }
        }
        func recordEmittedToken(_ token: Int) {
            group.lock.withLock { base.recordEmittedToken(token) }
        }
        func discardGeneratedToken() {
            group.lock.withLock {
                stopping = true
                staged = nil
                base.discardGeneratedToken()
            }
        }
        func synchronizeGeneration() { group.lock.withLock { base.synchronizeGeneration() } }
        func finalizeGeneration() {
            group.lock.withLock {
                guard !ended else { return }
                ended = true
                staged = nil
                base.finalizeGeneration()
            }
        }
    }
}

struct VerifiedWindowRow {
    let drafts: MLXArray
    let output: LMOutput
    let writes: [(MLXArray, MLXArray)]
}

extension MTPSpeculativeTokenIterator {
    /// A temporary merged view leaves each live ring untouched until its own
    /// acceptance decision. Only the new block passes through the normal round commit.
    static func verifyRows(_ rows: [Self], width: Int) -> [VerifiedWindowRow]? {
        guard let first = rows.first, let draft = first.drafter as? any GroupedWindowDraft else {
            return nil
        }
        let offsets = rows.map { $0.mainCacheStorage.processedTokenCount }
        guard let low = offsets.min(), let high = offsets.max(),
            high - low <= WindowedMTPBatch.maximumPadding
        else { return nil }
        let states = rows.compactMap { $0.drafterState }
        guard states.count == rows.count,
            rows.allSatisfy({ $0.mainCache.count == first.mainCache.count }),
            let caches = try? first.mainCache.indices.map({ layer in
                try mergeCaches(rows.map { $0.mainCache[layer] })
            })
        else { return nil }

        let anchors = concatenated(rows.map { $0.y.tokens.reshaped(1, 1) })
        let proposals = draft.draftRows(
            target: first.mainModel, anchors: anchors, states: states, blockSize: width,
            samplers: rows.map { $0.draftSampler })
        var flags = LMOutput.State()
        flags[mtpEmitFlagKey] = true
        flags[mtpTargetLayerIdsKey] = draft.targetLayerIds
        let result = first.mainModel(
            LMInput.Text(tokens: concatenated([anchors, proposals], axis: 1)),
            cache: caches, state: flags)
        guard let hidden = result.state?[mtpLastHiddenStatesKey],
            hidden.dim(0) == rows.count, hidden.dim(1) == width,
            result.logits.dim(0) == rows.count, result.logits.dim(1) == width,
            caches.allSatisfy({ cache in
                let entries = cache.state
                return entries.count >= 2
                    && entries.prefix(2).allSatisfy {
                        $0.ndim == 4 && $0.dim(0) == rows.count && $0.dim(2) >= width
                    }
            })
        else { return nil }
        let writes = caches.map { cache in
            cache.state.prefix(2).map { $0[0..., 0..., (-width)..., 0...] }
        }
        return rows.indices.map { i in
            let range = i ..< i + 1
            var state = LMOutput.State()
            state[mtpLastHiddenStatesKey] = hidden[range]
            state[mtpSharedKVSourceIndicesKey] = [:]
            return VerifiedWindowRow(
                drafts: proposals[range],
                output: LMOutput(logits: result.logits[range], state: state),
                writes: writes.map { ($0[0][range], $0[1][range]) })
        }
    }
}
