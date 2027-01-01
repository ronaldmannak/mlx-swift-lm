// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

/// Ordinary decoding that also checks spans copied from the prompt, for a reply that repeats
/// most of its input. It needs no draft model.
///
/// When the last six tokens occur earlier, one target call checks the tokens that followed them.
/// The first mismatch ends the copy with the target's own token. Between copies this is
/// ``TokenIterator``'s pipelined loop, so a reply that copies nothing runs at its speed.
@_spi(Pico) public struct PromptCopyTokenIterator: TokenIteratorProtocol {
    private var base: TokenIterator
    private let blockSize: Int
    private var copies: Bool
    private var lookup = VerifiedPromptLookup()
    /// Whether `base.y`, the token returned next, is in `lookup` already.
    private var nextIsKnown = false
    /// The tokens a round settled. The cache holds all of them.
    private var pending = [Int]()
    private var pendingIndex = 0
    private var telemetry = SpeculativeDecodingTelemetry()

    /// - Parameters:
    ///   - base: a new iterator whose cache can step back over a round. With any other cache, log
    ///     probabilities or a penalty, this only decodes ordinarily.
    ///   - prompt: the whole prompt, including a part `base` found in its cache.
    ///   - blockSize: the most positions one round checks, the token before the copy included.
    public init(_ base: TokenIterator, prompt: [Int], blockSize: Int) {
        precondition(blockSize >= 3, "a copy has at least two tokens")
        self.base = base
        self.blockSize = blockSize
        copies =
            base.logProbabilityTopK == nil
            && (base.processor == nil || base.processor is SuppressTokensProcessor)
        if copies {
            if let probe = base.cacheStorage.beginRound(maximumPositions: blockSize) {
                base.cacheStorage.rollback(probe)
            } else {
                copies = false
            }
        }
        lookup.append(prompt.map { Int32($0) })
    }

    public var maxTokens: Int? { base.maxTokens }
    public var tokenCount: Int { telemetry.emittedTokenCount }
    public var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    public var state: LMOutput.State? { base.state }
    public var evictedTokenCount: Int { base.evictedTokenCount }
    public var reasoningTokenCount: Int? { base.reasoningTokenCount }
    public var lastLogProbabilities: DeferredTokenLogProbabilities? { base.lastLogProbabilities }
    public var failure: (any Error)? { base.failure }
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        telemetry.roundCount > 0 ? telemetry : nil
    }

    public mutating func next() -> Int? {
        if pendingIndex == pending.count {
            let remaining = (base.maxTokens ?? .max) - tokenCount
            guard remaining > 0, base.failure == nil else { return nil }
            pending.removeAll(keepingCapacity: true)
            pendingIndex = 0
            // Reading the next token early costs the overlap with the step after it, so only do
            // so when a copy is likely.
            if copies, remaining > 2, nextIsKnown || lookup.expectsCopy() {
                autoreleasepool { checkCopy(limit: Swift.min(blockSize, remaining) - 1) }
            }
            if pending.isEmpty {
                guard let token = base.next() else { return nil }
                if !nextIsKnown { lookup.append([Int32(token)]) }
                nextIsKnown = false
                telemetry.recordPlainStep()
                telemetry.recordGeneratedToken()
                return token
            }
        }
        pendingIndex += 1
        telemetry.recordGeneratedToken()
        return pending[pendingIndex - 1]
    }

    private mutating func checkCopy(limit: Int) {
        let next = base.y.tokens.item(Int.self)
        if !nextIsKnown {
            lookup.append([Int32(next)])
            nextIsKnown = true
        }
        guard let copy = lookup.copied(limit: limit) else { return }
        let storage = base.cacheStorage
        guard let round = storage.beginRound(maximumPositions: copy.count + 1) else {
            copies = false
            return
        }
        var state = base.state ?? LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = []
        let input = LMInput.Text(tokens: MLXArray([Int32(next)] + copy))
        let (model, sampler) = (base.model, base.sampler)
        // Each target reads only its own flag. Sharing keeps every bit of the output projection.
        let result = RepeatableDecode.$isOn.withValue(sampler.repeatsTokens) {
            Qwen4Verification.$shareWeights.withValue(true) {
                Inkling2Verification.$shareHead.withValue(true) {
                    model(input[text: .newAxis], cache: round.caches, state: state)
                }
            }
        }
        // Row i is conditioned on the copy up to i, so sampling the rows on their own and keeping
        // those that agree with the copy follows the target's distribution.
        let rows = result.logits[0, (-(copy.count + 1))..., 0...]
        let sampled = sampler.sample(logits: base.processor?.process(logits: rows) ?? rows)
        #if MLX_LM_NATIVE_ID_READBACK
        let tokens = HostIDReadback.integers(sampled)
        #else
        let tokens = sampled.asArray(Int.self)
        #endif
        let accepted = zip(copy, tokens).prefix { Int($0) == $1 }.count

        storage.commit(round, retaining: accepted + 1)
        base.kvCachePlan.apply(to: storage)
        base.y = .init(tokens: sampled[accepted ..< accepted + 1])
        pending = [next] + tokens[..<accepted]
        lookup.append(tokens[...accepted].map { Int32($0) }, accepted: accepted)
        telemetry.recordRound(
            drafted: copy.count, accepted: accepted, targetVerified: copy.count + 1,
            draftModelCalls: 0)
    }

    public mutating func recordEmittedToken(_ token: Int) { base.recordEmittedToken(token) }
    public mutating func discardGeneratedToken() { telemetry.discardGeneratedToken() }
    public func synchronizeGeneration() { base.synchronizeGeneration() }
}

extension PromptCopyTokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        // Tokens the consumer never took leave the cache.
        base.cacheStorage.rewindLastRound(pending.count - pendingIndex)
        base.finalizeGeneration()
    }
}

extension PromptCopyTokenIterator: MTPStatsCollecting {
    public var proposedDraftTokens: Int { telemetry.draftTokenCount }
    public var acceptedDraftTokens: Int { telemetry.acceptedDraftTokenCount }
    public var passthroughReason: String? { nil }
}
