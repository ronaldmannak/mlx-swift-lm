// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon

/// Greedy text prediction using an independently loaded Qwen4 multi-token head.
/// Each iterator owns its target and draft histories. Tokens are returned only
/// after target verification. Sampling, EOS and output limits belong to the caller.
public final class Qwen4MTPGreedyIterator: IteratorProtocol {
    public enum Error: Swift.Error {
        case invalidPrompt, invalidDepth, incompatibleHead
    }

    private let target: Qwen4ExpModel
    private let head: Qwen4MTPHead
    private let cache: [KVCache]
    private let history: CacheList
    private let depth: Int
    private let scratch: Bool
    private var pending: [Int] = []
    private var bonus: Int32 = 0
    private var seed: MLXArray?
    public private(set) var proposed = 0
    public private(set) var accepted = 0

    /// A draft chain starts with the head's prediction for the last target token.
    /// Subsequent steps may write directly to a small private scratch buffer.
    public convenience init(
        target: Qwen4ExpModel, head: Qwen4MTPHead, prompt: [Int],
        draftCount: Int = 3, prefillStepSize: Int = 512,
        scratch: Bool = Qwen4ServingOptions.current.mtpScratch
    ) throws {
        try self.init(
            target: target, head: head, prompt: prompt, draftCount: draftCount,
            prefillStepSize: prefillStepSize, scratch: scratch, checkpoint: nil)
    }

    /// Continue a paired checkpoint. The history contains the target stream at
    /// each preceding position paired with the token one position ahead.
    package init(
        target: Qwen4ExpModel, head: Qwen4MTPHead, prompt: [Int],
        draftCount: Int, prefillStepSize: Int, scratch: Bool,
        checkpoint: (cache: [KVCache], history: CacheList)?
    ) throws {
        guard !prompt.isEmpty, prefillStepSize > 0,
            prompt.allSatisfy({ (0 ..< target.vocabularySize).contains($0) })
        else { throw Error.invalidPrompt }
        guard (1 ... 8).contains(draftCount) else { throw Error.invalidDepth }
        guard head.width == target.configuration.hiddenSize,
            head.streams == target.configuration.hcCount, head.vocabulary == target.vocabularySize
        else { throw Error.incompatibleHead }
        self.target = target
        self.head = head
        self.cache = try checkpoint?.cache.map { $0.copy() } ?? target.newCache(parameters: nil)
        self.history = checkpoint?.history.copy() as? CacheList ?? head.newHistory()
        self.depth = draftCount
        self.scratch = scratch

        // Keep the projection shapes identical to the target's ordinary prefill.
        var ranges = target.prefillChunks(
            for: .init(tokens: MLXArray(prompt.map { Int32($0) })),
            prefill: .init(stepSize: prefillStepSize))
        ranges.append((ranges.last?.upperBound ?? 0) ..< prompt.count)
        for range in ranges where !range.isEmpty {
            let start = range.lowerBound
            let end = range.upperBound
            let ids = MLXArray(prompt[start ..< end].map { Int32($0) }).reshaped(1, -1)
            let h = target.qwen4Backbone.forwardStreams(ids, cache: cache)
            var shifted = prompt[(start + 1) ..< min(end + 1, prompt.count)].map { Int32($0) }
            if end == prompt.count {
                bonus = greedy(h)
                shifted.append(bonus)
                pending = [Int(bonus)]
            }
            let next = advance(MLXArray(shifted).reshaped(1, -1), previous: h, cache: history)
            if end == prompt.count { seed = contiguous(next[0..., (-1)..., 0...]) }
            eval(cache, history, next)
        }
    }

    private func greedy(_ stream: MLXArray) -> Int32 {
        let hidden = target.qwen4Backbone.mix(stream)
        return argMax(target.mtpProjection(hidden, lastOnly: true)[0, -1]).item(Int32.self)
    }

    private func advance(_ ids: MLXArray, previous: MLXArray, cache: CacheList) -> MLXArray {
        head.advance(
            ids, embeddings: target.qwen4Backbone.embedTokens(ids),
            previous: previous, cache: cache)
    }

    /// The default verification path preserves the target's one-token forward
    /// order. A rejected chain never mutates the committed head or target.
    public func next() -> Int? {
        if !pending.isEmpty { return pending.removeFirst() }
        let draft = proposals()
        proposed += draft.count
        var tokens = [Int32]()
        var streams = [MLXArray]()
        for index in 0 ... draft.count {
            let input = MLXArray([bonus]).reshaped(1, 1)
            let stream = target.qwen4Backbone.forwardStreams(input, cache: cache)
            bonus = greedy(stream)
            streams.append(stream)
            tokens.append(bonus)
            guard index < draft.count, bonus == draft[index] else { break }
            accepted += 1
        }
        // Always use verified target streams to advance the committed history.
        let result = advance(
            MLXArray(tokens).reshaped(1, -1),
            previous: concatenated(streams, axis: 1), cache: history)
        seed = contiguous(result[0..., (-1)..., 0...])
        eval(cache, history, seed!)
        pending = tokens.dropFirst().map(Int.init)
        return Int(tokens[0])
    }

    /// Pure with respect to the committed histories. This can also be used to
    /// measure just the draft chain without conflating it with target verification.
    public func proposals(scratch override: Bool? = nil) -> [Int32] {
        var stream = seed!
        let draft = head.draftHistory(history, scratch: override ?? scratch)
        var tokens: [MLXArray] = []
        for index in 0 ..< depth {
            let next = argMax(target.mtpProjection(head.mix(stream)), axis: -1).asType(.int32)
            tokens.append(next)
            if index + 1 < depth {
                stream = advance(next, previous: stream, cache: draft)
            }
        }
        return concatenated(tokens, axis: 1).asArray(Int32.self)
    }
}

/// Use this head with MTPSpeculativeTokenIterator and an explicit rewind cache.
extension Qwen4MTPHead {
    /// Build an edit drafter for a loaded, resident Qwen4 35B-A3B target.
    /// Load the predictor weights and enter inference mode before creating the iterator.
    /// Use greedy decoding with up to 16 positions and a matching cache rewind window.
    public convenience init(
        _ configuration: Qwen4ExpConfiguration, deltaNorms: Bool,
        copyingFrom target: Qwen4ExpModel
    ) throws {
        guard target.isResident35BA3B,
            configuration.text.hiddenSize == target.configuration.hiddenSize,
            configuration.text.vocabularySize == target.vocabularySize,
            configuration.text.hcCount == target.configuration.hcCount,
            let plan = Qwen4Proposals(
                head: target.mtpVocabulary, threshold: 0.6, copyEnabled: true)
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen4MTPHead", expected: "resident Qwen4 35B-A3B with a Q6 output head",
                actual: "incompatible target or vocabulary")
        }
        self.init(configuration, deltaNorms: deltaNorms, proposals: plan)
    }
}

/// The predictor drafts autoregressively. The target verifies the entire block once.
extension Qwen4MTPHead: VariableMTPDrafter, GreedyPrefixMTPDrafter {
    public var maximumBlockSize: Int? { proposals?.copyEnabled == true ? 16 : 8 }
    public var requiresSharedTargetKV: Bool { false }
    public var requiresPromptPrefill: Bool { true }
    // The iterator also permits sampling for explicitly enabled plain chat rounds.
    public var requiresGreedySampling: Bool { proposals?.copyEnabled != true }

    public func validateCompatibility(with target: any LanguageModel) throws {
        // Only the plain chat head has a transactional partial-cache verifier.
        guard let qwen = target as? Qwen4ExpModel,
            proposals == nil
                ? qwen.qwen4Backbone.supportsMTPVerification
                : qwen.qwen4Backbone.supportsBlockVerification,
            !training, proposals?.matches(qwen.mtpVocabulary) ?? true,
            width == qwen.configuration.hiddenSize, streams == qwen.configuration.hcCount,
            vocabulary == qwen.vocabularySize
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen4MTPHead", expected: "matching Qwen4 text model in inference mode",
                actual: String(describing: type(of: target)))
        }
    }

    public func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: [newHistory()])
    }

    public func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus: MLXArray, positionDeltas: MLXArray?, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        let shifted = concatenated([
            promptTokens.flattened()[(state.nextPosition + 1)...].asType(.int32),
            firstBonus.flattened().asType(.int32),
        ])
        if let proposals {
            let context = Qwen4ProposalContext(proposals)
            context.append(promptTokens.asArray(Int32.self) + [firstBonus.item(Int32.self)])
            state.qwen4Context = context
        }
        absorb(target as! Qwen4ExpModel, shifted, targetHidden, &state)
    }

    private func absorb(
        _ target: Qwen4ExpModel, _ shifted: MLXArray, _ hidden: MLXArray,
        _ state: inout MTPDrafterState
    ) {
        let ids = shifted.reshaped(1, -1)
        let result = advance(
            ids, embeddings: target.qwen4Backbone.embedTokens(ids),
            previous: hidden, cache: state.cache[0] as! CacheList)
        state.seedHidden = contiguous(result[0..., (-1)..., 0...])
        state.nextPosition += ids.size
        asyncEval(state.cache, state.seedHidden!)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        absorb(target as! Qwen4ExpModel, lastToken, lastHidden, &state)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        let model = target as! Qwen4ExpModel
        if let copy = state.qwen4Context?.copied(limit: blockSize - 1) {
            return MLXArray(copy).reshaped(1, -1)
        }
        var stream = state.seedHidden!
        let limit = proposals?.threshold == nil ? min(blockSize, 8) : min(blockSize, 3)
        func chatToken(_ hidden: MLXArray) -> MLXArray {
            let logits = model.mtpProjection(mix(hidden))
            if proposals == nil, let proposal = sampler as? DraftProposalSampler,
                proposal.sampleQwen4Chat
            {
                // Suppression and filtering expect rows. Keep the head's [1, 1] token shape.
                return proposal.sample(logits: logits.reshaped(1, -1)).asType(.int32)
                    .reshaped(1, 1)
            }
            return argMax(logits, axis: -1).asType(.int32)
        }
        // One chat proposal reads the seed without forking or advancing the head's KV.
        if limit == 2, proposals == nil {
            return chatToken(stream)
        }
        let history = draftHistory(state.cache[0] as! CacheList, scratch: true)
        var tokens = [MLXArray]()
        for i in 1 ..< limit {
            let token: MLXArray
            if let proposals, let context = state.qwen4Context {
                let (next, keepGoing) = proposals.propose(
                    mix(stream), context: context, checkDepth: i == 1 && limit > 2)
                token = next
                if !keepGoing {
                    return context.adaptive ? MLXArray.zeros([1, 0], dtype: .int32) : token
                }
            } else {
                token = chatToken(stream)
            }
            tokens.append(token)
            if i + 1 < limit {
                stream = advance(
                    token, embeddings: model.qwen4Backbone.embedTokens(token),
                    previous: stream, cache: history)
            }
        }
        return concatenated(tokens, axis: 1)
    }

    package func commitGreedyPrefix(
        target: any LanguageModel, targetHidden: MLXArray, tokens: [Int],
        state: inout MTPDrafterState
    ) {
        // The verifier already read these IDs. Rebuilding them from the drafts
        // would require another synchronization for the edit history.
        let ids = tokens.map { Int32($0) }
        state.qwen4Context?.append(ids, accepted: ids.count - 1)
        absorb(
            target as! Qwen4ExpModel, MLXArray(ids), targetHidden[0..., ..<ids.count, 0...], &state)
    }

    public func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, positionDeltas: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        let shifted = concatenated([
            draftTokens.flattened()[..<acceptedCount].asType(.int32),
            finalToken.flattened().asType(.int32),
        ])
        state.qwen4Context?.append(shifted.asArray(Int32.self), accepted: acceptedCount)
        absorb(
            target as! Qwen4ExpModel, shifted, targetHidden[0..., ..<(acceptedCount + 1), 0...],
            &state)
    }
}
