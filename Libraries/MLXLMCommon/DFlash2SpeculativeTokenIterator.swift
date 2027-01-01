// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Why a ``DFlash2SpeculativeTokenIterator`` could not be built.
public enum DFlash2SpeculationError: Error, Equatable {
    /// The target model does not conform to ``DFlash2TargetModel``.
    case unsupportedTarget
    /// The cache or the requested KV cache configuration has entries the verify
    /// pass cannot write, such as quantized or rotating attention caches.
    case unsupportedCache
    /// Per-token log-probability reporting is unsupported.
    case unsupportedLogProbabilities
    /// The processor cannot safely observe draft tokens that may be rejected.
    case unsupportedProcessor
    /// The drafter was distilled for a target of another shape.
    case geometryMismatch(drafter: DFlash2Geometry, target: DFlash2Geometry)
    /// DFlash2 speculation covers text-only prompts.
    case textOnly
    /// `prefilledPrefixTokens` must leave at least one prompt token.
    case promptTooShort
    /// The block size is below 2 or above the drafter's.
    case unsupportedBlockSize(requested: Int, maximum: Int)
}

/// Targets whose plain scratch KV rows are valid only for a restricted request.
package protocol RestrictedDFlash2Target {
    func validateDFlash2(
        drafter: any DFlash2DrafterModel, input: LMInput, prefilledPrefixTokens: Int,
        parameters: GenerateParameters, blockSize: Int
    ) throws
}

/// Keep the ordinary prompt schedule and next-token projection while collecting every hidden row.
package protocol DFlash2NextTokenTarget {
    func dflash2NextTokenPrefill(
        _ tokens: MLXArray, cache: [KVCache], captureLayers: [Int]
    ) -> (logits: MLXArray, hidden: [MLXArray])
}

/// A DFlash2 target that keeps ordinary prompt chunking and one-token arithmetic.
package protocol OrderedDFlash2Target {
    /// When allowed, return only the matching prefix and its first correction row.
    func verifyInOrder(
        _ request: DFlash2VerifyRequest, cache: [KVCache], stopAtRejection: Bool
    ) -> DFlash2VerifyResult
}

/// A single-stream v1 target that can check proposals at ordinary decode width.
package protocol OrderedDFlashV1Target {
    func verifyDFlashV1InOrder(
        _ request: DFlash2VerifyRequest, cache: [KVCache], stopAtRejection: Bool
    ) -> DFlash2VerifyResult
}

/// Token iterator for DFlash2 block speculative decoding.
///
/// Each round verifies `[anchor, draft_1, ..., draft_{S-1}]`. Grouped targets
/// pipeline the next round with the current one. Greedy Qwen3.5 v1, Noema and Ripple check
/// proposals in order, using the exact position of the accepted prefix.
///
/// Greedy rounds accept the longest prefix that matches the target's argmax.
/// Unseeded sampled rounds use rejection sampling against the drafter's candidate
/// distribution. Seeded sampling uses ``TokenIterator`` to preserve its exact random stream.
/// A grouped pass can sum in a different order than a one-token step, so greedy
/// output can differ from ``TokenIterator`` where the top two logits nearly tie.
public struct DFlash2SpeculativeTokenIterator: TokenIteratorProtocol {
    let target: any DFlash2TargetModel
    let drafter: any DFlash2DrafterModel

    var cache: [KVCache]
    var drafterState: DFlash2DrafterState

    var processor: LogitProcessor?
    let sampler: LogitSampler
    /// Masks suppressed ids in the draft logits; the processor masks them in the target's.
    let draftSuppressor: SuppressTokensProcessor?
    let temperature: Float
    let topP: Float
    let topK: Int
    let minP: Float
    /// One stream for the first token, the drafts and the acceptance, so no key is drawn twice.
    let randomState: MLXRandom.RandomState

    public let maxTokens: Int?
    private let eosTokenIds: Set<Int>
    private let recurrentCaches: [MambaCache]
    private var ordinary: TokenIterator?
    private var ordinaryReachedEOS = false
    /// Tokens per verify pass: one anchor plus `blockSize - 1` drafts.
    public let blockSize: Int

    public private(set) var promptPrefillTime: TimeInterval = 0

    private var pendingTokens = [Int]()
    private var pendingIndex = 0
    /// Drafts the last round accepted, for ``finalizeGeneration()``.
    private var committedAcceptedCount = 0
    /// Tokens produced so far, drained or pending.
    private var producedTokens = 0

    /// A round whose verify pass is scheduled but whose accept is unknown.
    private struct Round {
        var drafts: MLXArray
        var candidates: MLXArray
        var probabilities: MLXArray?
        var width: Int
        var verify: DFlash2VerifyResult
    }

    private var inFlight: Round?
    /// Synchronous ordered checks wait until the caller drains the ready tokens.
    private var deferred: (anchor: MLXArray, hidden: MLXArray)?
    /// Absolute position of the in-flight round's anchor.
    private var anchorPosition = 0
    /// Recurrent captures of the last committed round, for ``finalizeGeneration()``.
    private var committedCaptures: [GatedDeltaCapture] = []

    private var profiler: DFlash2Profiler?
    private var pairedRows = false
    private var telemetry = SpeculativeDecodingTelemetry()
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        telemetry.roundCount > 0 ? telemetry : nil
    }
    /// Drafts the consumer took, including a stop token consumed by the generation loop.
    public var acceptedCount: Int { telemetry.acceptedDraftTokenCount }
    /// All proposals submitted for verification, including any in flight at an early stop.
    public var proposedCount: Int { telemetry.draftTokenCount }

    private var greedy: Bool { temperature <= 0 }

    private var orderedTarget: (any OrderedDFlashV1Target)? {
        guard greedy, (drafter as? any BatchedDFlashDrafterModel)?.supportsBatchedDFlashV1 == true
        else { return nil }
        return target as? any OrderedDFlashV1Target
    }

    private var orderedV2: (any OrderedDFlash2Target)? {
        greedy ? target as? any OrderedDFlash2Target : nil
    }

    private var verifiesInOrder: Bool {
        orderedTarget != nil || orderedV2 != nil
    }

    /// The caller handles stop tokens.
    public init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any DFlash2DrafterModel,
        mainCache: [KVCache]? = nil,
        prefilledPrefixTokens: Int = 0,
        parameters: GenerateParameters,
        blockSize: Int? = nil,
        components: GenerationComponents = .init()
    ) throws {
        try self.init(
            input: input, mainModel: mainModel, drafter: drafter, mainCache: mainCache,
            prefilledPrefixTokens: prefilledPrefixTokens, parameters: parameters,
            blockSize: blockSize, components: components, eosTokenIds: [])
    }

    /// - Parameters:
    ///   - input: the prompt, text only.
    ///   - mainModel: the target; must conform to ``DFlash2TargetModel``.
    ///   - drafter: a DFlash2 drafter distilled for `mainModel`'s shape.
    ///   - mainCache: a target cache to decode over. `input` continues after
    ///     the positions it already holds.
    ///   - prefilledPrefixTokens: leading positions of `input` that `mainCache`
    ///     already holds; only the rest is prefilled.
    ///   - parameters: sampling and generation limits. Non-nil `logProbabilities` is rejected.
    ///   - blockSize: tokens per verify pass, 2 through the drafter's; `nil` uses the drafter's.
    ///   - components: generation hooks such as a custom logit processor.
    ///   - eosTokenIds: return the first matching token, then stop. Empty leaves stopping to the caller.
    public init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any DFlash2DrafterModel,
        mainCache: [KVCache]? = nil,
        prefilledPrefixTokens: Int = 0,
        parameters: GenerateParameters,
        blockSize: Int? = nil,
        components: GenerationComponents = .init(),
        eosTokenIds: Set<Int>
    ) throws {
        guard parameters.logProbabilities == nil else {
            throw DFlash2SpeculationError.unsupportedLogProbabilities
        }
        guard let target = mainModel as? DFlash2TargetModel else {
            throw DFlash2SpeculationError.unsupportedTarget
        }
        guard
            drafter.targetGeometry.accepts(target.dflash2Geometry, layerIds: drafter.targetLayerIds)
        else {
            throw DFlash2SpeculationError.geometryMismatch(
                drafter: drafter.targetGeometry, target: target.dflash2Geometry)
        }
        let blockSize = blockSize ?? drafter.blockSize
        guard blockSize >= 2, blockSize <= drafter.blockSize else {
            throw DFlash2SpeculationError.unsupportedBlockSize(
                requested: blockSize, maximum: drafter.blockSize)
        }
        guard input.image == nil, input.video == nil, input.audio == nil else {
            throw DFlash2SpeculationError.textOnly
        }
        let promptLength = input.text.tokens.dim(-1)
        guard prefilledPrefixTokens >= 0, prefilledPrefixTokens < promptLength else {
            throw DFlash2SpeculationError.promptTooShort
        }
        self.target = target
        self.drafter = drafter
        self.eosTokenIds = eosTokenIds
        self.temperature = parameters.temperature
        self.topP = parameters.topP
        self.topK = parameters.topK
        self.minP = parameters.minP
        self.randomState = MLXRandom.RandomState()
        self.maxTokens = parameters.maxTokens
        self.blockSize = blockSize

        // Proposal and rejection draws would change the seeded target sequence.
        // Choose ordinary decoding before DFlash2 validates or writes scratch rows.
        if parameters.seed != nil, parameters.temperature != 0 {
            let plan = try parameters.kvCachePlan()
            let storage = KVCacheStorage(
                try mainCache ?? target.newCache(parameters: parameters), plan: plan)
            var suffix = input
            if prefilledPrefixTokens > 0 {
                guard storage.processedTokenCount == prefilledPrefixTokens else {
                    throw DFlash2SpeculationError.unsupportedCache
                }
                suffix = LMInput(text: input.text[.ellipsis, prefilledPrefixTokens...])
            }
            let iterator = try TokenIterator(
                input: suffix, model: mainModel, cacheStorage: storage, parameters: parameters,
                components: components, processorPrompt: input.text.tokens)
            self.ordinary = iterator
            self.promptPrefillTime = iterator.promptPrefillTime
            self.cache = iterator.cache
            self.recurrentCaches = []
            self.drafterState = DFlash2DrafterState(contextCaches: [])
            self.processor = nil
            self.draftSuppressor = nil
            self.sampler = iterator.sampler
            return
        }

        if let restricted = target as? any RestrictedDFlash2Target {
            try restricted.validateDFlash2(
                drafter: drafter, input: input, prefilledPrefixTokens: prefilledPrefixTokens,
                parameters: parameters, blockSize: blockSize)
        }
        // The verify pass writes plain attention rows: no compression or capacity.
        if let configuration = try parameters.kvCachePlan().configuration,
            configuration.capacity != nil || configuration.strategy != .fullPrecision
        {
            throw DFlash2SpeculationError.unsupportedCache
        }
        let cache = try mainCache ?? target.newCache(parameters: parameters)
        guard target.dflash2SupportsCache(cache) else {
            throw DFlash2SpeculationError.unsupportedCache
        }
        try components.validate(parameters: parameters)
        let processor = components.logitProcessor(parameters: parameters, model: mainModel)
        guard processor?.supportsDraftReplay ?? true else {
            throw DFlash2SpeculationError.unsupportedProcessor
        }

        self.cache = cache
        self.recurrentCaches = cache.compactMap { $0 as? MambaCache }
        self.drafterState = drafter.makeState()
        self.processor = processor
        self.draftSuppressor = makeSuppressTokensProcessor(model: mainModel)
        self.sampler = parameters.sampler()

        if orderedV2 != nil, orderedTarget == nil {
            pairedRows = processor == nil && DFlash2Profile.pairedRows
            if let observer = DFlash2Profile.onUpdate {
                profiler = DFlash2Profiler(observer: observer)
            }
        }
        let prefillStart = Date.timeIntervalSinceReferenceDate
        try prepare(
            input: input, prefilledPrefixTokens: prefilledPrefixTokens,
            prefill: parameters.prefill)
        self.promptPrefillTime = Date.timeIntervalSinceReferenceDate - prefillStart
    }

    // MARK: Prefill

    /// Chunked prefill that keeps the last `contextWindow` captured rows as the
    /// drafter's first context, then samples the first token and builds round 0.
    private mutating func prepare(
        input: LMInput, prefilledPrefixTokens: Int, prefill: PrefillParameters
    ) throws {
        processor?.prompt(input.text.tokens)
        let promptTokens = input.text.tokens
        let promptLength = promptTokens.dim(0)
        // The cache may hold positions `input` does not repeat, as when `input`
        // is the uncached tail of a conversation. Positions below are absolute;
        // `origin` is where `input`'s first token sits.
        let cached =
            (cache.first(where: { type(of: $0) == KVCacheSimple.self }) ?? cache.first)?.offset
            ?? 0
        if prefilledPrefixTokens > 0 {
            precondition(
                cached == prefilledPrefixTokens,
                "cache holds \(cached) positions, prefilledPrefixTokens is \(prefilledPrefixTokens)"
            )
        }
        let origin = cached - prefilledPrefixTokens
        prefill.prefix?(cached)

        let window = drafter.contextWindow
        let captureLayers = drafter.targetLayerIds
        let nextTokenTarget = greedy ? target as? any DFlash2NextTokenTarget : nil
        var hiddenWindow: MLXArray? = nil
        func forward(_ range: Range<Int>) -> MLXArray {
            let chunk = promptTokens[range].expandedDimensions(axis: 0)
            let result =
                nextTokenTarget?.dflash2NextTokenPrefill(
                    chunk, cache: cache, captureLayers: captureLayers)
                ?? target.dflash2Prefill(chunk, cache: cache, captureLayers: captureLayers)
            var hidden = concatenatedHidden(result.hidden)
            if let existing = hiddenWindow {
                hidden = concatenated([existing, hidden], axis: 1)
            }
            let rows = hidden.dim(1)
            if rows > window {
                hidden = hidden[0..., (rows - window)..., 0...]
            }
            hiddenWindow = hidden
            return result.logits
        }

        let total = promptLength - prefilledPrefixTokens
        // Match LLMModel.prepare for these targets. Splitting off the last token of a short
        // prompt changes the target state before the first proposal.
        let step = prefill.resolvedStepSize()
        let reservation =
            (verifiesInOrder || nextTokenTarget != nil)
                && (total <= step || prefill.chunking == .remainder)
            ? Swift.min(total, step) : 1
        let processed = try prefill.forEachChunk(total: total, reserving: reservation) { range in
            _ = forward(range.shifted(by: prefilledPrefixTokens))
            asyncEval(cache.flatMap { $0.innerState() } + [hiddenWindow!])
        }
        let logits = forward((prefilledPrefixTokens + processed) ..< promptLength)
        prefill.progress?(total, total)
        if let maxTokens, maxTokens <= 0 { return }

        var last = logits[0..., -1, 0...]
        last = processor?.process(logits: last) ?? last
        let token = sampleFirstToken(last)
        eval(token)
        let first = token.item(Int.self)
        pendingTokens.append(first)
        producedTokens = 1
        anchorPosition = origin + promptLength
        guard !eosTokenIds.contains(first), draftCount(producedAtLeast: 1) != nil else { return }
        let anchor = token.reshaped([1])
        if verifiesInOrder && processor == nil {
            deferred = (anchor, hiddenWindow!)
        } else {
            buildCommittedRound(anchor: anchor, context: hiddenWindow!)
        }
    }

    /// A prompt tail or an ordered match contains only committed rows.
    private mutating func buildCommittedRound(anchor: MLXArray, context: MLXArray) {
        let contextRows = buildRound(
            anchor: anchor,
            validRows: MLXArray(Int32(context.dim(1))),
            targetHidden: context,
            contextPosition: anchorPosition - context.dim(1),
            position: MLXArray([Int32(anchorPosition)]),
            positionUpperBound: anchorPosition,
            producedAtLeast: producedTokens)
        for contextCache in drafterState.contextCaches {
            contextCache.resolve(newest: contextRows, valid: contextRows)
        }
    }

    /// The first token. Sampled rounds draw it from `randomState`, the stream
    /// the drafts and the acceptance use: a sampler seeded alike would reuse
    /// its first key for the drafts and correlate them with the anchor.
    private func sampleFirstToken(_ logits: MLXArray) -> MLXArray {
        guard !greedy else { return sampler.sample(logits: logits) }
        let probabilities = speculativeSamplingProbabilities(
            logits, temperature: temperature, topP: topP, minP: minP, topK: topK)
        return withRandomState(randomState) { categorical(log(probabilities)) }
    }

    private func concatenatedHidden(_ layers: [MLXArray]) -> MLXArray {
        layers.count == 1 ? layers[0] : concatenated(layers, axis: -1)
    }

    // MARK: Rounds

    /// Drafts in the next round, fewer near `maxTokens`. `producedAtLeast` is
    /// the fewest tokens produced before that round runs.
    private func draftCount(producedAtLeast: Int) -> Int? {
        guard let maxTokens else { return blockSize - 1 }
        guard maxTokens > producedAtLeast else { return nil }
        return Swift.min(blockSize - 1, maxTokens - producedAtLeast)
    }

    /// Schedule one round from possibly lazy inputs: the proposal, then the
    /// verify pass over it. Returns the context rows appended to the drafter.
    @discardableResult
    private mutating func buildRound(
        anchor: MLXArray, validRows: MLXArray, targetHidden: MLXArray,
        contextPosition: Int, position: MLXArray, positionUpperBound: Int,
        producedAtLeast: Int
    ) -> Int {
        guard let drafts = draftCount(producedAtLeast: producedAtLeast) else {
            inFlight = nil
            return 0
        }
        profiler?.begin()
        let masks = MLXArray(Array(repeating: Int32(drafter.maskTokenId), count: drafts))
        let block = concatenated([anchor.asType(.int32), masks]).expandedDimensions(axis: 0)
        var proposalRequest = DFlash2ProposalRequest(
            block: block, targetHidden: targetHidden, contextPosition: contextPosition,
            validRows: validRows, temperature: temperature, suppressedTokens: draftSuppressor)
        proposalRequest.profiler = profiler
        // Drafts and rejection draws share this iterator's random state.
        let proposal = withRandomState(randomState) {
            drafter.propose(proposalRequest, target: target, state: &drafterState)
        }
        let draftTokens = proposal.tokens.flattened().asType(.int32)
        profiler?.proposalReady(draftTokens)
        var request = DFlash2VerifyRequest(
            tokens: concatenated([anchor.asType(.int32), draftTokens]).expandedDimensions(axis: 0),
            position: position,
            positionUpperBound: positionUpperBound,
            captureLayers: drafter.targetLayerIds)
        request.pairedRows = pairedRows
        func verifyBlock() -> DFlash2VerifyResult {
            orderedTarget?.verifyDFlashV1InOrder(
                request, cache: cache, stopAtRejection: processor == nil)
                ?? orderedV2?.verifyInOrder(
                    request, cache: cache, stopAtRejection: processor == nil)
                ?? target.dflash2Verify(request, cache: cache)
        }
        let verify: DFlash2VerifyResult
        if pairedRows, let profiler {
            verify = profiler.countProjections(verifyBlock)
        } else {
            verify = verifyBlock()
        }
        if verify.orderedAcceptance == nil {
            #if MLX_LM_BUFFER_BENCHMARK && canImport(Metal)
            CommandBufferBenchmark.verification { asyncEval(verify.logits) }
            #else
            asyncEval(verify.logits)
            #endif
        }
        profiler?.verified(verify)
        let rows = verify.orderedAcceptance?.verifiedRows ?? verify.logits.dim(1)
        let calls = verify.orderedAcceptance?.targetModelCalls ?? (verifiesInOrder ? rows : 1)
        telemetry.recordRound(
            drafted: drafts, accepted: 0, targetVerified: rows,
            targetModelCalls: calls, draftModelCalls: 1)
        inFlight = Round(
            drafts: draftTokens, candidates: proposal.candidates,
            probabilities: proposal.probabilities, width: drafts + 1, verify: verify)
        return targetHidden.dim(1)
    }

    private mutating func buildNextRound(
        after round: Round, bonus: MLXArray, validCount: MLXArray
    ) -> Int {
        // Keep the same proposal width and random draws whether we overlap or wait.
        buildRound(
            anchor: bonus,
            validRows: validCount,
            targetHidden: concatenatedHidden(round.verify.hidden),
            contextPosition: anchorPosition,
            position: MLXArray([Int32(anchorPosition)]) + validCount.asType(.int32),
            positionUpperBound: anchorPosition + round.width,
            producedAtLeast: producedTokens + 1)
    }

    /// Overlap the next round unless the current one could reach the cap.
    private mutating func speculateRound() {
        if let deferred {
            self.deferred = nil
            buildCommittedRound(anchor: deferred.anchor, context: deferred.hidden)
        }
        guard let round = inFlight else { return }
        inFlight = nil
        profiler?.begin()
        let gamma = round.width - 1

        let remaining = maxTokens.map { $0 - producedTokens } ?? Int.max
        let overlap =
            remaining > round.width && orderedV2 == nil
            && round.verify.orderedAcceptance == nil
        var appendedRows = 0
        let tokens: [Int32]
        let accepted: Int
        let bonus: MLXArray
        let bonusID: Int32
        if let ordered = round.verify.orderedAcceptance {
            // The ordered forwards already resolved all winners. Leave the concatenated
            // vocabulary logits lazy and skip the packed acceptance readback.
            tokens = ordered.tokens
            accepted = tokens.count - 1
            bonusID = tokens[accepted]
            bonus = MLXArray([bonusID])
        } else {
            // Drafts feed a copy of the processor row by row.
            let logits = processedRows(round.verify.logits[0], drafts: round.drafts)
            let acceptance =
                greedy
                ? Self.greedyAcceptance(drafts: round.drafts, logits: logits)
                : sampledAcceptance(round: round, logits: logits)
            asyncEval(acceptance.packed)
            bonus = acceptance.bonus
            if overlap {
                let validCount = acceptance.accepted + 1
                commitRecurrentState(round.verify.recurrentCaptures, validCount: validCount)
                appendedRows = buildNextRound(after: round, bonus: bonus, validCount: validCount)
            }
            tokens = acceptance.packed.asArray(Int32.self)
            accepted = Int(tokens[gamma])
            bonusID = tokens[gamma + 1]
        }
        var reachedEOS = false
        for index in 0 ..< Swift.min(accepted + 1, remaining) {
            let token = Int(index < accepted ? tokens[index] : bonusID)
            pendingTokens.append(token)
            if eosTokenIds.contains(token) {
                reachedEOS = true
                break
            }
        }

        profiler?.accepted()
        let kept = Swift.min(accepted, pendingTokens.count)
        if !overlap || kept < accepted {
            // Without lookahead, replay exactly the retained prefix once. An early EOS may
            // instead need to rewind a longer prefix already used for lookahead.
            let validCount = MLXArray(Int32(kept + 1))
            if let ordered = round.verify.orderedAcceptance, kept == accepted {
                precondition(ordered.finalStates.count == recurrentCaches.count)
                for (cache, state) in zip(recurrentCaches, ordered.finalStates) {
                    cache[0] = state.conv
                    cache[1] = state.recurrent
                }
            } else {
                commitRecurrentState(round.verify.recurrentCaptures, validCount: validCount)
            }
            profiler?.replayed(recurrentCaches)
            if !reachedEOS && pendingTokens.count < remaining {
                if round.verify.orderedAcceptance != nil {
                    deferred = (bonus, concatenatedHidden(round.verify.hidden))
                } else {
                    appendedRows = buildNextRound(
                        after: round, bonus: bonus, validCount: validCount)
                }
            }
        }
        // Starting the next proposal above must not be charged to cache commit.
        profiler?.begin()
        if reachedEOS { inFlight = nil }

        let committed = anchorPosition + kept + 1
        for entry in cache {
            if let recurrent = entry as? MambaCache {
                recurrent.offset = committed
            } else if let attention = entry as? KVCacheSimple {
                attention.commitRows(count: committed)
            }
        }
        for contextCache in drafterState.contextCaches {
            contextCache.resolve(newest: appendedRows, valid: kept + 1)
        }
        committedAcceptedCount = kept
        producedTokens += pendingTokens.count
        anchorPosition = committed
        committedCaptures = round.verify.recurrentCaptures
        profiler?.committed()
    }

    /// `[S, vocab]` verify logits through the processor, row by row on a copy
    /// that has seen the drafts before each row. Row `i` matters only when
    /// drafts `0 ..< i` were accepted, so that is the history it sees.
    private func processedRows(_ logits: MLXArray, drafts: MLXArray) -> MLXArray {
        guard let processor else { return logits }
        var scratch = processor.copy()
        var rows: [MLXArray] = []
        for i in 0 ..< logits.dim(0) {
            rows.append(scratch.process(logits: logits[i ..< (i + 1)]))
            if i < drafts.dim(0) {
                scratch.didSample(token: drafts[i ..< (i + 1)])
            }
        }
        return concatenated(rows, axis: 0)
    }

    /// Give every gated-delta layer the state it would hold after the first
    /// `validCount` positions of the pass. The count may still be lazy.
    private func commitRecurrentState(_ captures: [GatedDeltaCapture], validCount: MLXArray) {
        precondition(
            recurrentCaches.count == captures.count,
            "\(captures.count) recurrent captures for \(recurrentCaches.count) recurrent caches")
        for (recurrent, capture) in zip(recurrentCaches, captures) {
            let replayed = capture.replay(validCount: validCount)
            recurrent[0] = replayed.conv
            recurrent[1] = replayed.recurrent
        }
    }

    // MARK: Acceptance

    /// The accept outcome as lazy arrays, plus `[drafts..., accepted, bonus]`
    /// packed for the round's one sync.
    struct Acceptance {
        var accepted: MLXArray
        var bonus: MLXArray
        var packed: MLXArray
    }

    /// Accept the longest prefix that matches the target's argmax; the bonus is
    /// the argmax at the first mismatch.
    private static func greedyAcceptance(drafts: MLXArray, logits: MLXArray) -> Acceptance {
        let gamma = drafts.dim(0)
        let targets = argMax(logits, axis: -1).asType(.int32)
        let matches = (drafts .== targets[0 ..< gamma]).asType(.int32)
        let accepted = cumprod(matches).sum()
        let bonus = takeAlong(targets, accepted.reshaped([1]), axis: 0)
        return Acceptance(
            accepted: accepted, bonus: bonus,
            packed: concatenated([drafts, accepted.reshaped([1]), bonus]))
    }

    /// Rejection sampling against the drafter's candidate distribution, as the
    /// reference `_rejection_sample` does.
    private func sampledAcceptance(round: Round, logits: MLXArray) -> Acceptance {
        guard let probabilities = round.probabilities else {
            preconditionFailure("sampled proposal without selector probabilities")
        }
        let targetProbs = speculativeSamplingProbabilities(
            logits, temperature: temperature, topP: topP, minP: minP, topK: topK)
        return withRandomState(randomState) {
            Self.rejectionSample(
                drafts: round.drafts, targetProbs: targetProbs,
                draftProbs: probabilities[0], candidates: round.candidates[0])
        }
    }

    static func rejectionSample(
        drafts: MLXArray, targetProbs: MLXArray, draftProbs: MLXArray, candidates: MLXArray
    ) -> Acceptance {
        let gamma = drafts.dim(0)
        // p: the target's probability of each draft; q: the drafter's.
        let p = takeAlong(targetProbs[0 ..< gamma], drafts[0..., .newAxis], axis: -1)[0..., 0]
        let drafted = (candidates .== drafts[0..., .newAxis]).asType(.float32)
        let q = (draftProbs * drafted).sum(axis: -1)
        let accept = (uniform(0 ..< 1, [gamma]) * q) .< p
        let accepted = cumprod(accept.asType(.int32)).sum()

        // Past a fully accepted block the bonus is the target's own sample. At a
        // rejection it is drawn from `max(p - q, 0)`, or from `p` if that is empty.
        let targetRow = takeAlong(targetProbs, accepted.reshaped([1, 1]), axis: 0)[0]
        let rejectedRow = minimum(accepted, MLXArray(Int32(gamma - 1))).reshaped([1, 1])
        let candidateRow = takeAlong(candidates, rejectedRow, axis: 0)[0]
        let draftRow = takeAlong(draftProbs, rejectedRow, axis: 0)[0]
        var residual = putAlong(
            targetRow, candidateRow,
            values: takeAlong(targetRow, candidateRow, axis: -1) - draftRow, axis: -1)
        residual = maximum(residual, MLXArray(Float(0)))
        let total = residual.sum()
        residual = MLX.where(
            total .> 0, residual / maximum(total, MLXArray(Float(1e-30))), targetRow)
        let bonusDistribution = MLX.where(accepted .== Int32(gamma), targetRow, residual)
        let bonus = categorical(log(bonusDistribution)).asType(.int32).reshaped([1])
        return Acceptance(
            accepted: accepted, bonus: bonus,
            packed: concatenated([drafts, accepted.reshaped([1]), bonus]))
    }

    // MARK: TokenIteratorProtocol

    public var tokenCount: Int { telemetry.emittedTokenCount }

    public var state: LMOutput.State? { ordinary?.state }
    public var failure: (any Error)? { ordinary?.failure }
    public var evictedTokenCount: Int { ordinary?.evictedTokenCount ?? 0 }

    public var reasoningTokenCount: Int? {
        ordinary?.reasoningTokenCount
            ?? (processor as? any GenerationReasoningTokenCounting)?.generationReasoningTokenCount
    }

    public func synchronizeGeneration() {
        if let ordinary {
            ordinary.synchronizeGeneration()
        } else {
            GenerationStreamTracker().synchronize()
        }
    }

    public mutating func recordEmittedToken(_ token: Int) {
        ordinary?.recordEmittedToken(token)
        processor?.didEmit(token: token)
    }

    public mutating func discardGeneratedToken() {
        ordinary?.discardGeneratedToken()
        telemetry.discardGeneratedToken()
    }

    public mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens {
            return nil
        }
        if ordinary != nil {
            guard !ordinaryReachedEOS, let token = ordinary?.next() else { return nil }
            ordinaryReachedEOS = eosTokenIds.contains(token)
            telemetry.recordGeneratedToken()
            return token
        }
        if pendingIndex == pendingTokens.count {
            pendingTokens.removeAll(keepingCapacity: true)
            pendingIndex = 0
            committedAcceptedCount = 0
            autoreleasepool { speculateRound() }
            if pendingTokens.isEmpty {
                return nil
            }
        }
        // Return freed buffers after prefill and every 256 tokens, as TokenIterator does.
        if tokenCount % 256 == 0 {
            Memory.clearCache()
        }
        let token = pendingTokens[pendingIndex]
        // Cancellation can leave any pending tokens, including the first, undrained.
        processor?.didSample(token: MLXArray([Int32(token)]))
        if pendingIndex < committedAcceptedCount { telemetry.recordAcceptedDraftToken() }
        pendingIndex += 1
        telemetry.recordGeneratedToken()
        return token
    }
}

extension DFlash2SpeculativeTokenIterator: GenerationFinalizingTokenIterator {
    /// Rewind the cache to the tokens the consumer drained. Pending draft `j`
    /// sits at verify position `j + 1`; the bonus has no cache row yet.
    public mutating func finalizeGeneration() {
        if ordinary != nil {
            ordinary?.finalizeGeneration()
            return
        }
        defer {
            processor?.finalizeGeneration()
            profiler?.finish()
        }
        deferred = nil
        let kept = Swift.min(pendingIndex, committedAcceptedCount)
        let rewind = committedAcceptedCount - kept
        guard rewind > 0 else { return }
        profiler?.begin()
        for entry in cache {
            if let recurrent = entry as? MambaCache {
                recurrent.offset -= rewind
            } else if entry.isTrimmable {
                entry.trim(rewind)
            }
        }
        commitRecurrentState(committedCaptures, validCount: MLXArray(Int32(kept + 1)))
        anchorPosition -= rewind
        committedAcceptedCount = kept
        profiler?.rolledBack(recurrentCaches)
    }
}

extension DFlash2SpeculativeTokenIterator: MTPStatsCollecting {
    public var proposedDraftTokens: Int { proposedCount }
    public var acceptedDraftTokens: Int { acceptedCount }
    public var passthroughReason: String? {
        ordinary == nil ? nil : "seeded sampling uses the ordinary target token stream"
    }
}

// MARK: - Sampling distribution

/// The distribution a sampled round accepts against: ``TopPSampler``'s filters
/// in its order (top-p, min-p, top-k on log-probabilities, then temperature).
func speculativeSamplingProbabilities(
    _ logits: MLXArray, temperature: Float, topP: Float, minP: Float, topK: Int
) -> MLXArray {
    let filters = SamplingFilters(topP: topP, minP: minP, topK: topK)
    let logprobs = logSoftmax(logits.asType(.float32), axis: -1)
    return softmax(filters.apply(logprobs) * (1 / temperature), axis: -1)
}

extension Range where Bound == Int {
    fileprivate func shifted(by offset: Int) -> Range<Int> {
        (lowerBound + offset) ..< (upperBound + offset)
    }
}
