// Copyright © 2026 Apple Inc.

import Foundation
import MLX

enum MTPInitializationError: Error, LocalizedError {
    // Only emitted by the initial staging probe, before target prefill.
    case unsupportedSpeculativeCache

    var errorDescription: String? {
        switch self {
        case .unsupportedSpeculativeCache:
            "MTP speculative decoding requires a stageable main KV cache."
        }
    }
}

func batchedGreedyMTPVerification(
    logits: MLXArray, draftTokens: MLXArray
) -> (tokens: [Int], accepted: Int, finalToken: MLXArray) {
    compareMTPProposals(draftTokens, with: argMax(logits, axis: -1))
}

private func compareMTPProposals(
    _ draftTokens: MLXArray, with targetTokens: MLXArray
) -> (tokens: [Int], accepted: Int, finalToken: MLXArray) {
    // Both argmax and categorical produce UInt32. Widen only the emitted IDs on the host.
    #if MLX_LM_BUFFER_BENCHMARK && canImport(Metal)
    let tokens = CommandBufferBenchmark.verification {
        concatenated([draftTokens.asType(targetTokens.dtype), targetTokens]).asArray(UInt32.self)
    }
    #else
    let tokens = concatenated([draftTokens.asType(targetTokens.dtype), targetTokens])
        .asArray(UInt32.self)
    #endif
    let numDraft = draftTokens.size
    var accepted = 0
    while accepted < numDraft, tokens[accepted] == tokens[numDraft + accepted] {
        accepted += 1
    }
    return (
        tokens[numDraft ..< (numDraft + accepted + 1)].map(Int.init), accepted,
        targetTokens[accepted ..< (accepted + 1)]
    )
}

// Preview the remaining one-row draws without advancing the live stream past a rejection.
func categoricalMTPVerification(
    logits: MLXArray, draftTokens: MLXArray, sampler: CategoricalSampler
) -> (tokens: [Int], accepted: Int, finalToken: MLXArray) {
    var samples = [sampler.sample(logits: logits[0 ..< 1])]
    var cursor = sampler.randomState.innerState()[0]
    for i in 1 ..< logits.dim(0) {
        let (next, key) = MLXRandom.split(key: cursor)
        cursor = next
        samples.append(sampler.sample(logits: logits[i ..< (i + 1)], key: key))
    }
    let result = compareMTPProposals(draftTokens, with: concatenated(samples))
    // The first draw already consumed one key. Commit only the rest of the emitted prefix.
    for _ in 0 ..< result.accepted { _ = sampler.randomState.next() }
    return result
}

// Row i matters only if all earlier drafts matched. In that case the draft prefix
// gives the processor exactly the history it would have seen decoding one row at a time.
private func processDrafts(
    _ logits: MLXArray, drafts: MLXArray, processor: any LogitProcessor
) -> MLXArray {
    var trial = processor.copy()
    var rows = [MLXArray]()
    for i in 0 ..< drafts.size {
        rows.append(trial.process(logits: logits[i ..< (i + 1)]))
        trial.didSample(token: drafts[i ..< (i + 1)])
    }
    rows.append(trial.process(logits: logits[drafts.size...]))
    return concatenated(rows)
}

/// Generator of tokens using MTP (Multi-Token Prediction) speculative
/// decoding.
///
/// Parallels ``SpeculativeTokenIterator`` but for Gemma 4 - style drafters
/// that share K/V with the target model and produce K - 1 candidate tokens
/// per round in a single ``MTPDrafterModel/draftBlock(target:lastToken:lastHidden:sharedKV:positionDeltas:queryOffset:blockSize:sampler:)`` call (rather
/// than K sequential single-token calls). Every per-round input —
/// `lastToken`, `lastHidden`, `sharedKV`, `positionIds` — is threaded as a
/// method argument, with the target's last hidden state and per-`layer_type`
/// shared K/V extracted from the ``LMOutput/State`` emitted by the target on
/// the previous main-model call.
/// If the drafter needs its own KV cache (Qwen MTP or DSpark), that cache is owned by
/// this iterator, prefilled over the shifted prompt, and reconciled against
/// accepted target tokens after every verify pass; it is never stored on the
/// shared drafter model.
///
/// The iterator pre-populates each main-model call's incoming `state` with
/// ``mtpEmitFlagKey`` set to `true`, opting the target into populating
/// ``mtpLastHiddenStatesKey`` and ``mtpSharedKVStatesKey`` on its returned
/// ``LMOutput/state``. If the target ever returns nil or partial state
/// (for example when a shared-KV drafter can no longer read regular K/V), the
/// iterator transparently switches into a
/// single-token "passthrough" mode for the remainder of generation —
/// a mid-generation capability loss never crashes or corrupts the stream.
///
/// Seeded sampling and greedy Qwen 4 chat drafts compare against ordinary target
/// draws until the first mismatch. Sampled drafts can use probability-ratio verification.
///
/// Port of `_speculative_walk` from mlx-vlm/generate.py at SHA `d49d428`,
/// with no-mutation-during-eval idioms (state is threaded through method
/// args; drafter holds no target-derived state — the target and optional
/// per-stream drafter cache are passed as parameters to `draftBlock(...)` so
/// drafter instances are safe to share across iterators).
public struct MTPSpeculativeTokenIterator: TokenIteratorProtocol {
    /// The streams prefill and decode ran on, which can differ from the loop's.
    private let generationStreams = GenerationStreamTracker()

    public func synchronizeGeneration() {
        generationStreams.capture()
        generationStreams.synchronize()
    }

    var y: LMInput.Text

    let mainModel: any LanguageModel
    let drafter: any MTPDrafterModel

    var mainState: LMOutput.State?
    let mainCacheStorage: KVCacheStorage
    var mainCache: [KVCache] { mainCacheStorage.cache }
    var kvCachePlan: KVCachePlan { mainCacheStorage.plan }
    var drafterState: MTPDrafterState?
    private var promptLookup: VerifiedPromptLookup?
    private var copyRows = 0
    private var useTree = false
    /// Benchmark only. Fences change scheduling, so never use these samples for throughput.
    package var museTimings: [[Double]]?
    private var museOptions: MuseDecodeOptions = []
    private struct MuseDraft {
        let width: Int
        let tokens: MLXArray
        let proposal: MLXArray?
        let branches: MuseBranches?
    }
    private var nextMuseDraft: MuseDraft?
    package private(set) var adaptiveMuseRounds = 0
    package private(set) var overlappedMuseRounds = 0
    public private(set) var sampledTreeRounds = 0
    private let shareInklingHead: Bool
    private let orderInklingVerification: Bool
    private let singleTokenVerification: Bool
    private var minimumDSparkConfidence: Float?
    @_spi(Pico) public private(set) var dsparkEditPlainSteps = 0
    @_spi(Pico) public private(set) var dsparkEditShortenedRounds = 0
    /// Target-only steps after a Qwen4 edit proposal fell below its confidence threshold.
    @_spi(Pico) public private(set) var qwen4EditPlainSteps = 0

    private enum ChatPlan { case fixed, earlyExit }
    private var qwen4ChatPlan: ChatPlan?
    private var chatCostOnly = false
    private var observeChatSampling: (@Sendable (Qwen4ChatSampling) -> Void)?
    private var expandedQ4 = false
    private var observeLayer: (@Sendable (Int, Int, String, Double) -> Void)?
    private var routedQ4 = false
    private var observeRoutes: (@Sendable (Int) -> Void)?
    private var pairQ4 = false
    private var observeQ4Output: (@Sendable (Int) -> Void)?
    private var chatThroughput: Qwen4ChatThroughput?
    private var chatBaseline: Qwen4ChatBaseline?
    private var observeChatRound: (@Sendable (Qwen4ChatRound) -> Void)?
    /// True when low acceptance or sustained cost retired the chat head before the reply ended.
    @_spi(Pico) public private(set) var qwen4ChatStoppedEarly = false
    private var retiredChatToken: MLXArray?
    private var decodeBufferOperations: Int32?

    /// Rounds that used a copied proposal and tokens accepted from those proposals.
    public var promptLookupRounds: Int { promptLookup?.copyRounds ?? qwen4CopyRounds }
    public var promptLookupAccepted: Int { promptLookup?.copyAccepted ?? qwen4CopyAccepted }

    package var qwen4CopyRounds: Int { drafterState?.qwen4Context?.copyRounds ?? 0 }
    package var qwen4CopyAccepted: Int { drafterState?.qwen4Context?.copyAccepted ?? 0 }
    private var continuationToResume: MTPDrafterContinuation?
    private var finalizedContinuation: MTPDrafterContinuation?

    /// Hidden state of the final token currently represented by the target
    /// cache. This is the architecture-neutral seam a resumable drafter uses
    /// to bridge a later prompt suffix.
    private var targetBoundaryHidden: MLXArray?
    private var lastVerifyHidden: MLXArray?
    private var lastVerifyStart = 0
    private var lastVerifyAccepted = 0

    var processor: LogitProcessor?
    let sampler: LogitSampler
    let logProbabilityTopK: Int?
    let logProbabilitySource: LogProbabilitySource

    /// Log probabilities for the token returned by the most recent ``next()`` call.
    public private(set) var lastLogProbabilities: DeferredTokenLogProbabilities?

    /// Sampler handed to ``MTPDrafterModel/draftBlock``: the base sampler,
    /// wrapped to mask suppressed token IDs when the target has any.
    /// `draftBlock` receives no ``LogitProcessor``, and an unsuppressed
    /// draft of a suppressed token would always be rejected by the
    /// verifier, wasting draft slots.
    let draftSampler: LogitSampler

    /// Proposals have their own random stream, independent of the target's draws.
    private let proposalSampler: DraftProposalSampler?
    private let matchSeededSamples: Bool

    /// The sampler the drafter's own state updates draw with.
    private var drafterSampler: any LogitSampler {
        if draftSampler is ArgMaxSampler { return draftSampler }
        return proposalSampler ?? sampler
    }

    public var tokenCount: Int { telemetry.emittedTokenCount }
    public let maxTokens: Int?
    /// Total tokens proposed per round (`blockSize - 1` drafted, plus the
    /// bonus token from the previous verify). Mirrors mlx-vlm's
    /// `draft_block_size` parameter. With adaptive sizing, the largest block.
    public let blockSize: Int

    /// Chooses the block of each round up to `blockSize` when sizing is adaptive.
    private var blockSizer: MTPBlockSizer?

    private var pendingTokens = [Int]()
    /// The verifier's log probabilities for `pendingTokens`, when requested.
    private var pendingLogProbabilities = [DeferredTokenLogProbabilities]()
    private var pendingIndex = 0
    /// Number of pending tokens already represented by `mainCache`. The last
    /// verifier sample is not committed until a later forward pass.
    private var committedPendingTokenCount = 0

    /// Set to `true` when the iterator detects that the target can no
    /// longer emit drafter state (typically due to KV cache quantization
    /// converting `Gemma4SharedKVState.regular` to `.quantized`). Once set,
    /// `next()` runs single-token generation against the main model only —
    /// no further `speculateRound` calls. Sticky: never reverts to `false`.
    private var passthrough = false
    private var passthroughLoggedOnce = false

    /// Verify-position index in the prior round's emitted hidden that
    /// produced the newly-accepted bonus's logit prediction. Set at the end
    /// of each `speculateRound()`. `nil` on the first round means slice the
    /// last position (round 1's `lastHidden` has shape `[B, 1, hidden]`, so
    /// last-position == only-position == the correct slot). Round 2+ slices
    /// at this index, mirroring mlx-lm's `verify.hidden[:, accepted : accepted + 1, :]`.
    /// Mismatch (e.g. unconditional last-position) is silent: drafter still
    /// produces tokens, but they're conditioned on the wrong slot → less
    /// coherent drafts → lower acceptance, especially at higher blockSize.
    private var lastRoundAccepted: Int? = nil

    public var promptPrefillTime: TimeInterval = 0.0
    private var telemetry = SpeculativeDecodingTelemetry()
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        telemetry.roundCount > 0 || qwen4EditPlainSteps > 0 || dsparkEditPlainSteps > 0
            ? telemetry : nil
    }

    public var evictedTokenCount: Int {
        KVCacheTree.leaves(in: mainCache).map(\.cache.evictedTokenCount).max() ?? 0
    }

    public var reasoningTokenCount: Int? {
        (processor as? any GenerationReasoningTokenCounting)?.generationReasoningTokenCount
    }

    public mutating func recordEmittedToken(_ token: Int) {
        processor?.didEmit(token: token)
    }

    /// Target-owned continuation state with transient MTP exchange values
    /// removed. Model-owned anchors such as VLM M-RoPE deltas remain intact.
    public var state: LMOutput.State? {
        persistentTargetState(from: mainState)
    }

    public mutating func discardGeneratedToken() {
        telemetry.discardGeneratedToken()
    }

    // Optional instrumentation used by acceptance-rate floor tests.
    // Public read-only so test cases can compute `acceptedCount /
    // proposedCount` after the stream drains.
    public private(set) var acceptedCount: Int = 0
    public private(set) var proposedCount: Int = 0

    // Reason recorded the first time sticky-passthrough engaged, or nil if
    // the iterator stayed speculative for the full stream. Surfaced through
    // ``MTPStatsCollecting`` so `generateLoopTask` can include it on the
    // emitted `.info` event.
    public private(set) var passthroughReason: String?

    @_spi(Pico) public private(set) var editPrompt: VerifiedEditPrompt?
    @_spi(Pico) public private(set) var reusedPromptTokens = 0

    /// Start from the complete logical prompt. Only the unseen suffix is
    /// forwarded through the target. Mismatched checkpoints are cold misses.
    @_spi(Pico) public init(
        input: LMInput, mainModel: any LanguageModel, drafter: any MTPDrafterModel,
        parameters: GenerateParameters, blockSize: Int, editPrefix: VerifiedEditPrompt?,
        captureEditPrompt: Bool, adaptiveQwen4Edits: Bool = false,
        blockSizing: MTPBlockSizing = .fixed
    ) throws {
        let window = (drafter as? any WindowedEditDrafter)?.promptWindowSize
        guard (window ?? 0) > 0 || (parameters.usePromptLookup && drafter is Qwen4MTPHead),
            input.image == nil, input.video == nil, input.audio == nil, input.text.mask == nil,
            input.text.tokens.ndim == 1
                || (window != nil && input.text.tokens.ndim == 2 && input.text.tokens.dim(0) == 1),
            input.text.tokens.size > 1,
            parameters.kvBits == nil, parameters.kvScheme == nil, parameters.maxKVSize == nil,
            parameters.kvCache?.capacity == nil
        else {
            try self.init(
                input: input, mainModel: mainModel, drafter: drafter,
                parameters: parameters, blockSize: blockSize, blockSizing: blockSizing)
            return
        }
        let prompt = input.text.tokens.flattened()
        let ids = prompt.asArray(Int32.self)
        let hit = editPrefix.flatMap {
            $0.matches(
                target: mainModel, predictor: drafter, tokens: ids,
                configuration: parameters.kvCache) ? $0 : nil
        }
        let offset = hit?.tokens.count ?? 0
        let cache = try hit?.cache.map { $0.copy() } ?? mainModel.newCache(parameters: parameters)
        var suffix = offset == 0 ? input : LMInput(tokens: prompt[offset...])
        suffix.toolCopySource = input.toolCopySource
        try self.init(
            input: suffix,
            mainModel: mainModel, drafter: drafter,
            mainCacheStorage: KVCacheStorage(
                cache, plan: try parameters.kvCachePlan(), processedTokenCount: offset),
            parameters: parameters, blockSize: blockSize, blockSizing: blockSizing, editPrefix: hit,
            fullPrompt: prompt)
        self.reusedPromptTokens = offset
        if adaptiveQwen4Edits, sampler is ArgMaxSampler,
            (drafter as? Qwen4MTPHead)?.proposals?.copyEnabled == true
        {
            drafterState?.qwen4Context?.adaptive = true
        }
        guard captureEditPrompt, passthroughReason == nil,
            mainCacheStorage.processedTokenCount == ids.count
        else { return }
        if let window {
            guard let hidden = mainState?[mtpLastHiddenStatesKey],
                hidden.dim(1) >= Swift.min(window, ids.count)
            else { return }
            let start = Swift.max(0, hidden.dim(1) - window)
            editPrompt = VerifiedEditPrompt(
                target: mainModel, predictor: drafter, tokens: ids,
                configuration: parameters.kvCache, cache: mainCache, history: [],
                features: hidden[0..., start..., 0...])
        } else if let state = drafterState, state.nextPosition == ids.count,
            let history = state.cache.first?.copy() as? CacheList,
            history.trim(1) == 1, history[0].offset == ids.count - 1,
            history[1].offset == ids.count - 1,
            let boundary = targetBoundaryHidden
        {
            // The head is shifted one token ahead. Remove its sampled bonus
            // and keep the target row needed to pair with the next real token.
            editPrompt = VerifiedEditPrompt(
                target: mainModel, predictor: drafter, tokens: ids,
                configuration: parameters.kvCache, cache: mainCache,
                history: [history], features: boundary)
        }
    }

    public init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCache: [KVCache]? = nil,
        parameters: GenerateParameters,
        blockSize: Int,
        blockSizing: MTPBlockSizing = .fixed,
        components: GenerationComponents = .init()
    ) throws {
        try drafter.validateCompatibility(with: mainModel)

        let kvCachePlan = try parameters.kvCachePlan()
        let head = drafter as? Qwen4MTPHead
        let chatInput =
            head != nil && head?.proposals == nil && mainCache == nil
            && !parameters.usePromptLookup && blockSizing == .fixed
            && (2 ... 3).contains(blockSize)
            && input.image == nil && input.video == nil && input.audio == nil
            && input.text.mask == nil && input.text.tokens.ndim == 1
        // Only a fresh, plain chat can opt out of the head's greedy-only default.
        // A model's built-in token suppressor is applied by the verifier.
        let sampledChat =
            chatInput && parameters.qwen4ChatSampling != nil && input.text.tokens.size > 0
            && parameters.temperature.isFinite && parameters.temperature > 0
            && (0 ... 1).contains(parameters.topP) && (0 ... 1).contains(parameters.minP)
            && parameters.topK >= 0 && parameters.logProbabilities == nil
            && parameters.maxKVSize == nil && parameters.kvBits == nil && parameters.kvScheme == nil
            && parameters.kvCache?.capacity == nil
            && (parameters.kvCache?.strategy ?? .fullPrecision) == .fullPrecision
            && components.logitProcessorFactory == nil && parameters.processor() == nil
        let plainChat = chatInput && (parameters.temperature == 0 || sampledChat)
        let count = parameters.qwen4ChatDraftCount ?? 0
        let capped = plainChat && (1 ... 2).contains(count)
        try self.init(
            input: input,
            mainModel: mainModel,
            drafter: drafter,
            mainCacheStorage: KVCacheStorage(
                mainCache ?? (try mainModel.newCache(parameters: parameters)), plan: kvCachePlan),
            parameters: parameters,
            blockSize: capped ? Swift.min(blockSize, count + 1) : blockSize,
            blockSizing: blockSizing,
            components: components, sampledQwen4Chat: sampledChat)
        if plainChat && parameters.qwen4ChatEarlyExit {
            qwen4ChatPlan = .earlyExit
        } else if capped || sampledChat {
            qwen4ChatPlan = .fixed
        }
        if qwen4ChatPlan != nil {
            chatCostOnly = parameters.qwen4ChatCostOnly
            if sampledChat { observeChatSampling = parameters.qwen4ChatSamplingObserver }
            observeChatRound = parameters.qwen4ChatRoundObserver
            observeLayer = parameters.qwen4ChatLayerObserver
            routedQ4 = parameters.qwen4ChatRoutedQ4
            observeRoutes = parameters.qwen4ChatRoutedObserver
            if qwen4ChatPlan == .earlyExit {
                chatThroughput = Qwen4ChatThroughput(
                    ordinaryTokensPerSecond: parameters.qwen4ChatOrdinaryTokensPerSecond,
                    fastRetirement: parameters.qwen4ChatFastRetirement)
                if chatCostOnly, chatThroughput == nil {
                    if (parameters.maxTokens ?? Int.max) >= 32 {
                        chatBaseline = Qwen4ChatBaseline()
                        chatBaseline?.fastRetirement = parameters.qwen4ChatFastRetirement
                    } else {
                        // A short answer has too little runway to repay calibration.
                        chatCostOnly = false
                    }
                }
            }
        }
        if qwen4ChatPlan != nil && parameters.qwen4ChatExpandedQ4 {
            expandedQ4 = true
            pairQ4 = parameters.qwen4ChatPairExpert
            observeQ4Output = parameters.qwen4ChatProjectionObserver
        }
    }

    package init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCacheStorage: KVCacheStorage,
        mainState: LMOutput.State? = nil,
        mtpContinuation: MTPDrafterContinuation? = nil,
        parameters: GenerateParameters,
        blockSize: Int,
        blockSizing: MTPBlockSizing = .fixed,
        components: GenerationComponents = .init(),
        editPrefix: VerifiedEditPrompt? = nil, fullPrompt: MLXArray? = nil,
        sampledQwen4Chat: Bool = false
    ) throws {
        try drafter.validateCompatibility(with: mainModel)

        guard !mainModel.capabilities.contains(.blockDiffusion) else {
            throw GenerateError.unsupportedSpeculativeDecoding(
                String(describing: type(of: mainModel)))
        }
        if (mainModel as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "Speculative decoding is not supported on a pipeline-parallel model.")
        }

        guard blockSize >= 2 else {
            throw KVCacheError(
                message:
                    "MTPSpeculativeTokenIterator requires blockSize >= 2 (1 bonus + K-1 drafted)"
            )
        }
        let kvCachePlan = mainCacheStorage.plan
        try (mainModel as? any CheckedGenerationModel)?.validateGenerationCache(
            mainCacheStorage.cache, configuration: kvCachePlan.configuration)
        let mainCacheStorage = try kvCachePlan.validated(mainCacheStorage)
        let mainCache = mainCacheStorage.cache
        self.y = input.text
        self.mainModel = mainModel
        self.drafter = drafter
        self.singleTokenVerification = drafter is any SingleTokenVerificationDrafter

        self.mainCacheStorage = mainCacheStorage
        self.mainState = mainState
        self.continuationToResume = mtpContinuation
        var sampling = parameters
        if sampledQwen4Chat, parameters.seed == nil {
            sampling.seed = parameters.qwen4ChatBenchmarkSeed
        } else if let seed = MuseDecodeOptions.benchmarkSeed, parameters.seed == nil,
            drafter is any SampledTreeDrafter
        {
            sampling.seed = seed
        }
        self.sampler = sampling.sampler()
        self.matchSeededSamples = parameters.seed != nil && parameters.temperature > 0
        self.orderInklingVerification =
            sampler.repeatsTokens && mainModel is any Inkling2LanguageModel
        self.shareInklingHead =
            parameters.shareInklingVerificationHead && drafter is Inkling2DSparkDraftModel
        self.logProbabilityTopK = parameters.logProbabilities.map { Swift.max($0, 0) }
        self.logProbabilitySource = parameters.logProbabilitySource
        try components.validate(parameters: parameters)
        self.processor = components.logitProcessor(parameters: parameters, model: mainModel)
        // Draft proposals bypass the iterator's processor chain, so suppressed
        // ids have to be masked at the drafter's own sampler: a proposal the
        // verifier will always reject is a wasted speculation slot.
        let suppressor = makeSuppressTokensProcessor(model: mainModel)
        if sampledQwen4Chat && (parameters.qwen4ChatSampling != .speculative || matchSeededSamples)
        {
            // Reserve the target RNG for the verified prefix and its final draw.
            self.proposalSampler = nil
            self.draftSampler = ArgMaxSampler()
        } else if let distribution = self.sampler as? any LogitDistributionSampler {
            // Separate from the sampler's stream, which draws the first token from the same seed.
            let proposalSampler = DraftProposalSampler(
                distribution: distribution, suppressor: suppressor,
                randomState: sampling.seed.map { MLXRandom.RandomState(seed: $0 &+ 1) }
                    ?? MLXRandom.RandomState())
            proposalSampler.sampleQwen4Chat = sampledQwen4Chat
            self.proposalSampler = proposalSampler
            self.draftSampler = proposalSampler
        } else if let suppressor {
            self.proposalSampler = nil
            self.draftSampler = SuppressTokensSampler(base: self.sampler, suppressor: suppressor)
        } else {
            self.proposalSampler = nil
            self.draftSampler = self.sampler
        }

        self.maxTokens = parameters.maxTokens
        if parameters.useModelDecodeCommandBuffers {
            decodeBufferOperations =
                (mainModel as? any DecodeCommandBufferProviding)?.decodeBufferOperations
        }
        // A round presents `blockSize` positions at once, and a sliding layer can only show a
        // query the `maxSize` entries before it. Past that the extra drafts still decode
        // correctly -- masks are position-relative and the staged view is clamped -- but the
        // deepest ones attend over less context than the verifier gave them, so acceptance
        // stops meaning what the stats say it means. Clamp rather than trap: the block size is
        // a tuning knob, not a correctness input.
        let drafterBlockSize = Swift.min(blockSize, drafter.maximumBlockSize ?? blockSize)
        let effectiveBlockSize = Swift.min(
            drafterBlockSize, Self.maximumBlockSize(for: mainCache),
            orderInklingVerification ? 4 : Int.max)
        self.blockSize = effectiveBlockSize
        let eligibleMuse =
            (parameters.useMuseDraftTree || !parameters.museDecodeOptions.isEmpty)
            && parameters.seed == nil
            && parameters.temperature > 0 && parameters.topK > 1
            && parameters.logProbabilities == nil && !parameters.usePromptLookup
            && processor == nil && suppressor == nil && proposalSampler != nil
            && input.image == nil && input.video == nil && input.audio == nil
            && input.text.mask == nil && input.text.tokens.ndim <= 2
            && (input.text.tokens.ndim == 1 || input.text.tokens.dim(0) == 1)
            && parameters.kvCache == nil && parameters.maxKVSize == nil
            && parameters.kvBits == nil && parameters.kvScheme == nil
            && blockSizing == .fixed && mtpContinuation == nil
            && drafter is any SampledTreeDrafter
            && drafter.targetLayerIds?.isEmpty == false
            && (mainModel as? any SampledTreeTarget)?.supportsTree(cache: mainCache) == true
        useTree = eligibleMuse && parameters.useMuseDraftTree
        if eligibleMuse {
            museOptions = parameters.museDecodeOptions
            if parameters.minP > 0 || parameters.topK > 256 { museOptions.remove(.compactSampling) }
        }

        if blockSizing == .adaptive {
            self.blockSizer = MTPBlockSizer(
                maximumBlockSize: effectiveBlockSize,
                parallelDraft: drafter is any GroupedWindowDraft && sampler is ArgMaxSampler,
                measured: parameters.mtpMeasureVerificationCost && sampler is ArgMaxSampler
                    ? MTPVerificationCostSizer(
                        maximum: effectiveBlockSize, observer: parameters.mtpVerificationObserver)
                    : nil)
        }
        if matchSeededSamples, let fallback = drafter as? any MTPSeededSamplingFallback {
            switchToPassthrough(reason: fallback.seededSamplingFallbackReason)
        }

        // Rotating staging can expose expired keys on subsequent one-token
        // writes, and compression can change the cache halfway through a round.
        if singleTokenVerification,
            (kvCachePlan.configuration?.strategy ?? .fullPrecision) != .fullPrecision
                || !mainCache.allSatisfy({ type(of: $0) == KVCacheSimple.self })
        {
            switchToPassthrough(
                reason: "one-token verification requires full-precision append-only KV")
        }

        let needsGreedy =
            drafter.requiresGreedySampling && parameters.temperature != 0 && !sampledQwen4Chat
        let greedyReason =
            "the selected block drafter requires temperature == 0; generating without speculation"
        if singleTokenVerification {
            // Docling can skip collecting page features and prefilling all three heads.
            if needsGreedy {
                switchToPassthrough(reason: greedyReason)
            } else if let maxTokens, maxTokens <= 1 {
                passthrough = true
            }
        }
        if singleTokenVerification && passthrough {
            continuationToResume = nil
        } else {
            drafterState =
                mtpContinuation?.state
                ?? (drafter as? any StatefulMTPDrafterModel)?.makeState(parameters: parameters)
        }

        // Probe by opening a round at the width rounds will actually use and discarding it,
        // rather than duplicating the leaf classification as a predicate that could drift from
        // it. Hybrid targets with bounded recurrent rollback are the typed
        // exception and perform the round in place.
        let nativeRewindDepth =
            (mainModel as? any SpeculativeCacheRewindModel)?
            .maximumNativeTargetCacheRewind ?? 0
        let usesNativeHybridRewind =
            nativeRewindDepth >= effectiveBlockSize - 1
            && mainCache.contains { $0 is MambaCache }
            && mainCache.allSatisfy {
                $0 is MambaCache || $0.isTrimmable(after: effectiveBlockSize)
            }
        if !passthrough && !usesNativeHybridRewind {
            guard
                let probe = self.mainCacheStorage.beginRound(
                    maximumPositions: effectiveBlockSize)
            else {
                throw MTPInitializationError.unsupportedSpeculativeCache
            }
            self.mainCacheStorage.rollback(probe)
        }

        let prefillStart = Date.timeIntervalSinceReferenceDate
        var mtpPrefill = parameters.prefill
        mtpPrefill.mtpLastLogitOnly = true
        let preservesChunking =
            orderInklingVerification
            || (mainModel as? any MTPChunkedPromptPrefillModel)?.supportsChunkedPromptPrefill
                == true
        if ((needsPredictorPrefill && !(drafter is any WindowedMTPDrafterModel))
            || continuationToResume != nil) && !preservesChunking
        {
            // The target must expose one hidden row per prompt token so a
            // private MTP cache can be filled or resumed over the suffix.
            // Until model-specific chunk aggregation is available, use the
            // reference single-forward computation for this architecture.
            mtpPrefill.stepSize = Int.max
            mtpPrefill.chunking = .unchunked
        }
        if parameters.usePromptLookup,
            let compatible = drafter as? any PromptLookupDrafter,
            effectiveBlockSize >= 3, effectiveBlockSize <= compatible.maximumLookupWidth,
            input.image == nil, input.video == nil, input.audio == nil, input.text.mask == nil,
            input.text.tokens.ndim == 1
                || (input.text.tokens.ndim == 2 && input.text.tokens.dim(0) == 1),
            mainCacheStorage.processedTokenCount == 0 || editPrefix != nil,
            mtpContinuation == nil
        {
            // The requested block bounds target work. Only the learned path is capped
            // by the number of noise positions in the checkpoint.
            copyRows = effectiveBlockSize
            if let wide = drafter as? any WidePromptLookupDrafter,
                blockSize > effectiveBlockSize, blockSizing == .fixed,
                sampler is ArgMaxSampler || (parameters.seed == nil && proposalSampler != nil)
            {
                let cap = sampler is ArgMaxSampler ? 16 : type(of: wide).maximumCopyRows
                copyRows = Swift.min(blockSize, cap, Self.maximumBlockSize(for: mainCache))
            }
            let widen = copyRows > effectiveBlockSize
            promptLookup = VerifiedPromptLookup(
                wide: widen, toolTokens: widen ? input.toolCopySource?() ?? [] : [])
            if sampler is ArgMaxSampler, blockSizing == .fixed,
                let floor = parameters.minimumDSparkConfidence, floor > 0, floor <= 1
            {
                minimumDSparkConfidence = floor
            }
        }
        try Inkling2Verification.$ordered.withValue(orderInklingVerification) {
            try prepare(
                input: input, prefill: mtpPrefill, editPrefix: editPrefix, fullPrompt: fullPrompt)
        }
        self.promptPrefillTime = Date.timeIntervalSinceReferenceDate - prefillStart

        if !singleTokenVerification && needsGreedy {
            switchToPassthrough(reason: greedyReason)
        }
    }

    private var needsPredictorPrefill: Bool {
        drafter.requiresPromptPrefill && !(singleTokenVerification && passthrough)
    }

    static let missingSharedKVSourcesReason =
        "main model did not report which cache entries its shared K/V came from; continuing "
        + "without speculation"

    /// The tightest sliding window among the cache's layers, or `nil` when no layer slides.
    static func narrowestSlidingWindow(in cache: [KVCache]) -> Int? {
        KVCacheTree.leaves(in: cache)
            .compactMap { leaf -> Int? in
                guard case .rotating(let rotating) = leaf.kind else { return nil }
                return rotating.maxSize
            }
            .min()
    }

    /// The widest round the narrowest sliding layer can present coherently: one bonus plus a
    /// window's worth of drafts. Unbounded when no layer slides.
    static func maximumBlockSize(for cache: [KVCache]) -> Int {
        guard let narrowest = narrowestSlidingWindow(in: cache) else { return .max }
        return Swift.max(2, narrowest + 1)
    }

    /// Prefill the main model with the prompt. The drafter's own state starts
    /// empty; its first-round conditioning inputs come from the prefill's
    /// `LMOutput.state`.
    mutating func prepare(
        input: LMInput, prefill: PrefillParameters = .init(),
        editPrefix: VerifiedEditPrompt? = nil, fullPrompt: MLXArray? = nil
    ) throws {
        let logicalPrompt = fullPrompt ?? input.text.tokens
        processor?.prompt(logicalPrompt)
        prefill.prefix?(mainCacheStorage.processedTokenCount)
        let inputLength = input.text.cacheSequenceLength
        let cachePositionBeforePrefill = mainCacheStorage.processedTokenCount
        let needsFullPromptHidden = needsPredictorPrefill || continuationToResume != nil

        let persistentState = persistentTargetState(from: mainState)
        var prefillState = persistentState ?? LMOutput.State()
        prefillState[mtpEmitFlagKey] = true
        prefillState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        // Stateful drafters and warm continuations need one hidden row per
        // prompt token, so their `prepare` call receives the emit flag. Other
        // drafters are primed by the explicit one-token follow-up below.

        let incomingPrefillState: LMOutput.State? =
            needsFullPromptHidden ? prefillState : persistentState
        let prepared: PrepareResult
        let window = (drafter as? any WindowedMTPDrafterModel)?.promptWindowSize
        var windowFeatures = [MLXArray]()
        if let window, window > 0, input.text.tokens.ndim == 1,
            input.image == nil, input.audio == nil, input.video == nil,
            continuationToResume == nil, let target = mainModel as? any ResumablePrefillModel
        {
            // Follow the caller's chunk size even when it is smaller than the
            // draft window. Only keep target features inside that final window.
            let start = Swift.max(0, inputLength - window)
            let cache = mainCache
            // The target owns the final forward's shape. A fixed reservation
            // of one can split a short remainder and change the prompt state.
            let ranges = target.prefillChunks(for: input.text, prefill: prefill)
            let processed = try prefill.forEachChunk(in: ranges, total: inputLength) { range in
                if range.upperBound <= start {
                    target.prefillChunk(input.text, range: range, cache: cache)
                } else {
                    let output = target(
                        input.text[.newAxis, range], cache: cache, state: prefillState)
                    if let hidden = output.state?[mtpLastHiddenStatesKey] {
                        let skip = Swift.max(0, start - range.lowerBound)
                        let rows = hidden[0..., skip..., 0...]
                        windowFeatures.append(rows)
                        asyncEval(rows)
                    }
                    asyncEval(cache)
                }
            }
            if processed > 0 { eval(cache) }
            prepared = .tokens(input.text[processed...])
        } else {
            prepared = try mainModel.prepare(
                input, cache: mainCache, state: incomingPrefillState, prefill: prefill)
        }
        switch prepared {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "Main model prepare returned more tokens than it received")
            mainCacheStorage.commitProcessedTokens(inputLength - remainingLength)
            y = tokens
            // Final prompt position not yet evaluated -- run one forward to
            // produce the bonus token AND prime drafter state.
            let result = callTarget(
                y, cache: mainCache, state: passthrough ? persistentState : prefillState)
            mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
            let modelLogits = result.logits[0..., -1, 0...]
            let logits = processor?.process(logits: modelLogits) ?? modelLogits
            let token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            y = .init(tokens: token)
            mainState = result.state
            if !windowFeatures.isEmpty, let tail = mainState?[mtpLastHiddenStatesKey] {
                mainState?[mtpLastHiddenStatesKey] = concatenated(windowFeatures + [tail], axis: 1)
            }
            // Prefill emits too, and a multi-token prefill presents a sliding layer more than its
            // window just as a verify pass does. Nothing was rejected here, so only the head
            // clamp applies -- but a snapshot that cannot be placed against the entries at all is
            // refused here for the same reason it is mid-stream, and before anything reads it.
            if !reconcileSharedKVState(
                &mainState, discarding: 0,
                lengths: mainCacheStorage.emittedLength(forLeaf:))
            {
                switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
                mainState = nil
            }
            // Yield the bonus to the iterator's consumer. Without this,
            // the iterator silently starts 1 position ahead of an
            // equivalent autoregressive run, violating speculative
            // decoding's bit-exact-equivalence-to-greedy guarantee.
            pendingTokens.append(token.item(Int.self))
            recordLogProbabilities(of: [token], model: [modelLogits], processed: [logits])

            // the model reported per-chunk progress; the bonus forward above
            // consumed the remainder of the prompt
            let total = input.text.tokens.size
            prefill.progress?(total, total)
        case .logits(let prefillResult):
            mainCacheStorage.commitProcessedTokens(inputLength)
            // Some `prepare` implementations evaluate the final position
            // themselves and return logits directly; their `state` here may
            // or may not carry drafter state depending on whether the model
            // override threads it.
            let modelLogits = prefillResult.logits[0..., -1, 0...]
            let logits = processor?.process(logits: modelLogits) ?? modelLogits
            let token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            y = .init(tokens: token)
            mainState = prefillResult.state
            let placeable = reconcileSharedKVState(
                &mainState, discarding: 0,
                lengths: mainCacheStorage.emittedLength(forLeaf:))
            if !placeable {
                switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
                mainState = nil
            }

            // If prefill didn't emit drafter state, do one more forward call
            // with the just-sampled bonus token to prime the state. The cost
            // is one extra token's forward pass; acceptable. Skipped once the
            // snapshot has been refused: it exists only to obtain drafter
            // state, and this stream has stopped having a use for any.
            let missingRequiredDrafterState =
                mainState?[mtpLastHiddenStatesKey] == nil
                || (drafter.requiresSharedTargetKV
                    && mainState?[mtpSharedKVStatesKey] == nil)
            if !passthrough, placeable, missingRequiredDrafterState {
                var primeState = mainState ?? prefillState
                primeState[mtpEmitFlagKey] = true
                let primed = callTarget(y, cache: mainCache, state: primeState)
                mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
                mainState = primed.state
                if !reconcileSharedKVState(
                    &mainState, discarding: 0,
                    lengths: mainCacheStorage.emittedLength(forLeaf:))
                {
                    switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
                    mainState = nil
                }
                // Resample bonus from this forward's logits so the chain stays
                // coherent at this position (the cache offset moves by 1, so
                // we must re-pick the bonus from the new step's logits).
                let newModelLogits = primed.logits[0..., -1, 0...]
                let newLogits = processor?.process(logits: newModelLogits) ?? newModelLogits
                let newToken = sampler.sample(logits: newLogits)
                processor?.didSample(token: newToken)
                y = .init(tokens: newToken)
                // Yield BOTH bonuses to the consumer, in sample order.
                // `token` is the prefill-position-N sample (consumed by the
                // re-prime forward, now committed in cache); `newToken` is
                // the prefill-position-N+1 sample that becomes the input
                // to the first speculateRound.
                pendingTokens.append(token.item(Int.self))
                pendingTokens.append(newToken.item(Int.self))
                recordLogProbabilities(
                    of: [token, newToken], model: [modelLogits, newModelLogits],
                    processed: [logits, newLogits])
                committedPendingTokenCount = 1
            } else {
                // Prefill state already carried drafter keys; the single
                // bonus is the input to the first speculateRound.
                pendingTokens.append(token.item(Int.self))
                recordLogProbabilities(of: [token], model: [modelLogits], processed: [logits])
            }
        }

        let promptLength = input.text.tokens.dim(-1)
        if let targetHidden = mainState?[mtpLastHiddenStatesKey], targetHidden.dim(1) > 0 {
            targetBoundaryHidden = targetHidden[0..., (-1)..., 0...]
        }

        if let continuation = continuationToResume {
            defer { continuationToResume = nil }
            guard continuation.targetProcessedTokenCount == cachePositionBeforePrefill,
                let resumableDrafter = drafter as? any ResumableMTPDrafterModel,
                var currentDrafterState = drafterState,
                let suffixTargetHidden = mainState?[mtpLastHiddenStatesKey],
                suffixTargetHidden.dim(1) >= promptLength
            else {
                switchToPassthrough(
                    reason:
                        "MTP continuation is missing target suffix state or is not aligned; continuing without speculation"
                )
                return
            }

            proposalSampler?.discardProposals()
            let resumed = resumableDrafter.resumeDrafterState(
                target: mainModel,
                suffixTokens: input.text.tokens,
                suffixTargetHidden: suffixTargetHidden[0..., ..<promptLength, 0...],
                targetBoundaryHidden: continuation.targetBoundaryHidden,
                firstBonus: y.tokens,
                positionDeltas: mainState?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            guard resumed else {
                switchToPassthrough(
                    reason:
                        "MTP drafter refused the warm continuation; continuing without speculation"
                )
                return
            }
            drafterState = currentDrafterState
        } else if needsPredictorPrefill {
            guard cachePositionBeforePrefill == 0 || editPrefix != nil,
                let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
                var currentDrafterState = drafterState,
                let targetHidden = mainState?[mtpLastHiddenStatesKey],
                targetHidden.dim(1) >= Swift.min(promptLength, window ?? promptLength)
            else {
                switchToPassthrough(
                    reason:
                        "stateful MTP drafter cannot initialize from a warm target suffix; continuing without speculation"
                )
                return
            }
            proposalSampler?.discardProposals()
            let conditioning: MLXArray
            if let editPrefix, let window {
                let keep = Swift.min(window, targetHidden.dim(1))
                let suffix = targetHidden[0..., (targetHidden.dim(1) - keep)..., 0...]
                let start = Swift.max(0, editPrefix.features.dim(1) + keep - window)
                conditioning =
                    keep == window
                    ? suffix
                    : concatenated(
                        [editPrefix.features[0..., start..., 0...], suffix], axis: 1)
                mainState?[mtpLastHiddenStatesKey] = conditioning
            } else if let editPrefix {
                currentDrafterState = MTPDrafterState(
                    cache: editPrefix.history.map { $0.copy() },
                    nextPosition: editPrefix.tokens.count - 1)
                conditioning = concatenated([editPrefix.features, targetHidden], axis: 1)
            } else {
                conditioning = targetHidden
            }
            statefulDrafter.prepareDrafterState(
                target: mainModel,
                promptTokens: logicalPrompt,
                targetHidden: conditioning,
                firstBonus: y.tokens,
                positionDeltas: mainState?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            drafterState = currentDrafterState
            promptLookup?.append(
                logicalPrompt.asArray(Int32.self) + [y.tokens.item(Int32.self)])
        } else if !passthrough, cachePositionBeforePrefill > 0,
            drafter is any StatefulMTPDrafterModel
        {
            switchToPassthrough(
                reason:
                    "stateful MTP drafter has no warm continuation; continuing without speculation"
            )
        }

        try mainModel.checkGeneration()
        try kvCachePlan.applyAndValidate(to: mainCacheStorage)
    }

    var readyWidth: Int? {
        // A grouped pass is only valid when every row will consume the same width.
        // Timed adaptive choices and distributed collectives stay on the solo path.
        guard pendingIndex == pendingTokens.count, !passthrough, blockSizer == nil,
            promptLookup == nil,
            (drafter as? any GroupedWindowDraft)?.canGroup(target: mainModel) == true,
            drafterState != nil,
            mainState?[mtpLastHiddenStatesKey] != nil, kvCachePlan == .disabled,
            mainCacheStorage.processedTokenCount <= WindowedMTPBatch.contextLimit,
            mainCache.allSatisfy({
                type(of: $0) == KVCacheSimple.self || type(of: $0) == RotatingKVCache.self
            })
        else { return nil }
        let width = Swift.min(blockSize, (maxTokens ?? Int.max) - tokenCount)
        return width > 1 ? width : nil
    }

    mutating func enqueueVerified(_ row: VerifiedWindowRow) {
        generationStreams.capture()
        pendingTokens.removeAll(keepingCapacity: true)
        pendingLogProbabilities.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        speculateRound(verified: row)
    }

    private mutating func queuePlainStep() {
        if let step = passthroughStep(maintainingDrafterState: true) {
            pendingTokens.append(step.token)
            promptLookup?.append([Int32(step.token)])
            if let logProbabilities = step.logProbabilities {
                pendingLogProbabilities.append(logProbabilities)
            }
        }
        // The step's hidden state has one position, which the next round drafts from.
        lastRoundAccepted = nil
    }

    private func callTarget(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State?
    ) -> LMOutput {
        if routedQ4, Qwen4Verification.chatQ4 {
            return Qwen4Verification.$routedQ4.withValue(true) {
                Qwen4Verification.$observeRoutes.withValue(observeRoutes) {
                    profiledTarget(input, cache: cache, state: state)
                }
            }
        }
        return profiledTarget(input, cache: cache, state: state)
    }

    private func profiledTarget(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State?
    ) -> LMOutput {
        if let observeLayer, Qwen4Verification.chatQ4 {
            return Qwen4Verification.$observeLayer.withValue(observeLayer) {
                runTarget(input, cache: cache, state: state)
            }
        }
        return runTarget(input, cache: cache, state: state)
    }

    private func runTarget(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State?
    ) -> LMOutput {
        RepeatableDecode.$isOn.withValue(sampler.repeatsTokens) {
            if orderInklingVerification {
                return Inkling2Verification.$ordered.withValue(true) {
                    mainModel(input[text: .newAxis], cache: cache, state: state)
                }
            }
            return mainModel(input[text: .newAxis], cache: cache, state: state)
        }
    }

    /// Keep one lazy graph and one acceptance readback while matching the
    /// shape and visible KV prefix of each ordinary decode step.
    private func verifySingleTokens(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State
    ) -> LMOutput? {
        var logits = [MLXArray]()
        var hidden = [MLXArray]()
        var output: LMOutput.State?
        for index in 0 ..< input.tokens.size {
            let row = callTarget(input[index ..< (index + 1)], cache: cache, state: state)
            output = row.state
            guard let features = output?[mtpLastHiddenStatesKey], features.dim(1) == 1 else {
                return nil
            }
            logits.append(row.logits)
            hidden.append(features)
        }
        output?[mtpLastHiddenStatesKey] = concatenated(hidden, axis: 1)
        return LMOutput(
            logits: concatenated(logits, axis: 1), state: output, targetModelCallCount: logits.count
        )
    }

    private static func appendMuseRows(
        _ writes: [(MLXArray, MLXArray)], rows: MLXArray, to cache: [KVCache]
    ) {
        for (layer, write) in zip(cache, writes) {
            _ = layer.update(keys: write.0.take(rows, axis: 2), values: write.1.take(rows, axis: 2))
        }
    }

    private func prepareMuseDraft(
        _ model: any SampledTreeDrafter, state: MTPDrafterState,
        anchor: MLXArray, hidden: MLXArray, width: Int,
        sampler: DraftProposalSampler
    ) -> MuseDraft {
        let tree = useTree && (4 ... 16).contains(width)
        if tree, museOptions.contains(.adaptiveTree),
            let nodes = model.adaptiveDraft(
                target: mainModel, anchor: anchor, width: width,
                state: state, random: sampler.randomState)
        {
            return MuseDraft(
                width: width, tokens: nodes.tokens[1...].reshaped(1, -1),
                proposal: nil, branches: nodes)
        }
        var snapshot = state
        let count = tree ? SampledTreeLayout(width: width).primary + 1 : width
        // Glimmer reads only the assistant history and the new anchor. Its draft is read-only.
        let ids = model.draftBlock(
            target: mainModel, lastToken: anchor, lastHidden: hidden,
            sharedKV: [:], positionDeltas: nil, queryOffset: state.nextPosition,
            blockSize: count, state: &snapshot, sampler: sampler)
        return MuseDraft(
            width: width, tokens: ids, proposal: sampler.takeProposals(), branches: nil)
    }

    /// Single round: draft `blockSize - 1` tokens, verify with main, accept
    /// the longest matching prefix, emit the bonus correction.
    mutating func speculateRound(verified: VerifiedWindowRow? = nil) {
        guard !passthrough else { return }
        // A prior all-accepted round may keep one recurrent checkpoint until
        // its pending output is drained so early finalization can rewind it.
        discardSpeculativePromptCacheCheckpoints(mainCache)

        let roundStart = ContinuousClock.now
        var draftEnd = roundStart
        var verifyEnd = roundStart
        var settleEnd = roundStart
        // Reserve one output for the correction. A prompt hit skips the learned
        // drafter and can still pay even when the sizer prefers a plain step.
        let remaining = (maxTokens ?? Int.max) - tokenCount
        guard remaining > 0 else { return }
        if chatBaseline != nil, verified == nil {
            queuePlainStep()
            return
        }
        let limit = Swift.min(remaining, blockSize) - 1
        let copy =
            verified == nil ? promptLookup?.copied(limit: Swift.min(remaining, copyRows) - 1) : nil
        var numDraft = copy?.count ?? Swift.min(limit, (blockSizer?.blockSize ?? blockSize) - 1)
        let measuring = blockSizer?.measuresVerification == true
        let clipped = measuring && remaining < (blockSizer?.blockSize ?? blockSize)
        guard numDraft > 0 else {
            queuePlainStep()
            if !clipped {
                blockSizer?.record(drafted: 0, accepted: 0, duration: roundStart.duration(to: .now))
            }
            return
        }

        // A requested capacity can replace an Inkling ring with a staged rotating
        // cache. Once it wraps, a staged block cannot reproduce the decode layout.
        if orderInklingVerification,
            mainCache.contains(where: {
                guard let rotating = $0 as? RotatingKVCache, let limit = rotating.maxSize else {
                    return false
                }
                return limit - rotating.offset <= numDraft
            })
        {
            switchToPassthrough(reason: "Inkling 2 verification would cross the cache capacity")
            return
        }

        guard let state = mainState,
            let lastHidden = state[mtpLastHiddenStatesKey]
        else {
            switchToPassthrough(reason: "main model did not emit drafter state")
            return
        }
        let sharedKV = state[mtpSharedKVStatesKey] ?? [:]
        if drafter.requiresSharedTargetKV, sharedKV["full_attention"] == nil {
            switchToPassthrough(reason: "main model did not emit shared target K/V")
            return
        }

        // Attention-only targets verify through a staged round. Hybrid targets
        // with bounded recurrent rollback rewind in place; the typed capability
        // and cache topology keep that exception fail-closed.
        let nativeRewindDepth =
            (mainModel as? any SpeculativeCacheRewindModel)?
            .maximumNativeTargetCacheRewind ?? 0
        // The full verify write must remain rewindable, including the committed bonus.
        let nativeHybridRewind =
            nativeRewindDepth >= numDraft
            && mainCache.contains { $0 is MambaCache }
            && mainCache.allSatisfy { $0 is MambaCache || $0.isTrimmable(after: numDraft + 1) }
        let round =
            nativeHybridRewind
            ? nil : mainCacheStorage.beginRound(maximumPositions: numDraft + 1)
        guard nativeHybridRewind || round != nil else {
            switchToPassthrough(
                reason: "main KV cache cannot stage a speculative round; continuing without "
                    + "speculation")
            mainState = nil
            return
        }

        // Slice the hidden at the slot that produced the newly-accepted
        // bonus's prediction. Round 1: last (and only) position. Round 2+:
        // index `lastRoundAccepted`, matching mlx-lm's
        // `verify.hidden[:, accepted : accepted + 1, :]` semantic.
        let bonusSlotHidden: MLXArray
        if let idx = lastRoundAccepted {
            bonusSlotHidden = lastHidden[0..., idx ..< (idx + 1), 0...]
        } else {
            bonusSlotHidden = lastHidden[0..., (-1)..., 0...]
        }

        let queryOffset =
            state[mtpSharedKVOffsetsKey]?["full_attention"]
            ?? mainCacheStorage.processedTokenCount

        // Invariant: the snapshot the drafter attends over describes the emitted sequence and
        // nothing else. A global layer's entry spans the whole stream; a sliding layer's spans
        // its window. Both are exact, because the commit that decided what the cache kept also
        // reconciled the snapshot. `dim()` is shape metadata (no eval, no GPU sync).
        assert(
            {
                guard let sources = state[mtpSharedKVSourceIndicesKey] else { return false }
                let queryRows = state[mtpSharedQueryRowsKey] ?? []
                return sharedKV.allSatisfy { key, entry in
                    if queryRows.contains(key) { return true }
                    guard let leaf = sources[key] else { return false }
                    return entry.0.dim(-2) == mainCacheStorage.emittedLength(forLeaf: leaf)
                }
            }(),
            """
            stale sharedKV: spans \(sharedKV.mapValues { $0.0.dim(-2) }) do not match the \
            emitted lengths implied by a timeline of \(mainCacheStorage.processedTokenCount)
            """
        )

        let bonusToken = y.tokens
        let copiesBefore = qwen4CopyRounds
        var prepared: MuseDraft?
        if verified == nil, copy == nil, let state = drafterState, let sampler = proposalSampler,
            !museOptions.intersection([.adaptiveTree, .overlapDraft]).isEmpty,
            let model = drafter as? any SampledTreeDrafter
        {
            if let ready = nextMuseDraft, ready.width == numDraft + 1 {
                prepared = ready
                overlappedMuseRounds += 1
            } else {
                prepared = prepareMuseDraft(
                    model, state: state, anchor: bonusToken,
                    hidden: bonusSlotHidden, width: numDraft + 1, sampler: sampler)
            }
        }
        nextMuseDraft = nil
        let branches = prepared?.branches
        let layout =
            useTree && verified == nil && (4 ... 16).contains(numDraft + 1)
            ? SampledTreeLayout(
                width: numDraft + 1, deviceRanges: museOptions.contains(.deviceRanges),
                branches: branches) : nil
        let draftTokens: MLXArray
        if let prepared {
            draftTokens = prepared.tokens
        } else if let verified {
            draftTokens = verified.drafts
        } else if let copy {
            draftTokens = MLXArray(copy).reshaped(1, -1)
        } else if let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
            var currentDrafterState = drafterState
        {
            currentDrafterState.minimumDSparkConfidence = minimumDSparkConfidence
            draftTokens = statefulDrafter.draftBlock(
                target: mainModel,
                lastToken: bonusToken,
                lastHidden: bonusSlotHidden,
                sharedKV: sharedKV,
                positionDeltas: state[mtpPositionDeltasKey],
                queryOffset: queryOffset,
                blockSize: (layout?.primary ?? numDraft) + 1,
                state: &currentDrafterState,
                sampler: draftSampler
            )
            currentDrafterState.minimumDSparkConfidence = nil
            drafterState = currentDrafterState
        } else {
            draftTokens = drafter.draftBlock(
                target: mainModel,
                lastToken: bonusToken,
                lastHidden: bonusSlotHidden,
                sharedKV: sharedKV,
                positionDeltas: state[mtpPositionDeltasKey],
                queryOffset: queryOffset,
                blockSize: numDraft + 1,  // total round size: bonus + numDraft
                sampler: draftSampler
            )
        }
        let trimmed =
            minimumDSparkConfidence != nil && copy == nil && verified == nil
            && draftTokens.size < numDraft
        if trimmed && draftTokens.size > 0 { dsparkEditShortenedRounds += 1 }
        // Release the unused staging buffers before committing one real token.
        if draftTokens.size == 0, trimmed || drafterState?.qwen4Context?.adaptive == true {
            if let round { mainCacheStorage.rollback(round) }
            queuePlainStep()
            telemetry.recordDeclinedDraft()
            if trimmed { dsparkEditPlainSteps += 1 } else { qwen4EditPlainSteps += 1 }
            return
        }
        // A deterministic drafter can shorten a round even when the target samples.
        // The staged cache reserved the maximum, but only actual rows are written.
        if drafter is any VariableMTPDrafter,
            verified == nil, (1 ... numDraft).contains(draftTokens.size)
        {
            numDraft = draftTokens.size
        }
        // draftTokens shape [B, numDraft] -> flatten to [numDraft].
        let flatDraftTokens = draftTokens.flattened()

        // A drafter draws every draft through the sampler, or none: then it drafts without
        // drawing, and each proposal is the draft itself.
        let proposal = prepared?.proposal ?? proposalSampler?.takeProposals()
        guard
            proposalSampler?.sampleQwen4Chat != true || proposal != nil,
            branches != nil
                || (proposal.map({ $0.dim(0) == (layout?.primary ?? numDraft) }) ?? (layout == nil))
        else {
            if let round { mainCacheStorage.rollback(round) }
            switchToPassthrough(
                reason: "MTP drafter drew a different number of proposals than it drafted; "
                    + "continuing without speculation")
            return
        }

        if museTimings != nil, layout == nil {
            eval([draftTokens] + (proposal.map { [$0] } ?? []))
            draftEnd = .now
        }
        let timeVerification = observeChatRound != nil || measuring
        let verifyBegan = timeVerification ? ContinuousClock.now : nil
        // Verify [bonus, draft_1, ..., draft_numDraft] and retain the hidden rows.
        var verifyState = state
        verifyState[mtpEmitFlagKey] = true
        verifyState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        let verifyTokens = concatenated([bonusToken, flatDraftTokens])
        let verifyInput = LMInput.Text(tokens: verifyTokens)
        let verifyStart = verifyInput.tokens.dim(0) - (flatDraftTokens.size + 1)
        verifyState[mtpCacheCheckpointIndexKey] = nativeHybridRewind ? 1 : nil
        let verifyCache = nativeHybridRewind ? mainCache : round!.caches
        let mainResult: LMOutput
        var treeTokens: [Int]?
        var deferredWrites: (writes: [(MLXArray, MLXArray)], rows: MLXArray)?
        if let layout, let proposalSampler,
            let target = mainModel as? any SampledTreeTarget
        {
            let tree = proposal.map {
                SampledTree(
                    layout: layout, anchor: bonusToken, drafts: flatDraftTokens,
                    proposal: $0, random: proposalSampler.randomState)
            }
            let inputs = branches?.tokens ?? tree!.tokens
            if museTimings != nil {
                eval(inputs)
                draftEnd = .now
            }
            let pass = MuseDecodeOptions.$verification.withValue(museOptions) {
                target.scoreTree(
                    inputs.reshaped(1, -1), layout: layout,
                    cache: mainCache, layers: drafter.targetLayerIds ?? [])
            }
            guard var kept = pass.output.state, let taps = kept[mtpLastHiddenStatesKey],
                pass.writes.count == verifyCache.count
            else {
                if let round { mainCacheStorage.rollback(round) }
                switchToPassthrough(reason: "incomplete tree verification")
                return
            }
            if museTimings != nil {
                eval(pass.output.logits, taps)
                verifyEnd = .now
            }
            let compact = museOptions.contains(.compactSampling)
            let chosen: (rows: MLXArray, emitted: [Int])
            if let branches {
                adaptiveMuseRounds += 1
                chosen = branches.settle(
                    logits: pass.output.logits[0], sampler: proposalSampler, compact: compact)
            } else {
                chosen = tree!.settle(
                    logits: pass.output.logits[0], sampler: proposalSampler, compact: compact)
            }
            if museTimings != nil { settleEnd = .now }
            if museOptions.contains(.overlapDraft) {
                deferredWrites = (pass.writes, chosen.rows)
            } else {
                Self.appendMuseRows(pass.writes, rows: chosen.rows, to: verifyCache)
            }
            kept[mtpLastHiddenStatesKey] = taps.take(chosen.rows, axis: 1)
            mainResult = LMOutput(
                logits: pass.output.logits.take(chosen.rows, axis: 1), state: kept)
            treeTokens = chosen.emitted
            sampledTreeRounds += 1
        } else if let verified {
            for (cache, write) in zip(verifyCache, verified.writes) {
                _ = cache.update(keys: write.0, values: write.1)
            }
            mainResult = verified.output
        } else if singleTokenVerification {
            guard
                let result = verifySingleTokens(verifyInput, cache: verifyCache, state: verifyState)
            else {
                if let round { mainCacheStorage.rollback(round) }
                switchToPassthrough(reason: "target did not emit a verification row")
                return
            }
            mainResult = result
        } else if shareInklingHead {
            mainResult = Inkling2Verification.$shareHead.withValue(true) {
                callTarget(verifyInput, cache: verifyCache, state: verifyState)
            }
        } else if drafterState?.qwen4Context != nil {
            mainResult = Qwen4Verification.$shareWeights.withValue(true) {
                callTarget(verifyInput, cache: verifyCache, state: verifyState)
            }
        } else if qwen4ChatPlan != nil {
            mainResult = Qwen4Verification.$chatQ4.withValue(true) {
                if expandedQ4 {
                    return Qwen4Verification.$expandedQ4.withValue(true) {
                        Qwen4Verification.$pairQ4.withValue(pairQ4) {
                            Qwen4Verification.$observeOutput.withValue(observeQ4Output) {
                                callTarget(verifyInput, cache: verifyCache, state: verifyState)
                            }
                        }
                    }
                }
                return callTarget(verifyInput, cache: verifyCache, state: verifyState)
            }
        } else if !museOptions.intersection([.spanAttention, .groupedAttention]).isEmpty {
            mainResult = MuseDecodeOptions.$verification.withValue(museOptions) {
                callTarget(verifyInput, cache: verifyCache, state: verifyState)
            }
        } else {
            mainResult = callTarget(verifyInput, cache: verifyCache, state: verifyState)
        }
        if museTimings != nil, treeTokens == nil {
            eval(mainResult.logits)
            verifyEnd = .now
        }
        let mainLogits = mainResult.logits
        mainState = mainResult.state

        var accepted = 0
        let emittedFinalToken: MLXArray
        let batchedGreedy = sampler is ArgMaxSampler && (processor?.supportsDraftReplay ?? true)
        if let treeTokens {
            pendingTokens = treeTokens
            accepted = treeTokens.count - 1
            emittedFinalToken = MLXArray([Int32(treeTokens[accepted])])
        } else if batchedGreedy {
            let modelLogits = mainLogits[0, verifyStart ..< (verifyStart + numDraft + 1), 0...]
            // Match the token dtype that ArgMaxSampler passes to didSample.
            let drafts = flatDraftTokens.asType(.uint32)
            let replay = processor != nil && !(processor is SuppressTokensProcessor)
            let logits: MLXArray
            if replay, let processor {
                logits = processDrafts(modelLogits, drafts: drafts, processor: processor)
            } else {
                logits = processor?.process(logits: modelLogits) ?? modelLogits
            }
            let result = batchedGreedyMTPVerification(
                logits: logits, draftTokens: drafts)
            pendingTokens = result.tokens
            accepted = result.accepted
            if replay {
                for i in 0 ..< accepted {
                    processor?.didSample(token: drafts[i ..< (i + 1)])
                }
                processor?.didSample(token: result.finalToken)
            }
            recordLogProbabilities(
                of: [MLXArray(result.tokens)], model: [modelLogits[0 ..< (accepted + 1)]],
                processed: [logits[0 ..< (accepted + 1)]])
            emittedFinalToken = result.finalToken
        } else if let copy, copyRows > blockSize, !matchSeededSamples,
            logProbabilityTopK == nil, processor == nil || processor is SuppressTokensProcessor
        {
            // A copy has all its mass on one token. Drawing each target row and stopping
            // at the first mismatch avoids a dense proposal and residual for every row.
            let rows = mainLogits[0, verifyStart ..< (verifyStart + numDraft + 1), 0...]
            let samples = sampler.sample(logits: processor?.process(logits: rows) ?? rows)
            let ids = samples.asArray(Int.self)
            accepted = zip(copy, ids).prefix { Int($0) == $1 }.count
            pendingTokens = Array(ids[...accepted])
            emittedFinalToken = samples[accepted ..< (accepted + 1)]
        } else if let proposalSampler, !matchSeededSamples,
            proposal != nil || !(mainModel is any Inkling2LanguageModel)
        {
            (accepted, emittedFinalToken) = verifyBySpeculativeSampling(
                logits: mainLogits[0, verifyStart ..< (verifyStart + numDraft + 1), 0...],
                drafts: flatDraftTokens, proposal: proposal, sampler: proposalSampler)
        } else {
            (accepted, emittedFinalToken) = verifyByTargetSampling(
                logits: mainLogits[0, verifyStart ..< (verifyStart + numDraft + 1), 0...],
                drafts: flatDraftTokens)
        }
        committedPendingTokenCount = accepted
        promptLookup?.append(pendingTokens.map { Int32($0) }, accepted: accepted)

        if copiesBefore == qwen4CopyRounds {
            drafterState?.qwen4Context?.missedHead = accepted == 0
        }
        proposedCount += numDraft
        acceptedCount += accepted
        if let observer = observeChatSampling {
            observer(proposalSampler?.sampleQwen4Chat == true ? .speculative : .target)
            observeChatSampling = nil
        }
        lastRoundAccepted = accepted
        if let verifyHidden = mainResult.state?[mtpLastHiddenStatesKey] {
            lastVerifyHidden = verifyHidden
            lastVerifyStart = verifyStart
            lastVerifyAccepted = accepted
            targetBoundaryHidden =
                verifyHidden[0..., (verifyStart + accepted) ..< (verifyStart + accepted + 1), 0...]
        }
        telemetry.recordRound(
            drafted: numDraft,
            accepted: accepted,
            targetVerified: numDraft + 1,
            targetModelCalls: mainResult.targetModelCallCount,
            draftModelCalls: copy == nil && copiesBefore == qwen4CopyRounds ? 1 : 0
        )

        if museTimings != nil, treeTokens == nil { settleEnd = .now }
        let commitBegan = timeVerification ? ContinuousClock.now : nil
        // A single remaining output needs no further head update.
        let lastDraft = qwen4ChatPlan != nil && remaining <= accepted + 2
        let retireHead = qwen4ChatPlan == .earlyExit && !lastDraft && shouldStopQwen4ChatDrafts
        if !retireHead, !lastDraft, let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
            var currentDrafterState = drafterState
        {
            proposalSampler?.discardProposals()
            let hidden = mainResult.state?[mtpLastHiddenStatesKey] ?? lastHidden
            if batchedGreedy, let head = statefulDrafter as? any GreedyPrefixMTPDrafter {
                head.commitGreedyPrefix(
                    target: mainModel, targetHidden: hidden, tokens: pendingTokens,
                    state: &currentDrafterState)
            } else {
                statefulDrafter.commitDrafterState(
                    target: mainModel,
                    targetHidden: hidden,
                    draftTokens: draftTokens,
                    acceptedCount: accepted,
                    finalToken: emittedFinalToken,
                    positionDeltas: mainResult.state?[mtpPositionDeltasKey],
                    state: &currentDrafterState,
                    sampler: drafterSampler)
            }
            drafterState = currentDrafterState
        }

        // Start the GPU on the next proposal before submitting the target KV writes.
        let nextWidth = Swift.min(blockSize, remaining - accepted - 1)
        if museOptions.contains(.overlapDraft), nextWidth >= 2,
            let model = drafter as? any SampledTreeDrafter, let state = drafterState,
            let sampler = proposalSampler, let hidden = targetBoundaryHidden
        {
            nextMuseDraft = prepareMuseDraft(
                model, state: state, anchor: emittedFinalToken,
                hidden: hidden, width: nextWidth, sampler: sampler)
        }
        if let deferredWrites {
            Self.appendMuseRows(deferredWrites.writes, rows: deferredWrites.rows, to: verifyCache)
        }
        let rejected = numDraft - accepted
        let snapshotPlaced: Bool
        if nativeHybridRewind {
            if rejected == 0 {
                mainCacheStorage.commitProcessedTokens(verifyInput.cacheSequenceLength)
            } else {
                let rewound = rewindSpeculativePromptCache(
                    mainCache, numTokens: rejected)
                precondition(
                    rewound == rejected,
                    "Target advertised native speculative rewind depth \(nativeRewindDepth), but rewound \(rewound) of \(rejected) positions"
                )
                // Rewind attention and recurrent state together. Checkpointed
                // recurrent caches restore an atomic step; bounded trimmable
                // recurrent caches can discard a wider rejected suffix.
                mainCacheStorage.commitProcessedTokens(accepted + 1)
            }
            snapshotPlaced = reconcileSharedKVState(
                &mainState, discarding: rejected,
                lengths: mainCacheStorage.emittedLength(forLeaf:))
        } else {
            // Staged layers never held rejected rows; write-through layers clamp back over them.
            let commit = mainCacheStorage.commit(round!, retaining: accepted + 1)
            snapshotPlaced = reconcileSharedKVState(
                &mainState, discarding: rejected,
                lengths: { commit.emittedLengths[$0] })
        }

        guard snapshotPlaced else {
            switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
            mainState = nil
            y = .init(tokens: emittedFinalToken)
            return
        }

        // Dynamic cache quantization may convert regular K/V to quantized K/V,
        // at which point the target's emit-hook cannot provide full_attention
        // shared K/V and the next round transitions to passthrough.
        kvCachePlan.apply(to: mainCacheStorage)
        // Copy acceptance and cost do not estimate the next DFlash proposal.
        if copy == nil, !clipped, !measuring || copiesBefore == qwen4CopyRounds {
            var verification: Duration?
            if measuring, let verifyBegan, let commitBegan {
                verification = verifyBegan.duration(to: commitBegan)
            }
            blockSizer?.record(
                drafted: numDraft, accepted: accepted, duration: roundStart.duration(to: .now),
                verification: verification)
        }

        y = .init(tokens: emittedFinalToken)
        if museTimings != nil {
            eval(mainCache.flatMap { $0.innerState() } + (drafterState?.arrays ?? []))
            Stream.gpu.synchronize()
            let ends = [roundStart, draftEnd, verifyEnd, settleEnd, ContinuousClock.now]
            let phases = zip(ends, ends.dropFirst()).map {
                let t = $0.duration(to: $1).components
                return Double(t.seconds) * 1000 + Double(t.attoseconds) / 1e15
            }
            museTimings?.append(phases)
        }
        // Price only complete rounds, without counting consumer delays between next() calls.
        var retiredForCost = false
        if chatThroughput != nil || observeChatRound != nil {
            let end = ContinuousClock.now
            if !lastDraft && !retireHead {
                retiredForCost =
                    chatThroughput?.shouldRetire(
                        accepted: accepted, duration: roundStart.duration(to: end)) == true
            }
            if let verifyBegan, let commitBegan {
                observeChatRound?(
                    Qwen4ChatRound(
                        drafted: numDraft, accepted: accepted, retiredForCost: retiredForCost,
                        start: roundStart, verify: verifyBegan, commit: commitBegan, end: end))
            }
        }
        if retireHead || lastDraft || retiredForCost {
            // Keep the staged commit rewindable until the queued tokens have drained.
            qwen4ChatStoppedEarly = retireHead || retiredForCost
            passthrough = true
            mainState = persistentTargetState(from: mainState)
            drafterState = nil
            targetBoundaryHidden = nil
            lastVerifyHidden = nil
        }
    }

    // A two-draft round cost about 2.55 ordinary steps on the Studio. Allow some margin
    // and use a lower floor for one draft. This floor is independent of the optional cost check.
    private var shouldStopQwen4ChatDrafts: Bool {
        guard !chatCostOnly, proposedCount >= 16 else { return false }
        return blockSize == 3
            ? acceptedCount * 4 < proposedCount * 3 : acceptedCount * 2 < proposedCount
    }

    // A rejected suffix must never advance the target sampler or the live processor.
    private mutating func verifyByTargetSampling(
        logits rows: MLXArray, drafts: MLXArray
    ) -> (accepted: Int, finalToken: MLXArray) {
        if let categorical = sampler as? CategoricalSampler, drafts.size <= 3,
            processor == nil || processor is SuppressTokensProcessor
        {
            // Bound speculative vocabulary work to a short block (e.g. Inkling edits).
            let logits = processor?.process(logits: rows) ?? rows
            let result = categoricalMTPVerification(
                logits: logits, draftTokens: drafts, sampler: categorical)
            pendingTokens = result.tokens
            let count = result.tokens.count
            recordLogProbabilities(
                of: [MLXArray(result.tokens)], model: [rows[..<count]],
                processed: [logits[..<count]])
            return (result.accepted, result.finalToken)
        }

        // Read the drafts with the first sample. Later draws may depend on earlier ones.
        var draftIDs = [UInt32]()
        var emittedTokens = [MLXArray]()
        var emittedLogits = [MLXArray]()
        var accepted = 0
        while true {
            let row = rows[accepted ..< (accepted + 1)]
            let logits = processor?.process(logits: row) ?? row
            let token = sampler.sample(logits: logits)
            let value: Int
            if accepted == 0 {
                draftIDs = concatenated([drafts.asType(.uint32), token]).asArray(UInt32.self)
                value = Int(draftIDs.removeLast())
            } else {
                value = token.item(Int.self)
            }
            processor?.didSample(token: token)
            pendingTokens.append(value)
            emittedTokens.append(token)
            emittedLogits.append(logits)
            guard accepted < draftIDs.count, value == Int(draftIDs[accepted]) else {
                // The final sample is either the first mismatch or the all-accepted bonus.
                recordLogProbabilities(
                    of: emittedTokens, model: [rows[..<emittedTokens.count]],
                    processed: emittedLogits)
                return (accepted, token)
            }
            accepted += 1
        }
    }

    /// Keeps each draft with the probability-ratio rule and queues the kept drafts and the token
    /// after them, so the emitted tokens follow the target's sampling distribution exactly.
    ///
    /// - Parameters:
    ///   - rows: the verify logits `[numDraft + 1, V]`.
    ///   - drafts: the `numDraft` draft tokens.
    ///   - proposal: the distributions the drafts were drawn from, or `nil` when the drafter
    ///     drafted without drawing.
    /// - Returns: the number of kept drafts, and the correction or bonus token after them.
    private mutating func verifyBySpeculativeSampling(
        logits rows: MLXArray, drafts: MLXArray, proposal: MLXArray?,
        sampler proposals: DraftProposalSampler
    ) -> (accepted: Int, finalToken: MLXArray) {
        let numDraft = drafts.dim(0)
        let proposal = proposal ?? deterministicProposal(drafts: drafts, width: rows.dim(-1))
        let distribution = proposals.distribution
        let randomState = proposals.randomState

        if museOptions.contains(.compactSampling) {
            let target = MuseTarget(rows, sampler: proposals, compact: true)
            let decisions = target.choices(primary: drafts, q: proposal, random: randomState)
            let values = concatenated([drafts.asType(.int32), decisions]).asArray(Int.self)
            let accepted =
                (0 ..< numDraft).first { values[$0] != values[numDraft + $0] } ?? numDraft
            pendingTokens.append(contentsOf: values[numDraft ... (numDraft + accepted)])
            return (accepted, decisions[accepted ..< (accepted + 1)])
        }

        // A stateless processor lets every row be decided with one readback.
        if processor == nil || processor is SuppressTokensProcessor {
            let logits = processor?.process(logits: rows) ?? rows
            let target = distribution.logProbabilities(logits: logits)
            let decisions = speculativeSamplingDecisions(
                target: target[..<numDraft], proposal: proposal, drafts: drafts,
                randomState: randomState)
            let finals = concatenated([
                decisions.corrections, categorical(target[numDraft...], key: randomState),
            ])
            let values = concatenated([
                drafts.asType(.int32), decisions.kept.asType(.int32), finals.asType(.int32),
            ]).asArray(Int.self)
            let accepted = (0 ..< numDraft).first { values[numDraft + $0] == 0 } ?? numDraft
            let tokens = Array(values[..<accepted]) + [values[2 * numDraft + accepted]]
            pendingTokens.append(contentsOf: tokens)
            recordLogProbabilities(
                of: [MLXArray(tokens)], model: [rows[0 ..< (accepted + 1)]],
                processed: [logits[0 ..< (accepted + 1)]])
            return (accepted, finals[accepted ..< (accepted + 1)])
        }

        // Other processors see each emitted token before the next row.
        let draftValues = drafts.asArray(Int.self)
        var emittedTokens = [MLXArray]()
        var emittedLogits = [MLXArray]()
        func emit(_ token: MLXArray, value: Int, logits: MLXArray) {
            processor?.didSample(token: token)
            pendingTokens.append(value)
            emittedTokens.append(token)
            emittedLogits.append(logits)
        }
        defer {
            recordLogProbabilities(
                of: emittedTokens, model: [rows[..<emittedTokens.count]], processed: emittedLogits)
        }
        var accepted = 0
        while true {
            var logits = rows[accepted ..< (accepted + 1)]
            logits = processor?.process(logits: logits) ?? logits
            let target = distribution.logProbabilities(logits: logits)
            guard accepted < numDraft else {
                let bonus = categorical(target, key: randomState)
                emit(bonus, value: bonus.item(Int.self), logits: logits)
                return (accepted, bonus)
            }
            let draft = drafts[accepted ..< (accepted + 1)]
            let decision = speculativeSamplingDecisions(
                target: target, proposal: proposal[accepted ..< (accepted + 1)], drafts: draft,
                randomState: randomState)
            guard decision.kept.item(Bool.self) else {
                let correction = decision.corrections
                emit(correction, value: correction.item(Int.self), logits: logits)
                return (accepted, correction)
            }
            emit(draft, value: draftValues[accepted], logits: logits)
            accepted += 1
        }
    }

    /// Switch to single-token generation for the remainder of the stream.
    /// Sticky — once flipped, `next()` never returns to speculation.
    private mutating func switchToPassthrough(reason: String) {
        if !passthroughLoggedOnce {
            // Log one-time only so a quantization-onset round doesn't spam.
            // The Swift stdlib `print` is intentional here: the iterator is
            // a low-level component without access to a logger.
            print("[MTPSpeculativeTokenIterator] passthrough mode: \(reason)")
            passthroughLoggedOnce = true
        }
        passthroughReason = reason
        passthrough = true
        discardSpeculativePromptCacheCheckpoints(mainCache)
        mainState?[mtpEmitFlagKey] = false
        mainState?[mtpTargetLayerIdsKey] = nil
        mainState?[mtpCacheCheckpointIndexKey] = nil
        mainState?[mtpLastHiddenStatesKey] = nil
        mainState?[mtpSharedKVStatesKey] = nil
        mainState?[mtpSharedKVSourceIndicesKey] = nil
        mainState?[mtpSharedQueryRowsKey] = nil
        mainState?[mtpSharedKVOffsetsKey] = nil
        mainState?[mtpPositionDeltasKey] = nil
    }

    /// One single-token forward step against the main model.
    ///
    /// Sticky passthrough leaves the drafter alone. A one-token generation
    /// tail can instead advance stateful drafter state as an empty proposal,
    /// preserving an exact continuation at the final target boundary.
    private mutating func passthroughStep(
        maintainingDrafterState: Bool = false
    ) -> (token: Int, logProbabilities: DeferredTokenLogProbabilities?)? {
        if let maxTokens, tokenCount >= maxTokens { return nil }

        let calibrationStart =
            maintainingDrafterState && chatBaseline != nil ? ContinuousClock.now : nil
        var stepState = mainState
        if maintainingDrafterState {
            stepState = stepState ?? LMOutput.State()
            stepState?[mtpEmitFlagKey] = true
            stepState?[mtpTargetLayerIdsKey] = drafter.targetLayerIds
            stepState?[mtpCacheCheckpointIndexKey] = nil
        }
        let result = callTarget(y, cache: mainCache, state: stepState)
        mainState = result.state
        mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
        telemetry.recordPlainStep()
        // A drafting round may follow, so its snapshot must fit the cache as after any commit.
        if !reconcileSharedKVState(
            &mainState, discarding: 0,
            lengths: mainCacheStorage.emittedLength(forLeaf:))
        {
            switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
            mainState = nil
        }
        let modelLogits = result.logits[0..., -1, 0...]
        let logits = processor?.process(logits: modelLogits) ?? modelLogits
        let token = sampler.sample(logits: logits)
        processor?.didSample(token: token)
        if let calibrationStart {
            // Synchronize only during calibration, before updating the head.
            eval(token)
            let rate = chatBaseline?.observe(calibrationStart.duration(to: .now))
            if chatBaseline?.complete == true {
                chatThroughput = Qwen4ChatThroughput(
                    ordinaryTokensPerSecond: rate,
                    fastRetirement: chatBaseline?.fastRetirement == true)
                if chatThroughput == nil { chatCostOnly = false }
                chatBaseline = nil
            }
        }
        var settled = [token]

        if !passthrough, maintainingDrafterState,
            let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
            var currentDrafterState = drafterState,
            let targetHidden = result.state?[mtpLastHiddenStatesKey],
            targetHidden.dim(1) > 0
        {
            proposalSampler?.discardProposals()
            statefulDrafter.commitDrafterState(
                target: mainModel,
                targetHidden: targetHidden,
                draftTokens: MLXArray.zeros([0], dtype: token.dtype),
                acceptedCount: 0,
                finalToken: token,
                positionDeltas: result.state?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            drafterState = currentDrafterState
            targetBoundaryHidden = targetHidden[0..., (-1)..., 0...]
            // Evaluate the commit with the token: plain steps in a row would otherwise grow one
            // lazy graph, which pins its inputs and is paid for by the next drafting round.
            settled += currentDrafterState.arrays
        } else if !passthrough, maintainingDrafterState,
            drafter is any StatefulMTPDrafterModel
        {
            switchToPassthrough(
                reason:
                    "MTP drafter could not follow the final target-only token; continuation discarded"
            )
        }
        eval(settled)
        let tokenInt = token.item(Int.self)

        y = .init(tokens: token)
        kvCachePlan.apply(to: mainCacheStorage)
        return (
            tokenInt,
            DeferredTokenLogProbabilities.recording(
                [token], from: [logProbabilitySource.logits(model: modelLogits, processed: logits)],
                topK: logProbabilityTopK
            ).first
        )
    }

    /// Records the verifier's log probabilities for tokens just queued in `pendingTokens`.
    private mutating func recordLogProbabilities(
        of tokens: @autoclosure () -> [MLXArray], model: @autoclosure () -> [MLXArray],
        processed: @autoclosure () -> [MLXArray]
    ) {
        // Avoid building the accepted-prefix slices and uploading token IDs when
        // the caller wants only tokens. Zero still requests chosen scores and entropy.
        guard let logProbabilityTopK else { return }
        let scores = logProbabilitySource == .model ? model() : processed()
        pendingLogProbabilities += DeferredTokenLogProbabilities.recording(
            tokens(), from: scores, topK: logProbabilityTopK)
    }

    /// Returns the next queued token and makes its log probabilities current.
    private mutating func dequeuePendingToken() -> Int? {
        // Until the last verified token, the previous round still owns the rewind.
        if qwen4ChatStoppedEarly, pendingIndex + 1 == pendingTokens.count {
            autoreleasepool { submitRetiredChatStep() }
            guard failure == nil else { return nil }
        }
        lastLogProbabilities =
            logProbabilityTopK == nil ? nil : pendingLogProbabilities[pendingIndex]
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        telemetry.recordGeneratedToken()
        return token
    }

    /// Generates the next token with the main model alone and makes its log probabilities current.
    private mutating func emitPassthroughStep() -> Int? {
        guard let step = passthroughStep() else { return nil }
        lastLogProbabilities = step.logProbabilities
        telemetry.recordGeneratedToken()
        return step.token
    }

    /// Only a retired chat with private caches can write one token ahead. Unseeded
    /// chat samplers own their RNG. A cancelled lookahead rewinds the cache on finalization.
    /// Explicitly seeded draws, stateful processors and scored output stay synchronous.
    private mutating func submitRetiredChatStep() {
        guard qwen4ChatStoppedEarly, !matchSeededSamples,
            processor == nil || processor is SuppressTokensProcessor,
            mainState == nil, logProbabilityTopK == nil,
            kvCachePlan.configuration?.strategy == .fullPrecision,
            tokenCount + 1 < (maxTokens ?? Int.max),
            let round = mainCacheStorage.beginRound(maximumPositions: 1)
        else { return }

        let result = callTarget(y, cache: round.caches, state: nil)
        let logits = result.logits[0..., -1, 0...]
        let token = sampler.sample(logits: processor?.process(logits: logits) ?? logits)
        do {
            try mainModel.checkGeneration()
            let state = KVCacheEvaluationPolicy.allState.evaluationState(for: round.caches)
            try submitTokenEvaluation([token] + state, operations: decodeBufferOperations)
        } catch {
            mainCacheStorage.rollback(round)
            failure = error
            return
        }
        mainCacheStorage.commit(round, retaining: 1)
        telemetry.recordPlainStep()
        retiredChatToken = token
    }

    public private(set) var failure: (any Error)?

    public mutating func next() -> Int? {
        guard failure == nil else { return nil }
        let token = nextUnchecked()
        failure = failure ?? (mainModel as? any CheckedGenerationModel)?.generationFailure
        return failure == nil ? token : nil
    }

    private mutating func nextUnchecked() -> Int? {
        generationStreams.capture()
        if let maxTokens, tokenCount >= maxTokens {
            return nil
        }

        // Drain the pending buffer first — before the passthrough branch. A
        // stand-down at the end of `init` leaves the prepare-time bonus
        // sitting here, already committed to the cache (`y` is the token
        // after it). Short-circuiting to `passthroughStep()` would drop it and
        // start the stream one position ahead of an equivalent autoregressive
        // run. A chat head can also retire with its last verified block queued.
        if pendingIndex < pendingTokens.count {
            return dequeuePendingToken()
        }

        if let token = retiredChatToken {
            return autoreleasepool {
                retiredChatToken = nil
                y = .init(tokens: token)
                submitRetiredChatStep()
                guard failure == nil else { return nil }
                telemetry.recordGeneratedToken()
                return token.item(Int.self)
            }
        }

        if passthrough {
            return emitPassthroughStep()
        }

        // Run a new speculation round (may transition to passthrough).
        pendingTokens.removeAll(keepingCapacity: true)
        pendingLogProbabilities.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        autoreleasepool { speculateRound() }

        if pendingTokens.isEmpty {
            // speculateRound chose passthrough -- fall through.
            return passthrough ? emitPassthroughStep() : nil
        }

        return dequeuePendingToken()
    }

}

extension MTPSpeculativeTokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        generationStreams.capture()
        defer { processor?.finalizeGeneration() }
        if retiredChatToken != nil {
            // Match an interrupted synchronous tail: its last token is still the input.
            let rewound = mainCacheStorage.rewindLastRound(1)
            precondition(rewound == 1)
            retiredChatToken = nil
        }
        // A fully consumed all-accepted round can still retain the recurrent
        // checkpoint used for early-finalization rollback. Release it even
        // when no committed lookahead remains.
        var discardedTargetTokens = 0
        defer {
            discardSpeculativePromptCacheCheckpoints(mainCache)
            finalizeDrafterContinuation(discardedTargetTokens: discardedTargetTokens)
        }
        let consumed = Swift.min(pendingIndex, committedPendingTokenCount)
        let lookahead = committedPendingTokenCount - consumed
        guard lookahead > 0 else { return }

        let usesNativeHybridRewind =
            ((mainModel as? any SpeculativeCacheRewindModel)?
                .maximumNativeTargetCacheRewind ?? 0) >= blockSize - 1
            && mainCache.contains { $0 is MambaCache }
            && mainCache.allSatisfy { $0.isTrimmable || $0 is MambaCache }
        let rewound: Int
        if usesNativeHybridRewind {
            let trimmed = mainCacheStorage.trim(lookahead)
            rewound = trimmed > 0 ? trimmed : mainCacheStorage.rewindSpeculative(lookahead)
        } else {
            // A staged round keeps what a wrapped ring needs to undo committed lookahead exactly.
            rewound = mainCacheStorage.rewindLastRound(lookahead)
        }
        discardedTargetTokens = rewound
        if rewound == lookahead, let lastVerifyHidden {
            let retainedAccepted = lastVerifyAccepted - lookahead
            targetBoundaryHidden =
                lastVerifyHidden[
                    0...,
                    (lastVerifyStart + retainedAccepted)
                        ..< (lastVerifyStart + retainedAccepted + 1),
                    0...
                ]
        } else if rewound != lookahead {
            // The target cache itself remains authoritative, but there is no
            // exact hidden-state witness from which a drafter may resume.
            targetBoundaryHidden = nil
        }
        // The only site that ignores the result, and the only one that can: the stream is over,
        // so nothing reads the snapshot after this. Everywhere else a refusal stops speculation.
        reconcileSharedKVState(
            &mainState, discarding: rewound,
            lengths: mainCacheStorage.emittedLength(forLeaf:))
    }

    private mutating func finalizeDrafterContinuation(discardedTargetTokens: Int) {
        finalizedContinuation = nil
        guard !passthrough else { return }
        guard let resumableDrafter = drafter as? any ResumableMTPDrafterModel else { return }
        guard mainCacheStorage.processedTokenCount > 0 else { return }
        guard var currentDrafterState = drafterState, let targetBoundaryHidden else {
            passthroughReason =
                "MTP continuation boundary could not be normalized; continuation discarded"
            return
        }

        guard
            resumableDrafter.finalizeDrafterState(
                target: mainModel,
                targetBoundaryHidden: targetBoundaryHidden,
                targetProcessedTokenCount: mainCacheStorage.processedTokenCount,
                discardedTargetTokens: discardedTargetTokens,
                positionDeltas: mainState?[mtpPositionDeltasKey],
                state: &currentDrafterState)
        else {
            passthroughReason =
                "MTP drafter state could not be normalized; continuation discarded"
            return
        }

        // The continuation crosses back from the generation task only after
        // all of its lazy MLX values have been settled.
        eval([targetBoundaryHidden] + currentDrafterState.arrays)

        drafterState = currentDrafterState
        finalizedContinuation = MTPDrafterContinuation(
            state: currentDrafterState,
            targetBoundaryHidden: targetBoundaryHidden,
            targetProcessedTokenCount: mainCacheStorage.processedTokenCount)
    }
}

package protocol MTPDrafterContinuationProviding {
    var mtpDrafterContinuation: MTPDrafterContinuation? { get }
}

extension MTPSpeculativeTokenIterator: MTPDrafterContinuationProviding {
    package var mtpDrafterContinuation: MTPDrafterContinuation? {
        finalizedContinuation
    }
}

extension MTPSpeculativeTokenIterator: MTPStatsCollecting {
    public var proposedDraftTokens: Int { proposedCount }
    public var acceptedDraftTokens: Int { acceptedCount }
}

extension MTPSpeculativeTokenIterator {
    /// Test-only setter for the canonical `LogitProcessor`. Lets regression
    /// tests install a recording probe AFTER `init` (which calls `prepare`
    /// and would otherwise consume the prepare-time bonus before the probe
    /// is observable). Used by the emit-only invariant regression tests in
    /// `MTPSpeculativeTokenIteratorTests` (CI-scoped) and
    /// `MTPIteratorEndToEndDiagnosticTests` (31B end-to-end).
    @_spi(Testing) public mutating func _setProcessorForTesting(
        _ processor: LogitProcessor?
    ) {
        self.processor = processor
    }

    /// Test-only getter for the canonical `LogitProcessor` so regression
    /// tests can inspect its post-drain state (e.g., a recording probe's
    /// accumulated didSample log).
    @_spi(Testing) public var _processorForTesting: LogitProcessor? {
        processor
    }
}

extension MTPDrafterState {
    /// The arrays that hold the drafter's state, for evaluation.
    fileprivate var arrays: [MLXArray] {
        cache.flatMap(\.state) + [seedToken, seedHidden].compactMap { $0 }
    }
}

/// Remove MTP's transient target↔drafter exchange values while retaining
/// model-owned continuation state such as Qwen VLM M-RoPE anchors.
private func persistentTargetState(from state: LMOutput.State?) -> LMOutput.State? {
    guard var state else { return nil }
    state[mtpEmitFlagKey] = nil
    state[mtpCacheCheckpointIndexKey] = nil
    state[mtpLastHiddenStatesKey] = nil
    state[mtpSharedKVStatesKey] = nil
    state[mtpSharedKVSourceIndicesKey] = nil
    state[mtpSharedQueryRowsKey] = nil
    state[mtpSharedKVOffsetsKey] = nil
    state[mtpPositionDeltasKey] = nil
    return state.isEmpty ? nil : state
}

/// Bring the emitted MTP shared-K/V snapshot into line with what the cache actually kept.
///
/// The verify pass emits K/V spanning its whole chunk, materialized before acceptance is known,
/// and a sliding layer is presented more than its window on purpose so every query in the chunk
/// still sees a full one. The drafter has no cache of its own and attends over this snapshot
/// bidirectionally, so both excesses have to go: the rejected tail, then the head beyond what the
/// layer can still describe.
///
/// Order matters. Dropping the tail first and clamping the head second leaves a sliding entry
/// with a full window; clamping first would leave it `discarding` rows short, every round.
///
/// - Parameters:
///   - discarding: trailing positions the commit did not keep.
///   - lengths: for the cache entry behind a given key, how much of the emitted sequence it still
///     describes — the whole stream for a global layer, the trailing window for a sliding one.
///
/// No-op when `state` is nil or carries no snapshot (the quantization-onset round emits none).
/// Returns `false` when the snapshot cannot be placed against cache entries at all, which is a
/// signal to stop speculating rather than reconcile against a guess. Cost is metadata-only: every
/// slice is a lazy view consumed by the next `draftBlock` like the rest of the round's inputs.
@discardableResult
func reconcileSharedKVState(
    _ state: inout LMOutput.State?, discarding: Int, lengths: (Int) -> Int
) -> Bool {
    guard let sharedKV = state?[mtpSharedKVStatesKey] else { return true }
    guard let sources = state?[mtpSharedKVSourceIndicesKey],
        sharedKV.keys.allSatisfy({ sources[$0] != nil })
    else { return false }

    state?[mtpSharedKVStatesKey] = sharedKV.reduce(into: [:]) { result, entry in
        let (key, kv) = entry
        var length = kv.0.dim(-2)
        if discarding > 0 {
            length = Swift.max(0, length - discarding)
        }
        let bound = lengths(sources[key]!)
        let start = Swift.max(0, length - bound)
        result[key] = (
            kv.0[.ellipsis, start ..< length, 0...],
            kv.1[.ellipsis, start ..< length, 0...]
        )
    }
    if discarding > 0, let offsets = state?[mtpSharedKVOffsetsKey] {
        state?[mtpSharedKVOffsetsKey] = offsets.mapValues {
            Swift.max(0, $0 - discarding)
        }
    }
    return true
}
