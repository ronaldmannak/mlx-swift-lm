// Copyright © 2026 PicoMLX

import Dispatch
import Foundation
import MLX
@_spi(Pico) import MLXLMCommon
import MLXNN

/// A separately loaded prediction head. The embedding table and vocabulary
/// projection belong to the target. Each generation owns its own draft history.
public final class NemoChonkPredictor {
    let target: NemoChonkModel
    let head: NemoPredictionHead

    let draftProjection: QuantizedLinear?

    /// Optionally derive a private Q4 draft vocabulary from a single-rank Q8 target.
    /// This costs extra memory once per predictor. Verification always uses the target.
    public convenience init(target: NemoChonkModel, directory: URL, useQ4Draft: Bool = false) throws
    {
        try self.init(
            target: target, input: Self.read(directory, expected: target.configuration),
            useQ4Draft: useQ4Draft)
    }

    private struct Input {
        let config: NemoChonkConfiguration
        let base: BaseConfiguration
        let checkpoint: ModelCheckpoint
    }

    private static func read(_ directory: URL, expected: NemoChonkConfiguration) throws -> Input {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let args = try NemoChonkModel.parseConfig(data)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard try encoder.encode(expected) == encoder.encode(args),
            let mtp = args.mtp, mtp.nLayers == 1, mtp.depth > 0,
            mtp.normStrategy == "megatron", mtp.isMoE,
            mtp.dsa.nHeads > 0, mtp.dsa.headDim > 0, mtp.dsa.normEps > 0,
            mtp.dsa.topK > 0, (mtp.dsa.ropeHeadDim ?? 0) == 0
        else {
            throw ModelFactoryError.invalidConfiguration("Incompatible NemoChonk prediction head")
        }
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let prefix = base.modelType == "mistral_large5" ? "language_model.mtp" : "mtp"
        let checkpoint = try readCheckpointComponent(from: directory, namespaces: [prefix])
        return Input(config: args, base: base, checkpoint: checkpoint)
    }

    private init(target: NemoChonkModel, input: Input, useQ4Draft: Bool) throws {
        guard let mtp = input.config.mtp else {
            throw ModelFactoryError.invalidConfiguration("Missing NemoChonk prediction head")
        }
        self.target = target
        head = NemoPredictionHead(
            input.config, dsa: mtp.dsa, shortcut: mtp.shortcutMoE == true,
            quantization: input.base.perLayerQuantization)
        try applyCheckpointComponent(input.checkpoint, to: head)
        head.train(false)
        if useQ4Draft {
            guard !target.isTensorParallel else {
                throw ModelFactoryError.invalidConfiguration("Q4 drafting requires one rank")
            }
            draftProjection = try Self.makeDraftProjection(target.lmHead)
        } else {
            draftProjection = nil
        }
    }

    /// A single admitted request owns this read. Only immutable configuration crosses
    /// to the worker. The completed CPU tensors move once to the generation thread.
    @_spi(Pico) public final class Prefetch: @unchecked Sendable {
        private weak var owner: NemoChonkModel?
        private let queue = DispatchQueue(label: "MLXLLM.Nano.Prefetch", qos: .userInitiated)
        private var result: Result<Input, Error>?

        public init(target: NemoChonkModel, directory: URL) {
            owner = target
            let expected = target.configuration
            queue.async { [self] in
                result = Result { try NemoChonkPredictor.read(directory, expected: expected) }
            }
        }

        public func take(for target: NemoChonkModel, useQ4Draft: Bool) throws -> NemoChonkPredictor
        {
            guard owner === target else {
                throw ModelFactoryError.invalidConfiguration("Mismatched Nano prefetch target")
            }
            let loaded = queue.sync {
                defer { result = nil }
                return result
            }
            guard let loaded else {
                throw ModelFactoryError.invalidConfiguration("Nano prefetch was already consumed")
            }
            try Task.checkCancellation()
            return try NemoChonkPredictor(
                target: target, input: loaded.get(), useQ4Draft: useQ4Draft)
        }

        /// A peer took over. Drop the weights as soon as the read ends without
        /// blocking generation. The owner still calls discard at teardown.
        public func abandon() {
            queue.async { [self] in result = nil }
        }

        /// Drain early stops before releasing the predictor's memory reservation.
        public func discard() {
            queue.sync { result = nil }
        }
    }

    /// Extra bytes for the Q4 vocabulary during construction, including both
    /// the chunks and their concatenation. The caller reserves MLX workspace separately.
    public static func q4DraftPeakBytes(for target: NemoChonkModel) -> Int? {
        guard target.pages == nil, !target.isTensorParallel else { return nil }
        return q4DraftPeakBytes(for: target.lmHead)
    }

    private static let projectionChunkRows = 32768

    static func q4DraftPeakBytes(for layer: Linear) -> Int? {
        guard let q = layer as? QuantizedLinear, type(of: layer) == QuantizedLinear.self,
            q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
            q.globalScale == nil, let biases = q.biases, q.weight.ndim == 2,
            q.weight.dtype == .uint32, q.scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        let rows = q.weight.dim(0)
        let width = q.weight.dim(1) * 4
        guard rows > 0, width > 0, width.isMultiple(of: 64),
            q.scales.shape == [rows, width / 64], biases.shape == q.scales.shape
        else { return nil }
        // Each group has 32 packed bytes and two BF16 parameters.
        let packed = rows * (width / 64) * 36
        let temporary = min(rows, projectionChunkRows) * width * 2
        return packed + max(packed, temporary)
    }

    static func makeDraftProjection(_ layer: Linear, chunkRows: Int = projectionChunkRows) throws
        -> QuantizedLinear
    {
        guard let q = layer as? QuantizedLinear, type(of: layer) == QuantizedLinear.self,
            q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
            let biases = q.biases, q.weight.ndim == 2, q.weight.dim(0) > 0, chunkRows > 0
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected an affine Q8 group-64 vocabulary")
        }
        var weights = [MLXArray]()
        var scales = [MLXArray]()
        var offsets = [MLXArray]()
        // Materialize one chunk at a time to bound the temporary BF16 allocation.
        for start in stride(from: 0, to: q.weight.dim(0), by: chunkRows) {
            let rows = start ..< min(start + chunkRows, q.weight.dim(0))
            let values = dequantized(
                q.weight[rows], scales: q.scales[rows], biases: biases[rows],
                groupSize: 64, bits: 8, dtype: .bfloat16)
            let (w, s, b) = quantized(values, groupSize: 64, bits: 4, mode: .affine)
            guard let b else {
                throw ModelFactoryError.invalidConfiguration("Missing Q4 affine offsets")
            }
            eval(w, s, b)
            weights.append(w)
            scales.append(s)
            offsets.append(b)
        }
        let result = QuantizedLinear(
            weight: concatenated(weights), scales: concatenated(scales),
            biases: concatenated(offsets), groupSize: 64, bits: 4)
        result.train(false)
        eval(result)
        return result
    }

    init(target: NemoChonkModel, head: NemoPredictionHead) {
        self.target = target
        self.head = head
        draftProjection = nil
    }

    func advance(_ token: MLXArray, previous: MLXArray, history: CacheList, lastOnly: Bool = false)
        -> MLXArray
    {
        head(
            target.embedForPrediction(token), previous: previous, cache: history, lastOnly: lastOnly
        )
    }
}

final class NemoPredictionHead: Module, BaseLanguageModel {
    @ModuleInfo(key: "norm_e") var normE: RMSNorm
    @ModuleInfo(key: "norm_h") var normH: RMSNorm
    @ModuleInfo var linear: Linear
    @ModuleInfo var layer: NemoPredictionLayer
    @ModuleInfo(key: "out_norm") var outNorm: RMSNorm
    private let quantization: BaseConfiguration.PerLayerQuantization?
    private let heads: Int
    private let dim: Int

    init(
        _ args: NemoChonkConfiguration, dsa: NemoChonkConfiguration.DSA,
        shortcut: Bool, quantization: BaseConfiguration.PerLayerQuantization?
    ) {
        self.quantization = quantization
        heads = args.numAttentionHeads
        dim = args.headDim
        func norm() -> RMSNorm { RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps) }
        _normE.wrappedValue = norm()
        _normH.wrappedValue = norm()
        _linear.wrappedValue = Linear(2 * args.hiddenSize, args.hiddenSize, bias: false)
        _layer.wrappedValue = NemoPredictionLayer(args, dsa: dsa, shortcut: shortcut)
        _outNorm.wrappedValue = norm()
    }

    func callAsFunction(
        _ embeddings: MLXArray, previous: MLXArray, cache: CacheList, lastOnly: Bool = false
    ) -> MLXArray {
        let combined = concatenated([normE(embeddings), normH(previous)], axis: -1)
        return outNorm(layer(linear(combined), cache: cache, lastOnly: lastOnly))
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var quant = quantization
        quant?.perLayerQuantization = [:]
        var weights = [String: MLXArray]()
        for (key, tensor) in checkpoint.weights {
            let native = key.hasPrefix("mtp.")
            let prefix = native ? "mtp." : "language_model.mtp."
            guard key.hasPrefix(prefix) else { continue }
            var name = String(key.dropFirst(prefix.count))
            if !native {
                name = name.replacingOccurrences(of: "layers.0.", with: "layer.")
                    .replacingOccurrences(of: "mlp.shortcut_norm.", with: "shortcut_pre_norm.")
                    .replacingOccurrences(of: "eagle_linear.", with: "linear.")
                if name == "norm.weight" { name = "out_norm.weight" }
            }
            func put(_ k: String, _ value: MLXArray) throws {
                guard weights.updateValue(value, forKey: k) == nil else {
                    throw ModelFactoryError.invalidConfiguration("Duplicate prediction tensor \(k)")
                }
                if k.hasSuffix(".scales") {
                    quant?.perLayerQuantization[String(k.dropLast(7))] =
                        quantization?.perLayerQuantization[String(key.dropLast(7))]
                }
            }
            if name.contains(".qkv_proj.") {
                guard tensor.ndim > 0, tensor.dim(0) == dim * (heads + 2) else {
                    throw ModelFactoryError.invalidConfiguration("Invalid MTP projection \(name)")
                }
                let parts = split(tensor, indices: [dim * heads, dim * (heads + 1)], axis: 0)
                for (projection, part) in zip(["q_proj", "k_proj", "v_proj"], parts) {
                    try put(name.replacingOccurrences(of: "qkv_proj", with: projection), part)
                }
            } else {
                try put(name, tensor)
            }
        }
        return ModelCheckpoint(weights: weights, perLayerQuantization: quant)
    }
}

/// Verification appends every proposed position at once. Only the accepted
/// prefix may survive in the convolution, recurrent and attention histories.
final class NemoVerification {
    let shareGDPWeights: Bool

    init(shareGDPWeights: Bool = false) {
        self.shareGDPWeights = shareGDPWeights
    }

    private var fused = [(MambaCache, [[MLXArray]])]()
    func record(_ cache: MambaCache, snapshots: [[MLXArray]]) {
        fused.append((cache, snapshots))
    }

    private var saved = [(MambaCache, MLXArray, MLXArray)]()
    func record(_ cache: MambaCache, history: MLXArray, states: MLXArray) {
        saved.append((cache, history, states))
    }

    func commit(_ kept: Int, count: Int, cache: [KVCache]) {
        precondition(kept > 0 && kept <= count)
        let rejected = count - kept
        // Recurrence has already evaluated the whole block. Save only the
        // selected prefix and let the common rewind validate all layers together.
        func retain(_ recurrence: MambaCache, _ states: [MLXArray]) {
            if rejected == 0 {
                recurrence.state = states
            } else {
                recurrence.saveSpeculativeCheckpoint(
                    states: states, advancedBy: 0, rewindCount: rejected)
            }
        }
        for (recurrence, snapshots) in fused {
            retain(recurrence, snapshots[kept - 1])
        }
        for (recurrence, history, states) in saved {
            let width = history.dim(1) - count
            retain(recurrence, [history[0..., kept ..< (kept + width), 0...], states[kept - 1]])
        }
        if rejected > 0 {
            let removed = rewindSpeculativePromptCache(cache, numTokens: rejected)
            precondition(removed == rejected)
        }
    }
}

/// Draft selection for one generation. Fixed depths accept 1...4.
public enum NemoChonkDraftPolicy: Sendable {
    case fixed(Int)
    /// Measure local decode cost, including target verification. Single rank only.
    case adaptive
}

/// Compare wall time per committed position, including the bonus token. A batch
/// counts only the prefix accepted by all rows. Caller delays never enter the clock.
struct NemoDraftController {
    private(set) var depth = 0
    private let limit: Int
    private var costs = [Double](repeating: 0, count: 4)
    private var warmup = true
    private var rounds = 0
    private var positions = 0
    private var elapsed = 0.0
    private var cooldown = 0
    private var draftWindows = 0
    private let resident: Bool
    private let confirmPair: Bool
    private var strongPair = false

    init(limit: Int, resident: Bool = false, confirmPair: Bool = false) {
        self.confirmPair = confirmPair && resident
        self.resident = resident
        self.limit = min(max(limit, 1), 3)
    }

    mutating func observe(kept: Int, nanoseconds: UInt64) {
        // Exclude first-use kernels and the one-time predictor catch-up after a pause.
        if warmup {
            warmup = false
            return
        }
        rounds += 1
        positions += kept
        elapsed += Double(nanoseconds)
        guard rounds == 8 else { return }
        let cost = elapsed / Double(positions)
        let anyAccepted = positions > rounds
        let highAcceptance = (positions - rounds) * 4 >= 3 * rounds * depth
        // Require two consecutive strong pairs before paying for a third proposal.
        let canWiden = !confirmPair || depth != 2 || strongPair
        strongPair = depth == 2 && highAcceptance && cost < costs[0] * 0.95
        costs[depth] = cost
        rounds = 0
        positions = 0
        elapsed = 0

        draftWindows = depth == 0 ? 0 : draftWindows + 1
        // Require a 5% saving to pay for probing and catching up. Back off
        // for three additional windows before retrying an expensive depth.
        if depth > 0 && cost >= costs[0] * 0.95 {
            // If the first draft often succeeds, try a shorter window before
            // paying for another 32 ordinary steps. Full rejection stops now.
            depth = resident && depth > 1 && anyAccepted ? depth - 1 : 0
            cooldown = 3
        } else if draftWindows >= (resident ? 16 : 4) {
            // Refresh the reference when cache warmth or system load changes.
            depth = 0
            cooldown = 0
        } else if depth > 1 && costs[depth - 1] > 0 && cost >= costs[depth - 1] * 0.95 {
            depth -= 1
            cooldown = 3
        } else if cooldown > 0 {
            cooldown -= 1
        } else if depth == 0 {
            // For a resident model, try two drafts while the first costs are
            // still unknown. Measure a shorter proposal if the pair loses.
            warmup = true
            depth = resident ? min(2, limit) : 1
        } else if depth < limit && highAcceptance && canWiden {
            depth += 1
        }
    }
}

/// Greedy speculative decoding for one or two equal-length text prompts.
/// Each step yields one token per row. The caller handles EOS and output limits.
/// A batch commits only the prefix verified for every row.
public final class NemoChonkMTPGreedyIterator: IteratorProtocol {
    private var decodeProfile: NemoDecodeProfile?

    package func startVerificationProfile() { decodeProfile = NemoDecodeProfile() }

    package func finishVerificationProfile() -> [String: [UInt64]] {
        defer { decodeProfile = nil }
        return decodeProfile?.snapshot ?? [:]
    }

    private let target: NemoChonkModel
    private let fixedDepth: Int
    private var controller: NemoDraftController?
    private var lookup: VerifiedPromptLookup?
    private let targetSampler: (any LogitSampler)?
    public private(set) var promptLookupProposed = 0
    public private(set) var promptLookupRounds = 0
    public private(set) var promptLookupAccepted = 0
    private var deferredTokens = [MLXArray]()
    private var deferredHidden = [MLXArray]()
    private var cache: [KVCache]
    private let allowsBatchTransfer: Bool
    private let lastPredictionOnly: Bool
    // A permanent stop releases the private head and optional Q4 projection with the history.
    private typealias Draft = (predictor: NemoChonkPredictor, seed: MLXArray, history: CacheList)
    private enum Setup {
        case ready(NemoChonkPredictor)
        case deferred(() -> NemoChonkPredictor?)
    }
    private var draft: Draft?
    private var beginDraft: (() -> Draft?)?
    private let rows: Int
    // Benchmark only. A wide projection can reorder floating-point reductions.
    private let bulkVerificationHead: Bool
    let sharedVerificationHead: Bool
    let shareGDPWeights: Bool
    private var pending: [[Int]]
    private var bonus: MLXArray
    public private(set) var proposed = 0
    public private(set) var accepted = 0
    public private(set) var rounds = 0

    /// Index zero counts ordinary target steps, including after drafting stops.
    public private(set) var roundsByDepth = [Int](repeating: 0, count: 5)

    public convenience init(predictor: NemoChonkPredictor, prompts: [[Int]], draftCount: Int = 1)
        throws
    {
        try self.init(predictor: predictor, prompts: prompts, policy: .fixed(draftCount))
    }

    /// Pass a per-request preference for both shared Q8 kernels. Leaving it
    /// unset preserves the individual benchmark environment switches.
    /// For one resident prompt, pass the ordinary balanced prefill step size
    /// to reproduce its cache and first-token projection. Nil keeps a single pass.
    /// Prompt lookup requires one row, one rank and adaptive or fixed depth 2...4.
    /// Each copied block still passes through the same target and recurrent commit.
    /// For unseeded sampling, only the target samples. Drafts remain deterministic.
    public convenience init(
        predictor: NemoChonkPredictor, prompts: [[Int]], policy: NemoChonkDraftPolicy,
        sharedVerification: Bool? = nil, promptChunkSize: Int? = nil, usePromptLookup: Bool = false,
        samplingParameters: GenerateParameters? = nil
    ) throws {
        try self.init(
            predictor: predictor, prompts: prompts, policy: policy,
            sharedVerification: sharedVerification, promptChunkSize: promptChunkSize,
            usePromptLookup: usePromptLookup, samplingParameters: samplingParameters,
            editPrefix: nil, captureEditPrompt: false)
    }

    @_spi(Pico) public private(set) var editPrompt: VerifiedEditPrompt?
    @_spi(Pico) public private(set) var reusedPromptTokens = 0

    @_spi(Pico) public convenience init(
        predictor: NemoChonkPredictor, prompts: [[Int]], policy: NemoChonkDraftPolicy,
        sharedVerification: Bool? = nil, promptChunkSize: Int? = nil, usePromptLookup: Bool = false,
        samplingParameters: GenerateParameters? = nil,
        editPrefix: VerifiedEditPrompt?, captureEditPrompt: Bool
    ) throws {
        try self.init(
            target: predictor.target, setup: .ready(predictor), prompts: prompts, policy: policy,
            sharedVerification: sharedVerification, promptChunkSize: promptChunkSize,
            usePromptLookup: usePromptLookup, samplingParameters: samplingParameters,
            editPrefix: editPrefix, captureEditPrompt: captureEditPrompt)
    }

    /// A resident greedy chat can deliver target tokens before opening its private head.
    /// Reserve the head up front. Return nil from the one-shot loader to stay on the target.
    /// Compare the two-window promotion rule and last-row prediction independently.
    @_spi(Pico) public convenience init(
        residentTarget target: NemoChonkModel, prompt: [Int], policy: NemoChonkDraftPolicy,
        sharedVerification: Bool, promptChunkSize: Int, editPrefix: VerifiedEditPrompt?,
        captureEditPrompt: Bool, sustainAcceptance: Bool = true, lastOnly: Bool = true,
        loadPredictor: @escaping () -> NemoChonkPredictor?
    ) throws {
        guard target.pages == nil, !target.isTensorParallel else {
            throw ModelFactoryError.invalidConfiguration(
                "Deferred Nemo drafting requires a resident single-rank target")
        }
        let chat = editPrefix == nil && !captureEditPrompt
        try self.init(
            target: target, setup: .deferred(loadPredictor), prompts: [prompt], policy: policy,
            sharedVerification: sharedVerification, promptChunkSize: promptChunkSize,
            usePromptLookup: false, samplingParameters: nil,
            editPrefix: editPrefix, captureEditPrompt: captureEditPrompt,
            confirmPair: chat && sustainAcceptance, lastOnly: chat && lastOnly)
    }

    private init(
        target: NemoChonkModel, setup: Setup, prompts: [[Int]], policy: NemoChonkDraftPolicy,
        sharedVerification: Bool?, promptChunkSize: Int?, usePromptLookup: Bool,
        samplingParameters: GenerateParameters?, editPrefix: VerifiedEditPrompt?,
        captureEditPrompt: Bool, confirmPair: Bool = false, lastOnly: Bool = false
    ) throws {
        if let p = samplingParameters {
            guard prompts.count == 1, !target.isTensorParallel,
                p.temperature.isFinite, p.temperature > 0,
                p.seed == nil, p.processor() == nil, p.logProbabilities == nil
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Nemo sampling requires one prompt, one rank, no seed and no penalties")
            }
            targetSampler = p.sampler()
        } else {
            targetSampler = nil
        }
        switch policy {
        case .fixed(let depth):
            guard (1 ... 4).contains(depth) else {
                throw ModelFactoryError.invalidConfiguration("Expected NemoChonk draft depth 1...4")
            }
            fixedDepth = depth
        case .adaptive:
            // Independent timing decisions could desynchronize collective calls.
            guard !target.isTensorParallel else {
                throw ModelFactoryError.invalidConfiguration(
                    "Adaptive draft depth requires one rank")
            }
            fixedDepth = 0
            controller = NemoDraftController(
                limit: target.configuration.mtp?.depth ?? 3,
                resident: target.pages == nil && prompts.count == 1
                    && target.configuration.mtp?.shortcutMoE == true
                    && !usePromptLookup && samplingParameters == nil, confirmPair: confirmPair)
        }
        guard (1 ... 2).contains(prompts.count),
            let first = prompts.first, !first.isEmpty,
            prompts.allSatisfy({
                $0.count == first.count
                    && $0.allSatisfy { (0 ..< target.configuration.vocabSize).contains($0) }
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected one or two aligned NemoChonk prompts")
        }
        if usePromptLookup {
            guard prompts.count == 1, !target.isTensorParallel, controller != nil || fixedDepth >= 2
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Nemo prompt lookup requires one row, one rank and adaptive or fixed depth 2...4"
                )
            }
            lookup = VerifiedPromptLookup()
        }
        self.target = target
        rows = prompts.count
        let solo = rows == 1 && target.pages == nil && !target.isTensorParallel
        lastPredictionOnly = lastOnly
        allowsBatchTransfer =
            solo && samplingParameters == nil && !usePromptLookup && editPrefix == nil
            && !captureEditPrompt
        let environment = ProcessInfo.processInfo.environment
        bulkVerificationHead =
            solo && sharedVerification == nil && environment["MLX_NEMO_BULK_VERIFY_HEAD"] == "1"
        sharedVerificationHead =
            solo && !bulkVerificationHead
            && (sharedVerification ?? (environment["MLX_NEMO_SHARED_VERIFY_HEAD"] == "1"))
        shareGDPWeights =
            solo && (sharedVerification ?? (environment["MLX_NEMO_SHARED_VERIFY_GDP"] == "1"))
        // Nano's predictor can be reloaded between turns. Only target state
        // is reused, and the current head processes the shifted sequence anew.
        let tokens = solo ? first.map { Int32($0) } : []
        let hit = editPrefix.flatMap {
            solo
                && $0.matches(target: target, predictor: target, tokens: tokens, configuration: nil)
                ? $0 : nil
        }
        let consumed = hit?.tokenCount ?? 0
        reusedPromptTokens = consumed
        cache = try hit?.cache.map { $0.copy() } ?? target.newCache(parameters: nil)
        let full = MLXArray(prompts.flatMap { $0 }).reshaped(rows, -1)
        let ids = consumed == 0 ? full : full[0..., consumed...]
        // Preserve the target's prefill boundaries. In particular, projecting
        // the final single row as part of a long prompt can change its argmax.
        var prefix = hit.map { [$0.features] } ?? []
        var offset = 0
        if solo, let promptChunkSize {
            let prompt = LMInput(tokens: ids[0]).text
            for range in target.prefillChunks(
                for: prompt, prefill: .init(stepSize: promptChunkSize))
            {
                try Task.checkCancellation()
                let chunk = target.predictionHidden(ids[0..., range], cache: cache)
                prefix.append(chunk)
                asyncEval(chunk, cache)
                offset = range.upperBound
            }
        }
        let last = target.predictionHidden(offset == 0 ? ids : ids[0..., offset...], cache: cache)
        let input = quantizedVocabularyProjectionInput(last, projection: target.lmHead)
        let firstLogits = target.lmHead(input)[0..., -1, 0...]
        let firstToken =
            (targetSampler?.sample(logits: firstLogits) ?? argMax(firstLogits, axis: -1)).asType(
                .int32
            )
            .reshaped(rows, 1)
        #if MLX_LM_NATIVE_ID_READBACK
        pending = [HostIDReadback.integers(firstToken)]
        #else
        pending = [firstToken.asArray(Int.self)]
        #endif
        bonus = firstToken
        lookup?.append(first.map { Int32($0) } + [Int32(pending[0][0])])
        let shifted =
            first.count == 1
            ? firstToken : concatenated([full[0..., 1...].asType(.int32), firstToken], axis: 1)
        let h = prefix.isEmpty ? last : concatenated(prefix + [last], axis: 1)
        if solo && captureEditPrompt {
            editPrompt = VerifiedEditPrompt(
                target: target, predictor: target, tokens: tokens,
                configuration: nil, cache: cache, history: [], features: h)
        }
        func start(_ predictor: NemoChonkPredictor) -> Draft {
            let history = predictor.head.layer.newCache()
            let seed = predictor.advance(
                shifted, previous: h, history: history, lastOnly: lastOnly)[
                    0..., (-1)..., 0...]
            return (predictor, seed, history)
        }
        switch setup {
        case .ready(let predictor):
            draft = start(predictor)
        case .deferred(let load):
            beginDraft = {
                guard let predictor = load(), predictor.target === target, !Task.isCancelled else {
                    return nil
                }
                return start(predictor)
            }
        }
    }

    /// Permanently switch a single-row, single-rank turn to target decoding.
    /// Call between next() calls. Tokens already verified still leave the queue first.
    @_spi(Pico) public func stopDrafting() {
        guard rows == 1, !target.isTensorParallel else { return }
        beginDraft = nil
        draft = nil
        controller = nil
        lookup = nil
        deferredTokens.removeAll()
        deferredHidden.removeAll()
    }

    /// Move the committed prefix to the same target's greedy batch after stopping and
    /// draining verified tokens. Feed the last emitted token separately, exactly once.
    /// Include any left padding in the upper bound on positions. Success ends this iterator.
    @_spi(Pico) public func takeBatchCache(
        for model: NemoChonkModel, prefixCount: Int, maximumPositions: Int
    ) -> [KVCache]? {
        guard allowsBatchTransfer, model === target, !target.isTensorParallel,
            draft == nil, beginDraft == nil, pending.isEmpty, prefixCount > 0,
            maximumPositions > prefixCount, maximumPositions <= target.configuration.dsa.topK
        else { return nil }
        // Recurrent state has no position counter. Check every attention and index pair.
        var hasAttention = false
        for layer in cache {
            if layer is MambaCache { continue }
            guard let pair = layer as? CacheList, pair[0].offset == prefixCount,
                pair[1].offset == prefixCount
            else { return nil }
            hasAttention = true
        }
        guard hasAttention else { return nil }
        defer { cache = [] }
        return cache
    }

    private func propose(
        predictor: NemoChonkPredictor, depth: Int, seed: MLXArray, history: CacheList
    ) -> MLXArray {
        var hidden = seed
        var proposals = [bonus]
        for i in 0 ..< depth {
            let projection: Linear = predictor.draftProjection ?? predictor.target.lmHead
            let token = argMax(projection(hidden), axis: -1).asType(.int32)
            proposals.append(token)
            if i + 1 < depth {
                hidden = predictor.advance(token, previous: hidden, history: history)
            }
        }
        return concatenated(proposals, axis: 1)
    }

    private func targetStep() -> (tokens: [Int], hidden: MLXArray) {
        let hidden = target.predictionHidden(bonus, cache: cache)
        let scores = target.lmHead(hidden)
        bonus =
            targetSampler.map {
                $0.sample(logits: scores.reshaped(1, -1)).reshaped(1, 1).asType(.int32)
            }
            ?? argMax(scores, axis: -1).asType(.int32)
        // Stopped and deferred turns have one row. Avoid an MLX cast on the target path.
        #if MLX_LM_NATIVE_ID_READBACK
        let tokens = draft == nil ? [bonus.item(Int.self)] : HostIDReadback.integers(bonus)
        #else
        let tokens = draft == nil ? [bonus.item(Int.self)] : bonus.asArray(Int.self)
        #endif
        return (tokens, hidden)
    }

    public func next() -> [Int]? {
        guard !cache.isEmpty else { return nil }
        if !pending.isEmpty { return pending.removeFirst() }
        let requested = controller?.depth ?? fixedDepth
        // Adaptive warmup needs only the target. A short reply may never need the head.
        if requested > 0, let beginDraft {
            self.beginDraft = nil
            if !Task.isCancelled { draft = beginDraft() }
            if draft == nil { stopDrafting() }
            if Task.isCancelled { return nil }
        }
        rounds += 1
        // Copying skips the predictor, so it can pay off even during greedy cooldown.
        let copy = lookup?.copied(limit: controller == nil ? fixedDepth : 4)
        let depth = copy?.count ?? requested
        let start = controller == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        guard depth > 0, let draft else {
            roundsByDepth[0] += 1
            let (step, hidden) = targetStep()
            guard controller != nil else { return step }
            controller?.observe(kept: 1, nanoseconds: DispatchTime.now().uptimeNanoseconds - start)
            // Delay draft work during greedy decoding. At most 32 verified pairs
            // accumulate before the next probe, regardless of generation length.
            lookup?.append([Int32(step[0])])
            deferredTokens.append(bonus)
            deferredHidden.append(hidden)
            return step
        }
        roundsByDepth[depth] += 1
        let predictor = draft.predictor
        let history = draft.history
        var seed = draft.seed
        if !deferredTokens.isEmpty {
            seed =
                predictor.advance(
                    concatenated(deferredTokens, axis: 1),
                    previous: concatenated(deferredHidden, axis: 1),
                    history: history, lastOnly: lastPredictionOnly)[0..., (-1)..., 0...]
            deferredTokens.removeAll()
            deferredHidden.removeAll()
        }
        let block: MLXArray
        if let copy {
            promptLookupProposed += depth
            block = concatenated([bonus, MLXArray(copy).reshaped(1, -1)], axis: 1)
        } else {
            block = propose(predictor: predictor, depth: depth, seed: seed, history: history)
            // Start the GPU now, so it drafts while the CPU sets up the verification pass.
            asyncEval(block)
        }
        let verification = NemoVerification(shareGDPWeights: shareGDPWeights)
        let hidden = target.predictionHidden(block, cache: cache, verification: verification)
        let shared =
            sharedVerificationHead ? nemoSharedVerificationProjection(target.lmHead, hidden) : nil
        let logits = shared ?? nemoProject(target.lmHead, hidden, verifying: !bulkVerificationHead)
        // A point proposal survives exactly when the target draw matches it.
        // The first mismatch already follows the conditional residual distribution.
        let choices =
            targetSampler.map { $0.sample(logits: logits[0]).reshaped(1, -1).asType(.int32) }
            ?? argMax(logits, axis: -1).asType(.int32)
        let readStart = decodeProfile?.now() ?? 0
        let tokens = stacked([block, choices], axis: 0).asArray(Int32.self)
        decodeProfile?.finish(.verify, since: readStart)
        let width = depth + 1
        let base = rows * width
        var matched = 0
        for i in 0 ..< depth {
            if !(0 ..< rows).allSatisfy({ row in
                tokens[row * width + i + 1] == tokens[base + row * width + i]
            }) {
                break
            }
            matched += 1
        }
        let kept = matched + 1
        proposed += rows * depth
        accepted += rows * matched
        verification.commit(kept, count: width, cache: cache)
        for i in 0 ..< kept {
            pending.append((0 ..< rows).map { Int(tokens[base + $0 * width + i]) })
        }
        // Rebuild the draft tail with verified target states. The speculative
        // hidden states are not valid context, even for a correct token.
        lookup?.append(Array(tokens[base ..< base + kept]), accepted: matched)
        if copy != nil {
            promptLookupRounds += 1
            promptLookupAccepted += matched
        }
        if copy == nil && depth > 1 {
            let removed = history.trim(depth - 1)
            precondition(removed == depth - 1)
        }
        let verified = choices[0..., ..<kept]
        bonus = verified[0..., (-1)...]
        seed =
            predictor.advance(
                verified, previous: hidden[0..., ..<kept, 0...], history: history,
                lastOnly: lastPredictionOnly)[
                0..., (-1)..., 0...]
        self.draft = (predictor, seed, history)
        // Measure only the policy the controller selected.
        if copy == nil {
            controller?.observe(
                kept: kept, nanoseconds: DispatchTime.now().uptimeNanoseconds - start)
        }
        return pending.removeFirst()
    }
}
