// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon
import MLXNN

/// LFM3 generation that checks a tree of DFlash2 drafts in each target pass.
///
/// The GPU decides how many drafts to keep, and the next round is built from that lazy
/// result while the current one still runs. The CPU reads one small array per round, so
/// it learns the tokens of a round while the GPU works on the next.
///
/// A tree pass sums in a different order than a one-token step, so output can differ from
/// ``TokenIterator`` where the target's top two logits nearly tie.
///
/// Sampling draws the target's token at every row and keeps a draft only when it is that
/// token, so the target's distribution is unchanged. Each output position has one random
/// key, whichever row fills it, and takes the keys in the order one-token sampling does.
public struct LFM3TreeDecoder {
    private struct Round {
        let tree: DFlash2DraftTree
        let pass: LFM3TreePass
        /// `[L]` int32: the target's token after each row.
        let choices: MLXArray
    }

    private let target: LFM3Model
    private let drafter: DFlash2DraftModel
    private let nodes: Int
    private let chain: Bool

    private var state: LFM3TreeState
    private var drafterState: DFlash2DrafterState
    private var round: Round?
    /// Includes a pipelined pass whose output the caller may never request.
    package private(set) var scheduledRounds = 0
    /// Position of the anchor of `round`.
    private var anchorPosition: Int

    private let temperature: Float
    private let randomState: MLXRandom.RandomState
    /// Random keys for the tokens after `keyPosition` and the positions that follow it.
    private var keys: [MLXArray] = []
    private var keyPosition: Int

    /// - Parameters:
    ///   - anchor: the token the target chose after the prompt.
    ///   - features: `[1, rows, layers * hidden]` target outputs for the end of the prompt.
    ///   - context: ``DFlash2DraftModel/projectContext(_:position:)`` of the prompt before
    ///     `features`, or empty when `features` covers it all.
    ///   - cache: the target's caches after the prompt.
    ///   - nodes: drafted tokens per pass.
    ///   - chain: draft one path instead of a tree.
    ///   - temperature: 0 takes the target's likeliest token.
    ///   - randomState: where the keys for sampling come from.
    public init(
        anchor: Int, features: MLXArray, context: [MLXArray] = [], cache: [KVCache],
        target: LFM3Model, drafter: DFlash2DraftModel, nodes: Int = 15, chain: Bool = false,
        temperature: Float = 0, randomState: MLXRandom.RandomState = .init()
    ) throws {
        try target.validateDraftTarget()
        guard let selector = drafter.candidateSelector else {
            throw ModelFactoryError.invalidConfiguration("A draft tree needs a DFlash2 selector")
        }
        let config = drafter.config
        guard nodes > 0, nodes < selector.topK, selector.topK <= min(32, target.vocabularySize),
            drafter.blockSize > 1, !chain || nodes < drafter.blockSize,
            (0 ..< target.vocabularySize).contains(anchor), Int32(exactly: anchor) != nil,
            temperature.isFinite, temperature >= 0
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Invalid draft tree size, anchor or temperature")
        }
        guard config.hiddenSize == target.configuration.hiddenSize,
            features.ndim == 3, features.dim(0) == 1, features.dim(1) > 0,
            features.dim(2) == drafter.targetLayerIds.count * config.hiddenSize
        else {
            throw ModelFactoryError.invalidConfiguration("Invalid draft tree prompt features")
        }
        guard context.isEmpty || context.count == 2 * config.hiddenLayers,
            context.allSatisfy({ $0.ndim == 4 })
        else {
            throw ModelFactoryError.invalidConfiguration("Expected a key and value per draft layer")
        }
        let reused = context.first?.dim(2) ?? 0
        guard context.allSatisfy({ $0.shape == [1, config.kvHeads, reused, config.headDim] }),
            reused <= Int(Int32.max) - features.dim(1) - drafter.blockSize
        else {
            throw ModelFactoryError.invalidConfiguration("Invalid draft tree context dimensions")
        }
        self.target = target
        self.drafter = drafter
        self.nodes = nodes
        self.chain = chain
        state = try LFM3TreeState(cache, model: target.model)
        self.temperature = temperature
        self.randomState = randomState
        drafterState = drafter.makeState()
        if reused > 0 {
            for (index, cache) in drafterState.contextCaches.enumerated() {
                cache.append(
                    keys: context[2 * index], values: context[2 * index + 1],
                    positions: (0 ..< reused).map(Int32.init))
                cache.resolve(newest: reused, valid: reused)
            }
        }
        let rows = features.dim(1)
        anchorPosition = reused + rows
        keyPosition = anchorPosition
        build(
            anchor: MLXArray([Int32(anchor)]), features: features, featurePosition: reused,
            valid: MLXArray([Int32(rows)]), bounds: anchorPosition ... anchorPosition)
        resolveDrafter(newest: rows, valid: rows)
    }

    /// The next tokens: the accepted drafts, then one of the target's own.
    public mutating func next() -> [Int] {
        next(remainingTokens: .max).tokens
    }

    /// Return at most `remainingTokens`, including the first stop token if present.
    /// Once either limit is reached, later calls return no tokens.
    public mutating func next(
        remainingTokens: Int, stopTokens: Set<Int> = []
    ) -> (tokens: [Int], accepted: Int) {
        guard let current = round, remainingTokens > 0 else {
            round = nil
            return ([], 0)
        }
        let outcome = current.tree.accept(current.choices)
        asyncEval(outcome.packed)

        let rows = current.choices.dim(0)
        // Keep the pipeline full until this round could exhaust the output budget.
        let pipeline = remainingTokens > rows
        if pipeline { advance(current, outcome) }

        let packed = outcome.packed.asArray(Int32.self).map(Int.init)
        let kept = packed[0]
        let limit = min(kept, remainingTokens)
        let stop =
            stopTokens.isEmpty ? nil : packed[1 ... limit].firstIndex(where: stopTokens.contains)
        let count = stop ?? limit
        let result = (Array(packed[1 ... count]), min(kept - 1, count))
        guard stop == nil, kept < remainingTokens else {
            round = nil
            return result
        }
        if !pipeline { advance(current, outcome) }
        resolveDrafter(newest: rows, valid: kept)
        anchorPosition += kept
        return result
    }

    private mutating func advance(_ current: Round, _ outcome: DFlash2DraftTree.Outcome) {
        state.commit(current.pass, path: outcome.path, at: anchorPosition)
        build(
            anchor: outcome.next,
            features: take(current.pass.features, outcome.path.rows, axis: 1),
            featurePosition: anchorPosition, valid: outcome.path.kept,
            bounds: (anchorPosition + 1) ... (anchorPosition + current.choices.dim(0)))
    }

    /// Draft after `anchor` and start the target's pass over the tree.
    ///
    /// The first `valid` rows of `features` are committed, from `featurePosition` on. The
    /// anchor follows them, at a position within `bounds`.
    private mutating func build(
        anchor: MLXArray, features: MLXArray, featurePosition: Int, valid: MLXArray,
        bounds: ClosedRange<Int>
    ) {
        let masks = MLXArray(
            Array(repeating: Int32(drafter.maskTokenId), count: drafter.blockSize - 1))
        let request = DFlash2ProposalRequest(
            block: concatenated([anchor, masks]).expandedDimensions(axis: 0),
            targetHidden: features, contextPosition: featurePosition, validRows: valid,
            temperature: 0)
        let (hidden, logits) = drafter.draftLogits(
            request, embedding: target.model.embedTokens, state: &drafterState,
            projection: target.projectLogits)
        let (logProbabilities, candidates) = drafter.candidateSelector!.lattice(
            hidden: hidden, logits: logits, anchor: anchor)
        let tree = DFlash2DraftTree(
            logProbabilities: logProbabilities, candidates: candidates, anchor: anchor,
            nodes: nodes, window: target.configuration.convLCache, chain: chain)

        let position = MLXArray([Int32(featurePosition)]) + valid
        let pass = state.score(
            tree.tokens, layout: tree.layout, position: position, bounds: bounds,
            model: target.model, capture: drafter.targetLayerIds)
        let choices = choose(
            target.projectLogits(pass.hidden)[0], positions: position + tree.layout.depths,
            bounds: bounds)
        asyncEval(choices)
        scheduledRounds += 1
        round = Round(tree: tree, pass: pass, choices: choices)
    }

    /// The target's `[L]` int32 token after each row of `logits`, at `positions`.
    private mutating func choose(
        _ logits: MLXArray, positions: MLXArray, bounds: ClosedRange<Int>
    ) -> MLXArray {
        guard temperature > 0 else { return argMax(logits, axis: -1).asType(.int32) }
        // Which key a row needs is only known on the GPU, so pass all it could be.
        keys.removeFirst(bounds.lowerBound - keyPosition)
        keyPosition = bounds.lowerBound
        let rows = logits.dim(0)
        while keys.count < bounds.count - 1 + rows { keys.append(randomState.next()) }
        let rowKeys = take(stacked(keys), positions - Int32(keyPosition), axis: 0)
        let scaled = logits * (1 / MLXArray(temperature))
        return concatenated(
            (0 ..< rows).map { categorical(scaled[$0 ..< ($0 + 1)], key: rowKeys[$0]) }
        ).asType(.int32)
    }

    private func resolveDrafter(newest: Int, valid: Int) {
        for cache in drafterState.contextCaches { cache.resolve(newest: newest, valid: valid) }
    }
}
