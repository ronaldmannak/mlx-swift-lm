// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon
import MLXNN

/// Greedy LFM3 generation that checks a tree of DFlash2 drafts in each target pass.
///
/// The GPU decides how many drafts to keep, and the next round is built from that lazy
/// result while the current one still runs. The CPU reads one small array per round, so
/// it learns the tokens of a round while the GPU works on the next.
///
/// A tree pass sums in a different order than a one-token step, so output can differ from
/// ``TokenIterator`` where the target's top two logits nearly tie.
package struct LFM3TreeDecoder {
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
    private var round: Round!
    /// Position of the anchor of `round`.
    private var anchorPosition: Int

    /// - Parameters:
    ///   - anchor: the token the target chose after the prompt.
    ///   - features: `[1, prompt, layers * hidden]` target outputs the drafter reads.
    ///   - cache: the target's caches after the prompt.
    ///   - nodes: drafted tokens per pass.
    ///   - chain: draft one path instead of a tree.
    package init(
        anchor: Int, features: MLXArray, cache: [KVCache], target: LFM3Model,
        drafter: DFlash2DraftModel, nodes: Int = 15, chain: Bool = false
    ) throws {
        guard drafter.candidateSelector != nil else {
            throw ModelFactoryError.invalidConfiguration("A draft tree needs a DFlash2 selector")
        }
        self.target = target
        self.drafter = drafter
        self.nodes = nodes
        self.chain = chain
        state = try LFM3TreeState(cache, model: target.model)
        drafterState = drafter.makeState()
        let rows = features.dim(1)
        anchorPosition = rows
        build(
            anchor: MLXArray([Int32(anchor)]), features: features, featurePosition: 0,
            valid: MLXArray([Int32(rows)]), bounds: rows ... rows)
        resolveDrafter(newest: rows, valid: rows)
    }

    /// The next tokens: the accepted drafts, then one of the target's own.
    package mutating func next() -> [Int] {
        let current = round!
        let outcome = current.tree.accept(current.choices)
        asyncEval(outcome.packed)

        let rows = current.choices.dim(0)
        state.commit(current.pass, path: outcome.path, at: anchorPosition)
        build(
            anchor: outcome.next,
            features: take(current.pass.features, outcome.path.rows, axis: 1),
            featurePosition: anchorPosition, valid: outcome.path.kept,
            bounds: (anchorPosition + 1) ... (anchorPosition + rows))

        // The round's one wait for the GPU.
        let packed = outcome.packed.asArray(Int32.self).map(Int.init)
        let kept = packed[0]
        resolveDrafter(newest: rows, valid: kept)
        anchorPosition += kept
        return Array(packed[1 ... kept])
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

        let pass = state.score(
            tree.tokens, layout: tree.layout,
            position: MLXArray([Int32(featurePosition)]) + valid, bounds: bounds,
            model: target.model, capture: drafter.targetLayerIds)
        let choices = argMax(target.projectLogits(pass.hidden)[0], axis: -1).asType(.int32)
        asyncEval(choices)
        round = Round(tree: tree, pass: pass, choices: choices)
    }

    private func resolveDrafter(newest: Int, valid: Int) {
        for cache in drafterState.contextCaches { cache.resolve(newest: newest, valid: valid) }
    }
}
