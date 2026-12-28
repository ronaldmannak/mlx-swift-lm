// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN

/// A primary chain and a second child at each of its first few positions.
/// Rows are the anchor, primary children, then alternatives in parent order.
package struct SampledTreeLayout {
    package let primary: Int
    package let alternatives: Int

    let deviceRanges: Bool
    let branches: MuseBranches?
    package init(width: Int, deviceRanges: Bool = false, branches: MuseBranches? = nil) {
        self.deviceRanges = deviceRanges
        self.branches = branches
        precondition((4 ... 16).contains(width))
        alternatives = branches == nil ? width / 4 : 0
        primary = width - 1 - alternatives
    }

    package var depths: [Int] { Array(0 ... primary) + Array(1 ..< (1 + alternatives)) }

    package var positions: MLXArray { branches?.depths ?? MLXArray(depths.map(Int32.init)) }

    package func nodeMask(window: Int?) -> MLXArray {
        if let branches {
            let visible = branches.ancestry .!= 0
            guard let window, window < branches.tokens.size else { return visible }
            return logicalAnd(visible, (positions.reshaped(-1, 1) - positions) .< window)
        }
        let depths = depths
        let width = depths.count
        var ancestry = [Bool]()
        for (row, depth) in depths.enumerated() {
            for key in 0 ..< width {
                let ancestor = key < depth && depth - key < (window ?? Int.max)
                ancestry.append(ancestor || key == row)
            }
        }
        return MLXArray(ancestry).reshaped(width, width)
    }

    package func mask(prefix: Int, window: Int?) -> MLXArray {
        let width = primary + alternatives + 1
        let nodes = nodeMask(window: window)
        guard prefix > 0 else { return nodes }
        let history: MLXArray
        if let window {
            let columns =
                deviceRanges ? MLXArray.arange(prefix, dtype: .int32) : MLXArray(0 ..< prefix)
            history = greaterEqual(columns, positions.reshaped(width, 1) + (prefix + 1 - window))
        } else {
            history = .ones([width, prefix], dtype: .bool)
        }
        return concatenated([history, nodes], axis: 1)
    }

    /// One sample per verifier row. A sibling is a leaf and contributes its own bonus.
    func path(tokens: [Int], choices: [Int]) -> [Int] {
        var path = [0]
        for i in 0 ..< primary {
            if choices[i] == tokens[i + 1] {
                path.append(i + 1)
            } else {
                let sibling = primary + 1 + i
                if i < alternatives && choices[i] == tokens[sibling] { path.append(sibling) }
                break
            }
        }
        return path
    }
}

package protocol SampledTreeDrafter: StatefulMTPDrafterModel {
    func adaptiveDraft(
        target: any LanguageModel, anchor: MLXArray, width: Int,
        state: MTPDrafterState, random: MLXRandom.RandomState
    ) -> MuseBranches?
}

package protocol SampledTreeTarget: LanguageModel {
    func supportsTree(cache: [KVCache]) -> Bool

    /// Read the live prefix without advancing any layer.
    func scoreTree(
        _ tokens: MLXArray, layout: SampledTreeLayout, cache: [KVCache],
        layers: [Int]
    ) -> (output: LMOutput, writes: [(MLXArray, MLXArray)])
}

struct SampledTree {
    let layout: SampledTreeLayout
    let tokens: MLXArray
    let primaryLaw: MLXArray
    let siblingLaw: MLXArray

    init(
        layout: SampledTreeLayout, anchor: MLXArray, drafts: MLXArray, proposal: MLXArray,
        random: MLXRandom.RandomState
    ) {
        self.layout = layout
        primaryLaw = proposal
        let count = layout.alternatives
        let first = drafts[..<count].reshaped(count, 1).asType(.int32)
        let ids =
            layout.deviceRanges
            ? MLXArray.arange(proposal.dim(-1), dtype: .int32) : MLXArray(0 ..< proposal.dim(-1))
        let remaining = which(ids .== first, -Float.infinity, proposal[..<count])
        // A singleton shortlist has no second draw. Use another point proposal
        // instead, and verify it against the same residual as any other sibling.
        let fallback = which(first .== 0, Int32(1), Int32(0))
        let singleton = deterministicProposal(drafts: fallback.flattened(), width: proposal.dim(-1))
        siblingLaw = logSoftmax(
            which(
                remaining.max(axis: -1, keepDims: true) .> -Float.infinity,
                remaining, singleton))
        let siblings = categorical(siblingLaw, key: random)
        tokens = concatenated([anchor.flattened(), drafts, siblings].map { $0.asType(.int32) })
    }

    /// On rejection the conditional target is the normalized positive part of p - q.
    /// An empty residual cannot be reached when both laws are equal.
    static func residual(_ target: MLXArray, _ proposal: MLXArray) -> MLXArray {
        let mass = maximum(exp(target) - exp(proposal), 0)
        let total = mass.sum(axis: -1, keepDims: true)
        return which(total .> 0, log(mass) - log(total), target)
    }

    func settle(logits: MLXArray, sampler: DraftProposalSampler, compact: Bool = false) -> (
        rows: MLXArray, emitted: [Int]
    ) {
        let n = layout.primary
        let k = layout.alternatives
        let random = sampler.randomState
        let drafts = tokens[1 ... n]
        let siblings = tokens[(n + 1)...]
        if compact {
            let target = MuseTarget(logits, sampler: sampler, compact: true)
            let decisions = target.choices(
                primary: drafts, q: primaryLaw, sibling: siblings,
                q2: siblingLaw, random: random)
            return finish(decisions)
        }
        let target = sampler.distribution.logProbabilities(logits: logits)
        let first = speculativeSamplingDecisions(
            target: target[..<n], proposal: primaryLaw,
            drafts: drafts, randomState: random)
        let second = speculativeSamplingDecisions(
            target: Self.residual(target[..<k], primaryLaw[..<k]), proposal: siblingLaw,
            drafts: siblings, randomState: random)
        let corrected = which(second.kept, siblings, second.corrections.asType(.int32))
        let fallback = concatenated([corrected, first.corrections[k...].asType(.int32)])
        let choices = which(first.kept, drafts, fallback)
        let leafChoices = categorical(target[n...], key: random).asType(.int32)
        return finish(concatenated([choices, leafChoices]))
    }

    private func finish(_ choices: MLXArray) -> (rows: MLXArray, emitted: [Int]) {
        let batch = concatenated([tokens, choices]).asArray(Int.self)
        let ids = Array(batch.prefix(tokens.size))
        let picked = Array(batch.suffix(tokens.size))
        let path = layout.path(tokens: ids, choices: picked)
        return (MLXArray(path.map(Int32.init)), path.map { picked[$0] })
    }
}
