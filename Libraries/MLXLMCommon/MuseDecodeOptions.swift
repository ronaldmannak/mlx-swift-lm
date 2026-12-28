// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN

/// Experimental switches for a single sampled Glimmer request.
public struct MuseDecodeOptions: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    public static let deviceRanges = Self(rawValue: 1)
    public static let compactSampling = Self(rawValue: 2)
    public static let spanAttention = Self(rawValue: 4)
    public static let adaptiveTree = Self(rawValue: 8)
    public static let overlapDraft = Self(rawValue: 16)
    /// Verify 16 query heads sharing a KV head together on Apple10.
    public static let groupedAttention = Self(rawValue: 32)
    /// With grouped attention, address committed KV and proposed rows separately.
    public static let directHistory = Self(rawValue: 64)
    /// The original five-switch experiment, including scalar span attention.
    public static let all: Self = [
        .deviceRanges, .compactSampling, .spanAttention, .adaptiveTree, .overlapDraft,
    ]

    // Scope the attention override to a verification call, never prefill or greedy decode.
    @TaskLocal package static var verification: Self = []
    package static var useSpans: Bool { verification.contains(.spanAttention) }
    @TaskLocal package static var benchmarkSeed: UInt64?
}

/// The cut is computed against full vocabulary mass before renormalizing the survivors.
struct MuseTarget {
    let ids: MLXArray?
    let law: MLXArray

    init(_ logits: MLXArray, sampler: DraftProposalSampler, compact: Bool) {
        guard compact, let s = sampler.distribution as? TopPSampler,
            let k = s.filters.topK, k > 1, k < logits.dim(-1), s.filters.minP == nil
        else {
            ids = nil
            law = sampler.distribution.logProbabilities(logits: logits)
            return
        }
        let full = logSoftmax(logits.asType(.float32))
        let selection = argPartition(-full, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let top = takeAlong(full, selection, axis: -1)
        let rank = argSort(-top, axis: -1)
        ids = takeAlong(selection, rank, axis: -1).asType(.int32)
        var values = takeAlong(top, rank, axis: -1)
        if let threshold = s.filters.topP {
            let mass = exp(values)
            values = which(cumsum(mass, axis: -1) - mass .< threshold, values, -Float.infinity)
        }
        law = logSoftmax(values * (1 / s.temp))
    }

    func draw(_ p: MLXArray, from start: Int = 0, random: MLXRandom.RandomState) -> MLXArray {
        let i = categorical(p, key: random).asType(.int32)
        guard let ids else { return i }
        return takeAlong(ids[start ..< (start + p.dim(0))], i.reshaped(-1, 1), axis: -1).flattened()
    }

    /// Rejection leaves mass only on the target support, even for a draft outside it.
    func step(_ p: MLXArray, q: MLXArray, tokens: MLXArray, random: MLXRandom.RandomState)
        -> (kept: MLXArray, residual: MLXArray)
    {
        let n = tokens.size
        let column = tokens.reshaped(-1, 1).asType(.int32)
        let atP: MLXArray
        let restricted: MLXArray
        if let ids {
            atP = which(ids[..<n] .== column, p, -Float.infinity).max(axis: -1)
            restricted = takeAlong(q, ids[..<n], axis: -1)
        } else {
            atP = takeAlong(p, column, axis: -1).flattened()
            restricted = q
        }
        let atQ = takeAlong(q, column, axis: -1).flattened()
        let u = uniform(0 ..< 1, [n], key: random)
        return (log(u) .< (atP - atQ), SampledTree.residual(p, restricted))
    }

    func choices(
        primary: MLXArray, q: MLXArray, sibling: MLXArray? = nil,
        q2: MLXArray? = nil, random: MLXRandom.RandomState
    ) -> MLXArray {
        let n = primary.size
        let first = step(law[..<n], q: q, tokens: primary, random: random)
        var correction = draw(first.residual, random: random)
        if let sibling, let q2 {
            let k = sibling.size
            let second = step(first.residual[..<k], q: q2, tokens: sibling, random: random)
            let fixed = which(second.kept, sibling, draw(second.residual, random: random))
            correction = k == n ? fixed : concatenated([fixed, correction[k...]])
        }
        return concatenated([
            which(first.kept, primary.asType(.int32), correction),
            draw(law[n...], from: n, random: random),
        ])
    }
}

/// Parent links, visibility and proposal draws stay on the device until settlement.
package struct MuseBranches {
    package let tokens, parents, depths, ancestry, candidates, logLaws, draws: MLXArray

    package init(_ outputs: [MLXArray]) {
        tokens = outputs[0]
        parents = outputs[1]
        depths = outputs[2]
        ancestry = outputs[3]
        candidates = outputs[4]
        logLaws = outputs[5]
        draws = outputs[6]
    }

    func decide(logits: MLXArray, sampler: DraftProposalSampler, compact: Bool) -> MLXArray {
        let target = MuseTarget(logits, sampler: sampler, compact: compact)
        let random = sampler.randomState
        let n = tokens.size - 1
        var p = target.law[..<n]
        var chosen = MLXArray.full([n], values: MLXArray(Int32(-1)))
        let targetIDs = target.ids?[..<n]
        // Map the proposal support once, including the zero mass of absent tokens.
        let matches = targetIDs.map {
            $0.expandedDimensions(axis: 2) .== candidates.expandedDimensions(axis: 1)
        }
        for index in 0 ..< draws.dim(1) {
            let x = draws[0..., index]
            let q = logLaws[0..., index, 0...]
            let atQ = which(candidates .== x.reshaped(-1, 1), q, -Float.infinity).max(axis: -1)
            let local: MLXArray
            let atP: MLXArray
            if let matches, let targetIDs {
                local = which(matches, q.expandedDimensions(axis: 1), -Float.infinity).max(axis: -1)
                atP = which(targetIDs .== x.reshaped(-1, 1), p, -Float.infinity).max(axis: -1)
            } else {
                local = putAlong(
                    MLXArray.full(p.shape, values: MLXArray(-Float.infinity)),
                    candidates, values: q, axis: -1)
                atP = takeAlong(p, maximum(x, 0).reshaped(-1, 1), axis: -1).flattened()
            }
            let accept = log(uniform(0 ..< 1, [n], key: random)) .< (atP - atQ)
            chosen = which(chosen .>= 0, chosen, which(accept, x, Int32(-1)))
            // A missing child has an all-zero law and leaves the residual unchanged.
            p = SampledTree.residual(p, local)
        }
        return concatenated([
            which(chosen .>= 0, chosen, target.draw(p, random: random)),
            target.draw(target.law[n...], from: n, random: random),
        ])
    }

    func settle(logits: MLXArray, sampler: DraftProposalSampler, compact: Bool)
        -> (rows: MLXArray, emitted: [Int])
    {
        let decisions = decide(logits: logits, sampler: sampler, compact: compact)
        let packed = concatenated([tokens, parents, decisions]).asArray(Int.self)
        let count = tokens.size
        var path = [0]
        for row in 1 ..< count {
            let parent = packed[count + row]
            if parent == path.last && packed[row] == packed[2 * count + parent] { path.append(row) }
        }
        return (MLXArray(path.map(Int32.init)), path.map { packed[2 * count + $0] })
    }
}
