// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct Qwen4SamplingDistributionTests {
    enum Filter: String, CaseIterable, Sendable {
        case unfiltered, topP, topK, minP, combined

        // Each row below sums to 100. Count retained tokens by hand before applying
        // temperature. For example, a 76% nucleus needs 34+26+18 and 31+24+19+12.
        var settings: (topP: Float, topK: Int, minP: Float, targetCount: Int, draftCount: Int) {
            switch self {
            case .unfiltered: (1, 0, 0, 7, 7)
            case .topP: (0.76, 0, 0, 3, 4)
            case .topK: (1, 3, 0, 3, 3)
            case .minP: (1, 0, 0.20, 4, 5)
            case .combined: (0.84, 4, 0.20, 4, 4)
            }
        }
    }

    @Test(arguments: [Float(0.6), 1], Filter.allCases)
    func overlappingDistributions(temperature: Float, filter: Filter) throws {
        let trials = 32_768
        let target: [Double] = [34, 26, 18, 11, 6, 3, 2]
        let draft: [Double] = [12, 31, 7, 24, 19, 5, 2]
        let settings = filter.settings
        func exact(_ weights: [Double], keeping count: Int) -> [Double] {
            let cutoff = weights.sorted(by: >)[count - 1]
            let scaled = weights.map { $0 >= cutoff ? pow($0, 1 / Double(temperature)) : 0 }
            let total = scaled.reduce(0, +)
            return scaled.map { $0 / total }
        }
        let p = exact(target, keeping: settings.targetCount)
        let q = exact(draft, keeping: settings.draftCount)
        let shared = zip(p, q).map { min($0, $1) }
        let residual = zip(p, shared).map { $0 - $1 }
        #expect((0.2 ... 0.8).contains(shared.reduce(0, +)))

        func rows(_ weights: [Double]) -> MLXArray {
            let logits = MLXArray(weights.map { Float(log($0)) })
            return broadcast(logits, to: [trials, weights.count])
        }
        let parameters = GenerateParameters(
            temperature: temperature, topP: settings.topP, topK: settings.topK,
            minP: settings.minP, seed: 904)
        let sampler = try #require(parameters.sampler() as? any LogitDistributionSampler)
        let proposal = DraftProposalSampler(
            distribution: sampler, suppressor: nil, randomState: MLXRandom.RandomState(seed: 905))
        let targetRows = rows(target)
        let ordinary = sampler.sample(logits: targetRows)
        let drafts = proposal.sample(logits: rows(draft))
        let logQ = try #require(proposal.takeProposals())
        let logP = sampler.logProbabilities(logits: targetRows)
        let (kept, corrections) = speculativeSamplingDecisions(
            target: logP, proposal: logQ, drafts: drafts, randomState: proposal.randomState)
        for tensor in [ordinary, drafts, kept, corrections] {
            try #require(tensor.shape == [trials])
        }
        eval(ordinary, drafts, kept, corrections)
        let recordedP = exp(logP[0]).asArray(Float.self)
        let recordedQ = exp(logQ[0]).asArray(Float.self)
        for id in target.indices {
            #expect(abs(Double(recordedP[id]) - p[id]) < 1e-5)
            #expect(abs(Double(recordedQ[id]) - q[id]) < 1e-5)
        }

        let proposed = drafts.asArray(Int.self)
        let accepted = kept.asArray(Bool.self)
        let corrected = corrections.asArray(Int.self)
        let baseline = ordinary.asArray(Int.self)
        var counts = Array(repeating: 0, count: target.count)
        var proposals = counts
        var matches = counts
        var replacements = counts
        for i in 0 ..< trials {
            counts[baseline[i]] += 1
            proposals[proposed[i]] += 1
            if accepted[i] {
                matches[proposed[i]] += 1
            } else {
                replacements[corrected[i]] += 1
            }
        }

        // Kept and replacement histograms each use all trials as their denominator.
        func check(_ name: String, _ observed: [Int], _ expected: [Double]) {
            let n = Double(trials)
            var totalVariation = 0.0
            for id in expected.indices {
                let mass = expected[id]
                let error = abs(Double(observed[id]) / n - mass)
                let tolerance = 6 * sqrt(mass * (1 - mass) / n)
                #expect(error <= tolerance, "\(name) token \(id), expected mass \(mass)")
                totalVariation += error / 2
            }
            #expect(totalVariation < 0.02, "\(name) distribution")
        }
        check("ordinary", counts, p)
        check("draft", proposals, q)
        check("accepted", matches, shared)
        check("correction", replacements, residual)
        check("emitted", zip(matches, replacements).map { $0 + $1 }, p)
    }
}
