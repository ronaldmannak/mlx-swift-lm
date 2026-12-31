// Copyright © 2026 Apple Inc.

import Foundation

/// How ``MTPSpeculativeTokenIterator`` sizes the verification block of each round.
public enum MTPBlockSizing: Sendable, Hashable {
    /// Every round verifies the configured block size.
    case fixed

    /// Every round verifies the block expected to emit tokens fastest, up to the configured block
    /// size. A block of one token is a plain decoding step, so the iterator decodes without drafts
    /// while drafting does not pay.
    ///
    /// The blocks follow measured round times, so two runs can verify different blocks. When the
    /// target's results depend on the number of verified rows, as with quantized weights, the
    /// outputs of two runs can differ. A seed aligns target sampler draws but cannot
    /// compensate for differences in the target logits.
    case adaptive
}

/// Chooses the verification block of each MTP round from what earlier rounds cost and kept.
///
/// A draft is kept with about the same probability `a` at every depth, so a round that drafts
/// `k` tokens emits `1 + a + a² + … + aᵏ` tokens on average. The sizer estimates `a` from the
/// drafts kept and rejected over about the last 64 emitted tokens, prices each block size by the
/// median of its recent round times, and picks the block with the least expected time per emitted
/// token. A block size needs two round times before it has a price, so a single slow round, such
/// as the first run of cold kernels, cannot price it.
///
/// The sizer is optimistic about what it has not seen. One kept draft of prior evidence makes it
/// draft fully at first, and again after a stretch of plain decoding lets the evidence against
/// drafting fade. A block size it has not timed costs what the timed sizes around it suggest, and
/// nothing when no smaller size is timed, so it times each size it could choose.
struct MTPBlockSizer {
    /// The share of its weight that earlier evidence loses with each emitted token.
    private static let memory = 1.0 / 64

    /// The number of recent round times that price a block size.
    private static let timedRounds = 3

    /// The number of round times a block size needs before they price it.
    private static let minimumTimedRounds = 2

    /// The block size the next round verifies.
    private(set) var blockSize = 1

    private var kept = 0.0
    private var rejected = 0.0

    /// Recent round times, indexed by the number of drafted tokens.
    private var roundTimes: [[Duration]]

    // Start wide, then check narrower blocks even when the accepted prefix stays long.
    private let parallelDraft: Bool
    private var rounds = 0

    private var measured: MTPVerificationCostSizer?
    var measuresVerification: Bool { measured != nil }

    init(
        maximumBlockSize: Int, parallelDraft: Bool = false,
        measured: MTPVerificationCostSizer? = nil
    ) {
        precondition(maximumBlockSize >= 2, "an MTP round verifies at least one draft")
        self.parallelDraft =
            parallelDraft && maximumBlockSize >= 8 && maximumBlockSize.nonzeroBitCount == 1
        self.measured = measured
        if self.parallelDraft && measured == nil { blockSize = maximumBlockSize }
        roundTimes = Array(repeating: [], count: maximumBlockSize)
    }

    /// The probability that a draft is kept when every draft before it was.
    private var acceptance: Double { (kept + 1) / (kept + rejected + 1) }

    /// Records a round and chooses the block size of the next one.
    ///
    /// - Parameters:
    ///   - drafted: the drafts the round verified, zero for a plain decoding step.
    ///   - accepted: the drafts the round kept.
    ///   - duration: the time from the start of the round to its emitted tokens.
    ///   - verification: interval through acceptance readback on measured rounds.
    mutating func record(
        drafted: Int, accepted: Int, duration: Duration, verification: Duration? = nil
    ) {
        if measuresVerification {
            measured?.record(
                drafted: drafted, accepted: accepted, duration: duration, verification: verification)
            blockSize = measured?.blockSize ?? 1
            return
        }
        rounds += 1
        let fade = pow(1 - Self.memory, Double(accepted + 1))
        kept = kept * fade + Double(accepted)
        rejected = rejected * fade + (accepted < drafted ? 1 : 0)
        roundTimes[drafted] = (roundTimes[drafted] + [duration]).suffix(Self.timedRounds)
        blockSize = fastestBlockSize()
    }

    private func fastestBlockSize() -> Int {
        if parallelDraft, roundTimes[0].isEmpty, acceptance > 0.5 {
            // Doubling a width of n multiplies the expected yield by 1 + a^n.
            // Prefer the wider block if it costs less than that, using a 25%
            // premium until both widths have enough timing samples.
            var width = roundTimes.count
            while width >= 8 {
                let half = width / 2
                let gain = pow(acceptance, Double(half))
                if let wide = Self.median(of: roundTimes[width - 1]),
                    let short = Self.median(of: roundTimes[half - 1])
                {
                    if wide <= short * (1 + gain) { break }
                } else if gain >= 0.25 {
                    break
                }
                width = half
            }
            // The assumed premium can otherwise win forever without a shorter measurement.
            if width == 4 || rounds >= 6 {
                while width > 1 && roundTimes[width - 1].count >= Self.minimumTimedRounds {
                    width /= 2
                }
            }
            return width
        }
        let costs = roundCosts()
        var expectedTokens = 1.0
        var reach = 1.0
        var fastest = (blockSize: 1, timePerToken: costs[0])
        for drafts in costs.indices.dropFirst() {
            reach *= acceptance
            expectedTokens += reach
            let timePerToken = costs[drafts] / expectedTokens
            if timePerToken < fastest.timePerToken {
                fastest = (drafts + 1, timePerToken)
            }
        }
        return fastest.blockSize
    }

    /// The expected round time of each draft count.
    private func roundCosts() -> [Duration] {
        let timed = roundTimes.indices.compactMap { drafts in
            Self.median(of: roundTimes[drafts]).map { (drafts: drafts, cost: $0) }
        }
        return roundTimes.indices.map { drafts in
            switch (timed.last { $0.drafts <= drafts }, timed.first { $0.drafts >= drafts }) {
            case (let lower?, let upper?) where lower.drafts < upper.drafts:
                let share = Double(drafts - lower.drafts) / Double(upper.drafts - lower.drafts)
                return lower.cost + (upper.cost - lower.cost) * share
            case (let lower?, _):
                return lower.cost
            case (nil, _):
                return .zero
            }
        }
    }

    /// The lower median, so one stalled round does not price a block size.
    private static func median(of durations: [Duration]) -> Duration? {
        guard durations.count >= minimumTimedRounds else { return nil }
        return durations.sorted()[(durations.count - 1) / 2]
    }
}
