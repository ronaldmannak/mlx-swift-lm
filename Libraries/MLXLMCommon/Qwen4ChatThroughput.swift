/// Host time per completed greedy chat round, without extra MLX evaluation.
/// Deferred work is charged to the stage that waits for it, usually verification.
@_spi(Pico) public struct Qwen4ChatRound: Sendable {
    public let drafted: Int
    public let accepted: Int
    /// Round setup and construction of the draft graph.
    public let draftSeconds: Double
    /// Target verification through the readback of the verified IDs.
    public let verifySeconds: Double
    /// Head update, cache reconciliation and setup for the next round.
    public let commitSeconds: Double
    /// The ordinary throughput budget alone triggered retirement.
    public let retiredForCost: Bool
}

private func seconds(_ duration: Duration) -> Double {
    let parts = duration.components
    return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
}

/// A local decision for one greedy reply, with no shared history.
struct Qwen4ChatThroughput {
    private let ordinaryTokensPerSecond: Double
    private var warmed = false
    private var rounds = 0
    private var tokens = 0
    private var elapsed = Duration.zero
    private var previousLoss = false

    init?(ordinaryTokensPerSecond: Double?) {
        guard let ordinaryTokensPerSecond, ordinaryTokensPerSecond.isFinite,
            ordinaryTokensPerSecond > 0
        else { return nil }
        self.ordinaryTokensPerSecond = ordinaryTokensPerSecond
    }

    /// Skip the first round, which can still pay for prefill. Require two consecutive
    /// four-round windows over budget by more than 5% to tolerate isolated stalls.
    mutating func shouldRetire(accepted: Int, duration: Duration) -> Bool {
        guard warmed else {
            warmed = true
            return false
        }
        rounds += 1
        tokens += accepted + 1  // The target also contributed a correction or bonus.
        elapsed += duration
        guard rounds == 4 else { return false }
        let loss = seconds(elapsed) * ordinaryTokensPerSecond > 1.05 * Double(tokens)
        let retire = previousLoss && loss
        previousLoss = loss
        rounds = 0
        tokens = 0
        elapsed = .zero
        return retire
    }
}

extension Qwen4ChatRound {
    init(
        drafted: Int, accepted: Int, retiredForCost: Bool,
        start: ContinuousClock.Instant, verify: ContinuousClock.Instant,
        commit: ContinuousClock.Instant, end: ContinuousClock.Instant
    ) {
        self.init(
            drafted: drafted, accepted: accepted,
            draftSeconds: seconds(start.duration(to: verify)),
            verifySeconds: seconds(verify.duration(to: commit)),
            commitSeconds: seconds(commit.duration(to: end)),
            retiredForCost: retiredForCost)
    }
}
