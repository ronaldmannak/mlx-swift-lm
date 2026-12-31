// Copyright © 2026 PicoMLX. All rights reserved.

/// Host intervals for a completed round. Widths include the correction position.
@_spi(Pico) public struct MTPVerificationSample: Sendable {
    public let requestedWidth: Int
    public let verifiedWidth: Int
    public let emitted: Int
    public let verification: Duration
    public let round: Duration
    public let nextWidth: Int
}

/// Price observed yield at each width independently. A shared acceptance
/// probability can overestimate returns when deeper proposals rarely survive.
struct MTPVerificationCostSizer {
    private struct History {
        var samples: [(verification: Duration, other: Duration, emitted: Int)] = []
        var lastRound = 0

        var price: Duration {
            // Keep the two intervals paired. A slow phase can shift across the lazy boundary.
            let middle = (samples.count - 1) / 2
            let elapsed = samples.map { $0.verification + $0.other }.sorted()[middle]
            let meanEmitted = Double(samples.reduce(0) { $0 + $1.emitted }) / Double(samples.count)
            return elapsed / meanEmitted
        }
    }

    private let widths: [Int]
    private var history: [Int: History] = [:]
    private var round = 0
    private var preferred = 1
    private var roundsSinceProbe = 0
    private(set) var blockSize = 1
    private let observer: (@Sendable (MTPVerificationSample) -> Void)?

    init(maximum: Int, observer: (@Sendable (MTPVerificationSample) -> Void)? = nil) {
        precondition(maximum >= 2)
        // Sample dispatch boundaries without probing every possible depth.
        var candidates = [1, maximum]
        for width in [2, 4, 6, 8, 3, 16, 32] where width < maximum {
            candidates.append(width)
        }
        widths = candidates
        self.observer = observer
    }

    mutating func record(
        drafted: Int, accepted: Int, duration: Duration, verification: Duration?
    ) {
        let requested = blockSize
        guard drafted >= 0, drafted < requested, accepted >= 0, accepted <= drafted,
            duration > .zero
        else { return }
        // A plain step has no separate drafting or settlement interval.
        let verify = drafted == 0 ? duration : verification
        guard let verify, verify >= .zero, verify <= duration else { return }

        round += 1
        var entry = history[requested] ?? History()
        entry.lastRound = round
        entry.samples.append((verify, duration - verify, accepted + 1))
        if entry.samples.count > 3 { entry.samples.removeFirst() }
        history[requested] = entry
        blockSize = choose()
        observer?(
            MTPVerificationSample(
                requestedWidth: requested, verifiedWidth: drafted + 1, emitted: accepted + 1,
                verification: verify, round: duration, nextWidth: blockSize))
    }

    private mutating func choose() -> Int {
        var fastest = preferred
        var best = Duration.seconds(Int64.max)
        var incumbent = best
        for width in widths {
            guard let sample = history[width], sample.samples.count >= 2 else { return width }
            let price = sample.price
            if width == preferred { incumbent = price }
            if price < best {
                best = price
                fastest = width
            }
        }
        if best < incumbent * 0.95 { preferred = fastest }
        roundsSinceProbe += 1
        if roundsSinceProbe == 8 {
            roundsSinceProbe = 0
            return widths.filter { $0 != preferred }.min {
                (history[$0]?.lastRound ?? 0) < (history[$1]?.lastRound ?? 0)
            } ?? preferred
        }
        return preferred
    }
}
