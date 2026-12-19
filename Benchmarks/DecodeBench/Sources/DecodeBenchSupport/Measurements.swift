// Copyright © 2026 Apple Inc.

/// Preserve the historical prompt sequence when the original range fits.
package func syntheticPrompt(seed: UInt64, length: Int, vocabularySize: Int) -> [Int32] {
    precondition(vocabularySize > 0)
    let lower = vocabularySize >= 21_000 ? 1_000 : 0
    let count = UInt64(min(vocabularySize, 21_000) - lower)
    var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    return (0 ..< length).map { _ in
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Int32(lower + Int((state >> 33) % count))
    }
}

package struct BatchTiming {
    private var previous: ContinuousClock.Instant
    package private(set) var steadySteps = 0
    package private(set) var steadyTime = Duration.zero
    package private(set) var overlapSteps = 0
    package private(set) var overlapTime = Duration.zero

    package init(start: ContinuousClock.Instant) {
        previous = start
    }

    /// Sample once after processing each step. The GPU can already be working
    /// on the next token while the host handles the events.
    package mutating func record(
        decoded: Int, rows: Int, prefilled: Bool, firstTokens: Bool, at end: ContinuousClock.Instant
    ) {
        let elapsed = end - previous
        previous = end
        if prefilled, decoded > 0 {
            overlapSteps += 1
            overlapTime += elapsed
        } else if !prefilled, !firstTokens, decoded == rows {
            steadySteps += 1
            steadyTime += elapsed
        }
    }
}
