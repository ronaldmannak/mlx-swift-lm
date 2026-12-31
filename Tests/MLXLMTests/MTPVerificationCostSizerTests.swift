// Copyright © 2026 PicoMLX. All rights reserved.

import Testing

@_spi(Pico) @testable import MLXLMCommon

@Suite("Measured MTP verification cost")
struct MTPVerificationCostSizerTests {
    private func simulate(
        _ sizer: inout MTPBlockSizer, rounds: Int, keep: Int = Int.max,
        verifyMS: (Int) -> Int
    ) -> [Int] {
        (0 ..< rounds).map { _ in
            let width = sizer.blockSize
            let verify = verifyMS(width)
            let overhead = width == 1 ? 0 : 2
            sizer.record(
                drafted: width - 1, accepted: min(width - 1, keep),
                duration: .milliseconds(verify + overhead), verification: .milliseconds(verify))
            return width
        }
    }

    @Test func measuredWidthsAndNonMonotonicCosts() {
        var sizer = MTPBlockSizer(
            maximumBlockSize: 8, parallelDraft: true, measured: MTPVerificationCostSizer(maximum: 8))
        let widths = simulate(&sizer, rounds: 100) { $0 == 1 ? 10 : $0 == 4 ? 14 : 90 }
        #expect(Array(widths.prefix(4)) == [1, 1, 8, 8])
        #expect(Set(widths) == Set([1, 2, 3, 4, 6, 8]))
        #expect(widths.suffix(60).filter { $0 == 4 }.count >= 50)
    }

    @Test func deeperRejectionsChangeTheWinner() {
        var sizer = MTPBlockSizer(
            maximumBlockSize: 4, measured: MTPVerificationCostSizer(maximum: 4))
        let widths = simulate(&sizer, rounds: 48, keep: 1) { $0 == 1 ? 10 : 10 + 2 * $0 }
        #expect(widths.suffix(24).filter { $0 == 2 }.count >= 20)
    }

    @Test func nearTieStaysPlainAndLaterProbesRecover() {
        var sizer = MTPBlockSizer(
            maximumBlockSize: 2, measured: MTPVerificationCostSizer(maximum: 2))
        // 19.5 ms for two tokens beats 10 ms for one by less than the 5% margin.
        for _ in 0 ..< 4 {
            let drafts = sizer.blockSize - 1
            sizer.record(
                drafted: drafts, accepted: drafts,
                duration: .microseconds(drafts == 0 ? 10_000 : 19_500),
                verification: .milliseconds(10))
        }
        #expect(sizer.blockSize == 1)
        let widths = simulate(&sizer, rounds: 64) { _ in 10 }
        #expect(widths.suffix(24).filter { $0 == 2 }.count >= 20)
    }

    @Test func movingWorkAcrossTheVerificationBoundaryDoesNotCreateASpeedup() {
        var sizer = MTPVerificationCostSizer(maximum: 2)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: .milliseconds(10), verification: nil)
        }
        // Each round costs 22 ms for two tokens, regardless of when the lazy graph ran.
        for cost in [2, 20] {
            sizer.record(
                drafted: 1, accepted: 1, duration: .milliseconds(22), verification: .milliseconds(cost))
        }
        #expect(sizer.blockSize == 1)
    }

    @Test func incompleteMeasurementsDoNotPriceDrafts() {
        var sizer = MTPVerificationCostSizer(maximum: 4)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: .milliseconds(10), verification: nil)
        }
        for verify in [nil, Duration.milliseconds(-1), .milliseconds(21)] {
            sizer.record(
                drafted: 3, accepted: 3, duration: .milliseconds(20), verification: verify)
        }
        #expect(sizer.blockSize == 4)
        for _ in 0 ..< 2 {
            sizer.record(
                drafted: 1, accepted: 1, duration: .milliseconds(20), verification: .milliseconds(15))
        }
        #expect(sizer.blockSize == 2)
    }
}
