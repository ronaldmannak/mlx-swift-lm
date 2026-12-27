// Copyright © 2026 Apple Inc.

import Foundation

/// Set TEST_RUNNER_PICO_PROJECTION_PROFILE to check or time under xcodebuild.
/// These measure synthetic components, not generation throughput.
enum ProjectionProfile: String {
    case check, time

    struct Failure: Error {
        let reason: String
        init(_ reason: String) { self.reason = reason }
    }

    static let requested = Self(
        rawValue: ProcessInfo.processInfo.environment["PICO_PROJECTION_PROFILE"] ?? "")

    // Check every fixture in the test before starting any measurements.
    var passes: [Self] { self == .time ? [.check, .time] : [.check] }

    /// The caller must evaluate all lazy work in run. Validate outside the clock.
    func compare<Result>(
        _ label: String, reference: String, candidate: String,
        run: (_ optimized: Bool) throws -> Result,
        verify: (Result, Result) throws -> Void
    ) throws {
        let expected = try run(false)
        try verify(expected, run(true))
        if self == .check {
            print(
                "[PROJECTION_CHECK] \(label) reference=\(reference) candidate=\(candidate) parity=exact"
            )
            return
        }
        let clock = ContinuousClock()
        var samples = [String]()
        for pair in 0 ..< 6 {
            for optimized in pair.isMultiple(of: 2) ? [false, true] : [true, false] {
                try autoreleasepool {
                    let start = clock.now
                    let actual = try run(optimized)
                    let elapsed = (clock.now - start).components
                    try verify(expected, actual)
                    let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
                    let route = optimized ? candidate : reference
                    samples.append(
                        "[PROJECTION_TRIAL] \(label) pair=\(pair) route=\(route) seconds=\(seconds)"
                    )
                }
            }
        }
        for sample in samples { print(sample) }
    }
}
