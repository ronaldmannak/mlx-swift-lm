// Copyright © 2026 Apple Inc.

import DecodeBenchSupport
import Testing

@Test(arguments: [1, 256, 1_000, 1_001, 20_999, 21_000, 151_936])
func promptsStayInVocabulary(size: Int) {
    let ids = syntheticPrompt(seed: 1, length: 4096, vocabularySize: size)
    #expect(ids.count == 4096)
    #expect(ids.allSatisfy { (0 ..< size).contains(Int($0)) })
    #expect(ids == syntheticPrompt(seed: 1, length: 4096, vocabularySize: size))
    if size >= 21_000 {
        #expect(Array(ids.prefix(5)) == [5153, 2196, 13870, 12034, 20795])
    }
}

@Test func steadyTimeIncludesGapsAndExcludesOtherSteps() {
    let start = ContinuousClock.now
    var timing = BatchTiming(start: start)
    timing.record(decoded: 2, rows: 2, prefilled: false, firstTokens: true, at: start + .seconds(1))
    #expect(timing.steadySteps == 0)
    timing.record(
        decoded: 2, rows: 2, prefilled: false, firstTokens: false, at: start + .seconds(2))
    timing.record(
        decoded: 2, rows: 2, prefilled: false, firstTokens: false, at: start + .seconds(6))
    #expect(timing.steadyTime == .seconds(5))
    timing.record(decoded: 1, rows: 2, prefilled: true, firstTokens: false, at: start + .seconds(9))
    timing.record(
        decoded: 1, rows: 2, prefilled: false, firstTokens: false, at: start + .seconds(10))
    timing.record(
        decoded: 2, rows: 2, prefilled: false, firstTokens: false, at: start + .seconds(12))
    #expect(timing.steadySteps == 3)
    #expect(timing.steadyTime == .seconds(7))
    #expect(timing.overlapSteps == 1)
    #expect(timing.overlapTime == .seconds(3))
}
