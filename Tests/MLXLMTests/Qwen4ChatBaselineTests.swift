// Copyright © 2026 PicoMLX. All rights reserved.

import Testing

@testable import MLXLMCommon

struct Qwen4ChatBaselineTests {
    @Test func ignoresPrefillAndOneStall() {
        var baseline = Qwen4ChatBaseline()
        for ms in [900, 8, 9, 3000] {
            let rate = baseline.observe(.milliseconds(ms))
            #expect(rate == nil)
            #expect(!baseline.complete)
        }
        let rate = baseline.observe(.milliseconds(11))
        #expect(abs((rate ?? 0) - 100) < 1e-9)
        #expect(baseline.complete)
    }

    @Test func noInfiniteRateForZeroDurations() {
        var baseline = Qwen4ChatBaseline()
        for _ in 0 ..< 5 {
            let rate = baseline.observe(.zero)
            #expect(rate == nil)
        }
        #expect(baseline.complete)
    }
}
