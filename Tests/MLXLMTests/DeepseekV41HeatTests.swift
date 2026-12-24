// Copyright © 2026 PicoMLX

import MLXLMCommon
import Testing

@testable import MLXLLM

struct DeepseekV41HeatTests {
    @Test func sharedRowsCountOnceAndProtectionIsSoft() {
        let heat = ExpertHeat(expertCount: 384)
        heat.record([383, 1, 383, 1])
        #expect(heat.protectedIDs(capacity: 4).isEmpty)
        heat.record([383, 1])
        let preferred = heat.protectedIDs(capacity: 4)
        #expect(preferred == Set([383, 1]))

        let order = [383, 1, 4, 9]
        #expect(ExpertHeat.victim(order, needed: [4], preferred: preferred) == 3)
        #expect(ExpertHeat.victim(order, needed: [383, 4, 9], preferred: preferred) == 1)
        #expect(ExpertHeat.victim(order, needed: Set(order), preferred: preferred) == nil)
        #expect(ExpertHeat.victim(order, needed: [1], preferred: nil) == 0)
    }

    @Test func preferencesAgeOutAndTrackPressureLimits() {
        let heat = ExpertHeat(expertCount: 384)
        for _ in 0 ..< 32 { heat.record([0, 1, 2, 3, 4, 5]) }
        #expect(heat.protectedIDs(capacity: 8).count == 6)
        #expect(heat.protectedIDs(capacity: 4).count == 3)
        #expect(heat.protectedIDs(capacity: 0).isEmpty)
        for _ in 0 ..< 800 { heat.record([383]) }
        #expect(heat.protectedIDs(capacity: 8) == Set([383]))
    }
}
