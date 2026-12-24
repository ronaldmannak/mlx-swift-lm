// Copyright © 2026 PicoMLX

import MLXLMCommon
import Testing

@testable import MLXLLM

struct NemoExpertHeatTests {
    @Test func aSharedRouteCountsOncePerProjection() {
        let heat = ExpertHeat(expertCount: 512)
        #expect(heat.protectedIDs(capacity: 2, sizes: nil).isEmpty)
        heat.record([3, 3, 3, 3])
        #expect(heat.protectedIDs(capacity: 2, sizes: nil).isEmpty)
        heat.record([5])
        heat.record([5])
        #expect(heat.protectedIDs(capacity: 2, sizes: nil) == Set([5]))
    }

    @Test func preferenceRespectsNewCapacityAndReservesLRU() {
        let heat = ExpertHeat(expertCount: 512)
        for _ in 0 ..< 32 { heat.record(Array((0 ..< 10).reversed())) }
        for capacity in 0 ... 10 {
            let expected = Set(0 ..< (capacity / 2 + capacity / 4))
            #expect(heat.protectedIDs(capacity: capacity, sizes: nil) == expected)
        }
        #expect(heat.protectedIDs(capacity: 1, sizes: nil).isEmpty)
    }

    @Test func packedRankingUsesBytesAndUpdatesWhenSizesChange() {
        let unit = 256 << 10
        let heat = ExpertHeat(expertCount: 512)
        for _ in 0 ..< 32 { heat.record([0, 1, 2, 3]) }
        let sizes = [2 * unit, unit, unit, unit]
        let first = heat.protectedIDs(capacity: 4 * unit, sizes: sizes)
        #expect(first == Set([1, 2, 3]))
        #expect(first.reduce(0) { $0 + sizes[$1] } == 3 * unit)
        let changed = [unit, 2 * unit, unit, unit]
        #expect(heat.protectedIDs(capacity: 4 * unit, sizes: changed) == Set([0, 2, 3]))
        #expect(heat.protectedIDs(capacity: unit, sizes: changed).isEmpty)
    }

    @Test func recentDemandAndLongerHistoryCanCoexist() {
        let heat = ExpertHeat(expertCount: 512)
        for _ in 0 ..< 64 { heat.record([1, 2, 3]) }
        #expect(heat.protectedIDs(capacity: 4, sizes: nil) == Set([1, 2, 3]))
        for _ in 0 ..< 32 { heat.record([4, 5]) }
        #expect(heat.protectedIDs(capacity: 4, sizes: nil) == Set([1, 2, 4]))
        for _ in 0 ..< 64 { heat.record([4, 5]) }
        #expect(heat.protectedIDs(capacity: 4, sizes: nil) == Set([4, 5, 1]))
        for _ in 0 ..< 256 { heat.record([4, 5]) }
        #expect(heat.protectedIDs(capacity: 4, sizes: nil) == Set([4, 5]))
    }

    @Test func replayIsDeterministicAndSharesAreTunable() {
        func replay(reverse: Bool) -> [Set<Int>] {
            let heat = ExpertHeat(expertCount: 512, longShare: 0, recentShare: 0.5)
            return (0 ..< 96).map { step in
                let ids = step < 32 ? [7, 4, 9] : [3, 2, 1]
                heat.record(reverse ? Array(ids.reversed()) : ids)
                return heat.protectedIDs(capacity: 4, sizes: nil)
            }
        }
        let history = replay(reverse: true)
        #expect(history == replay(reverse: false))
        #expect(history[31] == Set([4, 7]))
        #expect(history[62] == history[31])
        #expect(history[63] == Set([1, 2]))
    }
}
