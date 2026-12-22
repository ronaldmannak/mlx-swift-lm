// Copyright © 2026 PicoMLX

import Testing

@testable import MLXLLM

struct DeepseekV41AllocationTests {
    @Test func samplesWholePositionsAcrossPromptsAndFreezesAtDecode() {
        let plan = DeepseekV41Allocation(layerCount: 2, expertCount: 384, equal: 38, topK: 6)
        let repeated = Array(repeating: Array(Int32(0) ..< 6), count: 32).flatMap { $0 }
        let other = Array(Int32(0) ..< 192)
        plan.observe(0, routes: repeated + other, rows: 2)
        #expect(plan.grant(0, freeze: false) == 38)
        plan.observe(0, routes: repeated + repeated, rows: 2)
        plan.observe(1, routes: repeated + repeated, rows: 2)
        // The second row contributes its first 16 positions. Demand is 96 to 6.
        #expect(plan.grant(0) == 55)
        #expect(plan.grant(1) == 21)
        plan.observe(1, routes: other, rows: 1)
        #expect(plan.grant(1, freeze: false) == 21)
    }

    @Test func partialPrefillFallsBackPermanently() {
        let plan = DeepseekV41Allocation(layerCount: 2, expertCount: 384, equal: 38, topK: 6)
        plan.observe(0, routes: Array(Int32(0) ..< 192), rows: 1)
        plan.observe(1, routes: [], rows: 1)
        #expect(plan.grant(1) == 38)
        plan.observe(1, routes: Array(Int32(0) ..< 6), rows: 1)
        #expect(plan.grant(0) == 38)
        #expect(plan.grant(1) == 38)
    }

    @Test func saturatedLayerReturnsExcessSlots() {
        let plan = DeepseekV41Allocation(layerCount: 3, expertCount: 32, equal: 24, topK: 2)
        plan.observe(0, routes: [0, 1], rows: 1)
        plan.observe(1, routes: Array(Int32(0) ..< 32), rows: 1)
        plan.observe(2, routes: [0, 1], rows: 1)
        #expect((0 ..< 3).map { plan.grant($0) } == [20, 32, 20])
    }

    @Test(arguments: [0, 1, 11, 12, 19, 38, 58, 77, 116, 155, 383, 384, Int.max])
    func boundsAndBudget(equal: Int) {
        let plan = DeepseekV41Allocation(layerCount: 40, expertCount: 384, equal: equal, topK: 6)
        for layer in (0 ..< 40).reversed() {
            let distinct = 6 * (1 + layer % 32)
            let routes = (0 ..< 192).map { Int32($0 % distinct) }
            plan.observe(layer, routes: routes, rows: 1)
        }
        let slots = (0 ..< 40).map { plan.grant($0) }
        let capped = min(384, equal)
        let minimum = min(capped, max(12, (capped + 1) / 2))
        #expect(slots.allSatisfy { (minimum ... 384).contains($0) })
        #expect(slots.reduce(0, +) == capped * 40)
        if (19 ... 155).contains(equal) {
            #expect(slots[0] < slots[31])
        }
    }
}
