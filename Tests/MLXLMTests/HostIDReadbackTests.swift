// Copyright © 2026 PicoMLX. All rights reserved.

#if MLX_LM_NATIVE_ID_READBACK
import MLX
import Testing

@testable import MLXLMCommon

struct HostIDReadbackTests {
    private func check(_ ids: MLXArray) {
        let expected = ids.asArray(Int32.self)
        #expect(HostIDReadback.integers(ids) == ids.asArray(Int.self))
        #expect(HostIDReadback.signed32(ids) == expected)
        #expect(HostIDReadback.routeIndices(ids) == expected.map { Int($0) })
    }

    @Test func preservesOrderAndBitPatterns() {
        let routes = MLXArray([UInt32(0), 2, 255, 2, 0x8000_0000, UInt32.max]).reshaped(2, 3)
        check(routes)
        check(routes.swappedAxes(0, 1))
        check(MLXArray([Int32.min, -1, 0, 1, Int32.max]))
        check(MLXArray([Int64(-1), 0, 1, 9999]))
        check(MLXArray([UInt16(2), 1, 1, 3]))
    }

    @Test func acceptsLiveSelectionGraphs() {
        let scores = MLXArray([Float(2), -4, 5, 4, 1, 2, 3, 0]).reshaped(2, 4)
        check(argMax(scores, axis: -1))
        check(argPartition(-scores, kth: 1, axis: -1)[.ellipsis, ..<2])
    }
}
#endif
