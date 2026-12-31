// Copyright © 2026 PicoMLX. All rights reserved.

#if MLX_LM_BUFFER_BENCHMARK && canImport(Metal)
import MLX
import Testing

@testable import MLXLMCommon

struct CommandBufferBenchmarkTests {
    private typealias Bench = CommandBufferBenchmark

    @Test func separatesBaselineFromMissingPhase() throws {
        let limits = try #require(Bench.parse("solo:default:default,batch:400:50"))
        #expect(limits[.solo] == .platform)
        #expect(limits[.batch] == .limits(400, 50))
        #expect(limits[.verify] == nil)
    }

    @Test func supportsIndependentThresholdCombinations() throws {
        let limits = try #require(Bench.parse("solo:400:50,batch:50:1048576,verify:400:1048576"))
        #expect(limits[.solo] == .limits(400, 50))
        #expect(limits[.batch] == .limits(50, 1 << 20))
        #expect(limits[.verify] == .limits(400, 1 << 20))
    }

    @Test func skipsPrefillAndTracksRowTransitions() {
        let phases = [0, 1, 2, 8, 1, 0].map { Bench.Phase.decode(rows: $0) }
        #expect(phases == [nil, .solo, .batch, .batch, .solo, nil])
    }

    @Test(arguments: [
        "", "solo:400", "multi:1:2", "solo:0:1", "verify:1:-1", "batch:1:2147483648",
        "solo:1:2,solo:3:4", "solo:1:2,", "solo:1:2,verify::3", "batch:default:50",
    ])
    func rejectsMalformedConfiguration(_ value: String) {
        #expect(Bench.parse(value) == nil)
    }

    @Test func nativeRoutesPreserveOrderAndSignedFallback() {
        let ids = [0, 255, 12, 12, 5, 128, 255, 0]
        let unsigned = MLXArray(ids.map { UInt32($0) }).reshaped(2, 4)
        let signed = MLXArray(ids.map { Int32($0) }).reshaped(2, 4)
        for routes in [unsigned, signed] {
            #expect(Qwen4RouteReadback.read(routes, useNative: false) == ids)
            #expect(Qwen4RouteReadback.read(routes, useNative: true) == ids)
        }
    }

    @Test func preservesResultAndRunsOnceUnderNestedLimits() {
        var calls = 0
        let result = Bench.Policy.limits(400, 50).apply {
            Bench.Policy.limits(50, 1 << 20).apply {
                calls += 1
                return [12, 34]
            }
        }
        #expect(result == [12, 34])
        #expect(calls == 1)
    }
}
#endif
