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

struct CommandBufferRowScheduleTests {
    private typealias Schedule = CommandBufferBenchmark.RowSchedule
    private typealias Policy = CommandBufferBenchmark.Policy

    @Test func followsRowsInBothDirectionsWithoutRepeatingMarkers() throws {
        let schedule = try #require(Schedule("2:200:400,4:100:200,8:default:default"))
        var markers = [String]()
        let selected = [0, 1, 2, 3, 4, 7, 8, 16, 3, 1].map { rows in
            schedule.resolve(rows: rows, explicit: nil) { markers.append($0) }
        }
        let expected: [Policy?] = [
            nil, nil, .limits(200, 400), .limits(200, 400), .limits(100, 200),
            .limits(100, 200), .platform, .platform, .limits(200, 400), nil,
        ]
        #expect(selected == expected)
        #expect(markers == [
            "MLX_LM_BENCH_BUFFER_ROWS applied 2:200:400",
            "MLX_LM_BENCH_BUFFER_ROWS applied 4:100:200",
            "MLX_LM_BENCH_BUFFER_ROWS applied 8:default:default",
        ])
    }

    @Test func explicitLimitsAndPlatformControlWinBeforeActivation() throws {
        let schedule = try #require(Schedule("1:400:1048576,2:200:400"))
        var markers = [String]()
        func resolve(_ rows: Int, _ explicit: Policy?) -> Policy? {
            schedule.resolve(rows: rows, explicit: explicit) { markers.append($0) }
        }
        #expect(resolve(0, .limits(90, 90)) == nil)
        #expect(resolve(1, .platform) == .platform)
        #expect(resolve(4, .limits(50, 50)) == .limits(50, 50))
        #expect(markers.isEmpty)
        #expect(resolve(1, nil) == .limits(400, 1 << 20))
        #expect(markers.count == 1)
    }

    @Test(arguments: [
        "", "1:1", "0:1:2", "-1:2:3", "2:1:2,1:3:4", "1:1:2,1:2:3",
        "1:1:2,", "1:2:3,4:1:0", "2:default:50", "1:2147483648:1", "1::2", "batch:1:1",
    ])
    func rejectsEntireMalformedSchedule(_ value: String) {
        let schedule = Schedule(value)
        #expect(schedule == nil)
    }

    @Test func concurrentIteratorsLogEachBandOnce() async throws {
        let schedule = try #require(Schedule("1:400:50,4:200:100"))
        let markers = await withTaskGroup(of: [String].self) { group in
            for index in 0 ..< 32 {
                group.addTask {
                    var log = [String]()
                    let rows = index.isMultiple(of: 2) ? 1 : 4
                    _ = schedule.resolve(rows: rows, explicit: nil) { log.append($0) }
                    return log
                }
            }
            var messages = [String]()
            for await log in group { messages.append(contentsOf: log) }
            return messages.sorted()
        }
        #expect(markers == [
            "MLX_LM_BENCH_BUFFER_ROWS applied 1:400:50",
            "MLX_LM_BENCH_BUFFER_ROWS applied 4:200:100",
        ])
    }
}
#endif
