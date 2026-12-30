// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .enabled(if: Device.defaultDevice().deviceType == .gpu))
struct Qwen4MappedReaderTests {
    private typealias Pages = Qwen4ExpertPages
    private let mapped: Pages.Layer

    init() throws {
        mapped = try Qwen4ExpertFixture.layer()
    }

    private func cached(_ lookup: Pages.LookupMode = .single, slots: Int = 32) -> (
        Pages.Layer, Pages.AdaptiveCache
    ) {
        let cache = Pages.AdaptiveCache(
            budget: slots * Pages.AdaptiveCache.bytesPerSlot, monitor: false, lookup: lookup
        ) { _ in (128 << 30, 100 << 30) }
        var layer = mapped
        layer.pool = Pages.DecodePool(persistent: true)
        layer.cache = cache
        return (layer, cache)
    }

    private static func project(
        _ layer: Pages.Layer, _ ids: [Int], access: Pages.Access? = nil
    ) -> MLXArray {
        let positions = ids.count / 8
        let x = MLXRandom.normal([1, positions, 128], key: MLXRandom.key(42)).asType(.bfloat16)
        let routes = MLXArray(ids.map(UInt32.init)).reshaped(1, positions, 8)
        let result = layer.project(x, indices: routes, access: access)
        guard let inverse = result.inverseOrder else { return result.output }
        return scatterUnsort(x: result.output, invOrder: inverse, shape: routes.shape)
            .squeezed(axis: -2)
    }

    private func checkLookup(_ layer: Pages.Layer, _ ids: [Int]) throws {
        let cache = try #require(layer.cache)
        let window = try #require(
            cache.window(startingAt: layer.layer, positions: ids.count / 8, limit: 1))
        #expect(window[0].traceInputs == nil)
        let proposed = Self.project(layer, ids, access: window[0])
        let result = window.finish(proposed, forward: nil)
        let expected = Self.project(mapped, ids)
        #expect(result.count == 1)
        #expect(result.output.shape == expected.shape)
        #expect(result.output.asData().data == expected.asData().data)
    }

    @Test(arguments: [1, 3])
    func duplicateRoutesLoadOnceAndHitWithoutRebuildingTheTable(positions: Int) throws {
        let (layer, cache) = cached()
        let ids: [Int] = (0 ..< positions).flatMap { i in [255, 1, 12 + i, 9, 1, 255, 4, i] }
        try checkLookup(layer, ids)
        try checkLookup(layer, Array(ids.reversed()))
        let builds = try #require(cache.statistics["lookupTableBuilds"])
        #expect(builds > 0)
        try checkLookup(layer, ids)
        let stats = cache.statistics
        #expect(stats["lookupTableBuilds"] == builds)
        #expect(stats["lookupRepairs"] == 1)
        #expect(stats["lookupLayers"] == 3)
        #expect(stats["requests"] == 3 * ids.count)
        #expect(stats["hits"] == 3 * ids.count - Set(ids).count)
        #expect(stats["decodeHostReadbacks"] == 3)
    }

    @Test(arguments: [1, 3])
    func pairCommitsOnlyThroughTheFirstMiss(positions: Int) throws {
        let (first, cache) = cached(.paired)
        var second = first
        second.layer = 1
        let count = positions * 8
        let a = Array(0 ..< count)
        let b = Array(32 ..< 32 + count)
        let c = Array(64 ..< 64 + count)
        func pair(_ next: [Int], committed: Int) throws {
            let window = try #require(cache.window(startingAt: 0, positions: positions, limit: 2))
            try #require(window.count == 2)
            let output = Self.project(first, a, access: window[0])
            let suffix = Self.project(second, next, access: window[1])
            guard case .lookup(let head) = window[0], case .lookup(let tail) = window[1] else {
                Issue.record("Both layers must use the GPU lookup")
                return
            }
            // Single-token decode injects the residual separately. Verification fuses it.
            head.combine = { $0 + 1 }
            if positions == 1 { head.inject = { $0 * 2 } }
            let proposedPrefix = positions == 1 ? (output + 1) * 2 : output + 1
            tail.combine = { $0 + proposedPrefix }
            let result = window.finish(suffix + proposedPrefix, forward: nil)
            #expect(result.count == committed)
            let combined = Self.project(mapped, a) + 1
            let prefix = positions == 1 ? combined * 2 : combined
            let expected = committed == 1 ? prefix : Self.project(mapped, next) + prefix
            #expect(result.output.asData().data == expected.asData().data)
        }

        try pair(b, committed: 1)
        #expect(cache.statistics["requests"] == count)
        #expect(cache.statistics["lookupRolledBackLayers"] == 1)
        // The discarded suffix must not have warmed the second bank.
        try checkLookup(second, b)
        #expect(cache.statistics["hits"] == 0)
        try pair(b, committed: 2)
        try pair(c, committed: 2)
        let stats = cache.statistics
        #expect(stats["hits"] == 3 * count)
        #expect(stats["requests"] == 6 * count)
        #expect(stats["lookupRepairs"] == 3)
        #expect(stats["lookupLayers"] == 6)
        #expect(stats["lookupWindows"] == 4)
        #expect(stats["lookupPairedWindows"] == 3)
        #expect(stats["decodeHostReadbacks"] == 4)
    }

    @Test func hitsRefreshRecencyAndCPUReplacementsInvalidateTheTable() throws {
        let (layer, cache) = cached(slots: 16)
        let a = Array(0 ..< 8)
        let b = Array(8 ..< 16)
        let c = Array(16 ..< 24)
        try checkLookup(layer, a)
        try checkLookup(layer, b)
        try checkLookup(layer, a)
        // A CPU fallback must evict b after the GPU touched a.
        #expect(Self.project(layer, c).asData().data == Self.project(mapped, c).asData().data)
        try checkLookup(layer, a)
        try checkLookup(layer, c)
        #expect(cache.statistics["hits"] == 24)
        #expect(cache.statistics["lookupRepairs"] == 2)
        try checkLookup(layer, b)
        #expect(cache.statistics["lookupRepairs"] == 3)
    }

    @Test func retainedRowsAreImmediatelyVisibleToLookup() throws {
        let (layer, cache) = cached(slots: 96)
        let prompt = Array(80 ..< 112)
        #expect(
            Self.project(layer, prompt).asData().data == Self.project(mapped, prompt).asData().data)
        try checkLookup(layer, Array(88 ..< 112))
        #expect(cache.statistics["retainedPrefillRows"] == 32)
        #expect(cache.statistics["hits"] == 24)
        #expect(cache.statistics["lookupRepairs"] == 0)
    }

    @Test func verificationThatExceedsTheBankFallsBackInRowGroups() throws {
        let (layer, cache) = cached(.paired, slots: 16)
        let ids = Array(0 ..< 24)
        #expect(cache.window(startingAt: 0, positions: 3, limit: 2) == nil)
        let access = layer.access(
            for: MLXArray.ones([1, 3, 128], dtype: .bfloat16), topK: 8,
            retainPrompt: false, verification: true)
        let result = Self.project(layer, ids, access: access)
        #expect(result.asData().data == Self.project(mapped, ids).asData().data)
        #expect(cache.statistics["requests"] == 24)
        try checkLookup(layer, Array(16 ..< 24))
        #expect(cache.statistics["hits"] == 8)
    }

    @Test func replacementDuringAWindowKeepsItsInputsAlive() throws {
        let (layer, cache) = cached()
        let ids = Array(0 ..< 8)
        let window = try #require(cache.window(startingAt: 0, positions: 1, limit: 1))
        let proposed = Self.project(layer, ids, access: window[0])
        cache.adjust(to: .warning)
        #expect(cache.statistics["slotsPerLayer"] == 16)
        #expect(cache.window(startingAt: 0, positions: 1, limit: 1) == nil)
        let result = window.finish(proposed, forward: nil)
        #expect(result.output.asData().data == Self.project(mapped, ids).asData().data)
        cache.adjust(to: .normal)
        try checkLookup(layer, ids)
        #expect(cache.statistics["hits"] == 0)
    }

    @Test func aDeferredRepairReservesOnlyItsOwnLayer() throws {
        let (layer, cache) = cached(.paired, slots: 8)
        let ids = Array(0 ..< 8)
        let forward = ExpertForward()
        let window = try #require(cache.window(startingAt: 0, positions: 1, limit: 1))
        let proposed = Self.project(layer, ids, access: window[0])
        let result = window.finish(proposed, forward: forward)
        #expect(cache.window(startingAt: 0, positions: 1, limit: 1) == nil)
        #expect(cache.window(startingAt: 1, positions: 1, limit: 1) != nil)
        forward.finish()
        try checkLookup(layer, Array(8 ..< 16))
        #expect(result.output.asData().data == Self.project(mapped, ids).asData().data)
    }

    @Test func cancellationAndAbandonmentReleaseReservations() async throws {
        let (layer, cache) = cached(.paired)
        let rejected = await Task.detached {
            withUnsafeCurrentTask { $0?.cancel() }
            return cache.window(startingAt: 0, positions: 1, limit: 2) == nil
        }.value
        #expect(rejected)
        _ = cache.pool(for: 0)
        do {
            let window = try #require(cache.window(startingAt: 1, positions: 1, limit: 1))
            withExtendedLifetime(window) {
                #expect(cache.window(startingAt: 1, positions: 1, limit: 1) == nil)
                #expect(cache.window(startingAt: 0, positions: 1, limit: 2)?.count == 1)
            }
        }
        let ids = Array(0 ..< 8)
        do {
            let abandoned = try #require(cache.window(startingAt: 0, positions: 1, limit: 2))
            try #require(abandoned.count == 2)
            _ = Self.project(layer, ids, access: abandoned[0])
        }
        #expect(cache.statistics["requests"] == 0)
        let bytes = try await Task.detached {
            let window = try #require(cache.window(startingAt: 0, positions: 1, limit: 1))
            let proposed = Self.project(layer, ids, access: window[0])
            withUnsafeCurrentTask { $0?.cancel() }
            return window.finish(proposed, forward: nil).output.asData().data
        }.value
        #expect(bytes == Self.project(mapped, ids).asData().data)
        try checkLookup(layer, ids)
    }

    @Test func concurrentForwardsNeverReadAnotherRequestsRows() {
        let (layer, cache) = cached(slots: 8)
        let reference = mapped
        DispatchQueue.concurrentPerform(iterations: 3) { worker in
            for step in 0 ..< 6 {
                let start = (worker * 6 + step) * 8
                let ids = Array(start ..< start + 8)
                let output: MLXArray
                if let window = cache.window(startingAt: 0, positions: 1, limit: 1) {
                    let proposed = Self.project(layer, ids, access: window[0])
                    output = window.finish(proposed, forward: nil).output
                } else {
                    output = Self.project(layer, ids)
                }
                #expect(output.asData().data == Self.project(reference, ids).asData().data)
            }
        }
        #expect(cache.statistics["requests"] == 144)
        #expect(cache.statistics["hits"] == 0)
    }

    @Test func onlySupportedPartialBanksUseLookup() {
        func width(_ mode: Pages.LookupMode, _ slots: Int, positions: Int = 1) -> Int {
            let (_, cache) = cached(mode, slots: slots)
            return cache.window(startingAt: 0, positions: positions, limit: 2)?.count ?? 0
        }
        #expect(width(.cpu, 192) == 0)
        #expect(width(.automatic, 96) == 0)
        #expect(width(.automatic, 128) == 0)
        #expect(width(.automatic, 192) == 2)
        #expect(width(.automatic, 192, positions: 2) == 0)
        #expect(width(.automatic, 192, positions: 3) == 0)
        #expect(width(.automatic, 256) == 0)
        #expect(width(.paired, 256) == 0)
        #expect(width(.paired, 0) == 0)
        #expect(width(.paired, 16, positions: 3) == 0)
        #expect(width(.paired, 64, positions: 8) == 2)
        #expect(width(.paired, 128, positions: 9) == 0)
        #expect(width(.single, 32) == 1)
    }
}
#endif
