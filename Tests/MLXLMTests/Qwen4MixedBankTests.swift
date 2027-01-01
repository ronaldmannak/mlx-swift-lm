// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Foundation
import MLX
import Synchronization
import Testing

@testable import MLXLMCommon

@Suite(.serialized) struct Qwen4MixedBankTests {
    private typealias Pages = Qwen4ExpertPages
    private typealias Cache = Pages.AdaptiveCache

    // Touch the largest banks first. A lazy shrink of smaller layers would overspend the grant.
    private func checkLayout(_ cache: Cache, slots: Int, full: Int, remaining: Int) throws {
        let order = (0 ..< 40).sorted { ($0 * 17) % 40 < ($1 * 17) % 40 }
        for (rank, layer) in order.enumerated() {
            let pool = try #require(cache.pool(for: layer))
            #expect(pool.capacity == (rank < full ? 256 : remaining))
            let allocated = try #require(cache.statistics["allocatedSlots"])
            #expect(allocated <= 40 * slots)
        }
        let stats = cache.statistics
        #expect(stats["slotsPerLayer"] == slots)
        #expect(stats["allocatedSlots"] == 40 * slots)
        #expect(stats["capacityBytes"] == Cache.bytesPerSlot * slots)
    }

    private func refresh(_ cache: Cache, to slots: Int) throws {
        for _ in 0 ... 64 {
            _ = cache.pool(for: 0)
            if cache.statistics["slotsPerLayer"] == slots { return }
        }
        try #require(cache.statistics["slotsPerLayer"] == slots)
    }

    @Test(arguments: [8, 16, 32, 48, 64, 96, 128])
    func smallGrantsStayUniform(slots: Int) throws {
        let cache = Cache(budget: slots * Cache.bytesPerSlot, monitor: false) { _ in
            (128 << 30, 100 << 30)
        }
        try checkLayout(cache, slots: slots, full: 0, remaining: slots)
    }

    @Test func pairedLookupRetainsUniformBanks() throws {
        let cache = Cache(budget: 192 * Cache.bytesPerSlot, monitor: false, lookup: .automatic) {
            _ in (128 << 30, 100 << 30)
        }
        try checkLayout(cache, slots: 192, full: 0, remaining: 192)
        #expect(cache.window(startingAt: 0, positions: 1, limit: 2)?.count == 2)
    }

    @Test func preloadUsesRoundedGrantAndSkipsPartialLayers() throws {
        let cache = Cache(
            budget: 240 * Cache.bytesPerSlot - 1, monitor: false, retainPrefill: false
        ) { _ in (128 << 30, 100 << 30) }
        for layer in 0 ..< 40 {
            let preload = cache.pool(for: layer, prefill: true)
            let expected: Int? = (layer * 17) % 40 < 30 ? 256 : nil
            #expect(preload?.capacity == expected)
        }
        #expect(cache.statistics["allocatedSlots"] == 30 * 256)
        try checkLayout(cache, slots: 224, full: 30, remaining: 128)
    }

    @Test func increasingTheGrantCanShrinkIndividualBanks() throws {
        let average = Mutex(128)
        let cache = Cache(budget: 256 * Cache.bytesPerSlot, monitor: false) { _ in
            let slots = average.withLock { $0 }
            return (128 << 30, (2 << 30) + 4 * slots * Cache.bytesPerSlot)
        }
        for (slots, full, remaining) in [
            (128, 0, 128), (192, 24, 96), (128, 0, 128),
            (240, 35, 128), (248, 38, 96), (240, 35, 128),
        ] {
            average.withLock { $0 = slots }
            try refresh(cache, to: slots)
            try checkLayout(cache, slots: slots, full: full, remaining: remaining)
        }
    }

    @Test func pressureDropsFullBanksAndRecoveryRestoresTheLayout() throws {
        let cache = Cache(budget: 192 * Cache.bytesPerSlot, monitor: false) { _ in
            (128 << 30, 100 << 30)
        }
        try checkLayout(cache, slots: 192, full: 24, remaining: 96)
        cache.adjust(to: .warning)
        #expect(cache.statistics["allocatedSlots"] == 16 * 96)
        #expect(cache.pool(for: 0, prefill: true) == nil)
        try checkLayout(cache, slots: 96, full: 0, remaining: 96)
        cache.adjust(to: .critical)
        #expect(cache.statistics["allocatedSlots"] == 0)
        #expect(cache.pool(for: 0) == nil)
        cache.adjust(to: .normal)
        for _ in 0 ..< 64 { #expect(cache.pool(for: 0) == nil) }
        try checkLayout(cache, slots: 192, full: 24, remaining: 96)
    }

    @Test func fourIndependentRowsMatchAcrossMixedLayersAndPressure() throws {
        let cache = Cache(budget: 192 * Cache.bytesPerSlot, monitor: false) { _ in
            (128 << 30, 100 << 30)
        }
        let reference = try Qwen4ExpertFixture.layer()
        var layer = reference
        layer.pool = Pages.DecodePool(persistent: true)
        layer.cache = cache
        let x = MLXArray.ones([4, 1, 128], dtype: .bfloat16)
        let ids = MLXArray((0 ..< 32).map { Int32(255 - $0 * 7) }).reshaped(4, 1, 8)
        let expected = (0 ..< 4).map { row in
            let range = row ..< row + 1
            return reference.project(x[range], indices: ids[range]).output.asData().data
        }
        for pressure in [ExpertPressure.normal, .warning, .critical, .normal] {
            cache.adjust(to: pressure)
            if pressure == .normal { try refresh(cache, to: 192) }
            // Layer zero is complete and layer two is partial at the 192-slot tier.
            for index in [0, 2] {
                layer.layer = index
                let batch = layer.project(x, indices: ids).output
                for row in 0 ..< 4 {
                    #expect(batch[row ..< row + 1].asData().data == expected[row])
                }
            }
        }
    }

    @Test func promotedLayerUsesExpertIDsInsteadOfOldLRUSlots() throws {
        let cache = Cache(budget: 192 * Cache.bytesPerSlot, monitor: false) { _ in
            (128 << 30, 100 << 30)
        }
        let reference = try Qwen4ExpertFixture.layer()
        var layer = reference
        layer.pool = Pages.DecodePool(persistent: true)
        layer.cache = cache
        try layer.prepareFullBank()
        #expect(cache.statistics["fullBanks"] == 1)
        let x = MLXArray.ones([1, 1, 128], dtype: .bfloat16)
        let ids = MLXArray([Int32(255), 31, 128, 31, 2, 5, 88, 9]).reshaped(1, 1, 8)
        let expected = reference.project(x, indices: ids).output.asData().data
        let pending = layer.project(x, indices: ids).output
        cache.adjust(to: .warning)
        #expect(cache.statistics["fullBanks"] == 0)
        #expect(layer.project(x, indices: ids).output.asData().data == expected)
        #expect(pending.asData().data == expected)
        cache.adjust(to: .normal)
        try refresh(cache, to: 192)
        let access = layer.access(for: x, topK: 8)
        #expect(access.traceInputs?.count == 9)
        let grown = layer.project(x, indices: ids, access: access).output
        #expect(grown.asData().data == expected)
        #expect(cache.statistics["decodeHostReadbacks"] == 1)
    }
}
#endif
