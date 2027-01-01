// Copyright © 2026 PicoMLX

import Foundation

// The loader selects the default once. The benchmark can request individual
// stages up to overlap, then compare the alternative eviction and read policies.
package enum CascadeCache: String {
    case base, indexed, uint, retain, drain, overlap, heat, mapped, prefix, suffix
    case mappedHeat, mappedPrefix, mappedSuffix

    // Restrict automatic selection to Cascade 3 30B's uniform affine layout.
    // With small banks, making any layer complete can increase replacement
    // traffic. At half capacity and up, early full layers save host reads.
    static func preferred(
        layouts: [(index: Int, input: Int, width: Int, experts: Int, topK: Int)],
        cacheBytes: Int
    ) -> Self {
        guard layouts.count == 23,
            layouts.allSatisfy({
                $0.input == 2688 && $0.width == 1856 && $0.experts == 128 && $0.topK == 6
            })
        else { return .base }
        // Two projections with 32 packed bytes and two BF16 values per group.
        let bytesPerSlot = layouts.count * 2 * 2688 * 1856 * 36 / 64
        switch cacheBytes / bytesPerSlot {
        case 16 ..< 64: return .mapped
        case 64 ..< 128: return .mappedPrefix
        default: return .base
        }
    }

    var useMapping: Bool {
        self == .mapped || self == .mappedHeat || self == .mappedPrefix || self == .mappedSuffix
    }
    var frequency: Bool { self == .heat || self == .mappedHeat }
    var typed: Bool { self != .base && self != .indexed }
    var keepRecent: Bool { typed && self != .uint }
    package var forward: Bool { keepRecent && self != .retain }
    package var overlapShared: Bool { forward && self != .drain }

    func capacity(at i: Int, layers: Int, experts: Int, topK: Int, uniform: Int) -> Int {
        let suffix = self == .suffix || self == .mappedSuffix
        guard self == .prefix || self == .mappedPrefix || suffix, uniform > topK, uniform < experts
        else {
            return uniform
        }
        // Reserve one token per layer before allocating any complete banks.
        let affordable = layers * (uniform - topK) / (experts - topK)
        // Measured on the 23-layer Cascade 3 layout. Use the previous
        // split at unmeasured grants and for other checkpoint layouts.
        let full: Int
        if self == .mappedPrefix, layers == 23, experts == 128, topK == 6,
            uniform == 96 || uniform == 112
        {
            full = uniform == 96 ? 15 : 19
        } else {
            full = (affordable + 1) / 2
        }
        let index = suffix ? layers - 1 - i : i
        if index < full { return experts }
        let remaining = layers * uniform - full * experts
        let partial = layers - full
        return remaining / partial + (index - full < remaining % partial ? 1 : 0)
    }
}

// Keep the full route union pinned until both projections have used it.
// Independent timestamps preserve LRU order even with duplicate routes.
package final class CascadeSlots {
    private(set) var positions: [Int]
    private var stamps: [Int]
    private var hits: [Int]
    private var clock = 0
    private var step = 0
    private var used = 0
    private let capacity: Int
    private let heat: Bool

    package init(experts: Int, capacity: Int, heat: Bool) {
        positions = Array(repeating: -1, count: experts)
        stamps = Array(repeating: 0, count: experts)
        hits = Array(repeating: 0, count: experts)
        self.capacity = capacity
        self.heat = heat
    }

    package func select(_ ids: ArraySlice<Int>, prompt: Bool) -> (
        rows: [UInt32], copies: [(id: Int, row: Int)]
    ) {
        if heat && !prompt {
            step += 1
            if step.isMultiple(of: 128) {
                for id in hits.indices { hits[id] >>= 1 }
            }
        }
        let start = clock
        for id in ids {
            if heat && !prompt && stamps[id] <= start { hits[id] += 1 }
            clock += 1
            stamps[id] = clock
        }
        var copies = [(id: Int, row: Int)]()
        var rows = [UInt32]()
        rows.reserveCapacity(ids.count)
        for id in ids {
            if positions[id] < 0 {
                if used < capacity {
                    positions[id] = used
                    used += 1
                } else {
                    var oldest = Int.max
                    var victim = -1
                    for other in positions.indices
                    where positions[other] >= 0 && stamps[other] <= start {
                        let priority = stamps[other] + 1024 * hits[other]
                        if priority < oldest {
                            oldest = priority
                            victim = other
                        }
                    }
                    precondition(victim >= 0, "Cascade route group exceeds bank capacity")
                    positions[id] = positions[victim]
                    positions[victim] = -1
                }
                copies.append((id, positions[id]))
            }
            rows.append(UInt32(positions[id]))
        }
        return (rows, copies)
    }

    // Process every distinct expert once, ending with the prompt's most recent
    // routes. The caller restores token order after the down projection.
    package static func order(_ ids: [Int], experts: Int) -> [Int] {
        var last = [Int](repeating: -1, count: experts)
        for i in ids.indices { last[ids[i]] = i }
        return ids.indices.sorted { last[ids[$0]] < last[ids[$1]] }
    }
}
