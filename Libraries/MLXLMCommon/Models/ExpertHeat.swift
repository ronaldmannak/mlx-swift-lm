// Copyright © 2026 PicoMLX

/// Each layer records decode demand under its own lock. Preferences
/// survive request boundaries and never require loading an unseen expert.
package final class ExpertHeat {
    private struct Counter {
        var lastStep = 0
        var long = 0.0
        var recent = 0.0
    }

    private let longShare: Double
    private let recentShare: Double
    private var counters: [Counter]
    private var step = 0
    private var cachedCapacity = -1
    private var cachedSizes: [Int]?
    private var preferred = Set<Int>()

    package init(expertCount: Int, longShare: Double = 0.5, recentShare: Double = 0.25) {
        precondition(longShare >= 0 && recentShare >= 0 && longShare + recentShare <= 0.75)
        counters = Array(repeating: Counter(), count: expertCount)
        self.longShare = longShare
        self.recentShare = recentShare
    }

    package func record(_ ids: [Int]) {
        // Age demand every 32 calls. During warm-up recompute on misses,
        // then invalidate periodically or when capacity or record sizes change.
        if step > 0 && step.isMultiple(of: 32) {
            for i in counters.indices {
                counters[i].long *= 0.875
                counters[i].recent *= 0.5
            }
        }
        step += 1
        if step <= 32 || step.isMultiple(of: 32) { cachedCapacity = -1 }
        for id in ids where counters[id].lastStep != step {
            counters[id].lastStep = step
            counters[id].long += 1
            counters[id].recent += 1
        }
    }

    /// Prefer the oldest unprotected ID. Current routes are never victims.
    package static func victim(_ order: [Int], needed: Set<Int>, preferred: Set<Int>?) -> Int? {
        if let preferred, !preferred.isEmpty,
            let index = order.firstIndex(where: {
                !needed.contains($0) && !preferred.contains($0)
            })
        {
            return index
        }
        return order.firstIndex { !needed.contains($0) }
    }

    /// Dense banks count rows. Packed banks count page-rounded bytes.
    /// The caller can still evict a preferred ID if the route union requires it.
    package func protectedIDs(capacity: Int, sizes: [Int]? = nil) -> Set<Int> {
        guard capacity > 0 else { return [] }
        if cachedCapacity == capacity && cachedSizes == sizes { return preferred }

        var selected = Set<Int>()
        func take(_ share: Double, score: (Counter) -> Double) {
            var remaining = Int(Double(capacity) * share)
            guard remaining > 0 else { return }
            var ranked = [(id: Int, value: Double)]()
            for id in counters.indices {
                let hits = score(counters[id])
                guard hits >= 1.5, !selected.contains(id) else { continue }
                let cost = sizes?[id] ?? 1
                guard cost > 0, cost <= remaining else { continue }
                // Model each avoided read as a fixed 256 KiB equivalent plus
                // transfer cost. Divide by its footprint for value per byte.
                let weight = sizes == nil ? 1.0 : 1.0 + 262144.0 / Double(cost)
                ranked.append((id, hits * weight))
            }
            ranked.sort { a, b in a.value == b.value ? a.id < b.id : a.value > b.value }
            for entry in ranked {
                let cost = sizes?[entry.id] ?? 1
                guard cost <= remaining else { continue }
                selected.insert(entry.id)
                remaining -= cost
                if remaining == 0 { break }
            }
        }
        take(longShare) { $0.long }
        take(recentShare) { $0.recent }
        cachedCapacity = capacity
        cachedSizes = sizes
        preferred = selected
        return selected
    }
}
