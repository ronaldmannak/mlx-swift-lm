// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

extension Qwen4ExpertPages {
    /// One budget for all 40 layers. Pressure events replace banks without mutating live views.
    final class AdaptiveCache: @unchecked Sendable {
        static let bytesPerSlot = 40 * 3 * (512 + 32 + 32) * 1024
        /// Average slots per layer. The largest step holds every expert.
        static let fullCapacity = 256
        static let steps = [fullCapacity, 248, 240, 224, 192, 128, 96, 64, 48, 32, 16, 8]
        // Smaller banks turn over too quickly to justify copying the prompt rows.
        private static let minimumPrefillCapacity = 96

        static func tier(within budget: Int) -> Int {
            let limit = budget / bytesPerSlot
            return steps.first { $0 <= limit } ?? 0
        }

        static func capacity(physical: Int, available: Int, budget: Int) -> Int {
            let gib = 1 << 30
            // Retain no experts on 16 GiB. Use at most a quarter of spare MLX headroom.
            guard physical >= 24 * gib, available > 2 * gib else { return 0 }
            return tier(within: min(budget, (available - 2 * gib) / 4))
        }

        // A complete layer can use GPU route IDs directly. Keep opt-in GPU lookup
        // on its uniform banks, since paired windows require equal widths.
        private func capacity(for layer: Int, average: Int) -> Int {
            guard lookup == .cpu else { return average }
            let complete: Int
            switch average {
            case 192: complete = 24
            case 224: complete = 30
            case 240: complete = 35
            case 248: complete = 38
            default: return average
            }
            // 17 is coprime to 40. Spread complete banks across the network
            // and distribute the remaining slots without exceeding the grant.
            let rank = (layer * 17) % 40
            if rank < complete { return Self.fullCapacity }
            let remaining = 40 * average - complete * Self.fullCapacity
            let partial = 40 - complete
            return remaining / partial + (rank - complete < remaining % partial ? 1 : 0)
        }

        private let budget: Int
        private let retainPrefill: Bool
        private let lookup: LookupMode
        private let limits: @Sendable (Int) -> (physical: Int, available: Int)
        private let lock = NSLock()
        private var pressure = ExpertPressure.normal
        private var pools = [Int: DecodePool]()
        private var slots = 0
        private var countdown = 0
        private var requests = 0
        private var hits = 0
        private var decodeHostReadbacks = 0
        private var lookupWindows = 0
        private var lookupPairedWindows = 0
        private var lookupLayers = 0
        private var lookupRepairs = 0
        private var lookupRolledBackLayers = 0
        private var lookupTableBuilds = 0
        private var lookupFallbacks = 0
        private var fullPrefillLayers = 0
        private var retainedPrefillLayers = 0
        private var retainedPrefillRows = 0
        private var trims = 0
        private var replaced = false
        private var monitor: ExpertPressureMonitor?

        init(
            budget: Int, monitor: Bool = true, retainPrefill: Bool = true,
            lookup: LookupMode = .cpu,
            limits: @escaping @Sendable (Int) -> (physical: Int, available: Int) = AdaptiveCache
                .systemLimits
        ) {
            self.budget = budget
            self.lookup = lookup
            self.retainPrefill =
                retainPrefill && budget >= Self.minimumPrefillCapacity * Self.bytesPerSlot
            self.limits = limits
            if monitor {
                self.monitor = ExpertPressureMonitor { [weak self] in self?.adjust(to: $0) }
            }
        }

        func adjust(to newPressure: ExpertPressure) {
            lock.withLock {
                guard newPressure != pressure else { return }
                pressure = newPressure
                switch newPressure {
                case .normal: break
                case .warning: resize(Self.steps.first { $0 <= slots / 2 } ?? 0)
                case .critical: resize(0)
                }
                countdown = 64
            }
        }

        private func resize(_ target: Int) {
            guard target != slots else { return }
            if target < slots { trims += 1 }
            // Even an increase from 240 to 248 shrinks two partial banks.
            // Release excess rows before growing any other layer on demand.
            if target == 0 {
                pools.removeAll()
            } else {
                // One layer at a time, so shrinking needs little extra memory. Leave
                // the banks that had not grown yet. A copy of `pools` would hold them all.
                for layer in Array(pools.keys) {
                    let width = capacity(for: layer, average: target)
                    guard let count = pools[layer]?.capacity, count > width else { continue }
                    // Full banks have no recency order. Release them without copying.
                    if count == Self.fullCapacity {
                        pools.removeValue(forKey: layer)
                    } else {
                        pools[layer] = pools[layer]?.resized(to: width)
                    }
                    Memory.clearCache()
                }
            }
            slots = target
        }

        // The caller holds a strong reference through projection. Trimming never
        // changes the contents of a bank that still has work in flight.
        func pool(for layer: Int, prefill: Bool = false, retainPrompt: Bool = false) -> DecodePool?
        {
            let canRetain = retainPrompt && retainPrefill
            return lock.withLock {
                guard pressure != .critical else { return nil }
                // A partial bank may be seeded once, from the first prompt chunk.
                // Never replace a warm layer or regrow a bank trimmed under pressure.
                let fresh = canRetain && pressure == .normal && requests == 0 && pools[layer] == nil
                if layer == 0 && replaced {
                    // MLX keeps replaced banks, and `systemLimits` counts them as used.
                    Memory.clearCache()
                    replaced = false
                }
                if layer == 0 && pressure == .normal {
                    if countdown == 0 {
                        let allocated =
                            pools.values.reduce(0) { $0 + $1.capacity } * (Self.bytesPerSlot / 40)
                        let memory = limits(allocated)
                        resize(
                            Self.capacity(
                                physical: memory.physical, available: memory.available,
                                budget: budget))
                        countdown = 63
                    } else {
                        countdown -= 1
                    }
                }
                guard slots > 0 else { return nil }
                let width = capacity(for: layer, average: slots)
                if prefill && width != Self.fullCapacity {
                    guard fresh, width >= Self.minimumPrefillCapacity, trims == 0 else {
                        return nil
                    }
                }
                if let pool = pools[layer],
                    pool.capacity == width || pressure == .warning && pool.capacity < width
                {
                    return pool
                }
                replaced = replaced || pools[layer] != nil
                // Full banks always start in expert-ID order, even after growing an LRU.
                let pool: DecodePool
                if width != Self.fullCapacity, let previous = pools[layer] {
                    pool = previous.resized(to: width)
                } else {
                    pool = DecodePool(persistent: true, slots: width)
                }
                pools[layer] = pool
                return pool
            }
        }

        func beginPrefill(_ pool: DecodePool, layer: Int) -> Bool {
            lock.withLock {
                guard pressure == .normal, trims == 0, requests == 0, !Task.isCancelled,
                    pools[layer] === pool
                else { return false }
                return pool.beginPrefill()
            }
        }

        func finishPrefill(_ seed: ExpertBank.PromptSeed, pool: DecodePool, layer: Int) {
            lock.withLock {
                // A pressure event can replace the pool while the tiles are in flight.
                let keep =
                    pressure == .normal && trims == 0 && pools[layer] === pool && !Task.isCancelled
                if keep {
                    retainedPrefillLayers += 1
                    retainedPrefillRows += seed.bank.slots.count
                }
                pool.finishPrefill(keep ? seed.bank : nil)
            }
        }

        static func systemLimits(allocated: Int) -> (physical: Int, available: Int) {
            let physical = Int(clamping: ProcessInfo.processInfo.physicalMemory)
            let limit = min(
                physical, GPU.maxRecommendedWorkingSetBytes() ?? physical, Memory.memoryLimit)
            // The current banks are included in activeMemory. Avoid charging them twice.
            let other = max(0, Memory.activeMemory - allocated) + Memory.cacheMemory
            return (physical, max(0, limit - other))
        }

        func record(requests: Int, hits: Int) {
            lock.withLock {
                self.requests += requests
                self.hits += hits
            }
        }

        func recordDecodeReadback() {
            lock.withLock { decodeHostReadbacks += 1 }
        }

        func lookupEnabled(positions: Int) -> Bool {
            guard lookup != .cpu, lookup != .automatic || positions == 1,
                budget >= lookup.minimumSlots * Self.bytesPerSlot
            else {
                return false
            }
            return lock.withLock {
                pressure == .normal
                    && (slots == 0 ? countdown == 0 : lookup.width(slots: slots) > 0)
            }
        }

        /// Fetch distinct partial pools before reserving either one. Pressure
        /// can replace a pool, but cannot invalidate a forward's reference.
        func window(startingAt layer: Int, positions: Int, limit: Int) -> LookupWindow? {
            guard limit > 0, (0 ..< 40).contains(layer), (1 ... 8).contains(positions),
                !Task.isCancelled, lookupEnabled(positions: positions)
            else { return nil }
            guard let first = pool(for: layer), first.capacity >= positions * 8,
                lookup.width(slots: first.capacity) > 0
            else {
                lock.withLock { lookupFallbacks += 1 }
                return nil
            }
            let paired = limit > 1 && layer < 39 && lookup.width(slots: first.capacity) == 2
            let second = paired ? pool(for: layer + 1) : nil
            let window = LookupWindow(
                cache: self, positions: positions, first: first, second: second)
            if window == nil || (paired && window?.count != 2) {
                lock.withLock { lookupFallbacks += 1 }
            }
            return window
        }

        func recordLookup(
            width: Int, committed: Int, requests: Int, loads: Int, tableBuilds: Int
        ) {
            lock.withLock {
                self.requests += requests
                hits += requests - loads
                decodeHostReadbacks += 1
                lookupWindows += 1
                if width == 2 { lookupPairedWindows += 1 }
                lookupLayers += committed
                if loads > 0 { lookupRepairs += 1 }
                lookupRolledBackLayers += width - committed
                lookupTableBuilds += tableBuilds
            }
        }

        func recordFullPrefill() {
            lock.withLock { fullPrefillLayers += 1 }
        }

        var statistics: [String: Int] {
            lock.withLock {
                [
                    "slotsPerLayer": slots, "layers": pools.count,
                    "allocatedSlots": pools.values.reduce(0) { $0 + $1.capacity },
                    "capacityBytes": slots * Self.bytesPerSlot, "requests": requests,
                    "hits": hits, "trims": trims,
                    "fullBanks": pools.values.filter { $0.isFull }.count,
                    "fullPrefillLayers": fullPrefillLayers,
                    "retainedPrefillLayers": retainedPrefillLayers,
                    "retainedPrefillRows": retainedPrefillRows,
                    "decodeHostReadbacks": decodeHostReadbacks,
                    "lookupWindows": lookupWindows,
                    "lookupSingleWindows": lookupWindows - lookupPairedWindows,
                    "lookupPairedWindows": lookupPairedWindows,
                    "lookupLayers": lookupLayers,
                    "lookupRepairs": lookupRepairs,
                    "lookupRolledBackLayers": lookupRolledBackLayers,
                    "lookupTableBuilds": lookupTableBuilds,
                    "lookupFallbacks": lookupFallbacks,
                ]
            }
        }
    }
}
