// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

extension Qwen4ExpertPages {
    /// One budget for all 40 layers. Pressure events replace banks without mutating live views.
    final class AdaptiveCache: @unchecked Sendable {
        enum Pressure { case normal, warning, critical }

        static let bytesPerSlot = 40 * 3 * (512 + 32 + 32) * 1024
        /// Slots per layer. The largest step holds every expert.
        static let steps = [256, 192, 128, 96, 64, 48, 32, 16, 8]

        static func capacity(physical: Int, available: Int, budget: Int) -> Int {
            let gib = 1 << 30
            // Retain no experts on 16 GiB. Use at most a quarter of spare MLX headroom.
            let tier = physical >= 32 * gib ? 256 : physical >= 24 * gib ? 16 : 0
            let headroom = max(0, available - 2 * gib) / 4
            let limit = min(budget, headroom) / bytesPerSlot
            return steps.first { $0 <= min(limit, tier) } ?? 0
        }

        private let budget: Int
        private let limits: @Sendable (Int) -> (physical: Int, available: Int)
        private let lock = NSLock()
        private var pressure = Pressure.normal
        private var pools = [Int: DecodePool]()
        private var slots = 0
        private var countdown = 0
        private var requests = 0
        private var hits = 0
        private var trims = 0
        #if os(macOS)
        private var source: DispatchSourceMemoryPressure?
        #endif

        init(
            budget: Int, monitor: Bool = true,
            limits: @escaping @Sendable (Int) -> (physical: Int, available: Int) = AdaptiveCache
                .systemLimits
        ) {
            self.budget = budget
            self.limits = limits
            #if os(macOS)
            if monitor {
                let source = DispatchSource.makeMemoryPressureSource(
                    eventMask: [.normal, .warning, .critical], queue: .global(qos: .utility))
                self.source = source
                source.setEventHandler { [weak self] in
                    guard let events = self?.source?.data else { return }
                    if events.contains(.critical) {
                        self?.adjust(to: .critical)
                    } else if events.contains(.warning) {
                        self?.adjust(to: .warning)
                    } else if events.contains(.normal) {
                        self?.adjust(to: .normal)
                    }
                }
                source.activate()
            }
            #endif
        }

        deinit {
            #if os(macOS)
            source?.cancel()
            #endif
        }

        func adjust(to newPressure: Pressure) {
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
            // Release memory now. Larger banks are built when a layer next decodes.
            if target == 0 {
                pools.removeAll()
            } else if target < slots {
                pools = pools.mapValues { $0.resized(to: target) }
            }
            slots = target
        }

        // The caller holds a strong reference through projection. Trimming never
        // changes the contents of a bank that still has work in flight.
        func pool(for layer: Int) -> DecodePool? {
            lock.withLock {
                guard pressure != .critical else { return nil }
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
                if let pool = pools[layer], pool.capacity == slots { return pool }
                let pool =
                    pools[layer]?.resized(to: slots)
                    ?? DecodePool(persistent: true, slots: slots)
                pools[layer] = pool
                return pool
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

        var statistics: [String: Int] {
            lock.withLock {
                [
                    "slotsPerLayer": slots, "layers": pools.count,
                    "capacityBytes": slots * Self.bytesPerSlot, "requests": requests,
                    "hits": hits, "trims": trims,
                ]
            }
        }
    }

    /// Select all current hits before reusing old slots. The order of the returned
    /// indices is the original router order, including duplicates.
    struct ExpertSlots {
        let capacity: Int
        private var assigned = [Int: Int]()
        private var order = [Int]()

        init(_ capacity: Int) { self.capacity = capacity }

        /// Keep the most recent experts. `rows` lists their old rows in the new order.
        func resized(to capacity: Int) -> (slots: ExpertSlots, rows: [Int]) {
            var slots = ExpertSlots(capacity)
            slots.order = Array(order.suffix(capacity))
            for (row, id) in slots.order.enumerated() { slots.assigned[id] = row }
            return (slots, slots.order.map { assigned[$0]! })
        }

        mutating func select(_ ids: [Int]) -> (rows: [Int], copies: [(id: Int, row: Int)]) {
            let needed = Set(ids)
            precondition(needed.count <= capacity)
            var rows = [Int]()
            var copies = [(id: Int, row: Int)]()
            for id in ids {
                let row: Int
                if let existing = assigned[id] {
                    row = existing
                    order.removeAll { $0 == id }
                } else {
                    if assigned.count < capacity {
                        row = assigned.count
                    } else {
                        let victim = order.firstIndex { !needed.contains($0) }!
                        row = assigned.removeValue(forKey: order.remove(at: victim))!
                    }
                    assigned[id] = row
                    copies.append((id, row))
                }
                rows.append(row)
                order.append(id)
            }
            return (rows, copies)
        }
    }
}
