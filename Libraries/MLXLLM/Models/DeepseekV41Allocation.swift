// Copyright © 2026 PicoMLX

import Foundation

/// Divide the control's whole expert slots once, before the first decode.
/// Memory pressure can trim a layer without moving its budget to another.
final class DeepseekV41Allocation: @unchecked Sendable {
    private let expertCount: Int
    private let equal: Int
    private let topK: Int
    private let lock = NSLock()
    private var demand: [Int]
    private var split: [Int]?

    init(layerCount: Int, expertCount: Int, equal: Int, topK: Int) {
        precondition(layerCount > 0 && expertCount > 0 && (1 ... expertCount).contains(topK))
        self.expertCount = expertCount
        self.equal = min(expertCount, max(0, equal))
        self.topK = topK
        demand = Array(repeating: 0, count: layerCount)
    }

    /// Sample at most 32 whole positions across batch rows, before sorting routes.
    func observe(_ layer: Int, routes: [Int32], rows: Int) {
        lock.withLock {
            guard split == nil, demand[layer] == 0, rows > 0, !routes.isEmpty,
                routes.count.isMultiple(of: rows)
            else { return }
            let stride = routes.count / rows
            guard stride.isMultiple(of: topK) else { return }

            let sampledRows = min(rows, 32)
            var experts = Set<Int32>()
            for i in 0 ..< sampledRows {
                let start = (i * rows / sampledRows) * stride
                let positions = 32 / sampledRows + (i < 32 % sampledRows ? 1 : 0)
                let end = start + min(stride, positions * topK)
                experts.formUnion(routes[start ..< end])
            }
            demand[layer] = experts.count
        }
    }

    /// Prefill can inspect the current limit without freezing a partial sample.
    func grant(_ layer: Int, freeze: Bool = true) -> Int {
        lock.withLock {
            if let split { return split[layer] }
            guard freeze else { return equal }
            let plan = allocate()
            split = plan
            return plan[layer]
        }
    }

    private func allocate() -> [Int] {
        // Preserve half of each layer and enough for two simultaneous routes when possible.
        let floor = min(equal, max((equal + 1) / 2, 2 * topK))
        guard floor < equal, equal < expertCount, !demand.contains(0) else {
            return Array(repeating: equal, count: demand.count)
        }
        var plan = Array(repeating: floor, count: demand.count)
        var remaining = (equal - floor) * demand.count
        // Fill the highest-demand layers first. Their unused shares stay in the pool.
        let order = demand.indices.sorted {
            demand[$0] == demand[$1] ? $0 < $1 : demand[$0] > demand[$1]
        }
        var total = demand.reduce(0, +)
        for index in order {
            let share = (remaining * demand[index] + total / 2) / total
            let slots = min(share, expertCount - floor)
            plan[index] += slots
            remaining -= slots
            total -= demand[index]
        }
        return plan
    }
}
