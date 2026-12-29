// Copyright © 2026 PicoMLX

import Foundation

/// The benchmark can hold the total grant fixed and change only the split.
package enum NemoFlashCachePolicy: String, Sendable {
    case equal, adaptive, equalMLX, adaptiveMLX, frequencyMLX

    var owned: Bool { self == .equalMLX || self == .adaptiveMLX || self == .frequencyMLX }
    var learns: Bool { self == .adaptive || self == .adaptiveMLX || self == .frequencyMLX }
}

/// The first prefill supplies one small sample per layer. Freeze the split at
/// first decode so a new prompt cannot invalidate a populated bank.
final class NemoFlashCache: @unchecked Sendable {
    struct Demand: Equatable {
        let workingRows: Int
        let maximumRows: Int
    }

    let policy: NemoFlashCachePolicy
    let count: Int
    let equalRows: Int
    let stride: Int
    private let nano: Bool
    private let completeLayers: Int
    private let lock = NSLock()
    private var samples = [Int: Demand]()
    private var split: [Int: Int]?
    private var nanoRows = [Int: Int]()

    init(
        policy: NemoFlashCachePolicy, count: Int, budget: Int, stride: Int, nano: Bool = false,
        completeLayers: Int = 0
    ) {
        self.policy = policy
        self.count = count
        self.stride = stride
        self.nano = nano
        self.completeLayers = min(count, max(0, completeLayers))
        equalRows = min(512, budget / count / stride)
    }

    func observe(_ layer: Int, ids: [Int], rows: Int = 1, file: NemoExpertFile?) {
        guard policy.learns else { return }
        lock.withLock {
            guard split == nil, samples[layer] == nil, nanoRows[layer] == nil else { return }
            // Flash routes ten experts per position. Bound the sample so a long
            // prompt cannot saturate every layer's working-set estimate.
            let indices: Set<Int>
            if rows > 1 && ids.count > 320 {
                // Sample whole positions across batch rows, not just the first prompt.
                let width = ids.count / rows
                let sampled = min(32, rows)
                var union = Set<Int>()
                for row in 0 ..< sampled {
                    let start = row * width
                    let length = min(width, (32 / sampled + (row < 32 % sampled ? 1 : 0)) * 10)
                    union.formUnion(ids[start ..< start + length])
                }
                indices = union
            } else {
                indices = Set(ids.prefix(320))
            }
            if nano {
                _ = assignNanoRows(layer, distinct: indices.count)
                return
            }
            guard let file else {
                samples[layer] = Demand(workingRows: indices.count, maximumRows: 512)
                return
            }
            let sizes = NemoExpertPages.DirectBank.sizes(file: file, dense: stride)
            let working = indices.reduce(0) { $0 + sizes[$1] }
            samples[layer] = Demand(
                workingRows: (working + stride - 1) / stride,
                maximumRows: (sizes.reduce(0, +) + stride - 1) / stride)
        }
    }

    // Commit the grant once so the first decode can reuse the prompt bank.
    // Keep ten slots for each of up to sixteen rows in every remaining layer.
    private func assignNanoRows(_ layer: Int, distinct: Int) -> Int {
        if let rows = nanoRows[layer] { return rows }
        let left = count - nanoRows.count
        precondition(left > 0)
        let remaining = count * equalRows - nanoRows.values.reduce(0, +)
        let floor = min(equalRows, 16 * 10)
        let average = (remaining + left / 2) / left
        if completeLayers > 0 {
            // Fill the first layers in execution order, keeping capacity for
            // every remaining layer even if the requested count cannot fit.
            let canFill = remaining >= 512 + (left - 1) * floor
            let take = nanoRows.count < completeLayers && canFill ? 512 : average
            nanoRows[layer] = take
            return take
        }
        let bonus = distinct > floor ? (average - floor) * distinct / 320 : 0
        let minimum = max(floor, remaining - (left - 1) * 512)
        // Limit what early hot layers can take from the last layers.
        let reserve = equalRows - (min(equalRows - floor, 512 - equalRows) + 1) / 2
        let maximum = min(512, remaining - (left - 1) * reserve)
        let rows = min(maximum, max(minimum, average + bonus))
        nanoRows[layer] = rows
        return rows
    }

    func settledGrant(_ layer: Int) -> Int? {
        lock.withLock { nanoRows[layer].map { $0 * stride } }
    }

    func grant(_ layer: Int) -> Int {
        guard policy.learns else { return equalRows * stride }
        return lock.withLock {
            if nano { return assignNanoRows(layer, distinct: 0) * stride }
            if split == nil {
                // Single-position starts may have no usable prefill at all.
                split =
                    samples.count == count
                    ? Self.allocate(samples, equal: equalRows, floor: (32 << 30) / count / stride)
                    : [:]
            }
            return (split?[layer] ?? equalRows) * stride
        }
    }

    /// Flash protects the 32 GiB control and distributes the surplus by demand.
    static func allocate(_ samples: [Int: Demand], equal: Int, floor: Int) -> [Int: Int] {
        let base = min(equal, floor)
        let order = samples.keys.sorted()
        var result = samples.mapValues { min($0.maximumRows, base) }
        var remaining = equal * samples.count - result.values.reduce(0, +)
        while remaining > 0 {
            let open = order.filter { result[$0]! < samples[$0]!.maximumRows }
            guard !open.isEmpty else { break }
            let weights = open.map { max(0, samples[$0]!.workingRows - base) }
            let total = weights.reduce(0, +)
            let pool = remaining
            // Cumulative shares distribute rounding remainders deterministically.
            var cumulative = 0
            var previous = 0
            for (id, weight) in zip(open, weights) {
                cumulative += total == 0 ? 1 : weight
                let share = pool * cumulative / (total == 0 ? open.count : total)
                let take = min(share - previous, samples[id]!.maximumRows - result[id]!)
                result[id]! += take
                remaining -= take
                previous = share
            }
        }
        return result
    }
}
