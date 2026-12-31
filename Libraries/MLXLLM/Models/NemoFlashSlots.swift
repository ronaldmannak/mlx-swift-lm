// Copyright © 2026 PicoMLX

import MLXLMCommon

/// A slot directory for dense Flash layers. Each layer owns its metadata.
final class NemoFlashSlots {
    enum Mode: String {
        case cpu, parallel, retain, combined, verifyHeat

        static func resolve(_ setting: String?, width: Int, packing: Bool) -> Self? {
            guard width == 7168, !packing else { return nil }
            guard let setting else { return .combined }
            // "legacy" and previously unrecognized settings keep the original path.
            return Self(rawValue: setting)
        }

        var splitReads: Bool { self == .parallel || self == .combined || self == .verifyHeat }
        var seed: Bool { self == .retain || self == .combined || self == .verifyHeat }
    }

    private var row = [Int](repeating: -1, count: 512)
    private var last = [UInt64](repeating: 0, count: 512)
    private var occupants = [Int]()
    private var clock: UInt64 = 0
    let capacity: Int
    var count: Int { occupants.count }
    subscript(id: Int) -> Int { row[id] }

    init(capacity: Int) {
        precondition((1 ... 512).contains(capacity))
        self.capacity = capacity
        occupants.reserveCapacity(capacity)
    }

    // Reserve the whole verification window before choosing the first victim.
    func select(_ ids: [Int], heat: ExpertHeat?) -> (
        rows: [UInt32], copies: [(id: Int, row: Int)], distinct: Int
    ) {
        let start = clock
        var distinct = 0
        for id in ids {
            if last[id] <= start { distinct += 1 }
            clock += 1
            last[id] = clock
        }
        precondition(distinct <= capacity)
        var rows = [UInt32]()
        rows.reserveCapacity(ids.count)
        var copies = [(Int, Int)]()
        var protected: Set<Int>?
        for id in ids {
            if row[id] < 0 {
                if occupants.count < capacity {
                    row[id] = occupants.count
                    occupants.append(id)
                } else {
                    if protected == nil { protected = heat?.protectedIDs(capacity: capacity) ?? [] }
                    var oldest = -1
                    var unprotected = -1
                    for candidate in occupants where last[candidate] <= start {
                        if oldest < 0 || last[candidate] < last[oldest] { oldest = candidate }
                        if (unprotected < 0 || last[candidate] < last[unprotected])
                            && protected?.contains(candidate) != true
                        {
                            unprotected = candidate
                        }
                    }
                    let victim = unprotected >= 0 ? unprotected : oldest
                    row[id] = row[victim]
                    occupants[row[id]] = id
                    row[victim] = -1
                }
                copies.append((id, row[id]))
            }
            rows.append(UInt32(row[id]))
        }
        return (rows, copies, distinct)
    }

    // Install the most recent distinct routes oldest first to preserve LRU order.
    static func tail(_ ids: [Int], capacity: Int) -> [Int] {
        var seen = Set<Int>()
        var chosen = [Int]()
        for id in ids.reversed() where seen.insert(id).inserted {
            chosen.append(id)
            if chosen.count == capacity { break }
        }
        return chosen.reversed()
    }
}
