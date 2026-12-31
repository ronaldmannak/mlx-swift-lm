// Copyright © 2026 PicoMLX

/// Each layer owns one directory under its bank lock. The logical time counts
/// route positions, including duplicates, so last use keeps router order.
final class NemoPartialRoutes {
    enum Policy: String {
        case cpuLRU, cpuHeat
    }

    private struct Entry {
        var row = -1
        var last = 0
        var frequency = 0
        var priority: Int { last + 1024 * frequency }
    }

    typealias Copies = [(id: Int, row: Int)]
    let capacity: Int
    private let policy: Policy
    private(set) var filled = 0
    private var entries = [Entry](repeating: Entry(), count: 512)
    private var step = 0
    private var stamp = 0

    init(_ policy: Policy, capacity: Int) {
        precondition((1 ... 512).contains(capacity))
        self.policy = policy
        self.capacity = capacity
    }

    func contains(_ id: Int) -> Bool {
        entries.indices.contains(id) && entries[id].row >= 0
    }

    func select(_ ids: [Int], prompt: Bool) -> (rows: [UInt32], copies: Copies, distinct: Int) {
        let start = stamp
        if policy == .cpuHeat && !prompt {
            step += 1
            if step.isMultiple(of: 128) {
                for i in entries.indices { entries[i].frequency /= 2 }
            }
        }
        // Reserve every current route before choosing any victims.
        var distinct = 0
        for id in ids {
            if entries[id].last <= start {
                distinct += 1
                if policy == .cpuHeat && !prompt { entries[id].frequency += 1 }
            }
            stamp += 1
            entries[id].last = stamp
        }
        precondition(distinct <= capacity)
        var copies = Copies()
        let rows = ids.map { id -> UInt32 in
            if entries[id].row < 0 {
                if filled < capacity {
                    entries[id].row = filled
                    filled += 1
                } else {
                    var best = Int.max
                    var victim = -1
                    for other in entries.indices {
                        let entry = entries[other]
                        if entry.row >= 0 && entry.last <= start && entry.priority < best {
                            victim = other
                            best = entry.priority
                        }
                    }
                    entries[id].row = entries[victim].row
                    entries[victim].row = -1
                }
                copies.append((id, entries[id].row))
            }
            return UInt32(entries[id].row)
        }
        return (rows, copies, distinct)
    }
}
