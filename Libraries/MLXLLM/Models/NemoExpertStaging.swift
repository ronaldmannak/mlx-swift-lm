// Copyright © 2026 PicoMLX

import Cmlx
import Foundation
import MLX
import MLXLMCommon

/// The directory owns logical slots. Reserve physical rows inside each bank
/// and exchange them with demand slots only after the exact route is known.
final class NemoExpertStaging {
    enum Layout: String {
        case uniform, wide, focused

        // Nano 16 GiB replay shows most overflow in the first two partial layers.
        func width(layer: Int) -> Int {
            if self == .uniform { return 4 }
            switch layer {
            case 8: return 12
            case 9: return 10
            default: return self == .focused ? 0 : 4
            }
        }
    }

    enum Mode: String {
        case reserve, trace, legacy, oracle
        case live, ranked, updated, selective, balanced
        case cover, expand, fit

        var targetsSet: Bool { self == .cover || self == .expand || self == .fit }

        var predicts: Bool {
            self == .live || self == .ranked || self == .balanced || afterMixer || targetsSet
        }
        var afterMixer: Bool { self == .updated || self == .selective }

        // The fused router returns each token's strongest route first. Visit
        // equal ranks across all MTP rows before spending slots on weaker ranks.
        func candidates(_ ids: [UInt32], k: Int, width: Int = 4) -> [Int] {
            guard predicts, k > 0, ids.count.isMultiple(of: k) else { return [] }
            if self == .live { return ids.map(Int.init) }
            let limit =
                self == .updated || targetsSet ? k : min(k, self == .balanced && width > 4 ? 8 : 4)
            var result = [Int]()
            for rank in 0 ..< limit {
                for i in stride(from: rank, to: ids.count, by: k) {
                    result.append(Int(ids[i]))
                }
            }
            return result
        }

        // Filter the union before dispatch. In fit mode an oversized forecast
        // cannot cover the predicted set, so leave all spare slots untouched.
        func missing(_ candidates: [Int], directory: NemoPartialRoutes, width: Int) -> [Int] {
            guard targetsSet, width > 0 else { return [] }
            var distinct = [Int]()
            for id in candidates
            where (0 ..< 512).contains(id) && !directory.contains(id)
                && !distinct.contains(id)
            {
                if distinct.count == width { return self == .fit ? [] : distinct }
                distinct.append(id)
            }
            return distinct
        }

        func shouldReplay(sourcePartial: Bool, destinationPartial: Bool, decoding: Bool) -> Bool {
            decoding && destinationPartial
                && (self == .oracle || (self == .legacy && sourcePartial))
        }
    }

    // The owner keeps the bank alive until all writers have joined. Each job
    // writes a single spare row which cannot be gathered by a pending reader.
    private final class Job: @unchecked Sendable {
        let id: Int
        let slot: Int
        let done = DispatchGroup()

        init(
            id: Int, slot: Int, pointers: [UnsafeMutableRawPointer], parts: [NemoExpertPages.Tensor]
        ) {
            self.id = id
            self.slot = slot
            nonisolated(unsafe) let addresses = pointers
            done.enter()
            DispatchQueue.global(qos: .userInitiated).async { [done] in
                defer { done.leave() }
                for (i, part) in parts.enumerated() {
                    part.mapping.copy(
                        to: addresses[i] + slot * part.stride,
                        offset: part.offset + id * part.stride, bytes: part.stride)
                }
            }
        }
    }

    private let bank: ExpertBank
    private let pointers: [UnsafeMutableRawPointer]
    private var slots: [Int]
    private var jobs = [Job]()
    private var pending = false
    let width: Int

    init(bank: ExpertBank, width: Int = 4) {
        precondition(width > 0 && width < bank.capacity)
        self.width = width
        self.bank = bank
        slots = Array(0 ..< bank.capacity)
        pointers = bank.weights.map {
            UnsafeMutableRawPointer(mutating: mlx_array_data_uint8($0.ctx)!)
        }
    }

    deinit { finish() }

    private func finish() {
        for job in jobs { job.done.wait() }
        jobs.removeAll(keepingCapacity: true)
    }

    func start(_ guesses: [Int], directory: NemoPartialRoutes, parts: [NemoExpertPages.Tensor])
        -> Int
    {
        precondition(directory.capacity == bank.capacity - width)
        finish()
        for id in guesses
        where (0 ..< parts[0].shape[0]).contains(id) && !directory.contains(id)
            && !jobs.contains(where: { $0.id == id })
        {
            let slot = slots[directory.capacity + jobs.count]
            jobs.append(Job(id: id, slot: slot, pointers: pointers, parts: parts))
            if jobs.count == width { break }
        }
        pending = !jobs.isEmpty
        return jobs.count
    }

    // Called after all old lazy readers have finished on any demand miss.
    func resolve(_ plan: (rows: [UInt32], copies: NemoPartialRoutes.Copies, distinct: Int))
        -> (rows: [UInt32], copies: NemoPartialRoutes.Copies, useful: Int, ready: Int)
    {
        var demand = NemoPartialRoutes.Copies()
        var ready = 0
        for copy in plan.copies {
            if pending, let index = jobs.firstIndex(where: { $0.id == copy.id }) {
                let job = jobs[index]
                if job.done.wait(timeout: .now()) == .success {
                    ready += 1
                } else {
                    job.done.wait()
                }
                slots.swapAt(copy.row, bank.capacity - width + index)
            } else {
                demand.append((copy.id, slots[copy.row]))
            }
        }
        pending = false
        // Unused guesses stay in spare slots. Join them before the next
        // forecast reuses these slots, outside this layer's demand path.
        return (
            plan.rows.map { UInt32(slots[Int($0)]) }, demand, plan.copies.count - demand.count,
            ready
        )
    }
}

/// Host elapsed time at existing evaluation boundaries. The benchmark creates
/// these counters after the first token and reads them after the final sync.
final class NemoDecodeProfile {
    enum Event: Int, CaseIterable {
        case routeHit, routeStaged, routeDemand
        case forecastRead, dispatch, select, drain, resolve, fill, verify
    }

    private var calls = [UInt64](repeating: 0, count: Event.allCases.count)
    private var nanos = [UInt64](repeating: 0, count: Event.allCases.count)

    func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    func record(_ event: Event, elapsed: UInt64) {
        calls[event.rawValue] += 1
        nanos[event.rawValue] += elapsed
    }

    func finish(_ event: Event, since start: UInt64) {
        record(event, elapsed: now() - start)
    }

    var snapshot: [String: [UInt64]] {
        var result = [String: [UInt64]]()
        for event in Event.allCases where calls[event.rawValue] > 0 {
            result[String(describing: event)] = [calls[event.rawValue], nanos[event.rawValue]]
        }
        return result
    }
}
