// Copyright © 2026 PicoMLX. All rights reserved.

import Cmlx
import Foundation
import MLX

#if os(macOS) && canImport(Cmlx.RouteRows)
import Cmlx.RouteRows
#endif

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Read one expert through its open file. Copying from a mapping instead faults
/// in one page at a time. Returns false when the caller must use its mapping.
package func readExpert(
    _ file: Int32, at offset: Int, count: Int, to destination: UnsafeMutableRawPointer
) -> Bool {
    var done = 0
    while done < count {
        let n = pread(file, destination + done, count - done, off_t(offset + done))
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else { return false }
        done += n
    }
    return true
}

package enum ExpertPressure: Sendable {
    case normal, warning, critical
}

/// Reports macOS memory pressure to one model's expert caches.
package final class ExpertPressureMonitor: Sendable {
    #if canImport(Darwin)
    private let source = DispatchSource.makeMemoryPressureSource(
        eventMask: [.normal, .warning, .critical], queue: .global(qos: .utility))

    package init(_ handler: @escaping @Sendable (ExpertPressure) -> Void) {
        source.setEventHandler { [weak self] in
            guard let events = self?.source.data else { return }
            let level: ExpertPressure =
                events.contains(.critical)
                ? .critical : events.contains(.warning) ? .warning : .normal
            handler(level)
            // MLX keeps the storage that a smaller cache just gave up.
            if level != .normal { Memory.clearCache() }
        }
        source.activate()
    }

    deinit { source.cancel() }
    #else
    package init(_ handler: @escaping @Sendable (ExpertPressure) -> Void) {}
    #endif
}

/// Which expert sits in which row. Evicts the oldest expert, or the oldest
/// unprotected one when `heat` tracks how often each expert is used.
package struct ExpertSlots {
    package let capacity: Int
    private var assigned = [Int: Int]()
    private var order = [Int]()
    package var count: Int { order.count }

    package init(_ capacity: Int) { self.capacity = capacity }

    package subscript(id: Int) -> Int? { assigned[id] }

    /// Every current route stays resident. Rows keep the router's order and duplicates.
    package mutating func select(_ ids: [Int], heat: ExpertHeat? = nil) -> (
        rows: [Int], copies: [(id: Int, row: Int)]
    ) {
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
                    let victim = ExpertHeat.victim(
                        order, needed: needed, preferred: heat?.protectedIDs(capacity: capacity))!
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

    /// Keep the experts worth keeping. `rows` lists their old rows in the new order.
    func resized(to capacity: Int, heat: ExpertHeat?) -> (slots: ExpertSlots, rows: [Int]) {
        var slots = ExpertSlots(capacity)
        slots.order = order
        let preferred = heat?.protectedIDs(capacity: capacity)
        while slots.order.count > capacity {
            let victim = ExpertHeat.victim(slots.order, needed: [], preferred: preferred)!
            slots.order.remove(at: victim)
        }
        for (row, id) in slots.order.enumerated() { slots.assigned[id] = row }
        return (slots, slots.order.map { assigned[$0]! })
    }
}

/// Split a decode batch into consecutive rows whose distinct experts fit in `capacity`.
/// Finish each group before loading the next, so loading never replaces an expert in use.
/// `ids` holds the same number of routes for every row. A group has at least one row.
package func expertRowGroups(_ ids: [Int], rows: Int, capacity: Int) -> [Range<Int>] {
    let routes = ids.count / rows
    var groups = [Range<Int>]()
    var experts = Set<Int>()
    var start = 0
    for row in 0 ..< rows {
        let needed = ids[row * routes ..< (row + 1) * routes]
        experts.formUnion(needed)
        if row > start && experts.count > capacity {
            groups.append(start ..< row)
            start = row
            experts = Set(needed)
        }
    }
    groups.append(start ..< rows)
    return groups
}

/// A fixed number of experts in MLX-owned storage. With raw buffers outside MLX's
/// residency sets, decoding slows down several times once memory fills up.
/// The caller serializes access and evaluates `previous` before the next change.
package final class ExpertBank {
    /// One tensor of a stacked projection. `shape` excludes the expert axis.
    package struct Plane: Sendable {
        let shape: [Int]
        let dtype: DType
        let stride: Int

        package init(shape: [Int], dtype: DType) {
            self.shape = shape
            self.dtype = dtype
            stride = shape.reduce(dtype.size, *)
        }
    }

    package let capacity: Int
    /// One array per plane, with the rows as first axis.
    package let weights: [MLXArray]
    package private(set) var slots: ExpertSlots
    /// The last output that reads this bank.
    package var previous: MLXArray?
    private let planes: [Plane]

    package var byteCount: Int { planes.reduce(0) { $0 + $1.stride } * capacity }

    package init(capacity: Int, planes: [Plane]) {
        self.capacity = capacity
        self.planes = planes
        slots = ExpertSlots(capacity)
        weights = planes.map { MLXArray.zeros([capacity] + $0.shape, dtype: $0.dtype) }
        eval(weights)
        for (array, plane) in zip(weights, planes) {
            precondition(array.nbytes == capacity * plane.stride)
            precondition(mlx_array_strides(array.ctx)![array.ndim - 1] == 1)
        }
    }

    private var addresses: [UnsafeMutableRawPointer] {
        weights.map { UnsafeMutableRawPointer(mutating: mlx_array_data_uint8($0.ctx)!) }
    }

    /// A fresh bank under construction. Staging workers write disjoint (expert, plane)
    /// pairs. The caller publishes the bank only after every worker has finished.
    final class PromptSeed: @unchecked Sendable {
        let bank: ExpertBank
        private let destination: [UnsafeMutableRawPointer]
        private let rows: [Int]

        init(capacity: Int, planes: [Plane], experts: Int, routes: ArraySlice<Int32>) {
            // Select by last use in token order, then install oldest first for LRU.
            var seen = Set<Int>()
            var recent = [Int]()
            for id in routes.reversed() where seen.insert(Int(id)).inserted {
                recent.append(Int(id))
                if recent.count == capacity { break }
            }
            let bank = ExpertBank(capacity: capacity, planes: planes)
            var rows = [Int](repeating: -1, count: experts)
            for (id, row) in bank.slots.select(Array(recent.reversed())).copies {
                rows[id] = row
            }
            self.bank = bank
            self.rows = rows
            destination = bank.addresses
        }

        func copy(_ id: Int, plane: Int, from source: UnsafeRawPointer) {
            let row = rows[id]
            guard row >= 0 else { return }
            let stride = bank.planes[plane].stride
            (destination[plane] + row * stride).copyMemory(from: source, byteCount: stride)
        }
    }

    /// Fill rows in parallel. Each call of `read` gets `group` consecutive planes of one row.
    package func fill(
        _ copies: [(id: Int, row: Int)], group: Int, workers: Int = .max,
        read: @Sendable (_ id: Int, _ plane: Int, _ rows: [UnsafeMutableRawBufferPointer]) -> Void
    ) {
        guard !copies.isEmpty else { return }
        fill(copies, group: group, workers: workers, storage: addresses, read: read)
    }

    private func fill(
        _ copies: [(id: Int, row: Int)], group: Int, workers: Int,
        storage: [UnsafeMutableRawPointer],
        read: @Sendable (_ id: Int, _ plane: Int, _ rows: [UnsafeMutableRawBufferPointer]) -> Void
    ) {
        nonisolated(unsafe) let addresses = storage
        let strides = planes.map(\.stride)
        let parts = strides.count / group
        let jobs = copies.count * parts
        let width = min(jobs, workers)
        DispatchQueue.concurrentPerform(iterations: width) { start in
            for job in Swift.stride(from: start, to: jobs, by: width) {
                let (id, row) = copies[job / parts]
                let first = job % parts * group
                read(
                    id, first,
                    (first ..< first + group).map {
                        UnsafeMutableRawBufferPointer(
                            start: addresses[$0] + row * strides[$0], count: strides[$0])
                    })
            }
        }
    }

    #if os(macOS) && canImport(Cmlx.RouteRows)
    /// The MLX worker must never call MLX. Capture addresses on the submitting thread.
    final class Stage: @unchecked Sendable {
        private let bank: ExpertBank
        private let destinations: [UnsafeMutableRawPointer]

        init(_ bank: ExpertBank) {
            self.bank = bank
            destinations = bank.addresses
        }

        // ExpertForward reserves this bank until its consumer has finished.
        func select(
            _ ids: [Int], group: Int,
            read: @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void
        ) -> [Int] {
            let (rows, copies) = bank.slots.select(ids)
            if !copies.isEmpty {
                bank.fill(copies, group: group, workers: .max, storage: destinations, read: read)
            }
            return rows
        }
    }
    #endif

    /// Make every routed expert resident. Returns its rows and the number of reads.
    package func select(
        _ ids: [Int], heat: ExpertHeat? = nil, group: Int, workers: Int = .max,
        read: @Sendable (_ id: Int, _ plane: Int, _ rows: [UnsafeMutableRawBufferPointer]) -> Void
    ) -> (rows: [Int], loaded: Int) {
        let (rows, copies) = slots.select(ids, heat: heat)
        fill(copies, group: group, workers: workers, read: read)
        return (rows, copies.count)
    }

    /// Seed a disjoint set of decode slots from the current prompt projection.
    /// Each worker owns one target row. The prompt bank is immutable until they return.
    func retainPromptRows(_ ids: [Int], offset: Int, from prompt: ExpertBank) -> Int {
        precondition(prompt !== self && slots.count + ids.count <= capacity)
        nonisolated(unsafe) let source = prompt.addresses
        let strides = planes.map(\.stride)
        let selected = select(ids.map { offset + $0 }, group: planes.count) { key, _, target in
            for (i, row) in target.enumerated() {
                row.baseAddress!.copyMemory(
                    from: source[i] + (key - offset) * strides[i], byteCount: strides[i])
            }
        }
        return selected.loaded
    }

    /// Copy the experts worth keeping into a bank of another size. GPU work can
    /// keep reading this one.
    package func resized(to capacity: Int, heat: ExpertHeat? = nil) -> ExpertBank {
        let bank = ExpertBank(capacity: capacity, planes: planes)
        let kept = slots.resized(to: capacity, heat: heat)
        bank.slots = kept.slots
        nonisolated(unsafe) let source = addresses
        let rows = kept.rows
        bank.fill(rows.indices.map { ($0, $0) }, group: planes.count) { row, _, target in
            for (from, to) in zip(source, target) {
                to.baseAddress!.copyMemory(
                    from: from + rows[row] * to.count, byteCount: to.count)
            }
        }
        return bank
    }
}

/// Each forward owns its lazy graph. Other requests wait for the bank without
/// ever evaluating an array built by another thread.
package final class ExpertForward {
    private var pending: (output: MLXArray, release: () -> Void)?

    package init() {}

    func hold(_ output: MLXArray, release: @escaping () -> Void) {
        precondition(pending == nil)
        pending = (output, release)
    }

    #if os(macOS) && canImport(Cmlx.RouteRows)
    private var staged = [MLXArray]()
    private var reservation: (owner: ObjectIdentifier, layer: Int, release: () -> Void)?

    // Within a single forward, each increasing layer owns a separate bank.
    func reserve(_ owner: AnyObject, layer: Int, acquire: () -> Void, release: @escaping () -> Void)
    {
        let key = ObjectIdentifier(owner)
        if let reservation, reservation.owner == key, layer > reservation.layer {
            self.reservation?.layer = layer
            return
        }
        finish()
        acquire()
        reservation = (key, layer, release)
    }

    func stage(_ output: MLXArray) {
        precondition(reservation != nil)
        staged.append(output)
    }
    #endif

    package func finish() {
        #if os(macOS) && canImport(Cmlx.RouteRows)
        if let reservation {
            if !staged.isEmpty {
                mlx_with_fast_route_fences { eval(staged) }
                staged.removeAll()
            }
            self.reservation = nil
            reservation.release()
        }
        #endif
        guard let pending else { return }
        eval(pending.output)
        self.pending = nil
        pending.release()
    }

    deinit { finish() }
}
