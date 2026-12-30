// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Entries retain packed bytes or mapped views through the last lazy GPU consumer.
final class DeepseekV41StreamedExperts {
    /// The mapping stays read-only and alive through the last lazy GPU consumer.
    private final class Mapping: @unchecked Sendable {
        let base: UnsafeMutableRawPointer
        let count: Int
        let page = Int(getpagesize())

        init(file: FileHandle, count: Int) throws {
            var info = stat()
            guard fstat(file.fileDescriptor, &info) == 0, info.st_size == count,
                let ptr = mmap(nil, count, PROT_READ, MAP_SHARED, file.fileDescriptor, 0),
                ptr != MAP_FAILED
            else { throw DeepseekV41Error("Cannot map expert shard") }
            self.base = ptr
            self.count = count
        }

        deinit { munmap(base, count) }

        func bytes(offset: Int, count: Int) -> MLXArray {
            precondition(offset >= 0 && count <= self.count - offset)
            let skip = offset % page
            let pointer = base + (offset - skip)
            let length = (skip + count + page - 1) / page * page
            let aligned = MLXArray(rawPointer: pointer, [length], dtype: .uint8) {
                [self] in withExtendedLifetime(self) {}
            }
            return aligned[skip ..< (skip + count)]
        }
    }

    private struct Shard {
        let mapping: Mapping?
        let file: FileHandle
        let data: Data
        let start: Int
        let header: [String: Any]

        init(
            _ url: URL, prefill: DeepseekV41Model.StreamingPrefill, mapped: Bool, uncached: Bool
        ) throws {
            let info = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard info.isRegularFile == true, info.isSymbolicLink != true else {
                throw DeepseekV41Error("Invalid expert shard")
            }
            file = try FileHandle(forReadingFrom: url)
            #if canImport(Darwin)
            if !uncached && (prefill != .serial || mapped) {
                // Reuse routed pages across prefill and decode without reading adjacent experts.
                _ = fcntl(file.fileDescriptor, F_RDAHEAD, 0)
            } else {
                _ = fcntl(file.fileDescriptor, F_NOCACHE, 1)
            }
            #endif
            let data = try Data(contentsOf: url, options: .alwaysMapped)
            guard data.count >= 8 else { throw DeepseekV41Error("Truncated expert shard") }
            let size = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
            guard size <= 100_000_000, size <= data.count - 8,
                let header = try JSONSerialization.jsonObject(with: data[8 ..< 8 + Int(size)])
                    as? [String: Any]
            else { throw DeepseekV41Error("Invalid expert header") }
            self.mapping = mapped ? try Mapping(file: file, count: data.count) : nil
            self.data = data
            self.header = header
            start = 8 + Int(size)
        }
    }

    private struct Tensor {
        let mapping: Mapping?
        let file: FileHandle
        let data: Data
        let start: Int
        let shape: [Int]
        let dtype: DType
        let stride: Int

        init(_ shard: Shard, key: String, shape: [Int], dtype: DType) throws {
            let types: [String: DType] = ["U32": .uint32, "BF16": .bfloat16]
            guard let entry = shard.header[key] as? [String: Any],
                let type = entry["dtype"] as? String, types[type] == dtype,
                entry["shape"] as? [Int] == shape,
                let bounds = entry["data_offsets"] as? [Int], bounds.count == 2,
                bounds[0] >= 0, bounds[1] <= shard.data.count - shard.start,
                bounds[1] >= bounds[0],
                bounds[1] - bounds[0] == shape.reduce(dtype.size, *)
            else { throw DeepseekV41Error("Invalid packed expert tensor \(key)") }
            self.mapping = shard.mapping
            self.file = shard.file
            self.data = shard.data
            self.start = shard.start + bounds[0]
            self.shape = Array(shape.dropFirst())
            self.dtype = dtype
            stride = (bounds[1] - bounds[0]) / shape[0]
        }

        func read(_ id: Int, into buffer: UnsafeMutableRawPointer) {
            let offset = start + id * stride
            if !readExpert(file.fileDescriptor, at: offset, count: stride, to: buffer) {
                // Keep the original mapped path available if positional I/O is unavailable.
                data.copyBytes(
                    to: UnsafeMutableRawBufferPointer(start: buffer, count: stride),
                    from: offset ..< offset + stride)
            }
        }

        /// Fill one cache row from the mapping or the file.
        func fill(_ id: Int, into row: UnsafeMutableRawBufferPointer) {
            guard let mapping else { return read(id, into: row.baseAddress!) }
            row.baseAddress!.copyMemory(
                from: mapping.base + start + id * stride, byteCount: stride)
        }

        func advise(_ ids: [Int]) {
            #if os(macOS)
            guard stride <= Int32.max else { return }
            var ranges = ids.map {
                radvisory(ra_offset: off_t(start + $0 * stride), ra_count: Int32(stride))
            }
            let fd = file.fileDescriptor
            ranges.withUnsafeMutableBufferPointer { buffer in
                #if compiler(>=6.4)
                if buffer.count <= READ_ADVISE_RANGES_MAX {
                    var vector = radvisoryv(
                        rav_flags: 0, rav_count: UInt32(buffer.count),
                        rav_ranges: buffer.baseAddress)
                    if fcntl(fd, F_RDADVISEV, &vector) == 0 { return }
                }
                #endif
                for i in buffer.indices { _ = fcntl(fd, F_RDADVISE, &buffer[i]) }
            }
            #endif
        }

        func mapped(_ id: Int) -> MLXArray {
            mapping!.bytes(offset: start + id * stride, count: stride)
        }

        func array(_ buffer: UnsafeMutableRawPointer) -> MLXArray {
            // MLX copies into owned storage before this slot can be reused.
            MLXArray(
                Data(bytesNoCopy: buffer, count: stride, deallocator: .none), shape, dtype: dtype)
        }
    }

    private struct Projection {
        let bits: Int
        let weight: Tensor
        let scales: Tensor
        let biases: Tensor

        var bytes: Int { weight.stride + scales.stride + biases.stride }

        func read(_ id: Int, into buffer: UnsafeMutableRawPointer) {
            weight.read(id, into: buffer)
            scales.read(id, into: buffer + weight.stride)
            biases.read(id, into: buffer + weight.stride + scales.stride)
        }

        func mapped(_ id: Int) -> Packed {
            Packed(weight: weight.mapped(id), scales: scales.mapped(id), biases: biases.mapped(id))
        }

        func packed(_ buffer: UnsafeMutableRawPointer) -> Packed {
            Packed(
                weight: weight.array(buffer), scales: scales.array(buffer + weight.stride),
                biases: biases.array(buffer + weight.stride + scales.stride))
        }
    }

    /// One staging area per model, shared across layers. Workers only touch disjoint byte ranges.
    private final class Reader {
        private let lock = NSLock()
        private var staging = Data()
        var monitor: ExpertPressureMonitor?

        // Pack a small overflow in plane order, using the same space as the two
        // eight-row staging buffers below. Each plane becomes a single MLX array.
        func overflow(_ ids: [Int], projections: [Projection]) -> [MLXArray] {
            let tensors = projections.flatMap { [$0.weight, $0.scales, $0.biases] }
            var required = 0
            let offsets = tensors.map { tensor in
                defer { required += ids.count * tensor.stride }
                return required
            }
            return lock.withLock {
                if staging.count < required { staging = Data(count: required) }
                return staging.withUnsafeMutableBytes { (storage: UnsafeMutableRawBufferPointer) in
                    nonisolated(unsafe) let base = storage.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: ids.count * 3) { job in
                        let row = job / 3
                        let start = (job % 3) * 3
                        for i in start ..< start + 3 {
                            let stride = tensors[i].stride
                            let target = base + offsets[i] + row * stride
                            tensors[i].fill(ids[row], into: .init(start: target, count: stride))
                        }
                    }
                    // MLX owns a copy before another layer can reuse staging.
                    return tensors.enumerated().map { i, tensor in
                        let bytes = Data(
                            bytesNoCopy: base + offsets[i], count: ids.count * tensor.stride,
                            deallocator: .none)
                        return MLXArray(bytes, [ids.count] + tensor.shape, dtype: tensor.dtype)
                    }
                }
            }
        }

        func load(_ ids: [Int], projections: [Projection]) -> [Expert] {
            guard !ids.isEmpty else { return [] }
            if projections[0].weight.mapping != nil {
                let tensors = projections.flatMap { [$0.weight, $0.scales, $0.biases] }
                DispatchQueue.concurrentPerform(iterations: tensors.count) { i in
                    tensors[i].advise(ids)
                }
                return ids.map { id in
                    Expert(
                        gate: projections[0].mapped(id), up: projections[1].mapped(id),
                        down: projections[2].mapped(id))
                }
            }
            let offsets = [0, projections[0].bytes, projections[0].bytes + projections[1].bytes]
            let bytes = offsets[2] + projections[2].bytes
            let width = min(8, ids.count)
            let required = width * bytes * (ids.count > width ? 2 : 1)
            return lock.withLock {
                if staging.count < required { staging = Data(count: required) }
                return staging.withUnsafeMutableBytes { (storage: UnsafeMutableRawBufferPointer) in
                    nonisolated(unsafe) let base = storage.baseAddress!
                    var result = [Expert]()
                    @Sendable func fill(_ start: Int, _ bank: Int) {
                        let n = min(width, ids.count - start)
                        DispatchQueue.concurrentPerform(iterations: n * 3) { index in
                            let slot = index / 3
                            let part = index % 3
                            projections[part].read(
                                ids[start + slot],
                                into: base + (bank * width + slot) * bytes + offsets[part])
                        }
                    }
                    // While MLX copies one bank, fill the other. Each submitted read
                    // is joined on the next iteration before the storage borrow ends.
                    let reads = DispatchGroup()
                    fill(0, 0)
                    for start in stride(from: 0, to: ids.count, by: width) {
                        let bank = (start / width) % 2
                        let n = min(width, ids.count - start)
                        reads.wait()
                        if start + width < ids.count {
                            DispatchQueue.global(qos: .userInitiated).async(group: reads) {
                                fill(start + width, 1 - bank)
                            }
                        }
                        for slot in 0 ..< n {
                            let ptr = base + (bank * width + slot) * bytes
                            result.append(
                                Expert(
                                    gate: projections[0].packed(ptr),
                                    up: projections[1].packed(ptr + offsets[1]),
                                    down: projections[2].packed(ptr + offsets[2])))
                        }
                    }
                    return result
                }
            }
        }
    }

    private struct Packed {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
    }

    private struct Expert {
        let gate: Packed
        let up: Packed
        let down: Packed
    }

    private let allocation: DeepseekV41Allocation?
    private let layer: Int
    private let persistent: Bool
    private let leanDecode: Bool
    private let seedPrompt: Bool
    let overlapShared: Bool
    let shareEngramInputs: Bool
    var counters: [Int] { cache.counters }
    let prefill: DeepseekV41Model.StreamingPrefill

    private let reader: Reader
    private let gate: Projection
    private let up: Projection
    private let down: Projection
    private let limit: Float
    private let cache: ExpertCache

    // Entries are immutable. All ownership changes, including trims from the
    // pressure queue, take the same lock as lookups.
    private final class ExpertCache: @unchecked Sendable {
        private let lock = NSLock()
        private var bank: ExpertBank?
        /// Recent outputs that may still read the bank.
        private var pending = [MLXArray]()
        private let heat: ExpertHeat?
        private var maximum: Int
        private var pressure = ExpertPressure.normal
        private var capacity: Int
        private var entries = [Int: Expert]()
        private var order = [Int]()
        private var hitBlocks = 0
        private var drains = 0
        private var seeded = 0
        var counters: [Int] { lock.withLock { [hitBlocks, drains, seeded] } }
        private var hits = 0
        private var misses = 0

        init(maximum: Int, heat: ExpertHeat?) {
            self.heat = heat
            self.maximum = maximum
            self.capacity = maximum
        }

        var statistics: (hits: Int, misses: Int, cached: Int) {
            lock.withLock { (hits, misses, bank?.slots.count ?? entries.count) }
        }

        var limit: Int { lock.withLock { maximum } }

        // No adaptive cache is populated before the split freezes.
        func activate(_ slots: Int) {
            lock.withLock {
                guard maximum != slots else { return }
                precondition(maximum == 0 && entries.isEmpty && bank == nil)
                maximum = slots
                applyPressure()
            }
        }

        func recordDecode(_ routes: [Int32]) {
            guard let heat else { return }
            // The counters deduplicate all rows within one projection.
            lock.withLock { heat.record(routes.map(Int.init)) }
        }

        private static func expert(_ weights: [MLXArray]) -> Expert {
            func packed(_ i: Int) -> Packed {
                Packed(weight: weights[i], scales: weights[i + 1], biases: weights[i + 2])
            }
            return Expert(gate: packed(0), up: packed(3), down: packed(6))
        }

        // A decode or verification step can need more distinct experts than fit.
        // Keep all its hits and admit as many misses as possible. Remaining misses
        // stay transient. A full set of hits can go straight to compact projection.
        private func admission(_ ids: [Int]) -> [Int] {
            guard capacity > 0 else { return [] }
            guard ids.count > capacity else { return ids }
            let resident = ids.filter { bank?.slots[$0] != nil }
            guard resident.count < capacity else { return [] }
            var room = capacity - resident.count
            var cold = ids.filter { bank?.slots[$0] == nil }
            if let hot = heat?.protectedIDs(capacity: capacity), !hot.isEmpty {
                // The compact projection lets us leave hot, unrouted rows in place.
                let routed = Set(ids)
                for id in hot where bank?.slots[id] != nil && !routed.contains(id) { room -= 1 }
                guard room > 0 else { return [] }
                cold = cold.filter { hot.contains($0) } + cold.filter { !hot.contains($0) }
            }
            return resident + Array(cold.prefix(room))
        }

        // Seed only a cold fixed bank. Compact prefill still visits every row in
        // its original order and borrows these rows instead of rereading them.
        func seed(_ routes: [Int32], projections: [Projection]) {
            lock.withLock {
                guard bank == nil, capacity > 0 else { return }
                var demand = [Int: (count: Int, last: Int)]()
                for (position, route) in routes.enumerated() {
                    let id = Int(route)
                    demand[id] = ((demand[id]?.count ?? 0) + 1, position)
                }
                let ranked = demand.sorted {
                    $0.value.count == $1.value.count
                        ? $0.value.last > $1.value.last : $0.value.count > $1.value.count
                }
                let ids = ranked.prefix(capacity).reversed().map(\.key)
                guard !ids.isEmpty else { return }
                let tensors = projections.flatMap { [$0.weight, $0.scales, $0.biases] }
                let loaded = ExpertBank(
                    capacity: capacity,
                    planes: tensors.map { .init(shape: $0.shape, dtype: $0.dtype) })
                let selected = loaded.select(ids, group: 3, workers: 12) { id, first, rows in
                    for (i, row) in rows.enumerated() { tensors[first + i].fill(id, into: row) }
                }
                seeded += selected.loaded
                bank = loaded
            }
        }

        func projectBank(
            _ ids: [Int], fill: Bool, lean: Bool, projections: [Projection],
            direct: (Expert, [Int32]) -> MLXArray, compact: ([Expert]) -> MLXArray,
            reader: Reader
        ) -> MLXArray {
            lock.withLock {
                let admitted = fill ? admission(ids) : []
                var inserted = 0
                if !admitted.isEmpty {
                    // A hit changes only recency. Keep every lazy reader alive
                    // until the next write or a bounded drain of the graph.
                    let hit =
                        admitted.count == ids.count && bank?.capacity == capacity
                        && admitted.allSatisfy { bank?.slots[$0] != nil }
                    if hit { hitBlocks += 1 }
                    if !lean || !hit || pending.count >= 8 {
                        if !pending.isEmpty { drains += 1 }
                        eval(pending)
                        pending.removeAll(keepingCapacity: true)
                    }
                    let tensors = projections.flatMap { [$0.weight, $0.scales, $0.biases] }
                    if bank == nil {
                        bank = ExpertBank(
                            capacity: capacity,
                            planes: tensors.map { .init(shape: $0.shape, dtype: $0.dtype) })
                    } else if bank!.capacity != capacity {
                        // Grow only when a request needs the room again.
                        bank = bank!.resized(to: capacity, heat: heat)
                    }
                    let bank = bank!
                    if tensors[0].mapping != nil && !(lean && hit) {
                        let cold = admitted.filter { bank.slots[$0] == nil }
                        DispatchQueue.concurrentPerform(iterations: tensors.count) { i in
                            tensors[i].advise(cold)
                        }
                    }
                    let selection = bank.select(admitted, heat: heat, group: 3) { id, first, rows in
                        for (i, row) in rows.enumerated() { tensors[first + i].fill(id, into: row) }
                    }
                    inserted = selection.loaded
                    if admitted.count == ids.count {
                        hits += ids.count - inserted
                        misses += inserted
                        let output = direct(
                            Self.expert(bank.weights), selection.rows.map(Int32.init))
                        pending.append(output)
                        return output
                    }
                }

                // Let the last group run while this one loads. Reassemble the original
                // expert order and count newly admitted rows as misses exactly once.
                if pending.count > 1 { eval(pending.removeFirst()) }
                let resident = ids.map { bank?.slots[$0] }
                let cold = ids.indices.compactMap { resident[$0] == nil ? ids[$0] : nil }
                hits += ids.count - cold.count - inserted
                misses += cold.count + inserted
                let output: MLXArray
                if fill, let bank, !cold.isEmpty, cold.count <= 16,
                    bank.capacity + cold.count == ids.count
                {
                    // Append the misses once per plane, avoiding nine slices per hit.
                    // Keep router order by remapping IDs instead of moving resident rows.
                    let extra = reader.overflow(cold, projections: projections)
                    let weights = zip(bank.weights, extra).map { concatenated([$0, $1]) }
                    var next = bank.capacity
                    let rows = resident.map { row -> Int32 in
                        if let row { return Int32(row) }
                        defer { next += 1 }
                        return Int32(next)
                    }
                    output = direct(Self.expert(weights), rows)
                } else {
                    let mapped = projections[0].weight.mapping != nil
                    var loaded = reader.load(cold, projections: projections).makeIterator()
                    output = compact(
                        resident.map { row in
                            guard let row, let bank else { return loaded.next()! }
                            return Self.expert(
                                bank.weights.map {
                                    mapped ? $0[row].view(dtype: .uint8).flattened() : $0[row]
                                })
                        })
                }
                if bank != nil { pending.append(output) }
                return output
            }
        }

        func experts(for ids: [Int], retain: Bool, load: ([Int]) -> [Expert])
            -> [Expert]
        {
            lock.withLock {
                let needed = heat == nil ? Set<Int>() : Set(ids)
                // Keep hits alive even when inserting an earlier miss evicts them.
                let hits = ids.map { entries[$0] }
                let misses = ids.indices.compactMap { hits[$0] == nil ? ids[$0] : nil }
                self.hits += ids.count - misses.count
                self.misses += misses.count
                var loaded = load(misses).makeIterator()
                return ids.indices.map { i in
                    let id = ids[i]
                    let value = hits[i] ?? loaded.next()!
                    if retain && capacity > 0 {
                        order.removeAll { $0 == id }
                        if order.count == capacity {
                            // An oversize union is served from the snapshots above.
                            let index =
                                ExpertHeat.victim(
                                    order, needed: needed,
                                    preferred: heat?.protectedIDs(capacity: capacity)) ?? 0
                            entries.removeValue(forKey: order.remove(at: index))
                        }
                        order.append(id)
                        entries[id] = value
                    }
                    return value
                }
            }
        }

        func adjust(to pressure: ExpertPressure) {
            lock.withLock {
                self.pressure = pressure
                applyPressure()
            }
        }

        private func applyPressure() {
            switch pressure {
            case .normal: capacity = maximum
            case .warning: capacity = maximum / 2
            case .critical: capacity = 0
            }
            // Pending GPU consumers retain the old views independently.
            if capacity == 0 {
                bank = nil
            } else if let bank, bank.capacity > capacity {
                self.bank = bank.resized(to: capacity, heat: heat)
            }
            // Rank for the new capacity so the trimmed cache keeps its hottest experts.
            let preferred = heat?.protectedIDs(capacity: capacity)
            while order.count > capacity {
                let index = ExpertHeat.victim(order, needed: [], preferred: preferred)!
                entries.removeValue(forKey: order.remove(at: index))
            }
        }
    }

    var slotLimit: Int { cache.limit }
    var statistics: (hits: Int, misses: Int, cached: Int) { cache.statistics }

    func adjustCache(to pressure: ExpertPressure) {
        cache.adjust(to: pressure)
    }

    private init(
        reader: Reader, gate: Projection, up: Projection, down: Projection, limit: Float,
        maximum: Int, prefill: DeepseekV41Model.StreamingPrefill,
        options: DeepseekV41Model.ExpertOptions, expertCount: Int, layer: Int,
        allocation: DeepseekV41Allocation?
    ) {
        self.allocation = allocation
        self.layer = layer
        persistent = options.persistent
        leanDecode = options.leanDecode
        overlapShared = options.overlapShared
        shareEngramInputs = options.shareEngramInputs
        seedPrompt = options.seedPrompt && options.persistent && !options.adaptive
        self.prefill = prefill
        self.reader = reader
        self.gate = gate
        self.up = up
        self.down = down
        self.limit = limit
        self.cache = ExpertCache(
            maximum: allocation == nil ? maximum : 0,
            heat: options.frequency ? ExpertHeat(expertCount: expertCount) : nil)
    }

    static func load(
        _ args: DeepseekV41Configuration, directory: URL, cacheBytes: Int,
        prefill: DeepseekV41Model.StreamingPrefill = .serial, mapped: Bool = false,
        options: DeepseekV41Model.ExpertOptions = .init()
    ) throws -> [DeepseekV41StreamedExperts] {
        #if !os(macOS)
        guard !mapped else { throw DeepseekV41Error("Read-only expert mappings require macOS") }
        #endif
        guard let layout = args.omlx, cacheBytes >= 0,
            [args.hiddenSize, args.moeIntermediateSize, args.nRoutedExperts, args.numHiddenLayers]
                .allSatisfy({ (1 ... 65536).contains($0) })
        else {
            throw DeepseekV41Error(
                "Streaming requires an oMLX checkpoint and a nonnegative cache budget")
        }

        struct Index: Decodable { let weight_map: [String: String] }
        let url = directory.appendingPathComponent("model.safetensors.index.json")
        let files = try JSONDecoder().decode(Index.self, from: Data(contentsOf: url)).weight_map
        let reader = Reader()
        var shards = [String: Shard]()
        func tensor(_ key: String, _ shape: [Int], _ dtype: DType) throws -> Tensor {
            guard let file = files[key], file == (file as NSString).lastPathComponent,
                file.hasSuffix(".safetensors")
            else { throw DeepseekV41Error("Missing or invalid shard for \(key)") }
            let shard =
                try shards[file]
                ?? Shard(
                    directory.appendingPathComponent(file), prefill: prefill, mapped: mapped,
                    uncached: options.uncached)
            shards[file] = shard
            return try Tensor(shard, key: key, shape: shape, dtype: dtype)
        }
        let layouts = try (0 ..< args.numHiddenLayers).map { layer in
            func projection(_ name: String, _ input: Int, _ output: Int) throws -> Projection {
                let path = "language_model.layers.\(layer).ffn.experts." + name
                guard let q = layout.quantizedModules[path], q.mode == .affine,
                    q.bits == 2 || q.bits == 3, q.groupSize == 64, input.isMultiple(of: 64)
                else {
                    throw DeepseekV41Error(
                        "Expected 2- or 3-bit group-64 affine experts at \(path)")
                }
                let shape = [args.nRoutedExperts, output]
                return try Projection(
                    bits: q.bits,
                    weight: tensor(path + ".weight", shape + [input * q.bits / 32], .uint32),
                    scales: tensor(path + ".scales", shape + [input / 64], .bfloat16),
                    biases: tensor(path + ".biases", shape + [input / 64], .bfloat16))
            }
            let h = args.hiddenSize
            let width = args.moeIntermediateSize
            let gate = try projection("w1", h, width)
            let up = try projection("w3", h, width)
            let down = try projection("w2", width, h)
            return (gate, up, down, gate.bytes + up.bytes + down.bytes)
        }
        // Adaptive grants move slots between layers. Charge every movable slot
        // at the largest validated row size so redistributing cannot overcommit.
        let peak = layouts.map { $0.3 }.max() ?? 1
        let allocation =
            options.adaptive
            ? DeepseekV41Allocation(
                layerCount: args.numHiddenLayers, expertCount: args.nRoutedExperts,
                equal: min(args.nRoutedExperts, cacheBytes / args.numHiddenLayers / peak),
                topK: args.numExpertsPerTok)
            : nil
        let layers = try layouts.enumerated().map { layer, layout in
            let (gate, up, down, rowBytes) = layout
            let maximum = min(args.nRoutedExperts, cacheBytes / args.numHiddenLayers / rowBytes)
            let largest = options.adaptive ? args.nRoutedExperts : maximum
            guard !options.persistent || largest <= Int(Int32.max) / (rowBytes / 4) else {
                throw DeepseekV41Error("Expert bank exceeds MLX dimension limit")
            }
            return DeepseekV41StreamedExperts(
                reader: reader, gate: gate, up: up, down: down, limit: args.swigluLimit,
                maximum: maximum, prefill: prefill, options: options,
                expertCount: args.nRoutedExperts, layer: layer,
                allocation: allocation)
        }
        if cacheBytes > 0 {
            // The handler owns only the caches, never the reader.
            let caches = layers.map { $0.cache }
            reader.monitor = ExpertPressureMonitor { level in
                for cache in caches {
                    cache.adjust(to: level)
                    // Return each old bank before the next layer copies its experts.
                    if level != .normal { Memory.clearCache() }
                }
            }
        }
        return layers
    }

    func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray, batchRows: Int = 1
    ) -> MLXArray {
        // argPartition produces unsigned IDs. Avoid a GPU cast before readback.
        let routes =
            leanDecode && indices.dtype == .uint32
            ? indices.asArray(UInt32.self).map { Int32(bitPattern: $0) }
            : indices.asArray(Int32.self)
        let k = indices.dim(1)
        let decode = x.dim(0) == batchRows
        if decode { cache.recordDecode(routes) }
        if let allocation {
            if decode {
                cache.activate(allocation.grant(layer))
            } else {
                allocation.observe(layer, routes: routes, rows: batchRows)
            }
        }
        // Decode directly. For prefill, group all uses of each expert so it is read
        // once even when the cache is too small to hold a layer.
        let mode = prefill.mode(for: x.dim(0))
        // Sorted IDs let MLX switch from vector to matrix products. Even with the
        // same routes, that changes quantized accumulation and subsequent routing.
        let sorted = mode == .fast
        let window = mode == .serial ? 32 : 64
        // Keep the experts of decode steps and of short blocks that check drafts. A
        // prompt would replace them.
        let fill = mode == .serial && x.dim(0) <= 8 * batchRows
        if seedPrompt && !fill {
            cache.seed(routes, projections: [gate, up, down])
        }
        if routes.count <= window {
            return projectRoutes(x, routes, weights, fill: fill).sum(axis: -2)
        }
        let metal = mode != .serial && k == 6 && DeepseekV41Metal.canRound(x)
        let order = routes.indices.sorted { routes[$0] < routes[$1] }
        var inverse = Array(repeating: Int32(0), count: order.count)
        var results = [MLXArray]()
        var start = 0
        let flatWeights = weights.flattened()
        while start < order.count {
            var end = start
            var distinct = 0
            while end < order.count {
                if end == start || routes[order[end]] != routes[order[end - 1]] {
                    if distinct == window { break }
                    distinct += 1
                }
                inverse[order[end]] = Int32(end)
                end += 1
            }
            let group = order[start ..< end]
            let inputs = x[MLXArray(group.map { Int32($0 / k) })]
            let scores = flatWeights[MLXArray(group.map { Int32($0) })].reshaped(-1, 1)
            // Each input row now has one expert, and the remapped IDs are nondecreasing.
            // A long prefill scans experts in ID order. Reuse hits without
            // replacing the decode working set with the tail of that scan.
            let output = projectRoutes(
                inputs, group.map { routes[$0] }, scores,
                sorted: sorted, metal: metal, retain: mode == .serial, fill: fill)
            // Load the next group while MLX evaluates this one. Wait before submitting
            // another so that at most one previous group's packed tensors stay in flight.
            if let previous = results.last { eval(previous) }
            if end < order.count {
                asyncEval(output)
            } else {
                eval(output)
            }
            results.append(output)
            start = end
        }
        let rows = concatenated(results)
        let permutation = MLXArray(inverse)
        if metal {
            return DeepseekV41Metal.sum(rows, inverse: permutation, k: k)
        }
        return rows[permutation].reshaped(x.dim(0), k, x.dim(-1)).sum(axis: -2)
    }

    private func projectRoutes(
        _ x: MLXArray, _ routes: [Int32], _ weights: MLXArray, sorted: Bool = false,
        metal: Bool = false, retain: Bool = true, fill: Bool
    ) -> MLXArray {
        var slots = [Int: Int32]()
        var unique = [Int]()
        let local = routes.map { id -> Int32 in
            if let slot = slots[Int(id)] { return slot }
            let slot = Int32(unique.count)
            slots[Int(id)] = slot
            unique.append(Int(id))
            return slot
        }
        let projections = [gate, up, down]
        func load(_ ids: [Int]) -> [Expert] {
            reader.load(ids, projections: projections)
        }
        func compact(_ experts: [Expert]) -> MLXArray {
            run(x, weights, ids: MLXArray(local, weights.shape), sorted: sorted, metal: metal) {
                key, part in
                stackedProjection(experts, key, part)
            }
        }
        if persistent {
            return cache.projectBank(
                unique, fill: fill, lean: leanDecode, projections: projections,
                direct: { bank, rows in
                    let ids = MLXArray(local.map { rows[Int($0)] }, weights.shape)
                    return run(x, weights, ids: ids, sorted: false, metal: false) { key, _ in
                        bank[keyPath: key]
                    }
                }, compact: compact, reader: reader)
        }
        return compact(cache.experts(for: unique, retain: retain, load: load))
    }

    private func stackedProjection(
        _ experts: [Expert], _ key: KeyPath<Expert, Packed>, _ projection: Projection
    ) -> Packed {
        let group = experts.map { $0[keyPath: key] }
        func batch(_ path: KeyPath<Packed, MLXArray>, _ tensor: Tensor) -> MLXArray {
            let values = group.map { $0[keyPath: path] }
            if tensor.mapping == nil { return stacked(values) }
            // Only reinterpret after copying the misaligned byte slices to a dense batch.
            let bytes =
                values.count == 1
                ? concatenated([values[0], MLXArray.zeros([4], dtype: .uint8)])[
                    ..<tensor.stride] : stacked(values)
            return bytes.view(dtype: tensor.dtype).reshaped([values.count] + tensor.shape)
        }
        return Packed(
            weight: batch(\.weight, projection.weight), scales: batch(\.scales, projection.scales),
            biases: batch(\.biases, projection.biases))
    }

    private func run(
        _ x: MLXArray, _ weights: MLXArray, ids: MLXArray, sorted: Bool, metal: Bool,
        packed: (KeyPath<Expert, Packed>, Projection) -> Packed
    ) -> MLXArray {
        func project(_ input: MLXArray, _ key: KeyPath<Expert, Packed>, _ projection: Projection)
            -> MLXArray
        {
            let tensors = packed(key, projection)
            return MLX.gatherQuantizedMM(
                input, tensors.weight, scales: tensors.scales, biases: tensors.biases,
                rhsIndices: ids,
                transpose: true, groupSize: 64, bits: projection.bits, sortedIndices: sorted)
        }
        let input = MLX.expandedDimensions(x, axes: [-2, -3])
        let gate = project(input, \.gate, self.gate)
        let up = project(input, \.up, self.up)
        let activation: MLXArray
        if metal && weights.dtype == .float32 && DeepseekV41Metal.canRound(gate) {
            activation = DeepseekV41Metal.weighted(gate, up: up, scores: weights, limit: limit)
        } else {
            let hidden = clampedSwiGLU(gate, up, limit: limit)
            let weighted = hidden * weights[.ellipsis, .newAxis, .newAxis]
            activation = deepseekV41RoundFP8(weighted.asType(x.dtype))
        }
        let down = project(activation, \.down, self.down).squeezed(axis: -2)
        return metal ? down : down.asType(.float32)
    }
}
