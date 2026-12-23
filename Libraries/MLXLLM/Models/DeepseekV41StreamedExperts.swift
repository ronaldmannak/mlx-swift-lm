// Copyright © 2026 Apple Inc.

import Cmlx
import Foundation
import MLX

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
            var done = 0
            while done < stride {
                let count = pread(
                    file.fileDescriptor, buffer + done, stride - done, off_t(offset + done))
                if count < 0 && errno == EINTR { continue }
                guard count > 0 else {
                    // Keep the original mapped path available if positional I/O is unavailable.
                    data.copyBytes(
                        to: UnsafeMutableRawBufferPointer(start: buffer, count: stride),
                        from: offset ..< offset + stride)
                    return
                }
                done += count
            }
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
        #if canImport(Darwin)
        var monitor: PressureMonitor?
        #endif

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

    // Keep the nine tensor planes contiguous across cache rows. The projection
    // views and any pending outputs retain the MLX allocation.
    private final class Bank {
        let capacity: Int
        let weights: Expert
        private let owner: MLXArray
        private let tensors: [Tensor]
        private let offsets: [Int]
        private var assigned = [Int: Int]()
        private var order = [Int]()
        var previous: MLXArray?
        var count: Int { order.count }

        convenience init(capacity: Int, projections: [Projection]) {
            self.init(
                capacity: capacity,
                planes: projections.flatMap { [$0.weight, $0.scales, $0.biases] })
        }

        private init(capacity: Int, planes: [Tensor]) {
            self.capacity = capacity
            var bytes = 0
            offsets = planes.map { tensor in
                defer { bytes += capacity * tensor.stride }
                return bytes
            }
            tensors = planes
            let storage = MLXArray.zeros([bytes / 4], dtype: .uint32)
            storage.eval()
            precondition(mlx_array_strides(storage.ctx)![0] == 1 && storage.nbytes == bytes)
            owner = storage
            let views = zip(planes, offsets).map { tensor, offset in
                let start = offset / 4
                return storage[start ..< start + capacity * (tensor.stride / 4)]
                    .view(dtype: tensor.dtype).reshaped([capacity] + tensor.shape)
            }
            func projection(_ i: Int) -> Packed {
                Packed(weight: views[i], scales: views[i + 1], biases: views[i + 2])
            }
            weights = Expert(gate: projection(0), up: projection(3), down: projection(6))
        }

        /// Copy the experts worth keeping into a bank of another size. This bank
        /// stays untouched for GPU work that still reads it.
        func resized(to capacity: Int, heat: ExpertHeat?) -> Bank {
            let bank = Bank(capacity: capacity, planes: tensors)
            var kept = order
            let preferred = heat?.protectedIDs(capacity: capacity)
            while kept.count > capacity {
                kept.remove(at: ExpertHeat.victim(kept, needed: [], preferred: preferred)!)
            }
            let rows = kept.map { assigned[$0]! }
            nonisolated(unsafe) let source = address
            nonisolated(unsafe) let target = bank.address
            let (planes, from, to) = (tensors, offsets, bank.offsets)
            DispatchQueue.concurrentPerform(iterations: rows.count) { slot in
                for i in planes.indices {
                    let stride = planes[i].stride
                    (target + to[i] + slot * stride).copyMemory(
                        from: source + from[i] + rows[slot] * stride, byteCount: stride)
                }
            }
            bank.order = kept
            for (slot, id) in kept.enumerated() { bank.assigned[id] = slot }
            return bank
        }

        private var address: UnsafeMutableRawPointer {
            UnsafeMutableRawPointer(mutating: mlx_array_data_uint32(owner.ctx)!)
        }

        // Larger groups use the ordinary compact projection. Preserve the
        // decoder's rows and match the reader's mapped or typed representation.
        func lookup(_ id: Int) -> Expert? {
            guard let slot = assigned[id] else { return nil }
            let mapped = tensors[0].mapping != nil
            func row(_ x: MLXArray) -> MLXArray {
                let value = x[slot]
                return mapped ? value.view(dtype: .uint8).flattened() : value
            }
            func packed(_ x: Packed) -> Packed {
                Packed(weight: row(x.weight), scales: row(x.scales), biases: row(x.biases))
            }
            return Expert(
                gate: packed(weights.gate), up: packed(weights.up), down: packed(weights.down))
        }

        func select(_ ids: [Int], heat: ExpertHeat?) -> (rows: [Int32], loaded: Int) {
            let needed = Set(ids)
            precondition(ids.count <= capacity && ids.count == needed.count)
            var copies = [(Int, Int)]()
            let rows = ids.map { id -> Int32 in
                defer { order.append(id) }
                if let slot = assigned[id] {
                    order.removeAll { $0 == id }
                    return Int32(slot)
                }
                let slot: Int
                if order.count == capacity {
                    let index = ExpertHeat.victim(
                        order, needed: needed, preferred: heat?.protectedIDs(capacity: capacity))!
                    slot = assigned.removeValue(forKey: order.remove(at: index))!
                } else {
                    slot = order.count
                }
                assigned[id] = slot
                copies.append((id, slot))
                return Int32(slot)
            }
            if !copies.isEmpty { refill(copies) }
            return (rows, copies.count)
        }

        private func refill(_ copies: [(Int, Int)]) {
            let planes = tensors
            let offsets = offsets
            nonisolated(unsafe) let base = address
            if planes[0].mapping != nil {
                let ids = copies.map { $0.0 }
                DispatchQueue.concurrentPerform(iterations: planes.count) { i in
                    planes[i].advise(ids)
                }
            }
            // Each worker owns one projection of one row. Finish all writes
            // before submitting the indexed products.
            DispatchQueue.concurrentPerform(iterations: copies.count * 3) { job in
                let (id, slot) = copies[job / 3]
                let start = (job % 3) * 3
                for i in start ..< start + 3 {
                    let plane = planes[i]
                    let destination = base + offsets[i] + slot * plane.stride
                    if let mapping = plane.mapping {
                        destination.copyMemory(
                            from: mapping.base + plane.start + id * plane.stride,
                            byteCount: plane.stride)
                    } else {
                        plane.read(id, into: destination)
                    }
                }
            }
        }
    }

    private let allocation: DeepseekV41Allocation?
    private let layer: Int
    private let persistent: Bool
    let prefill: DeepseekV41Model.StreamingPrefill

    private let reader: Reader
    private let gate: Projection
    private let up: Projection
    private let down: Projection
    private let limit: Float
    private let cache: ExpertCache

    enum Pressure {
        case normal, warning, critical
    }

    // Entries are immutable. All ownership changes, including trims from the
    // pressure queue, take the same lock as lookups.
    private final class ExpertCache: @unchecked Sendable {
        private let lock = NSLock()
        private var bank: Bank?
        private let heat: ExpertHeat?
        private var maximum: Int
        private var pressure: Pressure = .normal
        private var capacity: Int
        private var entries = [Int: Expert]()
        private var order = [Int]()
        private var hits = 0
        private var misses = 0

        init(maximum: Int, heat: ExpertHeat?) {
            self.heat = heat
            self.maximum = maximum
            self.capacity = maximum
        }

        var statistics: (hits: Int, misses: Int, cached: Int) {
            lock.withLock { (hits, misses, bank?.count ?? entries.count) }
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

        func projectBank(
            _ ids: [Int], decode: Bool, projections: [Projection],
            direct: (Expert, [Int32]) -> MLXArray, compact: ([Expert]) -> MLXArray,
            load: ([Int]) -> [Expert]
        ) -> MLXArray {
            lock.withLock {
                if let previous = bank?.previous { eval(previous) }
                bank?.previous = nil
                let output: MLXArray
                if decode && capacity >= ids.count {
                    if bank == nil {
                        bank = Bank(capacity: capacity, projections: projections)
                    } else if bank!.capacity != capacity {
                        // Grow only when a request needs the room again.
                        bank = bank!.resized(to: capacity, heat: heat)
                    }
                    let selection = bank!.select(ids, heat: heat)
                    hits += ids.count - selection.loaded
                    misses += selection.loaded
                    output = direct(bank!.weights, selection.rows)
                } else {
                    let resident = ids.map { bank?.lookup($0) }
                    let cold = ids.indices.compactMap { resident[$0] == nil ? ids[$0] : nil }
                    hits += ids.count - cold.count
                    misses += cold.count
                    var loaded = load(cold).makeIterator()
                    output = compact(resident.map { $0 ?? loaded.next()! })
                }
                bank?.previous = output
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

        func adjust(to pressure: Pressure) {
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

    #if canImport(Darwin)
    // One source per model. The handler owns only the caches, never the reader.
    private final class PressureMonitor: Sendable {
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical], queue: .global(qos: .utility))

        init(_ caches: [ExpertCache]) {
            source.setEventHandler { [weak self] in
                guard let events = self?.source.data else { return }
                let level: Pressure
                if events.contains(.critical) {
                    level = .critical
                } else if events.contains(.warning) {
                    level = .warning
                } else {
                    level = .normal
                }
                for cache in caches { cache.adjust(to: level) }
                if level != .normal { Memory.clearCache() }
            }
            source.activate()
        }

        deinit { source.cancel() }
    }
    #endif

    var slotLimit: Int { cache.limit }
    var statistics: (hits: Int, misses: Int, cached: Int) { cache.statistics }

    func adjustCache(to pressure: Pressure) {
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
        var allocation: DeepseekV41Allocation?
        let layers = try (0 ..< args.numHiddenLayers).map { layer in
            func projection(_ name: String, _ input: Int, _ output: Int) throws -> Projection {
                let path = "language_model.layers.\(layer).ffn.experts." + name
                guard let q = layout.quantizedModules[path], q.mode == .affine,
                    q.bits == 2, q.groupSize == 64, input.isMultiple(of: 64)
                else { throw DeepseekV41Error("Expected oQ2e group-64 affine experts at \(path)") }
                let shape = [args.nRoutedExperts, output]
                return try Projection(
                    weight: tensor(path + ".weight", shape + [input / 16], .uint32),
                    scales: tensor(path + ".scales", shape + [input / 64], .bfloat16),
                    biases: tensor(path + ".biases", shape + [input / 64], .bfloat16))
            }
            let h = args.hiddenSize
            let width = args.moeIntermediateSize
            let gate = try projection("w1", h, width)
            let up = try projection("w3", h, width)
            let down = try projection("w2", width, h)
            let rowBytes = gate.bytes + up.bytes + down.bytes
            let maximum = min(args.nRoutedExperts, cacheBytes / args.numHiddenLayers / rowBytes)
            if options.adaptive && allocation == nil {
                allocation = DeepseekV41Allocation(
                    layerCount: args.numHiddenLayers, expertCount: args.nRoutedExperts,
                    equal: maximum, topK: args.numExpertsPerTok)
            }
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
        #if canImport(Darwin)
        if cacheBytes > 0 { reader.monitor = PressureMonitor(layers.map { $0.cache }) }
        #endif
        return layers
    }

    func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray, batchRows: Int = 1
    ) -> MLXArray {
        let routes = indices.asArray(Int32.self)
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
        if routes.count <= window {
            return projectRoutes(x, routes, weights, decode: decode).sum(axis: -2)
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
                sorted: sorted, metal: metal, retain: mode == .serial)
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
        metal: Bool = false, retain: Bool = true, decode: Bool = false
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
                unique, decode: decode, projections: projections,
                direct: { bank, rows in
                    let ids = MLXArray(local.map { rows[Int($0)] }, weights.shape)
                    return run(x, weights, ids: ids, sorted: false, metal: false) { key, _ in
                        bank[keyPath: key]
                    }
                }, compact: compact, load: load)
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
                transpose: true, groupSize: 64, bits: 2, sortedIndices: sorted)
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
