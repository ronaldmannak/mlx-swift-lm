// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Each entry owns its packed bytes. Lazy GPU graphs keep evicted entries alive.
final class DeepseekV41StreamedExperts {
    private struct Shard {
        let file: FileHandle
        let data: Data
        let start: Int
        let header: [String: Any]

        init(_ url: URL, prefill: DeepseekV41Model.StreamingPrefill) throws {
            let info = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard info.isRegularFile == true, info.isSymbolicLink != true else {
                throw DeepseekV41Error("Invalid expert shard")
            }
            file = try FileHandle(forReadingFrom: url)
            #if canImport(Darwin)
            if prefill != .serial {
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
            self.data = data
            self.header = header
            start = 8 + Int(size)
        }
    }

    private struct Tensor {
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
        private let maximum: Int
        private var capacity: Int
        private var entries = [Int: Expert]()
        private var order = [Int]()
        private var hits = 0
        private var misses = 0

        init(maximum: Int) {
            self.maximum = maximum
            self.capacity = maximum
        }

        var statistics: (hits: Int, misses: Int, cached: Int) {
            lock.withLock { (hits, misses, entries.count) }
        }

        func experts(for ids: [Int], retain: Bool, load: ([Int]) -> [Expert]) -> [Expert] {
            lock.withLock {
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
                            entries.removeValue(forKey: order.removeFirst())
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
                switch pressure {
                case .normal: capacity = maximum
                case .warning: capacity = maximum / 2
                case .critical: capacity = 0
                }
                let count = max(0, order.count - capacity)
                for id in order.prefix(count) { entries.removeValue(forKey: id) }
                order.removeFirst(count)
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

    var statistics: (hits: Int, misses: Int, cached: Int) { cache.statistics }

    func adjustCache(to pressure: Pressure) {
        cache.adjust(to: pressure)
    }

    private init(
        reader: Reader, gate: Projection, up: Projection, down: Projection, limit: Float,
        budget: Int, prefill: DeepseekV41Model.StreamingPrefill
    ) {
        self.prefill = prefill
        self.reader = reader
        self.gate = gate
        self.up = up
        self.down = down
        self.limit = limit
        self.cache = ExpertCache(maximum: budget / (gate.bytes + up.bytes + down.bytes))
    }

    static func load(
        _ args: DeepseekV41Configuration, directory: URL, cacheBytes: Int,
        prefill: DeepseekV41Model.StreamingPrefill = .serial
    ) throws -> [DeepseekV41StreamedExperts] {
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
                ?? Shard(directory.appendingPathComponent(file), prefill: prefill)
            shards[file] = shard
            return try Tensor(shard, key: key, shape: shape, dtype: dtype)
        }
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
            return try DeepseekV41StreamedExperts(
                reader: reader, gate: projection("w1", h, width), up: projection("w3", h, width),
                down: projection("w2", width, h), limit: args.swigluLimit,
                budget: cacheBytes / args.numHiddenLayers, prefill: prefill)
        }
        #if canImport(Darwin)
        if cacheBytes > 0 { reader.monitor = PressureMonitor(layers.map { $0.cache }) }
        #endif
        return layers
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray) -> MLXArray {
        let routes = indices.asArray(Int32.self)
        let k = indices.dim(1)
        // Decode directly. For prefill, group all uses of each expert so it is read
        // once even when the cache is too small to hold a layer.
        let mode = prefill.mode(for: x.dim(0))
        // Sorted IDs let MLX switch from vector to matrix products. Even with the
        // same routes, that changes quantized accumulation and subsequent routing.
        let sorted = mode == .fast
        let window = mode == .serial ? 32 : 64
        if routes.count <= window {
            return projectRoutes(x, routes, weights).sum(axis: -2)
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
        metal: Bool = false, retain: Bool = true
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
        let experts = cache.experts(for: unique, retain: retain) {
            reader.load($0, projections: [gate, up, down])
        }
        let ids = MLXArray(local, weights.shape)
        func project(_ input: MLXArray, _ key: KeyPath<Expert, Packed>) -> MLXArray {
            let group = experts.map { $0[keyPath: key] }
            return MLX.gatherQuantizedMM(
                input, stacked(group.map(\.weight)), scales: stacked(group.map(\.scales)),
                biases: stacked(group.map(\.biases)), rhsIndices: ids,
                transpose: true, groupSize: 64, bits: 2, sortedIndices: sorted)
        }
        let input = MLX.expandedDimensions(x, axes: [-2, -3])
        let gate = project(input, \.gate)
        let up = project(input, \.up)
        let activation: MLXArray
        if metal && weights.dtype == .float32 && DeepseekV41Metal.canRound(gate) {
            activation = DeepseekV41Metal.weighted(gate, up: up, scores: weights, limit: limit)
        } else {
            let hidden = clampedSwiGLU(gate, up, limit: limit)
            let weighted = hidden * weights[.ellipsis, .newAxis, .newAxis]
            activation = deepseekV41RoundFP8(weighted.asType(x.dtype))
        }
        let down = project(activation, \.down).squeezed(axis: -2)
        return metal ? down : down.asType(.float32)
    }
}
