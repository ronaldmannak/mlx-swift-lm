// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// File-backed storage for stacked affine Qwen 4 experts. Partial caches
/// tile large prompts. A complete bank serves both prompts and decode.
package struct Qwen4ExpertPages {
    let layers: [Layer]
    let byteCount: Int
    private let cache: AdaptiveCache?
    package var cacheStatistics: [String: Int]? { cache?.statistics }
    package let namespaces: [String]

    static func invalid(_ detail: String) -> ModelFactoryError {
        .invalidConfiguration("Qwen 4 expert pages: \(detail)")
    }

    package enum DecodeMode {
        case mapped, staged, persistent
        case adaptive(budget: Int)
    }

    package init(
        directory: URL, configuration: Qwen4ExpConfiguration,
        quantization: BaseConfiguration.PerLayerQuantization, decode: DecodeMode = .mapped,
        retainPrefill: Bool = true, lookup: LookupMode = .cpu
    ) throws {
        let text = configuration.text
        guard text.hiddenLayers == 40, text.numExperts == 256, text.hiddenSize == 2048,
            text.moeIntermediateSize == 512, text.numExpertsPerTok == 8
        else { throw Self.invalid("expected the 35B A3B layout") }

        var tensors = [String: Tensor]()
        for url in try safetensorWeightURLs(in: directory) {
            guard let shard = try Shard.open(url) else { continue }
            for (name, spec) in shard.header {
                guard tensors[name] == nil else { throw Self.invalid("duplicate \(name)") }
                tensors[name] = Tensor(shard: shard, spec: spec)
            }
        }
        byteCount = tensors.values.reduce(0) { $0 + $1.spec.count }
        var prefixes = [String]()
        var result = [Layer]()
        let pool: DecodePool?
        switch decode {
        case .mapped:
            pool = nil
            cache = nil
        case .staged:
            pool = DecodePool()
            cache = nil
        case .persistent:
            pool = DecodePool(persistent: true)
            cache = nil
        case .adaptive(let budget):
            guard budget >= 0 else { throw Self.invalid("negative expert cache budget") }
            pool = DecodePool(persistent: true)
            cache = AdaptiveCache(budget: budget, retainPrefill: retainPrefill, lookup: lookup)
        }
        for layer in 0 ..< text.hiddenLayers {
            let suffix = "layers.\(layer).mlp.switch_mlp."
            guard
                let prefix = ["model.", "language_model.model.", "model.language_model."]
                    .map({ $0 + suffix }).first(where: { tensors[$0 + "gate_proj.weight"] != nil })
            else { throw Self.invalid("missing layer \(layer)") }
            prefixes.append(String(prefix.dropLast()))
            func projection(_ name: String, input: Int, output: Int) throws -> Projection {
                let path = prefix + name
                guard let q = quantization.quantization(layer: path),
                    q.mode == .affine, q.bits == 4, q.groupSize == 64
                else { throw Self.invalid("expected 4-bit affine groups of 64 at \(path)") }
                func take(_ part: String, _ type: String, _ width: Int) throws -> Tensor {
                    let key = path + "." + part
                    guard let t = tensors.removeValue(forKey: key),
                        t.spec.shape == [text.numExperts, output, width], t.spec.dtype == type,
                        t.spec.count == text.numExperts * output * width * (type == "U32" ? 4 : 2)
                    else { throw Self.invalid("invalid tensor \(key)") }
                    return t
                }
                return try Projection(
                    weight: take("weight", "U32", input / 8),
                    scales: take("scales", "BF16", input / 64),
                    biases: take("biases", "BF16", input / 64))
            }
            result.append(
                try Layer(
                    gate: projection("gate_proj", input: 2048, output: 512),
                    up: projection("up_proj", input: 2048, output: 512),
                    down: projection("down_proj", input: 512, output: 2048), pool: pool,
                    cache: cache, layer: layer))
        }
        guard tensors.isEmpty else { throw Self.invalid("unexpected routed weights") }
        layers = result
        namespaces = prefixes
    }

    struct Spec {
        let shape: [Int]
        let dtype: String
        let offset: Int
        let count: Int
    }

    /// The last MLX buffer keeps this read-only mapping alive through GPU completion.
    final class Shard: @unchecked Sendable {
        let header: [String: Spec]
        let file: FileHandle
        private let base: UnsafeMutableRawPointer
        private let size: Int
        private let page = Int(getpagesize())

        private init(file: FileHandle, size: Int, header: [String: Spec]) throws {
            guard let address = mmap(nil, size, PROT_READ, MAP_SHARED, file.fileDescriptor, 0),
                address != MAP_FAILED
            else { throw invalid("mapping failed") }
            self.file = file
            self.header = header
            self.size = size
            self.base = address
        }

        deinit { munmap(base, size) }

        static func open(_ url: URL) throws -> Shard? {
            try open(url) { name in
                name.contains(".mlp.switch_mlp.") && !name.hasPrefix("mtp.")
                    && !name.hasPrefix("model.mtp.")
            }
        }

        static func open(_ url: URL, matching: (String) -> Bool) throws -> Shard? {
            #if os(macOS)
            let file = try FileHandle(forReadingFrom: url)
            var info = stat()
            var volume = statfs()
            guard fstat(file.fileDescriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                fstatfs(file.fileDescriptor, &volume) == 0, volume.f_flags & UInt32(MNT_LOCAL) != 0,
                let first = try file.read(upToCount: 8), first.count == 8
            else { throw invalid("expected a local shard") }
            let n = first.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian
            guard n > 0, n < 100_000_000, n <= info.st_size - 8,
                let data = try file.read(upToCount: Int(n)), data.count == n,
                let fields = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { throw invalid("bad header") }
            let start = Int(n) + 8
            var header = [String: Spec]()
            for (name, value) in fields where matching(name) {
                guard let entry = value as? [String: Any],
                    let dtype = entry["dtype"] as? String,
                    let shape = entry["shape"] as? [Int], shape.count == 3,
                    let bounds = entry["data_offsets"] as? [Int], bounds.count == 2,
                    bounds[0] >= 0, bounds[1] > bounds[0], bounds[1] <= Int(info.st_size) - start
                else { throw invalid("invalid bounds for \(name)") }
                header[name] = Spec(
                    shape: shape, dtype: dtype, offset: start + bounds[0],
                    count: bounds[1] - bounds[0])
            }
            guard !header.isEmpty else { return nil }
            let ranges = header.values.sorted { $0.offset < $1.offset }
            for (a, b) in zip(ranges, ranges.dropFirst()) where a.offset + a.count > b.offset {
                throw invalid("overlapping tensors")
            }
            _ = fcntl(file.fileDescriptor, F_RDAHEAD, 0)
            return try Shard(file: file, size: Int(info.st_size), header: header)
            #else
            throw invalid("requires macOS")
            #endif
        }

        func copy(at offset: Int, count: Int, to destination: UnsafeMutableRawPointer) {
            precondition(offset >= 0 && count > 0 && count <= size - offset)
            destination.copyMemory(from: base + offset, byteCount: count)
        }

        /// Read through the file cache. Copying from the mapping faults in one page at a time.
        func read(at offset: Int, count: Int, to destination: UnsafeMutableRawPointer) {
            precondition(offset >= 0 && count > 0 && count <= size - offset)
            if !readExpert(file.fileDescriptor, at: offset, count: count, to: destination) {
                copy(at: offset, count: count, to: destination)
            }
        }

        func bytes(at offset: Int, count: Int) -> MLXArray {
            precondition(offset >= 0 && count > 0 && count <= size - offset)
            let skip = offset % page
            let length = (skip + count + page - 1) / page * page
            let array = MLXArray(rawPointer: base + (offset - skip), [length], dtype: .uint8) {
                [self] in withExtendedLifetime(self) {}
            }
            return array[skip ..< skip + count]
        }
    }

    struct Tensor: Sendable {
        let shard: Shard
        let spec: Spec
        var stride: Int { spec.count / spec.shape[0] }
        var dtype: DType { spec.dtype == "U32" ? .uint32 : .bfloat16 }
        var plane: ExpertBank.Plane { .init(shape: Array(spec.shape.dropFirst()), dtype: dtype) }

        func read(_ id: Int, to destination: UnsafeMutableRawPointer) {
            precondition((0 ..< spec.shape[0]).contains(id))
            shard.read(at: spec.offset + id * stride, count: stride, to: destination)
        }

        func advise(_ ids: [Int]) {
            #if os(macOS)
            var ranges = ids.map {
                radvisory(ra_offset: off_t(spec.offset + $0 * stride), ra_count: Int32(stride))
            }
            let fd = shard.file.fileDescriptor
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

        func batch(_ ids: [Int]) -> MLXArray {
            let slices = ids.map { shard.bytes(at: spec.offset + $0 * stride, count: stride) }
            // Offsets can be odd. Force dense storage even when every route agrees.
            let dense =
                slices.count == 1
                ? concatenated([slices[0], MLXArray.zeros([4], dtype: .uint8)])[..<stride]
                : stacked(slices)
            return dense.view(dtype: dtype)
                .reshaped([ids.count, spec.shape[1], spec.shape[2]])
        }
    }

    struct Projection {
        let weight: Tensor
        let scales: Tensor
        let biases: Tensor

        func project(_ input: MLXArray, _ ids: [Int], _ routes: MLXArray, sorted: Bool) -> MLXArray
        {
            MLX.gatherQuantizedMM(
                input, weight.batch(ids), scales: scales.batch(ids), biases: biases.batch(ids),
                rhsIndices: routes, transpose: true, groupSize: 64, bits: 4, sortedIndices: sorted)
        }
    }

    /// One pool per layer when cached, otherwise one per model. The staged path
    /// recycles only after the final MLX release.
    final class DecodePool: @unchecked Sendable {
        private let lock = NSLock()
        private var idle = [Buffer]()
        private let persistent: Bool
        private let decodeLock = NSCondition()
        private var busy = false
        private var bank: ExpertBank?
        private var lookupTable: MLXArray?
        private var complete: [MLXArray]?
        /// Zero keeps no experts between calls.
        let capacity: Int

        init(persistent: Bool = false, slots: Int = 0) {
            self.persistent = persistent
            capacity = slots
        }

        var isFull: Bool { decodeLock.withLock { complete != nil } }

        private static func reader(_ tensors: [Tensor])
            -> @Sendable (
                Int, Int, [UnsafeMutableRawBufferPointer]
            ) -> Void
        {
            { id, first, rows in
                for (i, row) in rows.enumerated() {
                    tensors[first + i].read(id, to: row.baseAddress!)
                }
            }
        }

        /// Publish immutable planes once. Every expert's row equals its router ID.
        func fullWeights(_ tensors: @autoclosure () -> [Tensor]) -> [MLXArray] {
            decodeLock.withLock {
                if let complete { return complete }
                let tensors = tensors()
                precondition(bank == nil && capacity == AdaptiveCache.fullCapacity)
                precondition(tensors.allSatisfy { $0.spec.shape[0] == capacity })
                let storage = ExpertBank(capacity: capacity, planes: tensors.map(\.plane))
                storage.fill(
                    (0 ..< capacity).map { ($0, $0) }, group: 3, read: Self.reader(tensors))
                complete = storage.weights
                return storage.weights
            }
        }

        /// Copy the most recent experts into a new pool. GPU work can keep reading this one.
        func resized(to count: Int) -> DecodePool {
            let pool = DecodePool(persistent: true, slots: count)
            decodeLock.withLock { pool.bank = bank?.resized(to: count) }
            return pool
        }

        private final class Buffer: @unchecked Sendable {
            let base: UnsafeMutableRawPointer
            let capacity: Int

            init(bytes: Int) {
                let page = Int(getpagesize())
                capacity = (bytes + page - 1) / page * page
                base = .allocate(byteCount: capacity, alignment: page)
            }

            deinit { base.deallocate() }
        }

        // Reserve the empty bank through staging so a concurrent decode cannot
        // allocate a second bank for the same grant or read half-written rows.
        func beginPrefill() -> Bool {
            decodeLock.withLock {
                guard !busy, bank == nil, capacity > 0, capacity < AdaptiveCache.fullCapacity
                else { return false }
                busy = true
                return true
            }
        }

        func finishPrefill(_ seed: ExpertBank?) {
            decodeLock.withLock {
                precondition(busy && bank == nil && (seed == nil || seed?.capacity == capacity))
                bank = seed
                busy = false
                decodeLock.broadcast()
            }
        }

        func stage(
            _ tensors: [Tensor], ids: [Int], seed: ExpertBank.PromptSeed? = nil
        ) -> [MLXArray] {
            precondition(!persistent && tensors.count == 9 && !ids.isEmpty)
            var size = 0
            let starts = tensors.map { tensor in
                let offset = size
                size += tensor.stride * ids.count
                return offset
            }
            let cached = lock.withLock { idle.popLast() }
            let buffer = cached.flatMap { $0.capacity >= size ? $0 : nil } ?? Buffer(bytes: size)
            // Each worker owns one route and projection, including scales and biases.
            DispatchQueue.concurrentPerform(iterations: ids.count * 3) { i in
                let row = i / 3
                let first = (i % 3) * 3
                for j in first ..< first + 3 {
                    let target = buffer.base + starts[j] + row * tensors[j].stride
                    tensors[j].read(ids[row], to: target)
                    seed?.copy(ids[row], plane: j, from: target)
                }
            }
            let bytes = MLXArray(rawPointer: buffer.base, [buffer.capacity], dtype: .uint8) {
                [self, buffer] in
                lock.withLock {
                    if idle.count < 2 { idle.append(buffer) }
                }
            }
            return tensors.enumerated().map { i, t in
                bytes[starts[i] ..< starts[i] + t.stride * ids.count]
                    .view(dtype: t.dtype)
                    .reshaped([ids.count, t.spec.shape[1], t.spec.shape[2]])
            }
        }

        func decode(
            _ expanded: MLXArray, indices: MLXArray, tensors: [Tensor], cache: AdaptiveCache? = nil,
            forward: ExpertForward? = nil
        ) -> MLXArray {
            precondition(capacity != AdaptiveCache.fullCapacity)
            cache?.recordDecodeReadback()
            #if MLX_LM_BUFFER_BENCHMARK && canImport(Metal)
            let ids = Qwen4RouteReadback.decode(indices)
            #else
            let ids = indices.asArray(Int32.self).map { Int($0) }
            #endif
            forward?.finish()
            guard persistent else {
                return project(expanded, indices: indices, weights: stage(tensors, ids: ids))
            }
            let routes = indices.dim(-1)
            let groups = expertRowGroups(ids, rows: ids.count / routes, capacity: capacity)
            if groups.count == 1 {
                return decode(
                    expanded, indices: indices, ids: ids, tensors: tensors, cache: cache,
                    forward: forward)
            }
            return concatenated(
                groups.map { rows in
                    decode(
                        expanded[rows], indices: indices[rows],
                        ids: Array(ids[rows.lowerBound * routes ..< rows.upperBound * routes]),
                        tensors: tensors, cache: cache, forward: rows == groups.last ? forward : nil
                    )
                }, axis: 0)
        }

        func releaseBank() {
            decodeLock.withLock {
                precondition(busy)
                busy = false
                decodeLock.broadcast()
            }
        }

        func reserveLookup() -> Bool {
            decodeLock.withLock {
                guard !busy, persistent, capacity > 0, capacity < AdaptiveCache.fullCapacity
                else { return false }
                busy = true
                return true
            }
        }

        func lookupWeights(_ tensors: [Tensor]) -> (
            weights: [MLXArray], table: MLXArray, built: Bool
        ) {
            decodeLock.withLock {
                precondition(busy)
                if bank == nil {
                    bank = ExpertBank(capacity: capacity, planes: tensors.map(\.plane))
                }
                let bank = bank!
                if let lookupTable { return (bank.weights, lookupTable, false) }
                // A missing ID sets bit 8 and gathers row zero, a valid
                // placeholder even when the zero-initialized bank is empty.
                let table = MLXArray(
                    (0 ..< 256).map { id in
                        Int32((id << 9) | (bank.slots[id] ?? 256))
                    })
                lookupTable = table
                return (bank.weights, table, true)
            }
        }

        func commitLookup(_ ids: [Int], tensors: [Tensor]) -> (rows: [Int], loaded: Int) {
            decodeLock.withLock {
                precondition(busy)
                return select(ids, in: bank!, tensors: tensors)
            }
        }

        // Both readers update the same LRU. Recency alone preserves the map.
        private func select(_ ids: [Int], in bank: ExpertBank, tensors: [Tensor]) -> (
            rows: [Int], loaded: Int
        ) {
            let selection = bank.select(ids, group: 3, read: Self.reader(tensors))
            if selection.loaded > 0 { lookupTable = nil }
            return selection
        }

        /// One group of rows. Without a cache it is a single row.
        private func decode(
            _ expanded: MLXArray, indices: MLXArray, ids: [Int], tensors: [Tensor],
            cache: AdaptiveCache?, forward: ExpertForward?
        ) -> MLXArray {
            let (result, hits) = decodeLock.withLock {
                while busy { decodeLock.wait() }
                let rows = capacity > 0 ? capacity : ids.count
                if bank?.capacity != rows {
                    bank = ExpertBank(capacity: rows, planes: tensors.map(\.plane))
                }
                let bank = bank!
                var selection: (rows: [Int], loaded: Int)?
                if capacity > 0 {
                    selection = select(ids, in: bank, tensors: tensors)
                } else {
                    bank.fill(
                        ids.enumerated().map { ($1, $0) }, group: 3, read: Self.reader(tensors))
                }
                let result = project(
                    expanded, indices: indices, weights: bank.weights, rows: selection?.rows)
                // Only the final group can defer completion to its own next route read.
                if let forward {
                    busy = true
                    forward.hold(result, release: releaseBank)
                } else {
                    eval(result)
                }
                return (result, ids.count - (selection?.loaded ?? ids.count))
            }
            // The cache takes this pool's lock while resizing, so never call it with the lock held.
            cache?.record(requests: ids.count, hits: hits)
            return result
        }

        private func project(
            _ expanded: MLXArray, indices: MLXArray, weights: [MLXArray], rows: [Int]? = nil
        )
            -> MLXArray
        {
            let order = rows.map { MLXArray($0.map(Int32.init)) } ?? MLXArray(0 ..< indices.size)
            let slots = order.asType(indices.dtype).reshaped(indices.shape)
            return Self.project(expanded, slots: slots, weights: weights, sorted: false)
                .squeezed(axis: -2)
        }

        static func project(
            _ expanded: MLXArray, slots: MLXArray, weights: [MLXArray], sorted: Bool
        ) -> MLXArray {
            func project(_ x: MLXArray, _ start: Int) -> MLXArray {
                MLX.gatherQuantizedMM(
                    x, weights[start], scales: weights[start + 1], biases: weights[start + 2],
                    rhsIndices: slots, transpose: true, groupSize: 64, bits: 4,
                    sortedIndices: sorted
                )
            }
            let activated = compiledSiluProduct(project(expanded, 0), project(expanded, 3))
            return project(activated, 6)
        }
    }

    /// Select storage once per layer, outside any compiled trace. A pressure event
    /// may replace the cache's bank while this forward is still reading its planes.
    enum Access {
        case resident
        case full([MLXArray])
        case pooled(DecodePool)
        case lookup(LookupStep)
        case retaining(DecodePool)
        case tiled

        var traceInputs: [MLXArray]? {
            switch self {
            case .resident: return []
            case .full(let weights): return weights
            case .pooled, .lookup, .retaining, .tiled: return nil
            }
        }

        static func traced(_ inputs: ArraySlice<MLXArray>) -> Access {
            inputs.isEmpty ? .resident : .full(Array(inputs))
        }
    }

    struct Layer {
        let gate: Projection
        let up: Projection
        let down: Projection
        var pool: DecodePool?
        var cache: AdaptiveCache?
        var layer = 0

        private var tensors: [Tensor] {
            [gate, up, down].flatMap { [$0.weight, $0.scales, $0.biases] }
        }

        func prepareFullBank() throws {
            guard let selected = cache?.pool(for: layer, prefill: true) else { return }
            try Task.checkCancellation()
            _ = selected.fullWeights(tensors)
        }

        private func isDecode(_ x: MLXArray) -> Bool {
            x.size == x.dim(-1) || (x.ndim == 3 && x.dim(1) == 1)
        }

        func access(
            for x: MLXArray, topK: Int, retainPrompt: Bool = true, verification: Bool = false
        ) -> Access {
            guard let pool else { return .tiled }
            let decode = isDecode(x)
            let singleRequest = x.ndim == 3 && x.dim(0) == 1
            let verify = verification && singleRequest && (2 ... 16).contains(x.dim(1))
            let prompt = !verification && !decode && retainPrompt && singleRequest
            let selected =
                cache?.pool(for: layer, prefill: !decode && !verify, retainPrompt: prompt) ?? pool
            guard selected.capacity == AdaptiveCache.fullCapacity else {
                if decode || (verify && selected !== pool) { return .pooled(selected) }
                return selected === pool ? .tiled : .retaining(selected)
            }
            let weights = selected.fullWeights(tensors)
            if decode || verify {
                let count = x.size / x.dim(-1) * topK
                cache?.record(requests: count, hits: count)
            } else {
                cache?.recordFullPrefill()
            }
            return .full(weights)
        }

        func project(
            _ x: MLXArray, indices: MLXArray, forward: ExpertForward? = nil, access: Access? = nil
        ) -> (output: MLXArray, inverseOrder: MLXArray?) {
            let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
            let access = access ?? self.access(for: x, topK: indices.dim(-1))
            if case .lookup(let step) = access {
                return (step.project(expanded, indices: indices, tensors: tensors), nil)
            }
            if case .pooled(let selected) = access {
                if !isDecode(x) {
                    // Treat verifier positions as consecutive decode rows.
                    // Small banks can split the block along this first axis.
                    let count = x.dim(1)
                    let output = selected.decode(
                        expanded.reshaped(count, 1, 1, 1, x.dim(-1)),
                        indices: indices.reshaped(count, 1, indices.dim(-1)),
                        tensors: tensors, cache: cache, forward: forward)
                    return (output.reshaped(1, count, indices.dim(-1), x.dim(-1)), nil)
                }
                return (
                    selected.decode(
                        expanded, indices: indices, tensors: tensors, cache: cache, forward: forward
                    ), nil
                )
            }
            let sorted =
                !(pool != nil && isDecode(x))
                && shouldSortExpertRoutes(routeCount: indices.size, quantized: true)
            let (input, routes, inverse) =
                sorted
                ? gatherSort(x: expanded, indices: indices) : (expanded, indices, MLXArray())
            if case .full(let weights) = access {
                let output = DecodePool.project(
                    input, slots: routes, weights: weights, sorted: sorted)
                return sorted ? (output, inverse) : (output.squeezed(axis: -2), nil)
            }
            let tensors = self.tensors
            let routeIDs: ArraySlice<Int32>
            let seed: ExpertBank.PromptSeed?
            if sorted, case .retaining(let destination) = access, let cache {
                // Read both orders in a single synchronization. Sorted IDs drive
                // tiled I/O, while the original token order determines recency.
                let both = concatenated([routes.flattened(), indices.flattened()])
                    .asArray(Int32.self)
                routeIDs = both.prefix(indices.size)
                if cache.beginPrefill(destination, layer: layer) {
                    seed = ExpertBank.PromptSeed(
                        capacity: destination.capacity, planes: tensors.map(\.plane),
                        experts: gate.weight.spec.shape[0], routes: both.suffix(indices.size))
                } else {
                    seed = nil
                }
            } else {
                routeIDs = routes.asArray(Int32.self)[...]
                seed = nil
            }
            // Return prompt tiles at layer exit. Only selected rows are copied
            // to the decode bank by their staging workers.
            let staging = sorted && pool != nil ? DecodePool() : nil
            var pieces = [MLXArray]()
            var start = 0
            while start < routeIDs.count {
                var slots = [Int: Int32]()
                var ids = [Int]()
                var local = [Int32]()
                // Cap packed storage at 108 MiB. Keep a repeated expert in one tile.
                for id in routeIDs[start...] {
                    let key = Int(id)
                    if slots[key] == nil {
                        if ids.count == 64 { break }
                        slots[key] = Int32(ids.count)
                        ids.append(key)
                    }
                    local.append(slots[key]!)
                }
                let end = start + local.count
                let selected = ids
                DispatchQueue.concurrentPerform(iterations: tensors.count) { i in
                    tensors[i].advise(selected)
                }
                // MLX 0.32.5 GatherQMM chooses the sorted matrix kernel at 16 rows
                // and four rows per resident expert. Match the untiled dispatch even
                // when a small tail tile or a very popular expert changes that ratio.
                let matrix = sorted && routeIDs.count >= max(16, 4 * gate.weight.spec.shape[0])
                var rows = sorted ? input[start ..< end] : input
                let count = local.count
                let pad = matrix ? max(16, 4 * ids.count) - count : 0
                if pad > 0 {
                    rows = concatenated(
                        [rows, MLXArray.zeros([pad, 1, x.dim(-1)], dtype: x.dtype)], axis: 0)
                    local += Array(repeating: Int32(ids.count - 1), count: pad)
                }
                let rhs = MLXArray(local).asType(routes.dtype)
                    .reshaped(sorted ? [local.count] : routes.shape)
                let packed = staging?.stage(tensors, ids: ids, seed: seed)
                func multiply(_ plane: Int, _ projection: Projection, _ x: MLXArray) -> MLXArray {
                    guard let packed else { return projection.project(x, ids, rhs, sorted: matrix) }
                    return MLX.gatherQuantizedMM(
                        x, packed[plane], scales: packed[plane + 1], biases: packed[plane + 2],
                        rhsIndices: rhs, transpose: true, groupSize: 64, bits: 4,
                        sortedIndices: matrix)
                }
                let activated = compiledSiluProduct(multiply(0, gate, rows), multiply(3, up, rows))
                var output = multiply(6, down, activated)
                if pad > 0 { output = output[..<count] }
                if sorted { eval(output) }
                pieces.append(output)
                start = end
            }
            if sorted {
                if let seed, case .retaining(let destination) = access {
                    cache?.finishPrefill(seed, pool: destination, layer: layer)
                }
                return (pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0), inverse)
            }
            return (pieces[0].squeezed(axis: -2), nil)
        }
    }
}
