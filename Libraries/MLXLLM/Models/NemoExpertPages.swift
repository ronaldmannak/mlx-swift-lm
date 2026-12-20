// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLMCommon

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// File-backed, two-projection MXFP4 experts for the Nano and Flash oQ4e checkpoints.
final class NemoExpertPages {
    static func invalid(_ key: String) -> ModelFactoryError {
        .invalidConfiguration("Invalid NemoChonk expert checkpoint: " + key)
    }

    final class Mapping: @unchecked Sendable {
        let address: UnsafeMutableRawPointer
        let count: Int
        let start: Int
        let header: [String: Any]

        // Flash's routed weights exceed the file cache on a 128 GB Mac.
        // Keep the shard open for concurrent, explicit-offset reads into the bank.
        private let reader: FileHandle?

        init(_ url: URL, direct: Bool = false) throws {
            let file = try FileHandle(forReadingFrom: url)
            reader = direct ? file : nil
            defer { if !direct { try? file.close() } }
            var statInfo = stat()
            guard fstat(file.fileDescriptor, &statInfo) == 0, statInfo.st_size > 8,
                let bytes = try file.read(upToCount: 8), bytes.count == 8
            else {
                throw invalid(url.lastPathComponent)
            }
            let length = bytes.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
            guard length < 100_000_000, length <= statInfo.st_size - 8,
                let data = try file.read(upToCount: Int(length)), data.count == Int(length),
                let header = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let ptr = mmap(
                    nil, Int(statInfo.st_size), PROT_READ, MAP_PRIVATE, file.fileDescriptor, 0),
                ptr != MAP_FAILED
            else { throw invalid(url.lastPathComponent) }
            self.header = header
            address = ptr
            count = Int(statInfo.st_size)
            start = 8 + Int(length)
        }
        func copy(to dst: UnsafeMutableRawPointer, offset: Int, bytes: Int) {
            if let reader, pread(reader.fileDescriptor, dst, bytes, off_t(offset)) == bytes {
                return
            }
            // Nano uses the mapped path. It also covers short or interrupted reads.
            dst.copyMemory(from: address + offset, byteCount: bytes)
        }

        deinit { munmap(address, count) }
    }

    struct Tensor: Sendable {
        let mapping: Mapping
        let offset: Int
        let stride: Int
        let dtype: DType
        let shape: [Int]

        init(_ file: Mapping, _ key: String, _ shape: [Int], _ dtype: DType) throws {
            guard let field = file.header[key] as? [String: Any],
                field["dtype"] as? String == (dtype == .uint32 ? "U32" : "U8"),
                field["shape"] as? [Int] == shape,
                let range = field["data_offsets"] as? [Int], range.count == 2,
                range[0] >= 0, range[1] >= range[0], range[1] <= file.count - file.start,
                range[1] - range[0] == shape.reduce(dtype.size, *)
            else { throw invalid(key) }
            mapping = file
            offset = file.start + range[0]
            self.shape = shape
            self.dtype = dtype
            stride = (range[1] - range[0]) / shape[0]
        }

    }

    // A bank remains alive until MLX releases its last lazy view.
    final class Bank: @unchecked Sendable {
        let capacity: Int
        let address: UnsafeMutableRawPointer
        let count: Int
        init(_ capacity: Int, bytes: Int) {
            self.capacity = capacity
            let page = Int(getpagesize())
            count = (capacity * bytes + page - 1) / page * page
            address = .allocate(byteCount: count, alignment: page)
        }
        func views(_ tensors: [Tensor]) -> [MLXArray] {
            // A full Flash layer is 5.58 GiB. A flat UInt8 shape overflows
            // MLX's Int32 dimensions. All four projections are page-aligned.
            var offset = 0
            return tensors.map { t in
                defer { offset += capacity * t.stride }
                return MLXArray(
                    rawPointer: address + offset, [capacity, t.shape[1], t.shape[2]], dtype: t.dtype
                ) { [self] in withExtendedLifetime(self) {} }
            }
        }
        deinit { address.deallocate() }
    }

    struct Slots {
        let capacity: Int
        private var assigned = [Int: Int]()
        private var order = [Int]()
        init(_ capacity: Int) { self.capacity = capacity }

        // Protect the entire union of both rows before replacing a cold entry.
        mutating func select(_ ids: [Int]) -> (rows: [Int], copies: [(Int, Int)]) {
            let needed = Set(ids)
            precondition(needed.count <= capacity)
            var rows = [Int]()
            var copies = [(Int, Int)]()
            for id in ids {
                let slot: Int
                if let existing = assigned[id] {
                    slot = existing
                    order.removeAll { $0 == id }
                } else {
                    if assigned.count < capacity {
                        slot = assigned.count
                    } else {
                        let victim = order.firstIndex { !needed.contains($0) }!
                        slot = assigned.removeValue(forKey: order.remove(at: victim))!
                    }
                    assigned[id] = slot
                    copies.append((id, slot))
                }
                rows.append(slot)
                order.append(id)
            }
            return (rows, copies)
        }
    }

    // Apply pressure changes on the next decode call. The notification thread
    // must never mutate a bank while an MLX command still references it.
    final class Pressure: @unchecked Sendable {
        private let lock = NSLock()
        private var divisor = 1
        #if canImport(Darwin)
        private let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical], queue: .global(qos: .utility))
        init() {
            source.setEventHandler { [weak self] in
                guard let self else { return }
                let events = source.data
                lock.withLock {
                    divisor = events.contains(.critical) ? 0 : events.contains(.warning) ? 2 : 1
                }
            }
            source.activate()
        }
        deinit { source.cancel() }
        #endif
        func adjust(_ budget: Int) -> Int {
            lock.withLock { divisor == 0 ? 0 : budget / divisor }
        }
    }

    final class Layer {
        let pressure: Pressure
        let tensors: [Tensor]
        let prefetch: Bool
        let bytes: Int
        let limit: Float
        let budget: Int
        let layerCount: Int
        let file: NemoExpertFile?
        let lock = NSLock()
        private var bank: Bank?
        private var slots = Slots(0)
        private var packed: [MLXArray] = []
        private var previous: MLXArray?
        private var requests = 0
        private var misses = 0
        private var prefillBytes = 0

        init(
            tensors: [Tensor], budget: Int, layerCount: Int, prefetch: Bool, limit: Float,
            pressure: Pressure, pack: Bool = false
        ) {
            file = pack ? NemoExpertFile(tensors) : nil
            self.layerCount = layerCount
            self.pressure = pressure
            self.tensors = tensors
            bytes = tensors.reduce(0) { $0 + $1.stride }
            self.budget = budget
            self.prefetch = prefetch
            self.limit = limit
        }

        var stats: (Int, Int, Int) { lock.withLock { (requests, misses, bank?.count ?? 0) } }

        var staged: (prefill: Int, decode: Int) {
            lock.withLock { (prefillBytes, misses * bytes) }
        }

        // Bound temporary packed records even if prefill touches every expert.
        private static func copyRows(
            _ count: Int, packed: Bool, body: @Sendable (Int) -> Void
        ) {
            let workers = packed ? min(count, 8) : count
            DispatchQueue.concurrentPerform(iterations: workers) { start in
                for i in stride(from: start, to: count, by: workers) { body(i) }
            }
        }

        private static func copy(
            _ id: Int, to row: Int, storage: Bank, parts: [Tensor], file: NemoExpertFile?
        ) {
            var dst = storage.address
            if let file {
                let buffers = parts.map { t in
                    defer { dst += t.stride * storage.capacity }
                    return UnsafeMutableRawBufferPointer(
                        start: dst + row * t.stride, count: t.stride)
                }
                if file.restore(id, into: buffers) { return }
                dst = storage.address
            }
            for t in parts {
                t.mapping.copy(
                    to: dst + row * t.stride, offset: t.offset + id * t.stride,
                    bytes: t.stride)
                dst += t.stride * storage.capacity
            }
        }

        func project(_ latent: MLXArray, indices: MLXArray, verifying: Bool = false) -> MLXArray {
            func run(_ input: MLXArray, _ weights: [MLXArray], _ routes: MLXArray) -> MLXArray {
                var x = expandedDimensions(input, axes: [-2, -3])
                var idx = routes
                let sorted = routes.size >= 16
                var inverse: MLXArray?
                if sorted { (x, idx, inverse) = gatherSort(x: x, indices: routes) }
                func matmul(_ y: MLXArray, _ start: Int) -> MLXArray {
                    MLX.gatherQuantizedMM(
                        y, weights[start], scales: weights[start + 1],
                        rhsIndices: idx, transpose: true, groupSize: 32, bits: 4, mode: .mxfp4,
                        sortedIndices: sorted)
                }
                x = matmul(squaredReLU(matmul(x, 0), limit: limit), 2)
                if let inverse { x = scatterUnsort(x: x, invOrder: inverse, shape: routes.shape) }
                return x.squeezed(axis: -2)
            }
            // Stage only the union for this prefill layer, outside the decode LRU.
            // Feeding an entire file mapping to Metal can fault unused pages in.
            func transient(_ ids: [Int]) -> MLXArray {
                let unique = Set(ids).sorted()
                var offsets = Array(repeating: Int32(0), count: 512)
                for (slot, id) in unique.enumerated() { offsets[id] = Int32(slot) }
                let routes = MLXArray(ids.map { offsets[$0] }).asType(indices.dtype).reshaped(
                    indices.shape)
                let storage = Bank(unique.count, bytes: bytes)
                let parts = tensors
                let file = self.file
                Self.copyRows(unique.count, packed: file != nil) { row in
                    Self.copy(unique[row], to: row, storage: storage, parts: parts, file: file)
                }
                let output = run(latent, storage.views(parts), routes)
                eval(output)
                return output
            }
            let ids = indices.asArray(Int32.self).map(Int.init)
            let distinct = Set(ids).count
            guard latent.dim(1) == 1 || verifying else {
                lock.withLock { prefillBytes += distinct * bytes }
                return transient(ids)
            }
            return lock.withLock {
                if let previous { eval(previous) }
                let available = max(
                    0, Memory.memoryLimit - Memory.activeMemory - Memory.cacheMemory)
                // Share half of remaining MLX headroom over all routed layers.
                let headroom = max(0, available - (2 << 30)) / (2 * layerCount)
                let target = min(
                    512, min(pressure.adjust(budget), (bank?.count ?? 0) + headroom) / bytes)
                let steps = latent.dim(1)
                let perStep = indices.size / steps
                let splitBlock = verifying && target < distinct && target >= perStep
                guard target >= distinct || splitBlock else {
                    // A verification block can exceed the bank even when one step fits.
                    if verifying, let bank, target >= bank.capacity {
                        requests += distinct
                        misses += distinct
                        return transient(ids)
                    }
                    bank = nil
                    packed = []
                    previous = nil
                    slots = Slots(0)
                    requests += distinct
                    misses += distinct
                    return transient(ids)
                }
                if bank == nil || slots.capacity != target {
                    let allocation = Bank(target, bytes: bytes)
                    packed = allocation.views(tensors)
                    bank = allocation
                    slots = Slots(target)
                }
                func cached(_ input: MLXArray, ids: [Int], count: Int) -> MLXArray {
                    let selection = slots.select(ids)
                    let copies = selection.copies
                    let storage = bank!
                    let parts = tensors
                    requests += count
                    misses += copies.count
                    let file = self.file
                    Self.copyRows(copies.count, packed: file != nil) { index in
                        let (id, row) = copies[index]
                        Self.copy(id, to: row, storage: storage, parts: parts, file: file)
                    }
                    let routes = MLXArray(selection.rows.map(Int32.init)).asType(indices.dtype)
                        .reshaped(input.dim(0), input.dim(1), indices.dim(-1))
                    let out = run(input, packed, routes)
                    previous = out
                    return out
                }
                guard splitBlock else { return cached(latent, ids: ids, count: distinct) }

                // An entire draft can exceed the bank. Keep consecutive positions together
                // and reuse slots across groups without another GPU route readback.
                let width = target / perStep
                let k = indices.dim(-1)
                var outputs = [MLXArray]()
                for start in stride(from: 0, to: steps, by: width) {
                    if start > 0, let previous { eval(previous) }
                    let end = min(steps, start + width)
                    var group = [Int]()
                    for row in 0 ..< latent.dim(0) {
                        let offset = row * steps
                        group.append(
                            contentsOf: ids[((offset + start) * k) ..< ((offset + end) * k)])
                    }
                    outputs.append(
                        cached(
                            latent[0..., start ..< end, 0...], ids: group, count: Set(group).count))
                }
                return concatenated(outputs, axis: 1)
            }
        }
    }

    let layers: [Int: Layer]
    let root: String

    struct Layout {
        let width: Int
        let latent: Int
        let layerCount: Int

        init(width: Int, latent: Int, layerCount: Int) throws {
            switch (width, latent, layerCount) {
            case (4096, 768, 28), (7168, 1536, 36): break
            default: throw invalid("expected Nano or Flash expert dimensions")
            }
            self.width = width
            self.latent = latent
            self.layerCount = layerCount
        }

        var projections: [(String, Int, Int)] {
            [("w1", latent, width), ("w2", width, latent)]
        }
    }

    init(
        directory: URL, args: NemoChonkConfiguration, budget: Int, prefetch: Bool,
        quantization: BaseConfiguration.PerLayerQuantization?, wrapped: Bool,
        packLayers: Set<Int> = []
    ) throws {
        root = wrapped ? "language_model.model.layers" : "model.layers"
        guard args.moe.numExperts == 512, args.moe.numExpertsPerTok == 10, budget >= 0
        else { throw Self.invalid("unsupported routing or cache size") }
        let blocks = args.blocks
        let layout = try Layout(
            width: args.moe.expertHiddenDim, latent: args.moe.expertLatentDim,
            layerCount: blocks.filter { $0.last == "E" }.count)
        let raw = try Data(
            contentsOf: directory.appendingPathComponent("model.safetensors.index.json"))
        struct Index: Decodable { let weight_map: [String: String] }
        let index = try JSONDecoder().decode(Index.self, from: raw).weight_map
        let pressure = Pressure()
        var mapped = [String: Mapping]()
        var layers = [Int: Layer]()
        for (i, block) in blocks.enumerated() where block.last == "E" {
            var tensors = [Tensor]()
            for (part, input, output) in layout.projections {
                let prefix = "\(root).\(i).mlp.switch_mlp.\(part)"
                guard let format = quantization?.quantization(layer: prefix),
                    format.mode == .mxfp4, format.groupSize == 32, format.bits == 4
                else { throw Self.invalid(prefix) }
                for (suffix, divisor, dtype) in [
                    ("weight", 8, DType.uint32), ("scales", 32, DType.uint8),
                ] {
                    let key = prefix + "." + suffix
                    guard let name = index[key], !name.contains("/"), name.hasSuffix(".safetensors")
                    else { throw Self.invalid(key) }
                    if mapped[name] == nil {
                        mapped[name] = try Mapping(
                            directory.appendingPathComponent(name), direct: layout.width == 7168)
                    }
                    tensors.append(
                        try Tensor(mapped[name]!, key, [512, output, input / divisor], dtype))
                }
            }
            layers[i] = Layer(
                tensors: tensors, budget: budget / layout.layerCount, layerCount: layout.layerCount,
                prefetch: prefetch,
                limit: args.squaredReluTanhClampScale, pressure: pressure,
                pack: layout.width == 7168 && packLayers.contains(i))
        }
        self.layers = layers
    }
}
