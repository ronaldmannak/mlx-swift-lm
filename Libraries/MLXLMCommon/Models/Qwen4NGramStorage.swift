// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#endif

/// Read only the PLE rows selected by the model's hashes. The mapped checkpoint files must
/// remain unchanged for the model's lifetime, including while another process uses them.
final class Qwen4NGramStorage: Sendable {
    let names: Set<String>
    let byteCount: Int

    private let files: [Mapping]
    private let tables: [Table]
    private let sizes: [Int]
    private let starts: [Int]
    private let shardRows: Int?
    private let headDim: Int
    let quantization: BaseConfiguration.Quantization
    private let scaleType: DType
    private let sharedScale: Data?

    private struct Tensor: Sendable {
        let bytes: Data
        let range: Range<Int>
        let shape: [Int]
        let dtype: String

        func matches(rows: Int, columns: Int, type: DType) -> Bool {
            let (count, overflow) = rows.multipliedReportingOverflow(by: columns * type.size)
            return !overflow && shape == [rows, columns] && range.count == count
        }

        func append(row: Int, to output: inout Data) {
            let stride = range.count / shape[0]
            let start = range.lowerBound + row * stride
            output.append(bytes[start ..< start + stride])
        }
    }

    private struct Table: Sendable {
        let weight: Tensor
        let scales: Tensor
        let biases: Tensor
    }

    private init(
        names: Set<String>, byteCount: Int, files: [Mapping], tables: [Table], sizes: [Int],
        starts: [Int], shardRows: Int?, headDim: Int, quantization: BaseConfiguration.Quantization,
        scaleType: DType, sharedScale: Data?
    ) {
        self.names = names
        self.byteCount = byteCount
        self.files = files
        self.tables = tables
        self.sizes = sizes
        self.starts = starts
        self.shardRows = shardRows
        self.headDim = headDim
        self.quantization = quantization
        self.scaleType = scaleType
        self.sharedScale = sharedScale
    }

    private static func invalid(_ reason: String) -> ModelFactoryError {
        .invalidConfiguration("Qwen4 n-gram storage: \(reason)")
    }

    /// Return nil for layouts that must use the ordinary resident loader.
    static func open(
        files: [URL], layerIndex: Int, sizes: [Int], headDim: Int,
        quantization: BaseConfiguration.PerLayerQuantization?
    ) throws -> Qwen4NGramStorage? {
        guard let quantization else { return nil }
        guard !sizes.isEmpty, headDim > 0, headDim <= Int(Int32.max) / sizes.count else {
            throw Qwen4NGramStorage.invalid("invalid head geometry")
        }
        let suffix = "layers.\(layerIndex).ple.ple_embedding.ngram_embedding."
        let prefixes = ["model.", "model.language_model.", "language_model.model."].map {
            $0 + suffix
        }
        func key(_ name: String) -> String? {
            guard let prefix = prefixes.first(where: { name.hasPrefix($0) }) else { return nil }
            let tail = name.dropFirst(prefix.count)
            return tail.hasPrefix("shard_") ? "shards." + tail.dropFirst(6) : String(tail)
        }
        let settings = try ModelCheckpoint(weights: [:], perLayerQuantization: quantization)
            .mapNames(key).perLayerQuantization
        var names = Set<String>()
        var mappings = [Mapping]()
        var tensors = [String: Tensor]()
        var byteCount = 0
        for url in files {
            guard let file = try Mapping.open(url, selecting: key) else { continue }
            mappings.append(file)
            for (raw, tensor) in file.tensors {
                guard let name = key(raw), tensors.updateValue(tensor, forKey: name) == nil else {
                    throw Qwen4NGramStorage.invalid("duplicate tensor \(raw)")
                }
                names.insert(raw)
                let (total, overflow) = byteCount.addingReportingOverflow(tensor.range.count)
                guard !overflow else { throw Qwen4NGramStorage.invalid("oversized tables") }
                byteCount = total
            }
        }
        guard !tensors.isEmpty else { return nil }
        let sharded = tensors.keys.contains { $0.hasPrefix("shards.") }
        let count = tensors.keys.count { $0.hasSuffix(".weight") }
        let paths = (0 ..< count).map { (sharded ? "shards." : "") + String($0) }
        guard let first = paths.first, let weight = tensors[first + ".weight"],
            sharded || count == sizes.count
        else { throw Qwen4NGramStorage.invalid("missing tables") }
        guard let q = settings?.quantization(layer: first), q.mode == .affine,
            [4, 8].contains(q.bits), [32, 64, 128].contains(q.groupSize),
            weight.dtype == "U32"
        else { return nil }
        guard headDim.isMultiple(of: q.groupSize) else {
            throw Qwen4NGramStorage.invalid("invalid group size")
        }
        guard let scales = tensors[first + ".scales"] else {
            throw Qwen4NGramStorage.invalid("missing scales")
        }
        let type: DType
        switch scales.dtype {
        case "BF16": type = .bfloat16
        case "F16": type = .float16
        case "F32": type = .float32
        default: throw Qwen4NGramStorage.invalid("invalid scale type \(scales.dtype)")
        }
        var starts = [Int]()
        var logicalRows = 0
        for size in sizes {
            starts.append(logicalRows)
            guard size > 0, size <= Int(Int32.max), size <= Int.max - logicalRows else {
                throw Qwen4NGramStorage.invalid("invalid table size")
            }
            logicalRows += size
        }
        var sharedScale: Data?
        if let scale = tensors.removeValue(forKey: "weight_scale") {
            guard scale.dtype == scales.dtype, scale.range.count == type.size else {
                throw Qwen4NGramStorage.invalid("incompatible shared n-gram scale")
            }
            sharedScale = scale.bytes.subdata(in: scale.range)
        }
        let rows = weight.shape[0]
        guard tensors.count == count * 3, !sharded || (logicalRows - 1) / rows < count else {
            throw Qwen4NGramStorage.invalid("incorrect table coverage")
        }
        var tables = [Table]()
        for (i, path) in paths.enumerated() {
            guard settings?.quantization(layer: path) == q else { return nil }
            let n = sharded ? rows : sizes[i]
            let groups = headDim / q.groupSize
            guard let w = tensors[path + ".weight"], let s = tensors[path + ".scales"],
                let b = tensors[path + ".biases"], w.dtype == "U32",
                s.dtype == scales.dtype, b.dtype == scales.dtype,
                w.matches(rows: n, columns: headDim * q.bits / 32, type: .uint32),
                s.matches(rows: n, columns: groups, type: type),
                b.matches(rows: n, columns: groups, type: type)
            else { throw Qwen4NGramStorage.invalid("invalid table \(path)") }
            tables.append(Table(weight: w, scales: s, biases: b))
        }
        return Qwen4NGramStorage(
            names: names, byteCount: byteCount, files: mappings, tables: tables, sizes: sizes,
            starts: starts, shardRows: sharded ? rows : nil, headDim: headDim, quantization: q,
            scaleType: type, sharedScale: sharedScale)
    }

    func validateFiles() throws {
        for file in files { try file.validate() }
    }

    private struct Rows: Sendable {
        var weights = Data()
        var scales = Data()
        var biases = Data()
    }

    func lookup(_ hashes: MLXArray) -> MLXArray {
        let ids = hashes.asArray(Int64.self)
        let shape = Array(hashes.shape.dropLast()) + [headDim * sizes.count]
        guard !ids.isEmpty else { return MLXArray.zeros(shape, dtype: scaleType) }
        let workers = min(8, ids.count)
        let lock = NSLock()
        nonisolated(unsafe) var parts = Array(repeating: Rows(), count: workers)
        // Allow independent page faults to overlap. Workers never share MLX arrays.
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
            var part = Rows()
            for i in worker * ids.count / workers ..< (worker + 1) * ids.count / workers {
                let h = i % sizes.count
                let id = max(-sizes[h], min(Int(ids[i]), sizes[h] - 1))
                let local = id < 0 ? sizes[h] + id : id
                let table: Table
                let row: Int
                if let shardRows {
                    let global = starts[h] + local
                    table = tables[global / shardRows]
                    row = global % shardRows
                } else {
                    table = tables[h]
                    row = local
                }
                table.weight.append(row: row, to: &part.weights)
                table.scales.append(row: row, to: &part.scales)
                table.biases.append(row: row, to: &part.biases)
            }
            lock.withLock { parts[worker] = part }
        }
        var rows = Rows()
        for part in parts {
            rows.weights.append(part.weights)
            rows.scales.append(part.scales)
            rows.biases.append(part.biases)
        }
        let groups = headDim / quantization.groupSize
        var scales = MLXArray(rows.scales, [ids.count, groups], dtype: scaleType)
        var biases = MLXArray(rows.biases, [ids.count, groups], dtype: scaleType)
        // Apply the same affine conversion as the resident loader, before dequantization.
        if let sharedScale {
            let scale = MLXArray(sharedScale, [1], dtype: scaleType)
            scales = scales * scale
            biases = biases * scale
        }
        return dequantized(
            MLXArray(rows.weights, [ids.count, headDim * quantization.bits / 32], dtype: .uint32),
            scales: scales, biases: biases,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode
        ).reshaped(shape)
    }

    private struct Mapping: Sendable {
        let url: URL
        let handle: FileHandle
        let tensors: [String: Tensor]
        #if canImport(Darwin)
        let status: stat
        #endif

        static func open(_ url: URL, selecting key: (String) -> String?) throws -> Mapping? {
            #if canImport(Darwin)
            let handle = try FileHandle(forReadingFrom: url)
            let fd = handle.fileDescriptor
            var status = stat()
            var volume = statfs()
            guard fstat(fd, &status) == 0, status.st_mode & S_IFMT == S_IFREG,
                fstatfs(fd, &volume) == 0, volume.f_flags & UInt32(MNT_LOCAL) != 0
            else {
                throw Qwen4NGramStorage.invalid("expected a local file at \(url.lastPathComponent)")
            }
            let size = Int(status.st_size)
            guard let first = try handle.read(upToCount: 8), first.count == 8 else {
                throw Qwen4NGramStorage.invalid("missing header in \(url.lastPathComponent)")
            }
            let length = first.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian
            guard length > 0, length < 100_000_000, length <= size - 8,
                let data = try handle.read(upToCount: Int(length)), data.count == length,
                let header = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { throw Qwen4NGramStorage.invalid("invalid header in \(url.lastPathComponent)") }
            guard header.keys.contains(where: { key($0) != nil }) else { return nil }
            guard let pointer = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0),
                pointer != MAP_FAILED
            else { throw Qwen4NGramStorage.invalid("cannot map \(url.lastPathComponent)") }
            _ = madvise(pointer, size, MADV_RANDOM)
            let bytes = Data(
                bytesNoCopy: pointer, count: size,
                deallocator: .custom { p, n in
                    munmap(p, n)
                })
            let start = Int(length) + 8
            var tensors = [String: Tensor]()
            var ranges = [Range<Int>]()
            for (name, value) in header where name != "__metadata__" {
                guard let item = value as? [String: Any],
                    let offsets = item["data_offsets"] as? [Int], offsets.count == 2,
                    offsets[0] >= 0, offsets[1] >= offsets[0], offsets[1] <= size - start
                else { throw Qwen4NGramStorage.invalid("invalid byte range for \(name)") }
                let range = (start + offsets[0]) ..< (start + offsets[1])
                if !range.isEmpty { ranges.append(range) }
                guard let local = key(name) else { continue }
                guard let shape = item["shape"] as? [Int],
                    local == "weight_scale" ? (shape == [1] || shape.isEmpty) : shape.count == 2,
                    shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }),
                    let dtype = item["dtype"] as? String, !range.isEmpty
                else { throw Qwen4NGramStorage.invalid("invalid matrix \(name)") }
                tensors[name] = Tensor(bytes: bytes, range: range, shape: shape, dtype: dtype)
            }
            ranges.sort { $0.lowerBound < $1.lowerBound }
            for (a, b) in zip(ranges, ranges.dropFirst()) where a.overlaps(b) {
                throw Qwen4NGramStorage.invalid("overlapping tensors in \(url.lastPathComponent)")
            }
            let file = Mapping(url: url, handle: handle, tensors: tensors, status: status)
            try file.validate()
            return file
            #else
            return nil
            #endif
        }

        func validate() throws {
            #if canImport(Darwin)
            func matches(_ s: stat) -> Bool {
                status.st_dev == s.st_dev && status.st_ino == s.st_ino
                    && status.st_size == s.st_size
                    && status.st_mtimespec.tv_sec == s.st_mtimespec.tv_sec
                    && status.st_mtimespec.tv_nsec == s.st_mtimespec.tv_nsec
                    && status.st_ctimespec.tv_sec == s.st_ctimespec.tv_sec
                    && status.st_ctimespec.tv_nsec == s.st_ctimespec.tv_nsec
            }
            var s = stat()
            guard fstat(handle.fileDescriptor, &s) == 0, matches(s),
                stat(url.path, &s) == 0, matches(s)
            else {
                throw Qwen4NGramStorage.invalid("checkpoint changed at \(url.lastPathComponent)")
            }
            #endif
        }
    }
}
