// Copyright © 2026 PicoMLX

import Foundation
import zlib

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Optional per-layer disk cache for benchmarking. Failure to build or read a record
/// falls back to the original shard. Concurrent reads have independent offsets.
final class NemoExpertFile: @unchecked Sendable {
    private struct Entry {
        let offset: Int
        let layout: NemoPackedExpert
        let checksum: UInt32?
    }
    private struct Record: Codable {
        let id: Int
        let columns: Data
        let checksum: UInt32
    }
    private struct Index: Codable {
        let version: Int
        let sources: [String]
        let records: [Record]
    }
    private static func checksum(_ bytes: UnsafeRawBufferPointer) -> UInt32 {
        UInt32(crc32(0, bytes.bindMemory(to: UInt8.self).baseAddress!, UInt32(bytes.count)))
    }
    private static func read(_ fd: Int32, offset: Int, size: Int) -> Data? {
        var data = Data(count: size)
        let n = data.withUnsafeMutableBytes { pread(fd, $0.baseAddress!, size, off_t(offset)) }
        return n == size ? data : nil
    }
    private static func reopen(
        fd: Int32, sources: [String], count: Int, width: Int, latent: Int, stride: Int
    ) -> ([Int: Entry], Int)? {
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG, info.st_size > 8,
            let tail = read(fd, offset: Int(info.st_size) - 8, size: 8)
        else { return nil }
        let length = tail.withUnsafeBytes { Int($0.loadUnaligned(as: UInt32.self)) }
        let digest = tail.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
        let total = Int(info.st_size) - 8 - length
        guard length > 0, length <= 16 << 20, total > 0, total <= count * stride,
            let data = read(fd, offset: total, size: length),
            data.withUnsafeBytes(checksum) == digest,
            let index = try? PropertyListDecoder().decode(Index.self, from: data),
            index.version == 1, index.sources == sources, !index.records.isEmpty,
            index.records.count <= count
        else { return nil }
        var entries = [Int: Entry]()
        var offset = 0
        for record in index.records {
            guard (0 ..< count).contains(record.id), entries[record.id] == nil,
                let layout = NemoPackedExpert.checked(
                    width: width, latent: latent, indices: record.columns),
                layout.byteCount <= stride * 9 / 10, layout.byteCount <= total - offset
            else { return nil }
            entries[record.id] = Entry(offset: offset, layout: layout, checksum: record.checksum)
            offset += layout.byteCount
        }
        guard offset == total else { return nil }
        return (entries, offset)
    }
    private let file: UnsafeMutablePointer<FILE>
    private let entries: [Int: Entry]
    private let lock = NSLock()
    private var restored = 0
    private var readBytes = 0
    let payloadBytes: Int
    let denseBytes: Int

    var stats: (records: Int, bytes: Int, restored: Int, readBytes: Int) {
        lock.withLock { (entries.count, payloadBytes, restored, readBytes) }
    }

    // Keep a shared directory lock while an adaptive file is still in use.
    private let lease: FileHandle?

    init?(
        _ tensors: [NemoExpertPages.Tensor], store: URL? = nil, build: Bool = false,
        maxFileBytes: Int = .max, lease: FileHandle? = nil
    ) {
        self.lease = lease
        guard tensors.count == 4, tensors[0].shape.count == 3, tensors[2].shape.count == 3
        else { return nil }
        let count = tensors[0].shape[0]
        let width = tensors[0].shape[1]
        let latent = tensors[2].shape[1]
        guard
            tensors.map({ $0.shape }) == [
                [count, width, latent / 8], [count, width, latent / 32],
                [count, latent, width / 8], [count, latent, width / 32],
            ], tensors.map({ $0.dtype }) == [.uint32, .uint8, .uint32, .uint8]
        else { return nil }
        guard (1 ... 512).contains(count), (32 ... 7168).contains(width), width.isMultiple(of: 32),
            (32 ... 1536).contains(latent), latent.isMultiple(of: 32)
        else { return nil }
        let stride = tensors.reduce(0) { $0 + $1.stride }
        let sources = tensors.map {
            "\($0.mapping.sourceID)-\($0.offset)-\($0.stride)-\(width)-\(latent)-\(count)"
        }
        let handle: UnsafeMutablePointer<FILE>
        let pending = store?.deletingLastPathComponent().appendingPathComponent(
            UUID().uuidString + ".part")
        if let store, !build {
            let fd = open(store.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            guard fd >= 0 else { return nil }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_size <= maxFileBytes,
                let saved = Self.reopen(
                    fd: fd, sources: sources, count: count, width: width, latent: latent,
                    stride: stride),
                let stream = fdopen(fd, "rb")
            else {
                close(fd)
                return nil
            }
            file = stream
            entries = saved.0
            payloadBytes = saved.1
            denseBytes = saved.0.count * stride
            print("reopened", store.lastPathComponent, entries.count, payloadBytes)
            return
        } else if let pending {
            let fd = open(pending.path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
            guard fd >= 0 else { return nil }
            guard let stream = fdopen(fd, "w+b") else {
                close(fd)
                unlink(pending.path)
                return nil
            }
            handle = stream
        } else {
            guard let stream = tmpfile() else { return nil }
            handle = stream
        }
        var complete = false
        defer {
            if !complete {
                fclose(handle)
                if let pending { unlink(pending.path) }
            }
        }
        var entries = [Int: Entry]()
        var offset = 0
        for id in 0 ..< count {
            let source = tensors.map { tensor in
                UnsafeRawBufferPointer(
                    start: tensor.mapping.address + tensor.offset + id * tensor.stride,
                    count: tensor.stride)
            }
            guard let record = NemoPackedExpert.encode(source, width: width, latent: latent),
                record.payload.count <= stride * 9 / 10
            else { continue }
            guard offset <= maxFileBytes, record.payload.count <= maxFileBytes - offset else {
                return nil
            }
            let written = record.payload.withUnsafeBytes { buf in
                pwrite(fileno(handle), buf.baseAddress!, buf.count, off_t(offset))
            }
            guard written == record.payload.count else { return nil }
            let digest = store == nil ? nil : record.payload.withUnsafeBytes(Self.checksum)
            entries[id] = Entry(offset: offset, layout: record.layout, checksum: digest)
            offset += written
        }
        guard !entries.isEmpty else { return nil }
        if let pending, let store {
            let records = entries.keys.sorted().map { id in
                let entry = entries[id]!
                return Record(id: id, columns: entry.layout.columnData, checksum: entry.checksum!)
            }
            let encoder = PropertyListEncoder()
            encoder.outputFormat = .binary
            guard
                var body = try? encoder.encode(
                    Index(version: 1, sources: sources, records: records)),
                body.count <= 16 << 20
            else { return nil }
            let trailer = [UInt32(body.count), body.withUnsafeBytes(Self.checksum)]
            trailer.withUnsafeBytes { body.append(contentsOf: $0) }
            guard body.count <= maxFileBytes - offset,
                body.withUnsafeBytes({
                    pwrite(fileno(handle), $0.baseAddress!, $0.count, off_t(offset))
                }) == body.count,
                fsync(fileno(handle)) == 0, rename(pending.path, store.path) == 0
            else { return nil }
            print("published", store.lastPathComponent, entries.count, offset, body.count)
        }
        self.entries = entries
        file = handle
        payloadBytes = offset
        denseBytes = entries.count * stride
        complete = true
    }

    deinit { fclose(file) }

    func recordSize(_ id: Int) -> Int? { entries[id].map { 1792 + $0.layout.byteCount } }
    func liveCount(_ id: Int) -> Int { entries[id]?.layout.liveCount ?? 0 }

    func readDirect(_ id: Int, into dst: UnsafeMutableRawPointer) -> Bool {
        guard let entry = entries[id] else { return false }
        let n = entry.layout.byteCount
        let buffer = UnsafeRawBufferPointer(start: dst + 1792, count: n)
        guard pread(fileno(file), dst + 1792, n, off_t(entry.offset)) == n,
            entry.checksum.map({ Self.checksum(buffer) == $0 }) ?? true
        else { return false }
        entry.layout.writeRanks(dst)
        lock.withLock { readBytes += n }
        return true
    }

    func restore(_ id: Int, into parts: [UnsafeMutableRawBufferPointer]) -> Bool {
        guard let entry = entries[id] else { return false }
        let count = entry.layout.byteCount
        let bytes = UnsafeMutableRawBufferPointer.allocate(byteCount: count, alignment: 16)
        defer { bytes.deallocate() }
        guard pread(fileno(file), bytes.baseAddress!, count, off_t(entry.offset)) == count,
            entry.checksum.map({ Self.checksum(UnsafeRawBufferPointer(bytes)) == $0 }) ?? true,
            entry.layout.restore(UnsafeRawBufferPointer(bytes), into: parts)
        else { return false }
        lock.withLock {
            restored += 1
            readBytes += count
        }
        return true
    }
}
