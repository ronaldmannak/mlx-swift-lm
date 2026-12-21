// Copyright © 2026 PicoMLX

import Foundation

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// An anonymous, session-local backing file. Failure to build or read a record
/// falls back to the original shard. Concurrent reads have independent offsets.
final class NemoExpertFile: @unchecked Sendable {
    private struct Entry {
        let offset: Int
        let layout: NemoPackedExpert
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

    init?(_ tensors: [NemoExpertPages.Tensor]) {
        guard tensors.count == 4, tensors[0].shape.count == 3, tensors[2].shape.count == 3,
            let handle = tmpfile()
        else { return nil }
        var complete = false
        defer { if !complete { fclose(handle) } }
        let count = tensors[0].shape[0]
        let width = tensors[0].shape[1]
        let latent = tensors[2].shape[1]
        guard
            tensors.map({ $0.shape }) == [
                [count, width, latent / 8], [count, width, latent / 32],
                [count, latent, width / 8], [count, latent, width / 32],
            ], tensors.map({ $0.dtype }) == [.uint32, .uint8, .uint32, .uint8]
        else { return nil }
        let stride = tensors.reduce(0) { $0 + $1.stride }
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
            let written = record.payload.withUnsafeBytes { buf in
                pwrite(fileno(handle), buf.baseAddress!, buf.count, off_t(offset))
            }
            guard written == record.payload.count else { return nil }
            entries[id] = Entry(offset: offset, layout: record.layout)
            offset += written
        }
        guard !entries.isEmpty else { return nil }
        self.entries = entries
        file = handle
        payloadBytes = offset
        denseBytes = entries.count * stride
        complete = true
    }

    deinit { fclose(file) }

    func restore(_ id: Int, into parts: [UnsafeMutableRawBufferPointer]) -> Bool {
        guard let entry = entries[id] else { return false }
        let count = entry.layout.byteCount
        let bytes = UnsafeMutableRawBufferPointer.allocate(byteCount: count, alignment: 16)
        defer { bytes.deallocate() }
        guard pread(fileno(file), bytes.baseAddress!, count, off_t(entry.offset)) == count,
            entry.layout.restore(UnsafeRawBufferPointer(bytes), into: parts)
        else { return false }
        lock.withLock {
            restored += 1
            readBytes += count
        }
        return true
    }
}
