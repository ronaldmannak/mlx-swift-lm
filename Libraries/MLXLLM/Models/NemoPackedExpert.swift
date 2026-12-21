// Copyright © 2026 PicoMLX

import CNemoPacking
import Foundation

/// MXFP4 expert layout. The index stores the original live column numbers.
/// Each live W2 column costs one byte per output pair. Its W1 row keeps
/// its original group scales, as does the complete W2 projection.
struct NemoPackedExpert: Sendable {
    private let width: Int
    private let latent: Int
    private let columns: [UInt16]
    private var pairs: Int { columns.count * latent / 2 }
    private var up: Int { columns.count * latent / 2 }
    private var upScales: Int { columns.count * latent / 32 }
    private var downScales: Int { width * latent / 32 }
    var byteCount: Int { pairs + up + upScales + downScales }

    var liveCount: Int { columns.count }

    // Store the first compact column and the 16-bit mask for each SIMD lane.
    func writeRanks(_ dst: UnsafeMutableRawPointer) {
        var i = 0
        for block in 0 ..< 448 {
            var rank = UInt32(i)
            while i < columns.count, Int(columns[i]) < (block + 1) * 16 {
                rank |= 1 << (16 + Int(columns[i] & 15))
                i += 1
            }
            dst.storeBytes(of: rank, toByteOffset: block * 4, as: UInt32.self)
        }
    }

    var columnData: Data { columns.withUnsafeBytes { Data($0) } }

    static func checked(width: Int, latent: Int, indices: Data) -> Self? {
        guard indices.count > 0, indices.count < 2 * width, indices.count.isMultiple(of: 2) else {
            return nil
        }
        var columns = [UInt16](repeating: 0, count: indices.count / 2)
        _ = columns.withUnsafeMutableBytes { indices.copyBytes(to: $0) }
        var previous = -1
        for value in columns {
            guard Int(value) > previous, Int(value) < width else { return nil }
            previous = Int(value)
        }
        return Self(width: width, latent: latent, columns: columns)
    }

    static func inspect(
        _ source: [UnsafeRawBufferPointer], width: Int, latent: Int
    ) -> Self? {
        guard (32 ... 7168).contains(width), width.isMultiple(of: 32),
            (32 ... 1536).contains(latent), latent.isMultiple(of: 32)
        else { return nil }
        let matrix = width * latent
        guard source.map({ $0.count }) == [matrix / 2, matrix / 32, matrix / 2, matrix / 32],
            !source[1].contains(255), !source[3].contains(255)
        else { return nil }

        // Disregard the sign bit on both zero encodings.
        var mask = [UInt8](repeating: 0, count: width / 2)
        let down = source[2].baseAddress!.assumingMemoryBound(to: UInt8.self)
        mask.withUnsafeMutableBufferPointer { bits in
            for row in 0 ..< latent {
                let values = down + row * width / 2
                for i in 0 ..< width / 2 { bits[i] |= values[i] }
            }
        }
        var live = [UInt16]()
        for i in 0 ..< width where mask[i / 2] & (i.isMultiple(of: 2) ? 0x07 : 0x70) != 0 {
            live.append(UInt16(i))
        }
        guard !live.isEmpty, live.count < width else { return nil }
        return Self(width: width, latent: latent, columns: live)
    }

    static func encode(
        _ source: [UnsafeRawBufferPointer], width: Int, latent: Int
    ) -> (layout: Self, payload: Data)? {
        guard let layout = inspect(source, width: width, latent: latent) else { return nil }
        let live = layout.columns
        let down = source[2].baseAddress!.assumingMemoryBound(to: UInt8.self)
        var data = Data(count: layout.byteCount)
        data.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) in
            let dst = buffer.baseAddress!
            // W1 follows the pairs and supplies the last vector load's 16-byte padding.
            nemo_pack_pairs(
                down, dst.assumingMemoryBound(to: UInt8.self), latent, width, live, live.count)
            var start = layout.pairs
            for part in 0 ... 1 {
                let stride = source[part].count / width
                for column in live {
                    (dst + start).copyMemory(
                        from: source[part].baseAddress! + Int(column) * stride, byteCount: stride)
                    start += stride
                }
            }
            (dst + start).copyMemory(from: source[3].baseAddress!, byteCount: layout.downScales)
        }
        return (layout, data)
    }

    func restore(_ data: UnsafeRawBufferPointer, into parts: [UnsafeMutableRawBufferPointer])
        -> Bool
    {
        let matrix = width * latent
        guard data.count == byteCount,
            parts.map({ $0.count }) == [matrix / 2, matrix / 32, matrix / 2, matrix / 32]
        else { return false }
        let src = data.baseAddress!
        nemo_restore_pairs(
            src.assumingMemoryBound(to: UInt8.self),
            parts[2].baseAddress!.assumingMemoryBound(to: UInt8.self),
            latent, width, columns, columns.count)
        var start = pairs
        for part in 0 ... 1 {
            let stride = parts[part].count / width
            let dst = parts[part].baseAddress!
            // Missing rows must not reuse values from an evicted expert.
            memset(dst, part == 0 ? 0 : 127, parts[part].count)
            for column in columns {
                (dst + Int(column) * stride).copyMemory(from: src + start, byteCount: stride)
                start += stride
            }
        }
        parts[3].baseAddress!.copyMemory(from: src + start, byteCount: downScales)
        return true
    }
}
