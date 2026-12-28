// Copyright © 2026 Apple Inc.
//
// Engram memory of Hy4 Flash. Port of omlx/patches/hy_v4/flash.py (jundot/omlx, Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization

/// Maps each token and the ones before it to the rows of one layer's table.
struct HyV4FlashNgrams {
    private let tokenMap: [Int32]
    private let multipliers: [Int]
    private let primes: [Int]
    private let offsets: [Int]
    private let padId: Int
    let rowCount: Int

    var heads: Int { primes.count }
    /// The earlier tokens a hash reads.
    static let history = 2

    /// `NumPy default_rng(layer * 10007).integers(0, (INT64_MAX // 92620) // 2, 3) * 2 + 1`.
    /// The trained rows are only found with these exact values.
    private static let releasedMultipliers: [Int: [Int]] = [
        2: [81_853_575_799_317, 39_690_085_502_883, 24_229_915_018_165],
        12: [19_457_948_045_719, 44_729_556_510_419, 84_779_352_922_315],
        22: [72_974_230_057_307, 21_530_602_121_221, 55_998_057_243_097],
        32: [29_128_509_562_787, 16_745_155_128_523, 22_474_588_302_733],
    ]
    private static let releasedVocabulary = 92_620

    init(_ config: HyV4FlashConfiguration, layer: Int, tokenMap: [Int32]) throws {
        guard let multipliers = Self.releasedMultipliers[layer],
            let sizes = config.engramHeadSizes[layer], sizes.count == multipliers.count - 1
        else { throw HyV4FlashError("Unsupported Engram hash for layer \(layer)") }
        guard tokenMap.indices.contains(config.engramPadId), tokenMap.min() == 0,
            tokenMap.max().map(Int.init) == Self.releasedVocabulary - 1
        else { throw HyV4FlashError("Unsupported Engram token map in layer \(layer)") }
        self.init(
            tokenMap: tokenMap, multipliers: multipliers, sizes: sizes, padId: config.engramPadId)
    }

    init(tokenMap: [Int32], multipliers: [Int], sizes: [[Int]], padId: Int) {
        self.tokenMap = tokenMap
        self.multipliers = multipliers
        self.padId = padId
        primes = sizes.flatMap { $0 }
        var offsets = [Int]()
        var total = 0
        for prime in primes {
            offsets.append(total)
            total += prime
        }
        self.offsets = offsets
        rowCount = total
    }

    /// Rows for every token of `window` after its first ``history`` ones, `heads` per token.
    func rows(_ window: ArraySlice<Int32>) -> [Int] {
        // Ids added to the tokenizer after training read as padding.
        let ids = window.map { id in
            Int(tokenMap[tokenMap.indices.contains(Int(id)) ? Int(id) : padId])
        }
        let headsPerOrder = heads / (multipliers.count - 1)
        var rows = [Int]()
        rows.reserveCapacity((ids.count - Self.history) * heads)
        for position in Self.history ..< ids.count {
            var hash = ids[position] * multipliers[0]
            for lag in 1 ..< multipliers.count {
                hash ^= ids[position - lag] * multipliers[lag]
                for head in (lag - 1) * headsPerOrder ..< lag * headsPerOrder {
                    rows.append(offsets[head] + hash % primes[head])
                }
            }
        }
        return rows
    }
}

/// One 32 GB table, left in its checkpoint file. Lookups read only the selected rows.
final class HyV4FlashNgramTable: Sendable {
    let ngrams: HyV4FlashNgrams
    private let file: FileHandle
    private let failed = Mutex(false)
    var readFailed: Bool { failed.withLock { $0 } }
    private let start: Int
    private let width: Int

    init(ngrams: HyV4FlashNgrams, file: URL, span: SafetensorSpan, width: Int) throws {
        guard Int(span.byteCount) == ngrams.rowCount * width * DType.bfloat16.size else {
            throw HyV4FlashError("Unexpected size of \(span.name)")
        }
        self.ngrams = ngrams
        self.file = try FileHandle(forReadingFrom: file)
        self.start = Int(span.byteOffset)
        self.width = width
    }

    /// Read the rows of several tables together, so that their disk reads overlap.
    /// A false entry in `keep` skips all heads of that token in every table.
    static func lookup(
        _ requests: [(table: HyV4FlashNgramTable, rows: [Int])], keep: [Bool]? = nil
    ) -> [MLXArray] {
        // Each block is one worker's share of a table. Rows are scattered over the file.
        let block = 16
        var jobs = [(request: Int, first: Int)]()
        nonisolated(unsafe) let buffers = requests.map { request in
            UnsafeMutableRawBufferPointer.allocate(
                byteCount: request.rows.count * request.table.stride, alignment: 16)
        }
        for (i, request) in requests.enumerated() {
            if let keep {
                precondition(request.rows.count == keep.count * request.table.ngrams.heads)
            }
            jobs += Swift.stride(from: 0, to: request.rows.count, by: block).map { (i, $0) }
        }
        DispatchQueue.concurrentPerform(iterations: jobs.count) { [jobs] index in
            let job = jobs[index]
            let (table, rows) = requests[job.request]
            let output = buffers[job.request].baseAddress!
            for i in job.first ..< min(job.first + block, rows.count) {
                let destination = output + i * table.stride
                if let keep, !keep[i / table.ngrams.heads] {
                    destination.initializeMemory(as: UInt8.self, repeating: 0, count: table.stride)
                } else {
                    table.read(rows[i], into: destination)
                }
            }
        }
        return zip(requests, buffers).map { request, buffer in
            // The array copies the bytes; the buffer is freed with the data.
            let data = Data(
                bytesNoCopy: buffer.baseAddress!, count: buffer.count,
                deallocator: .custom { pointer, _ in pointer.deallocate() })
            return MLXArray(data, [request.rows.count, request.table.width], dtype: .bfloat16)
        }
    }

    private var stride: Int { width * DType.bfloat16.size }

    private func read(_ row: Int, into output: UnsafeMutableRawPointer) {
        guard readExpert(file.fileDescriptor, at: start + row * stride, count: stride, to: output)
        else {
            // Never expose uninitialized bytes. The iterator rejects this forward and
            // all later requests on the damaged checkpoint until it is reloaded.
            output.initializeMemory(as: UInt8.self, repeating: 0, count: stride)
            failed.withLock { $0 = true }
            return
        }
    }
}

/// Adds an n-gram memory to the hidden streams before attention.
final class HyV4FlashEngram: Module {
    /// The key projection of every stream, then the shared value projection.
    @ModuleInfo(key: "kv_proj") var kvProj: Linear
    @ParameterInfo(key: "head_norm") var headNorm: MLXArray
    @ParameterInfo(key: "key_norm") var keyNorm: MLXArray
    @ParameterInfo(key: "query_norm") var queryNorm: MLXArray
    @ParameterInfo(key: "value_scale") var valueScale: MLXArray
    @ParameterInfo(key: "stream_scale") var streamScale: MLXArray

    // PyTorch's RMSNorm default.
    private static let eps = Float.ulpOfOne

    init(_ args: HyV4FlashConfiguration) {
        let (streams, width) = (args.hcMult, args.hiddenSize)
        _kvProj.wrappedValue = Linear(
            args.engramHeads * args.engramHeadDim, (streams + 1) * width, bias: true)
        _headNorm.wrappedValue = MLXArray.ones([args.engramHeads, args.engramHeadDim])
        _keyNorm.wrappedValue = MLXArray.ones([streams, width])
        _queryNorm.wrappedValue = MLXArray.ones([streams, width])
        _valueScale.wrappedValue = MLXArray.ones([width])
        _streamScale.wrappedValue = MLXArray.zeros([streams, width])
        super.init()
    }

    private func normalized(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: .mlxNone, eps: Self.eps)
    }

    /// - Parameters:
    ///   - rows: the table rows of every token, `[batch * length * heads, headDim]`
    ///   - keep: `[batch, length]`, false where a token has no n-gram memory
    func callAsFunction(_ streams: MLXArray, rows: MLXArray, keep: MLXArray) -> MLXArray {
        let (batch, length, count, width) = streams.shape4
        if HyV4FlashExact.isOn, length > 1 {
            let heads = rows.dim(0) / length
            return concatenated(
                (0 ..< length).map {
                    self(
                        streams[0..., $0 ..< $0 + 1], rows: rows[$0 * heads ..< ($0 + 1) * heads],
                        keep: keep[0..., $0 ..< $0 + 1])
                }, axis: 1)
        }
        let dtype = streams.dtype
        let embeddings = (normalized(rows).reshaped(batch, length, -1, rows.dim(-1)) * headNorm)
            .asType(dtype)
        let kv = kvProj(embeddings.reshaped(batch, length, -1))
            .reshaped(batch, length, count + 1, width)

        // Each step rounds to the activation type, as in training.
        let key = (normalized(kv[0..., 0..., ..<count]) * keyNorm).asType(dtype)
        let query = (normalized(streams) * queryNorm).asType(dtype)
        let dot = (key * query).asType(.float32).sum(axis: -1).asType(dtype)
        let score = (dot.asType(.float32) * (1 / sqrt(Float(width)))).asType(dtype)
        let gate = sigmoid((sqrt(maximum(abs(score), 1e-6)) * sign(score)).asType(.float32))
            .asType(dtype).expandedDimensions(axis: -1)

        let value =
            (valueScale * normalized(kv[0..., 0..., count...]).asType(dtype)).asType(dtype)
        let memory = gate * value + streamScale.asType(dtype) * value
        return streams
            + MLX.where(keep[0..., 0..., .newAxis, .newAxis], memory, MLXArray(0, dtype: dtype))
    }
}
