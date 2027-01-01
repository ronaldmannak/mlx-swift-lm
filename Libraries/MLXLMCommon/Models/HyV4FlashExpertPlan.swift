// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Synchronization

/// A local Tencent Hy4 Flash INT4 checkpoint. Keep the directory unchanged through generation.
/// Each model gets its own expert staging buffers and bounded decode cache.
public struct HyV4FlashExpertPlan: Equatable, Sendable {
    public static let maximumCacheBytes = 32 << 30

    /// Resident expert weights, including the biases derived from signed codes. Excludes Engram.
    public let offloadedBytes: Int
    /// The channel partition used to compute the local reservation.
    public let rank: Int
    public let worldSize: Int
    /// One local layer of prompt scratch, transient biases, read buffers and the cache grant.
    public let bufferBytes: Int
    private let cacheBytes: Int
    private let config: Data
    private let files: [URL]
    private let identities: [ExpertShardIdentity]

    /// Validate all routed projections before reducing the resident memory reservation.
    public static func prepare(
        in directory: URL, cacheBytes: Int, rank: Int = 0, worldSize: Int = 1
    ) throws -> Self {
        guard (0 ... maximumCacheBytes).contains(cacheBytes) else {
            throw ModelFactoryError.invalidConfiguration("Invalid Hy4 expert cache budget")
        }
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let files = try safetensorWeightURLs(in: directory)
        let identities = try files.map(ExpertShardIdentity.init)
        let pages = try HyV4FlashExpertPages(
            data: config, files: files, cacheBytes: cacheBytes, rank: rank, worldSize: worldSize)
        return Self(
            offloadedBytes: pages.layerBytes * pages.namespaces.count,
            rank: rank, worldSize: worldSize,
            bufferBytes: pages.layerBytes + cacheBytes + (1 << 20) + pages.readBufferBytes,
            cacheBytes: cacheBytes, config: config, files: files, identities: identities)
    }

    package func open(_ configuration: ResolvedModelConfiguration, data: Data) throws
        -> HyV4FlashExpertPages
    {
        let group = configuration.tensorParallelGroup
        guard (group == nil) == (worldSize == 1),
            try (group?.rank ?? 0) == rank, try (group?.size ?? 1) == worldSize,
            configuration.qwen4ExpertPlan == nil,
            configuration.inkling2ExpertPlan == nil,
            configuration.weightFileSelection == .automatic,
            data == config, try safetensorWeightURLs(in: configuration.modelDirectory) == files,
            try files.map(ExpertShardIdentity.init) == identities
        else {
            throw ModelFactoryError.invalidConfiguration("Hy4 checkpoint or loading mode changed")
        }
        return try HyV4FlashExpertPages(
            data: data, files: files, cacheBytes: cacheBytes, rank: rank, worldSize: worldSize)
    }
}

/// One shared prompt bank and optional per-layer decode banks. The forward reserves
/// the banks until the GPU finishes reading their rows.
package final class HyV4FlashExpertPages: @unchecked Sendable {
    private typealias Tensor = Qwen4ExpertPages.Tensor

    package let namespaces: [String]
    let layerBytes: Int
    package let rank: Int
    package let worldSize: Int
    private static let blockBytes = 64 << 10
    private var workers: Int { worldSize == 1 ? .max : 8 }
    var readBufferBytes: Int { worldSize == 1 ? 0 : workers * Self.blockBytes }
    private let layers: [Int: [Tensor]]
    private let planes: [ExpertBank.Plane]
    private let decodePlanes: [ExpertBank.Plane]
    private let experts: Int
    private let decodeRows: Int
    private let failed = Mutex(false)
    private let lock = NSCondition()
    private var busy = false
    private var scratch: ExpertBank?
    private var decode = [Int: ExpertBank]()

    package var readFailed: Bool { failed.withLock { $0 } }

    var retainedBytes: Int {
        lock.withLock { decode.values.reduce(0) { $0 + $1.byteCount } }
    }

    init(data: Data, files: [URL], cacheBytes: Int, rank: Int = 0, worldSize: Int = 1) throws {
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("Invalid Hy4 Flash INT4 experts: " + message)
        }

        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            root["model_type"] as? String == "hy_v4_flash",
            let text = root["text_config"] as? [String: Any],
            let count = text["num_hidden_layers"] as? Int, (1 ... 42).contains(count),
            let first = text["first_k_dense_replace"] as? Int, (0 ..< count).contains(first),
            let experts = text["n_routed_experts"] as? Int, (1 ... 512).contains(experts),
            let width = text["moe_intermediate_size"] as? Int, (128 ... 1536).contains(width),
            let latent = text["routed_expert_hidden_size"] as? Int, (128 ... 1536).contains(latent),
            width.isMultiple(of: 128), latent.isMultiple(of: 128)
        else { throw invalid("unsupported configuration") }

        guard (1 ... 2).contains(worldSize), (0 ..< worldSize).contains(rank),
            width.isMultiple(of: 128 * worldSize)
        else { throw invalid("unaligned expert partition") }
        self.rank = rank
        self.worldSize = worldSize

        var tensors = [String: Tensor]()
        for file in files {
            guard
                let shard = try Qwen4ExpertPages.Shard.open(
                    file,
                    matching: {
                        $0.hasPrefix("model.layers.") && $0.contains(".mlp.experts.")
                    })
            else { continue }
            for (name, spec) in shard.header {
                guard tensors[name] == nil else { throw invalid("duplicate \(name)") }
                tensors[name] = Tensor(shard: shard, spec: spec)
            }
        }
        var layers = [Int: [Tensor]]()
        var planes = [ExpertBank.Plane]()
        var names = [String]()
        for layer in first ..< count {
            let name = "model.layers.\(layer).mlp.experts"
            names.append(name)
            var parts = [Tensor]()
            for (projection, input, output) in [
                ("gate_up_proj", latent, 2 * width), ("down_proj", width, latent),
            ] {
                for (suffix, dtype, columns, storage) in [
                    ("packed", "I32", input / 8, DType.uint32),
                    ("scale", "BF16", input / 128, DType.bfloat16),
                ] {
                    let key = "\(name).\(projection)_\(suffix)"
                    guard let tensor = tensors.removeValue(forKey: key),
                        tensor.spec.dtype == dtype,
                        tensor.spec.shape == [experts, output, columns],
                        tensor.spec.count == experts * output * columns * storage.size
                    else { throw invalid(key) }
                    parts.append(tensor)
                    if layer == first {
                        let shape =
                            projection == "gate_up_proj"
                            ? [output / worldSize, columns] : [output, columns / worldSize]
                        planes.append(.init(shape: shape, dtype: storage))
                    }
                }
            }
            layers[layer] = parts
        }
        guard tensors.isEmpty else { throw invalid("unexpected routed weights") }
        let stride = planes.reduce(0) { $0 + $1.stride }
        let biases = planes[1].stride + planes[3].stride
        self.layerBytes = experts * (stride + biases)
        self.experts = experts
        let budget = cacheBytes / layers.count
        let withBias = min(experts, budget / (stride + biases))
        // Keep raw rows if two disjoint route sets would churn the bias cache.
        if let routes = text["num_experts_per_tok"] as? Int, routes > 0, withBias / 2 >= routes {
            self.decodeRows = withBias
            self.decodePlanes = [planes[0], planes[1], planes[1], planes[2], planes[3], planes[3]]
        } else {
            self.decodeRows = min(experts, budget / stride)
            self.decodePlanes = planes
        }
        self.namespaces = names
        self.layers = layers
        self.planes = planes
    }

    // Match the resident tensor split. Gate and up each have one contiguous
    // slice. Down needs the same columns from every output row.
    static func readHalf(
        file: Int32, offset: Int, rank: Int, downRows: Int?, into row: UnsafeMutableRawBufferPointer
    ) -> Bool {
        let destination = row.baseAddress!
        guard let rows = downRows else {
            let half = row.count / 2
            let start = offset + rank * half
            return readExpert(file, at: start, count: half, to: destination)
                && readExpert(file, at: start + row.count, count: half, to: destination + half)
        }
        let local = row.count / rows
        let stride = local * 2
        let blockRows = Self.blockBytes / stride
        return withUnsafeTemporaryAllocation(byteCount: Self.blockBytes, alignment: 16) { buffer in
            let source = buffer.baseAddress!
            for start in Swift.stride(from: 0, to: rows, by: blockRows) {
                let count = min(blockRows, rows - start)
                guard
                    readExpert(file, at: offset + start * stride, count: count * stride, to: source)
                else { return false }
                for index in 0 ..< count {
                    (destination + (start + index) * local).copyMemory(
                        from: source + index * stride + rank * local, byteCount: local)
                }
            }
            return true
        }
    }

    private func releaseBank() {
        lock.withLock {
            busy = false
            lock.broadcast()
        }
    }

    /// Multiplication by -8 is exact in BF16 for finite, in-range results.
    /// Populate just the replaced row while its worker owns both buffers.
    private static func writeBiases(
        scales: UnsafeMutableRawBufferPointer, biases: UnsafeMutableRawBufferPointer
    ) {
        let source = scales.bindMemory(to: UInt16.self)
        let target = biases.bindMemory(to: UInt16.self)
        for i in source.indices {
            let scale = Float(bitPattern: UInt32(source[i]) << 16)
            target[i] = UInt16(truncatingIfNeeded: (scale * -8).bitPattern >> 16)
        }
    }

    package func project(
        _ input: MLXArray, indices: MLXArray, layer: Int, decoding: Bool,
        forward: ExpertForward? = nil, segments: [Int] = [],
        activate: (MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray {
        #if MLX_LM_NATIVE_ID_READBACK
        let ids = HostIDReadback.integers(indices)
        #else
        let ids = indices.asArray(Int.self)
        #endif
        // Reading the next routes usually completes the previous projection.
        forward?.finish()
        guard let tensors = layers[layer], ids.allSatisfy({ (0 ..< experts).contains($0) }) else {
            failed.withLock { $0 = true }
            return MLXArray.zeros(indices.shape + [input.dim(-1)], dtype: input.dtype)
        }
        let read: @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void = {
            [self] id, first, rows in
            // Each projection has two file planes and an optional in-memory bias.
            let start = first == 0 ? 0 : 2
            for (i, row) in rows.prefix(2).enumerated() {
                let tensor = tensors[start + i]
                let file = tensor.shard.file.fileDescriptor
                let offset = tensor.spec.offset + id * tensor.stride
                let success =
                    worldSize == 1
                    ? readExpert(file, at: offset, count: row.count, to: row.baseAddress!)
                    : Self.readHalf(
                        file: file, offset: offset, rank: rank,
                        downRows: start == 0 ? nil : tensor.spec.shape[1], into: row)
                if !success {
                    row.baseAddress!.initializeMemory(
                        as: UInt8.self, repeating: 0, count: row.count)
                    failed.withLock { $0 = true }
                }
            }
            if rows.count == 3 {
                Self.writeBiases(scales: rows[1], biases: rows[2])
            }
        }
        return lock.withLock {
            while busy { lock.wait() }
            let bank: ExpertBank
            let routes: MLXArray
            // Route rows flatten batch and length. Cache a complete decode batch
            // only when all of its distinct experts fit without eviction mid-call.
            // A smaller bank must not change MLX's sorted kernel at four routes per expert.
            if decoding, ids.count < 4 * decodeRows,
                ids.count <= decodeRows || Set(ids).count <= decodeRows
            {
                bank = decode[layer] ?? ExpertBank(capacity: decodeRows, planes: decodePlanes)
                decode[layer] = bank
                let selected = bank.select(
                    ids, group: decodePlanes.count / 2, workers: workers, read: read)
                routes = MLXArray(selected.rows.map(Int32.init)).asType(indices.dtype).reshaped(
                    indices.shape)
            } else {
                // Preserve the expert numbers for sorted prompts, including batched requests.
                bank = scratch ?? ExpertBank(capacity: experts, planes: planes)
                scratch = bank
                bank.fill(Set(ids).map { ($0, $0) }, group: 2, workers: workers, read: read)
                routes = indices
            }
            let group = bank.weights.count / 2
            // Several prompt tiles share one staging bank and one pair of bias arrays.
            let gateBias = group == 3 ? bank.weights[2] : bank.weights[1] * -8
            let downBias = group == 3 ? bank.weights[group + 2] : bank.weights[group + 1] * -8
            func multiply(_ plane: Int, _ x: MLXArray, _ ids: MLXArray, _ sorted: Bool) -> MLXArray
            {
                MLX.gatherQuantizedMM(
                    x, bank.weights[plane], scales: bank.weights[plane + 1],
                    biases: plane == 0 ? gateBias : downBias, rhsIndices: ids,
                    transpose: true, groupSize: 128, bits: 4, sortedIndices: sorted)
            }
            func projectRows(_ x: MLXArray, _ ids: MLXArray) -> MLXArray {
                FusedGateUpSwitchGLU.project(
                    x, indices: ids, quantized: true,
                    gateUp: { multiply(0, $0, $1, $2) }, activate: activate,
                    down: { multiply(group, $0, $1, $2) })
            }
            let result: MLXArray
            // A gather stays on the one-vector kernel below four routes per bank slot.
            // Avoid crossing either the sorting or the matrix-kernel threshold.
            let shareDecode =
                decoding && ids.count < 4 * bank.capacity
                && shouldSortExpertRoutes(routeCount: ids.count, quantized: true)
                    == shouldSortExpertRoutes(routeCount: indices.dim(-1), quantized: true)
            if segments.isEmpty || shareDecode {
                result = projectRows(input, routes)
            } else {
                // Keep route sorting and the quantized kernel choice local to each tile.
                var start = 0
                result = concatenated(
                    segments.map { count in
                        let range = start ..< start + count
                        start += count
                        return projectRows(input[range], routes[range])
                    })
                precondition(start == input.dim(0))
            }
            if let forward {
                busy = true
                forward.hold(result, release: releaseBank)
            } else {
                eval(result)
            }
            return result
        }
    }
}
