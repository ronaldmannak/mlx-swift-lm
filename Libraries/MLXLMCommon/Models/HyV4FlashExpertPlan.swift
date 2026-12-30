// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Synchronization

#if os(macOS) && canImport(Cmlx.RouteRows)
import Cmlx.RouteRows
import Metal
#endif

/// A local Tencent Hy4 Flash INT4 checkpoint. Keep the directory unchanged through generation.
/// Each model gets its own expert staging buffers and bounded decode cache.
public struct HyV4FlashExpertPlan: Equatable, Sendable {
    public static let maximumCacheBytes = 32 << 30

    /// Resident expert weights, including the biases derived from signed codes. Excludes Engram.
    public let offloadedBytes: Int
    /// One layer of prompt scratch, including transient biases, plus the cache grant.
    public let bufferBytes: Int
    private let cacheBytes: Int
    private let config: Data
    private let files: [URL]
    private let identities: [ExpertShardIdentity]

    /// Validate all routed projections before reducing the resident memory reservation.
    public static func prepare(in directory: URL, cacheBytes: Int) throws -> Self {
        guard (0 ... maximumCacheBytes).contains(cacheBytes) else {
            throw ModelFactoryError.invalidConfiguration("Invalid Hy4 expert cache budget")
        }
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let files = try safetensorWeightURLs(in: directory)
        let identities = try files.map(ExpertShardIdentity.init)
        // Metadata validation must not initialize a GPU. Select the execution path at open.
        let pages = try HyV4FlashExpertPages(
            data: config, files: files, cacheBytes: cacheBytes, schedule: false)
        return Self(
            offloadedBytes: pages.layerBytes * pages.namespaces.count,
            bufferBytes: pages.layerBytes + cacheBytes + (1 << 20),
            cacheBytes: cacheBytes, config: config, files: files, identities: identities)
    }

    package func open(_ configuration: ResolvedModelConfiguration, data: Data) throws
        -> HyV4FlashExpertPages
    {
        guard configuration.tensorParallelGroup == nil, configuration.qwen4ExpertPlan == nil,
            configuration.inkling2ExpertPlan == nil,
            configuration.weightFileSelection == .automatic,
            data == config, try safetensorWeightURLs(in: configuration.modelDirectory) == files,
            try files.map(ExpertShardIdentity.init) == identities
        else {
            throw ModelFactoryError.invalidConfiguration("Hy4 checkpoint or loading mode changed")
        }
        return try HyV4FlashExpertPages(data: data, files: files, cacheBytes: cacheBytes)
    }
}

/// One shared prompt bank and optional per-layer decode banks. The forward reserves
/// the banks until the GPU finishes reading their rows.
package final class HyV4FlashExpertPages: @unchecked Sendable {
    private typealias Tensor = Qwen4ExpertPages.Tensor

    package let namespaces: [String]
    let layerBytes: Int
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

    package let scheduled: Bool
    private let prefixLimit: Int
    private var immutable = [Int: ExpertBank]()
    #if os(macOS) && canImport(Cmlx.RouteRows)
    private var writers = [Int: ExpertBank.Stage]()
    #endif

    package var readFailed: Bool { failed.withLock { $0 } }

    var retainedBytes: Int {
        lock.withLock {
            decode.values.reduce(0) { $0 + $1.byteCount }
                + immutable.values.reduce(0) { $0 + $1.byteCount }
        }
    }

    init(data: Data, files: [URL], cacheBytes: Int, schedule: Bool? = nil) throws {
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
                        planes.append(.init(shape: [output, columns], dtype: storage))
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
        let routes = text["num_experts_per_tok"] as? Int ?? 0
        #if os(macOS) && canImport(Cmlx.RouteRows)
        let measured =
            layers.count == 41 && experts == 512 && width == 1536 && latent == 1536
            && (cacheBytes == 16 << 30 || cacheBytes == 32 << 30)
        scheduled =
            (schedule ?? measured) && routes == 16 && withBias >= 32
            && Device.defaultDevice().deviceType == .gpu
            && MTLCreateSystemDefaultDevice()?.supportsFamily(.metal3) == true
        #else
        scheduled = false
        #endif
        // At 32 GiB, pin the first eight routed layers and divide the remaining
        // rows equally. At 16 GiB, uniform LRU preserves more of the working set.
        let full =
            scheduled && cacheBytes == 32 << 30 && layers.count == 41 && experts == 512
                && withBias == 222 ? 8 : 0
        prefixLimit = first + full
        if routes > 0, withBias / 2 >= routes {
            self.decodeRows = (withBias * layers.count - full * experts) / (layers.count - full)
            self.decodePlanes = [planes[0], planes[1], planes[1], planes[2], planes[3], planes[3]]
        } else {
            self.decodeRows = min(experts, budget / stride)
            self.decodePlanes = planes
        }
        self.namespaces = names
        self.layers = layers
        self.planes = planes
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

    private func reader(_ tensors: [Tensor])
        -> @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void
    {
        let read: @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void = {
            [self] id, first, rows in
            // Each projection has two file planes and an optional in-memory bias.
            let start = first == 0 ? 0 : 2
            for (i, row) in rows.prefix(2).enumerated() {
                let tensor = tensors[start + i]
                let offset = tensor.spec.offset + id * tensor.stride
                if !readExpert(
                    tensor.shard.file.fileDescriptor, at: offset, count: row.count,
                    to: row.baseAddress!)
                {
                    row.baseAddress!.initializeMemory(
                        as: UInt8.self, repeating: 0, count: row.count)
                    failed.withLock { $0 = true }
                }
            }
            if rows.count == 3 {
                Self.writeBiases(scales: rows[1], biases: rows[2])
            }
        }
        return read
    }

    package func project(
        _ input: MLXArray, indices: MLXArray, layer: Int, decoding: Bool,
        forward: ExpertForward? = nil,
        activate: (MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray {
        func run(_ bank: ExpertBank, _ routes: MLXArray) -> MLXArray {
            let group = bank.weights.count / 2
            func multiply(_ plane: Int, _ x: MLXArray, _ ids: MLXArray, _ sorted: Bool) -> MLXArray
            {
                let scale = bank.weights[plane + 1]
                // The checkpoint stores signed values as unsigned codes offset by eight.
                let bias = group == 3 ? bank.weights[plane + 2] : scale * -8
                return MLX.gatherQuantizedMM(
                    x, bank.weights[plane], scales: scale, biases: bias, rhsIndices: ids,
                    transpose: true, groupSize: 128, bits: 4, sortedIndices: sorted)
            }
            // One top-k selection has no repeated experts for sorting to group.
            let singleToken =
                decoding && input.dim(0) == 1 && routes.size == 16
            return FusedGateUpSwitchGLU.project(
                input, indices: routes, quantized: true, skipSort: singleToken,
                gateUp: { multiply(0, $0, $1, $2) }, activate: activate,
                down: { multiply(group, $0, $1, $2) })
        }
        if layer < prefixLimit, let tensors = layers[layer] {
            let full: ExpertBank = lock.withLock {
                if let existing = immutable[layer] { return existing }
                let bank = ExpertBank(capacity: experts, planes: decodePlanes)
                bank.fill(
                    (0 ..< experts).map { ($0, $0) }, group: 3, workers: 8, read: reader(tensors))
                immutable[layer] = bank
                return bank
            }
            return run(full, indices)
        }
        #if os(macOS) && canImport(Cmlx.RouteRows)
        if scheduled, decoding, indices.shape == [1, 16], indices.dtype == .uint32,
            let forward, let tensors = layers[layer]
        {
            let read = reader(tensors)
            forward.reserve(
                self, layer: layer,
                acquire: {
                    lock.withLock {
                        while busy { lock.wait() }
                        busy = true
                    }
                }, release: releaseBank)
            // Only the owner may mutate the rows. Other requests wait without
            // evaluating arrays that belong to this forward.
            let (bank, writer) = lock.withLock {
                let bank = decode[layer] ?? ExpertBank(capacity: decodeRows, planes: decodePlanes)
                decode[layer] = bank
                let writer = writers[layer] ?? ExpertBank.Stage(bank)
                writers[layer] = writer
                return (bank, writer)
            }
            var buffer = mlx_array_new()
            let status = mlx_route_rows(&buffer, indices.ctx) { [self] src, dst, n in
                let ids = UnsafeBufferPointer(start: src, count: n).map(Int.init)
                guard ids.allSatisfy({ $0 < experts }) else {
                    dst!.initialize(repeating: 0, count: n)
                    failed.withLock { $0 = true }
                    return
                }
                let selected = writer.select(ids, group: 3, read: read)
                for i in 0 ..< n { dst![i] = UInt32(selected[i]) }
            }
            guard status == 0 else {
                mlx_array_free(buffer)
                failed.withLock { $0 = true }
                forward.finish()
                return MLXArray.zeros(indices.shape + [input.dim(-1)], dtype: input.dtype)
            }
            let result = run(bank, MLXArray(buffer))
            forward.stage(result)
            return result
        }
        #endif
        // argPartition returns UInt32. Avoid a GPU cast to Int64 before the host read.
        let ids =
            indices.dtype == .uint32
            ? indices.asArray(UInt32.self).map(Int.init) : indices.asArray(Int.self)
        // Reading the next routes usually completes the previous projection.
        forward?.finish()
        guard let tensors = layers[layer], ids.allSatisfy({ (0 ..< experts).contains($0) }) else {
            failed.withLock { $0 = true }
            return MLXArray.zeros(indices.shape + [input.dim(-1)], dtype: input.dtype)
        }
        let read = reader(tensors)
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
                let selected = bank.select(ids, group: decodePlanes.count / 2, read: read)
                routes = MLXArray(selected.rows.map(UInt32.init)).asType(indices.dtype).reshaped(
                    indices.shape)
            } else {
                // Preserve the expert numbers for sorted prompts, including batched requests.
                bank = scratch ?? ExpertBank(capacity: experts, planes: planes)
                scratch = bank
                bank.fill(Set(ids).map { ($0, $0) }, group: 2, read: read)
                routes = indices
            }
            let result = run(bank, routes)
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
