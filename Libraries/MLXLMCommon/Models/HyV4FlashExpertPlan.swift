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
        let pages = try HyV4FlashExpertPages(data: config, files: files, cacheBytes: cacheBytes)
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
    private let experts: Int
    private let decodeRows: Int
    private let failed = Mutex(false)
    private let lock = NSCondition()
    private var busy = false
    private var scratch: ExpertBank?
    private var decode = [Int: ExpertBank]()

    package var readFailed: Bool { failed.withLock { $0 } }

    init(data: Data, files: [URL], cacheBytes: Int) throws {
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
        self.decodeRows = min(experts, cacheBytes / layers.count / stride)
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

    package func project(
        _ input: MLXArray, indices: MLXArray, layer: Int, decoding: Bool,
        forward: ExpertForward? = nil,
        activate: (MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray {
        let ids = indices.asArray(Int.self)
        // Reading the next routes usually completes the previous projection.
        forward?.finish()
        guard let tensors = layers[layer], ids.allSatisfy({ (0 ..< experts).contains($0) }) else {
            failed.withLock { $0 = true }
            return MLXArray.zeros(indices.shape + [input.dim(-1)], dtype: input.dtype)
        }
        let read: @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void = {
            [self] id, first, rows in
            for (i, row) in rows.enumerated() {
                let tensor = tensors[first + i]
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
                bank = decode[layer] ?? ExpertBank(capacity: decodeRows, planes: planes)
                decode[layer] = bank
                let selected = bank.select(ids, group: 2, read: read)
                routes = MLXArray(selected.rows.map(Int32.init)).asType(indices.dtype).reshaped(
                    indices.shape)
            } else {
                // Preserve the expert numbers for sorted prompts, including batched requests.
                bank = scratch ?? ExpertBank(capacity: experts, planes: planes)
                scratch = bank
                bank.fill(Set(ids).map { ($0, $0) }, group: 2, read: read)
                routes = indices
            }
            func multiply(_ plane: Int, _ x: MLXArray, _ ids: MLXArray, _ sorted: Bool) -> MLXArray
            {
                let scale = bank.weights[plane + 1]
                // The checkpoint stores signed values as unsigned codes offset by eight.
                return MLX.gatherQuantizedMM(
                    x, bank.weights[plane], scales: scale, biases: scale * -8, rhsIndices: ids,
                    transpose: true, groupSize: 128, bits: 4, sortedIndices: sorted)
            }
            let result = FusedGateUpSwitchGLU.project(
                input, indices: routes, quantized: true,
                gateUp: { multiply(0, $0, $1, $2) }, activate: activate,
                down: { multiply(2, $0, $1, $2) })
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
