// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

package protocol Qwen4NGramModel {
    var qwen4Backbone: Qwen4ExpModelInner { get }
}

/// Storage for Qwen4's frozen n-gram lookup tables.
public enum Qwen4NGramPolicy: Sendable, Equatable {
    /// Use file-backed rows when the resident load would exceed the device's working set.
    case automatic
    /// Keep the full tables in MLX. Required for training and converting checkpoints.
    case resident
    /// Use this exact preflight plan. A changed checkpoint fails the load.
    case fileBacked(Qwen4NGramPlan)

    func resolve(for model: BaseLanguageModel, in directory: URL, files: [URL]) throws
        -> Qwen4NGramPlan?
    {
        switch self {
        case .resident:
            return nil
        case .fileBacked(let plan):
            guard model is any Qwen4NGramModel, plan.files == files else {
                throw ModelFactoryError.invalidConfiguration("Mismatched Qwen4 n-gram plan")
            }
            try plan.validateFiles()
            return plan
        case .automatic:
            guard model is any Qwen4NGramModel,
                let plan = try? Qwen4NGramPlan.prepare(in: directory, files: files)
            else { return nil }
            let physical = Int(clamping: ProcessInfo.processInfo.physicalMemory)
            let limit = min(physical, GPU.maxRecommendedWorkingSetBytes() ?? physical)
            let available = max(0, limit - Memory.activeMemory)
            return plan.needsOffload(
                residentBytes: plan.fileBytes, availableBytes: available) ? plan : nil
        }
    }
}

/// A validated set of read-only n-gram tables for a local Qwen4 checkpoint.
///
/// Keep the files immutable while using the plan or a model loaded with it. File-backed
/// tables use the OS page cache and are omitted from the model's MLX parameters.
public struct Qwen4NGramPlan: Sendable, Equatable {
    // Two inspections of the same path may refer to different mapped files.
    private let id = UUID()

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.id == rhs.id
    }

    struct Layer: Sendable {
        let sizes: [Int]
        let headDim: Int
        let storage: Qwen4NGramStorage
        var quantization: BaseConfiguration.Quantization { storage.quantization }
    }

    let layers: [Int: Layer]
    let names: Set<String>
    fileprivate let files: [URL]
    fileprivate let fileBytes: Int

    /// Packed weights, scales and biases that need no resident allocation.
    public let byteCount: Int
    /// Extra space to allow when assembling the resident head tables from row shards.
    public let reassemblyBytes: Int

    /// The loader assembles sharded tables before generation, so the two peaks do not add.
    public func needsOffload(
        residentBytes: Int, availableBytes: Int, generationBytes: Int = 0
    ) -> Bool {
        guard residentBytes >= 0, availableBytes >= 0 else { return true }
        let extra = max(reassemblyBytes, generationBytes)
        return residentBytes > availableBytes || extra > availableBytes - residentBytes
    }

    /// Inspect a local checkpoint before reserving its weights. Returns nil when the
    /// model or quantization layout is unsupported. Only deduct the plan's bytes if the
    /// loader will receive this same plan via `Qwen4NGramPolicy.fileBacked`.
    public static func prepare(
        in directory: URL, weightFileSelection: WeightFileSelection = .automatic
    ) throws -> Self? {
        guard weightFileSelection != .none else { return nil }
        let files = try safetensorWeightURLs(in: directory, selection: weightFileSelection)
        return try prepare(in: directory, files: files)
    }

    fileprivate static func prepare(in directory: URL, files: [URL]) throws -> Self? {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let decoder = JSONDecoder.json5()
        let base = try decoder.decode(BaseConfiguration.self, from: data)
        guard ["qwen4_moe", "qwen4_moe_text"].contains(base.modelType),
            let quantization = base.perLayerQuantization
        else { return nil }
        let config = try decoder.decode(Qwen4ExpConfiguration.self, from: data)
        let args = config.text
        // Bound the prime search even when inspecting an untrusted config before model creation.
        guard (2 ... 64).contains(args.ngramSize), (1 ... 256).contains(args.headsPerNgram),
            (2 ... Int(Int32.max)).contains(args.ngramVocabSizeBase),
            (1 ... Int(Int32.max)).contains(args.pleEmbedDim), !args.pleLayerIds.isEmpty,
            Set(args.pleLayerIds).count == args.pleLayerIds.count
        else { return nil }
        try config.validateModelConfiguration()
        let heads = (args.ngramSize - 1) * args.headsPerNgram
        guard args.pleLayerIds.count <= 1024 / heads else { return nil }
        let headDim = args.pleEmbedDim / heads
        let primes = Qwen4ExpNGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: 0, count: heads * args.pleLayerIds.count)
        var fileBytes = 0
        for url in files {
            let size = try url.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey])
                .fileSize
            guard let size, size > 0, size <= Int.max - fileBytes else { return nil }
            fileBytes += size
        }

        var layers = [Int: Layer]()
        var names = Set<String>()
        var bytes = 0
        var reassembly = 0
        for (i, id) in args.pleLayerIds.enumerated() {
            let sizes = Array(primes[i * heads ..< (i + 1) * heads])
            guard
                let storage = try Qwen4NGramStorage.open(
                    files: files, layerIndex: id - 1, sizes: sizes, headDim: headDim,
                    quantization: quantization),
                storage.byteCount <= fileBytes - bytes,
                names.isDisjoint(with: storage.names)
            else { return nil }
            layers[id - 1] = Layer(sizes: sizes, headDim: headDim, storage: storage)
            names.formUnion(storage.names)
            bytes += storage.byteCount
            if storage.names.contains(where: { $0.contains(".ngram_embedding.shard") }) {
                reassembly += storage.byteCount
            }
        }
        return Self(
            layers: layers, names: names, files: files, fileBytes: fileBytes,
            byteCount: bytes, reassemblyBytes: reassembly)
    }

    fileprivate func validateFiles() throws {
        for layer in layers.values { try layer.storage.validateFiles() }
    }

    func install(in model: BaseLanguageModel, checkpoint: inout ModelCheckpoint) throws {
        guard let model = model as? any Qwen4NGramModel else {
            throw ModelFactoryError.invalidConfiguration("Expected Qwen4 for file-backed n-grams")
        }
        try validateFiles()
        try model.qwen4Backbone.installNGramStorage(self, checkpoint: &checkpoint)
    }
}
