// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation

/// A local 35B A3B affine 4-bit checkpoint with file-backed experts and n-grams.
/// Keep the files immutable until the model and all pending GPU work are released.
/// Each load creates its own expert storage.
public struct Qwen4ExpertPlan: Sendable, Equatable {
    package let ngrams: Qwen4NGramPlan
    private let config: Data
    private let shards: [ExpertShardIdentity]

    /// Packed weights omitted from the resident model, including the n-gram tables.
    public let offloadedBytes: Int
    /// Reserve this much additional memory for decode buffers and cached experts.
    public var bufferBytes: Int { cacheBytes + (14 << 20) }
    private let cacheBytes: Int
    private let fixed: Bool

    /// Enough for every routed expert.
    public static let maximumCacheBytes = 256 * Qwen4ExpertPages.AdaptiveCache.bytesPerSlot

    /// Validate all projections before reducing the weight reservation. The cache
    /// adapts to live headroom within this caller-supplied ceiling.
    public static func prepare(in directory: URL, cacheBytes: Int) throws -> Self {
        try prepare(in: directory, cacheBytes: cacheBytes, fixed: false)
    }

    /// Load every expert into an immutable bank at model open. This reserves
    /// the full cache and cannot shrink under pressure. Use only when the model,
    /// all banks and inference buffers can remain resident for the entire session.
    /// Opening fails if the adaptive capacity check cannot admit the full bank.
    public static func prepareFixed(in directory: URL) throws -> Self {
        try prepare(in: directory, cacheBytes: maximumCacheBytes, fixed: true)
    }

    private static func prepare(in directory: URL, cacheBytes: Int, fixed: Bool) throws -> Self {
        guard (0 ... maximumCacheBytes).contains(cacheBytes),
            let ngrams = try Qwen4NGramPlan.prepare(in: directory)
        else { throw Qwen4ExpertPages.invalid("unsupported checkpoint or cache budget") }
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let shards = try ngrams.files.map(ExpertShardIdentity.init)
        let pages = try makePages(directory, config, .mapped)
        return Self(
            ngrams: ngrams, config: config, shards: shards,
            offloadedBytes: ngrams.byteCount + pages.byteCount, cacheBytes: cacheBytes, fixed: fixed
        )
    }

    private static func makePages(
        _ directory: URL, _ config: Data, _ decode: Qwen4ExpertPages.DecodeMode
    ) throws -> Qwen4ExpertPages {
        let decoder = JSONDecoder.json5()
        let args = try decoder.decode(Qwen4ExpConfiguration.self, from: config)
        try args.validateModelConfiguration()
        guard
            let quantization = try decoder.decode(BaseConfiguration.self, from: config)
                .perLayerQuantization
        else { throw Qwen4ExpertPages.invalid("missing quantization") }
        return try Qwen4ExpertPages(
            directory: directory, configuration: args, quantization: quantization, decode: decode)
    }

    package func open(_ configuration: ResolvedModelConfiguration, data: Data) throws
        -> Qwen4ExpertPages
    {
        let directory = configuration.modelDirectory
        guard configuration.tensorParallelGroup == nil,
            configuration.weightFileSelection == .automatic,
            data == config, try safetensorWeightURLs(in: directory) == ngrams.files,
            try ngrams.files.map(ExpertShardIdentity.init) == shards
        else { throw Qwen4ExpertPages.invalid("checkpoint or loading mode changed") }
        return try Self.makePages(directory, data, fixed ? .fixed : .adaptive(budget: cacheBytes))
    }
}

struct ExpertShardIdentity: Sendable, Equatable {
    let device: UInt64
    let inode: UInt64
    let size: UInt64
    let modified: Date

    init(_ url: URL) throws {
        let attributes = try FileManager.default.attributesOfItem(
            atPath: url.resolvingSymlinksInPath().path)
        guard let device = attributes[.systemNumber] as? NSNumber,
            let inode = attributes[.systemFileNumber] as? NSNumber,
            let size = attributes[.size] as? NSNumber,
            let modified = attributes[.modificationDate] as? Date
        else { throw ModelFactoryError.invalidConfiguration("Missing expert shard metadata") }
        self.device = device.uint64Value
        self.inode = inode.uint64Value
        self.size = size.uint64Value
        self.modified = modified
    }
}
