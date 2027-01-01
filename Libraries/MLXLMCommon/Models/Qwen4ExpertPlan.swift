// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation

/// A local 35B A3B affine 4-bit checkpoint with file-backed experts and n-grams.
/// Keep the files immutable until the model and all pending GPU work are released.
/// Each load creates a private decode buffer and adaptive cache.
public struct Qwen4ExpertPlan: Sendable, Equatable {
    package let ngrams: Qwen4NGramPlan
    private let config: Data
    private let shards: [ExpertShardIdentity]

    /// Packed weights omitted from the resident model, including the n-gram tables.
    public let offloadedBytes: Int
    /// A 64-expert prompt tile can coexist with the persistent decode buffer.
    public var bufferBytes: Int { cacheBytes + ((108 + 14) << 20) }
    private let cacheBytes: Int

    /// Allow paired GPU lookup for unpadded single-token decode at 192 slots per layer.
    /// Smaller grants, multi-token verification and memory pressure use CPU selection.
    /// Complete banks always use the resident path.
    public var allowsGPUExpertLookup: Bool = false

    /// Enough for every routed expert.
    public static let maximumCacheBytes = 256 * Qwen4ExpertPages.AdaptiveCache.bytesPerSlot

    /// Round a byte ceiling down to a supported grant across all 40 expert layers.
    public static func cacheBytes(within budget: Int) -> Int {
        typealias Cache = Qwen4ExpertPages.AdaptiveCache
        return Cache.tier(within: budget) * Cache.bytesPerSlot
    }

    /// Validate all projections before reducing the weight reservation. The cache
    /// adapts to live headroom within this caller-supplied ceiling.
    public static func prepare(in directory: URL, cacheBytes: Int) throws -> Self {
        guard (0 ... maximumCacheBytes).contains(cacheBytes),
            let ngrams = try Qwen4NGramPlan.prepare(in: directory)
        else { throw Qwen4ExpertPages.invalid("unsupported checkpoint or cache budget") }
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let shards = try ngrams.files.map(ExpertShardIdentity.init)
        let pages = try makePages(directory, config, .mapped)
        return Self(
            ngrams: ngrams, config: config, shards: shards,
            offloadedBytes: ngrams.byteCount + pages.byteCount, cacheBytes: cacheBytes)
    }

    private static func makePages(
        _ directory: URL, _ config: Data, _ decode: Qwen4ExpertPages.DecodeMode,
        lookup: Qwen4ExpertPages.LookupMode = .cpu
    ) throws -> Qwen4ExpertPages {
        let decoder = JSONDecoder.json5()
        let args = try decoder.decode(Qwen4ExpConfiguration.self, from: config)
        try args.validateModelConfiguration()
        guard
            let quantization = try decoder.decode(BaseConfiguration.self, from: config)
                .perLayerQuantization
        else { throw Qwen4ExpertPages.invalid("missing quantization") }
        return try Qwen4ExpertPages(
            directory: directory, configuration: args, quantization: quantization, decode: decode,
            lookup: lookup)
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
        return try Self.makePages(
            directory, data, .adaptive(budget: cacheBytes),
            lookup: allowsGPUExpertLookup ? .automatic : .cpu)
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
