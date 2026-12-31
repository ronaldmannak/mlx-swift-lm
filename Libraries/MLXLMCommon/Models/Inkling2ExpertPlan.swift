// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation

/// A validated local affine Mini checkpoint. Keep its shards immutable through generation.
/// Each load creates private banks of expert rows shared by all loop passes.
public struct Inkling2ExpertPlan: Sendable, Equatable {
    /// Decode storage for all 128 experts in 24 physical layers.
    public static let maximumCacheBytes = 10206 << 20

    private let config: Data
    private let files: [URL]
    private let shards: [ExpertShardIdentity]
    private let cacheBytes: Int

    /// Subtract the packed experts before charging bufferBytes. A positional
    /// cache can keep the original tensors for its immutable layers.
    public let offloadedBytes: Int
    /// Eight slots per distinct layout, so every request can read a complete route.
    public let minimumCacheBytes: Int

    /// Include prompt scratch even when an earlier request filled the decode bank.
    public var bufferBytes: Int { cacheBytes + scratchBytes + (1 << 20) }
    /// One layer of prompt workspace per packed layout, excluding the decode bank.
    public let scratchBytes: Int

    public static func prepare(in directory: URL, cacheBytes: Int) throws -> Self {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let files = try safetensorWeightURLs(in: directory)
        let shards = try files.map(ExpertShardIdentity.init)
        let pages = try makePages(directory: directory, data: data, cacheBytes: cacheBytes)
        let total = pages.layers.reduce(0) { $0 + $1.tensors.reduce(0) { $0 + $1.spec.count } }
        return Self(
            config: data, files: files, shards: shards, cacheBytes: pages.decodeBudget,
            offloadedBytes: total, minimumCacheBytes: max(27 << 20, pages.minimumCacheBytes),
            scratchBytes: pages.scratchBytes)
    }

    private static func makePages(directory: URL, data: Data, cacheBytes: Int) throws
        -> Inkling2ExpertPages
    {
        let decoder = JSONDecoder.json5()
        let config = try decoder.decode(Inkling2Configuration.self, from: data)
        guard
            let quantization = try decoder.decode(BaseConfiguration.self, from: data)
                .perLayerQuantization
        else {
            throw Inkling2ExpertPages.invalid("missing quantization")
        }
        return try Inkling2ExpertPages(
            directory: directory, configuration: config,
            quantization: quantization, cacheBytes: cacheBytes, readMode: .positional)
    }

    package func open(_ configuration: ResolvedModelConfiguration, data: Data) throws
        -> Inkling2ExpertPages
    {
        let directory = configuration.modelDirectory
        guard configuration.tensorParallelGroup == nil, configuration.qwen4ExpertPlan == nil,
            configuration.weightFileSelection == .automatic, data == config,
            try safetensorWeightURLs(in: directory) == files,
            try files.map(ExpertShardIdentity.init) == shards
        else { throw Inkling2ExpertPages.invalid("checkpoint or loading mode changed") }
        return try Self.makePages(directory: directory, data: data, cacheBytes: cacheBytes)
    }
}
