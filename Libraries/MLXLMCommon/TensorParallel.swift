// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

/// A model that can keep only its share of the weights, so that a group of processes
/// runs it together with tensor parallelism.
///
/// ``loadShardedWeights(modelDirectory:model:group:quantization:perLayerQuantization:weightFileSelection:qwen4NGramPolicy:)``
/// shards a model through this protocol before it reads the weights. Port of the `shard`
/// methods of mlx-lm's models.
public protocol TensorParallelModel {
    /// Keep this process' share of the model.
    ///
    /// Every process in `group` holds the same weights and calls this before its first
    /// forward pass; they must then run the same forward passes in the same order. A
    /// group of one keeps every weight. Throws when a dimension does not divide by the
    /// group size; discard the model then.
    func shard(group: MLXDistributed.Group) throws
}

/// The image and video rows and token positions for a single prompt or one chunk of it.
public struct TensorParallelImageInput {
    /// One row per placeholder, in the text embedding dtype, shaped [N, hidden].
    public let features: MLXArray
    /// Increasing token indices relative to the start of this chunk.
    public let indices: [Int]
    /// Int32 positions for every token, shaped [length, axes], or nil for ordinary text positions.
    public let positions: MLXArray?

    public init(features: MLXArray, indices: [Int], positions: MLXArray?) {
        self.features = features
        self.indices = indices
        self.positions = positions
    }

    package func insert(into embeddings: MLXArray) {
        guard !indices.isEmpty else { return }
        embeddings[0, MLXArray(indices), 0...] = features
    }
}

extension TensorParallelImageInput {
    /// Select a prefill chunk. Placeholder indices become chunk-relative, while
    /// rotary positions keep their original values even in text-only chunks.
    public func slice(_ range: Range<Int>) -> TensorParallelImageInput {
        func firstRow(atOrAfter token: Int) -> Int {
            var low = 0
            var high = indices.count
            while low < high {
                let mid = low + (high - low) / 2
                if indices[mid] < token {
                    low = mid + 1
                } else {
                    high = mid
                }
            }
            return low
        }

        let rows = firstRow(atOrAfter: range.lowerBound) ..< firstRow(atOrAfter: range.upperBound)
        return TensorParallelImageInput(
            features: features[rows], indices: indices[rows].map { $0 - range.lowerBound },
            positions: positions?[range])
    }

    /// One prompt's rows from several kinds of media, in placeholder order.
    package static func merging(_ parts: [TensorParallelImageInput], positions: MLXArray?)
        -> TensorParallelImageInput
    {
        if parts.count == 1 {
            return .init(
                features: parts[0].features, indices: parts[0].indices, positions: positions)
        }
        let indices = parts.flatMap(\.indices)
        let order = indices.indices.sorted { indices[$0] < indices[$1] }
        return .init(
            features: concatenated(parts.map(\.features), axis: 0)[MLXArray(order)],
            indices: order.map { indices[$0] }, positions: positions)
    }
}

/// A language shard that can prefill image features computed by the host.
public protocol TensorParallelImageModel: TensorParallelModel {
    var imageFeatureWidth: Int { get }
    /// Zero when the model derives positions from its cache.
    var imagePositionWidth: Int { get }
    var imagePlaceholderID: Int { get }

    /// Run one aligned chunk on every rank. Tokens have shape [1, length].
    /// A chunk with no placeholders still needs any positions supplied by the encoder.
    func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
}

/// The host holds the full vision tower alongside its language shard.
public protocol TensorParallelImageEncoder: TensorParallelImageModel {
    /// The token that each video row replaces, or nil when the model does not take video here.
    var videoPlaceholderID: Int? { get }

    /// Encode a complete unpadded prompt with images, video or both, starting from an empty cache.
    /// The members place the rows by index, so they need no video support of their own.
    func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput

    /// The bytes ``encodeImages(_:)`` works in for media with these patch grids, besides its
    /// input and its rows, for a host to reserve first. Zero when the model has no estimate.
    func encodingBytes(images: [THW], video: [THW]) -> Int
}

extension TensorParallelImageEncoder {
    public var videoPlaceholderID: Int? { nil }
    public func encodingBytes(images: [THW], video: [THW]) -> Int { 0 }
}

/// Why a model cannot be sharded.
public enum TensorParallelError: Error, Equatable {
    /// The model holds unfused LoRA or DoRA layers, which sharding would drop. Fuse the
    /// adapters into the model first.
    case unfusedAdapters

    /// The model already holds shards.
    case alreadySharded
}

/// Throws when sharding `model` would drop its adapters or split its shards again.
package func validateShardable(_ model: Module) throws {
    let modules = model.modules()
    let sharded = modules.contains {
        $0 is AllToShardedLinear || $0 is ShardedToAllLinear
            || $0 is QuantizedAllToShardedLinear || $0 is QuantizedShardedToAllLinear
    }
    guard !sharded else { throw TensorParallelError.alreadySharded }
    guard !modules.contains(where: { $0 is LoRALayer }) else {
        throw TensorParallelError.unfusedAdapters
    }
}

/// Throws when a named dimension does not divide by the group `size`, before any layer
/// is sharded.
package func requireDivisible(_ dimensions: KeyValuePairs<String, Int>, by size: Int) throws {
    for (name, count) in dimensions where count % size != 0 {
        throw ShardingError.indivisible(dimension: name, of: count, across: size)
    }
}

/// Splits an expert's hidden width: the gate and up projections by output row, the down
/// projection by input column. The down projection's bias applies to the summed result,
/// so it stays whole.
package func expertSharding(_ path: String, _ weight: MLXArray) -> (axis: Int, segments: Segments)?
{
    if path.hasPrefix("down_proj.") {
        return path.hasSuffix(".bias") ? nil : (-1, .count(1))
    }
    return path.hasSuffix(".bias") ? (-1, .count(1)) : (weight.ndim - 2, .count(1))
}

extension FusedGateUpSwitchGLU {
    package func validateExpertSharding(size: Int) throws {
        try requireDivisible(["expert width": hiddenDims], by: size)
        if let q = downProj as? any Quantized, !(hiddenDims / size).isMultiple(of: q.groupSize) {
            throw ShardingError.quantizationGroup(
                inputDimensions: hiddenDims, groupSize: q.groupSize, across: size)
        }
    }

    /// Split gate and up separately so every channel stays with its partner.
    /// The caller sums the partial down projections across ranks.
    package func shardExperts(group: MLXDistributed.Group) throws {
        try shardInPlace(gateUpProj, sharding: .allToSharded, segments: .count(2), group: group)
        try shardInPlace(downProj, sharding: .shardedToAll, group: group)
    }
}

extension Module {
    /// Replaces `Linear` children with this process' shards. The `allToSharded` keys
    /// split their outputs; the `shardedToAll` keys split their inputs and sum the
    /// results across `group`.
    package func shardLinears(
        allToSharded: [String] = [], shardedToAll: [String] = [], group: MLXDistributed.Group
    ) throws {
        let children = children()
        var sharded = [String: NestedItem<String, Module>]()
        for (keys, sharding) in [
            (allToSharded, ShardingType.allToSharded), (shardedToAll, .shardedToAll),
        ] {
            for key in keys {
                guard case .value(let layer as Linear) = children[key] else {
                    preconditionFailure("\(key) is not a Linear child of \(type(of: self))")
                }
                sharded[key] = .value(try shardLinear(layer, sharding: sharding, group: group))
            }
        }
        try update(modules: ModuleChildren(values: sharded), verify: [])
    }
}
