// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN

/// The ordered helpers keep the time axis independent. A batch of concurrent
/// requests has one token each, so use that axis for the rows instead.
func inkling2Projection(
    _ layer: Linear, _ x: MLXArray, decodeOrder: Bool
) -> MLXArray {
    guard decodeOrder, x.dim(0) > 1, x.dim(1) == 1 else {
        return decodeOrderProjection(layer, x, decodeOrder: decodeOrder)
    }
    return decodeOrderProjection(layer, x.swappedAxes(0, 1), decodeOrder: true).swappedAxes(0, 1)
}

func inkling2MatrixVector(_ weight: MLXArray, _ x: MLXArray) -> MLXArray {
    guard x.dim(0) > 1, x.dim(1) == 1 else { return decodeOrderMatrixVector(weight, x) }
    return decodeOrderMatrixVector(weight, x.swappedAxes(0, 1)).swappedAxes(0, 1)
}

/// For repeatable one-token decode only. A global layer tracks the actual
/// lengths on the host even while the sliding layers keep left padding.
package struct Inkling2DecodeRows {
    private let lengths: [Int]

    init?(embeddings: MLXArray, cache: [KVCache]?) {
        guard RepeatableDecode.isOn, inkling2UsesKernels(), embeddings.dim(1) == 1,
            let global = cache?.first(where: { $0 is BatchKVCache }) as? BatchKVCache,
            global.batchSize == embeddings.dim(0)
        else { return nil }
        let offsets = global.batchOffset.asArray(Int32.self)
        guard offsets.allSatisfy({ $0 >= 0 }) else { return nil }
        lengths = offsets.map { Int($0) + 1 }
    }

    private func shift(row: Int, width: Int, cache: KVCache) -> Int {
        guard let ring = cache as? BatchRotatingKVCache else { return 0 }
        let start = ring.ringWriteIndex ?? 0
        guard lengths[row] >= width else { return -start }
        guard let origins = ring.mergedRingOrigins else { return 0 }
        // Long and chunked prefills can start the solo ring at a nonzero origin.
        let solo = (lengths[row] - origins[row]) % width
        return solo - start
    }

    func needsCompactAttention(width: Int, cache: KVCache) -> Bool {
        lengths.indices.contains {
            lengths[$0] < width || shift(row: $0, width: width, cache: cache) != 0
        }
    }

    /// SDPA reduction order depends on both padding and the physical ring
    /// layout. Reorder only the attention inputs, leaving the batch intact.
    func attend(
        _ attention: Inkling2Attention, cache: KVCache, queries: MLXArray,
        keys: MLXArray, values: MLXArray, positionBias: MLXArray, sinks: MLXArray,
        positions: MLXArray, stored: MLXArray
    ) -> MLXArray {
        let width = keys.dim(2)
        let outputs = lengths.indices.map { row in
            let range = row ..< row + 1
            let rotation = shift(row: row, width: width, cache: cache)
            func live(_ array: MLXArray, axis: Int) -> MLXArray {
                let slice = array[range]
                let ordered = rotation == 0 ? slice : MLX.roll(slice, shift: rotation, axis: axis)
                guard lengths[row] < width else { return ordered }
                let first = width - lengths[row]
                return axis == 1 ? ordered[0..., first...] : ordered[.ellipsis, first..., 0...]
            }
            return attention.decodeAttention(
                queries: queries[range], keys: live(keys, axis: 2), values: live(values, axis: 2),
                positionBias: positionBias[range], sinks: sinks[range],
                queryPositions: positions[range], storedKeyPositions: live(stored, axis: 1))
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs)
    }
}
