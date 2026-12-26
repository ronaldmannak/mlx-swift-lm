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

    func needsCompactAttention(width: Int) -> Bool {
        lengths.contains { $0 < width }
    }

    /// Masking the left padding still changes SDPA's reduction order. Remove
    /// those columns from the forward while leaving the shared cache intact.
    func attend(
        _ attention: Inkling2Attention, cache: KVCache, queries: MLXArray,
        keys: MLXArray, values: MLXArray, positionBias: MLXArray, sinks: MLXArray,
        positions: MLXArray, stored: MLXArray
    ) -> MLXArray {
        let width = keys.dim(2)
        let start = (cache as? BatchRotatingKVCache)?.ringWriteIndex
        let outputs = lengths.indices.map { row in
            let range = row ..< row + 1
            func live(_ array: MLXArray, axis: Int) -> MLXArray {
                let slice = array[range]
                guard lengths[row] < width else { return slice }
                let ordered = start.map { MLX.roll(slice, shift: -$0, axis: axis) } ?? slice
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
