// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN

/// Preserve the one-token matrix reduction. Affine projections can broadcast their
/// weights over time without dispatching a separate matrix multiply per position.
package func decodeOrderProjection(_ layer: Linear, _ x: MLXArray, decodeOrder: Bool) -> MLXArray {
    guard decodeOrder else { return layer(x) }
    if type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear,
        q.mode == .affine, q.bias == nil, q.globalScale == nil
    {
        let result = quantizedMM(
            x.swappedAxes(0, 1), expandedDimensions(q.weight, axis: 0),
            scales: expandedDimensions(q.scales, axis: 0),
            biases: q.biases.map { expandedDimensions($0, axis: 0) },
            groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        return result.swappedAxes(0, 1)
    }
    if type(of: layer) == Linear.self, layer.bias == nil {
        return decodeOrderMatrixVector(layer.weight, x)
    }
    return concatenated(
        (0 ..< x.dim(1)).map { i in
            layer(x[0..., i ..< (i + 1), 0...].contiguous())
        }, axis: 1)
}

// With the shared matrix on the left, MLX cannot collapse the time batch into
// matrix rows. Each vector gets the same reduction as a single decode token.
func decodeOrderMatrixVector(_ weight: MLXArray, _ x: MLXArray) -> MLXArray {
    matmul(weight[.newAxis], x.transposed(1, 2, 0)).transposed(2, 0, 1)
}
