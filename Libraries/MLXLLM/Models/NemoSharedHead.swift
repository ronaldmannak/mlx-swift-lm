// Copyright © 2026 PicoMLX

import MLX
import MLXNN

// Keep the affine Q8 decode reduction (eight values per lane, 32 lanes).
// Verification rows reuse the same packed weights and quantization parameters.
private let nemoSharedHead = MLXFast.metalKernel(
    name: "nemo_verify_affine8",
    inputNames: ["x", "weight", "scales", "biases"],
    outputNames: ["output"],
    source: """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup * 4;
        const uint start = threadgroup_position_in_grid.y * Rows;
        const uint count = x_shape[0] * x_shape[1];
        float acc[Rows][4] = {};
        for (uint k = lane * 8; k < K; k += 256) {
            float values[Rows][8];
            float sums[Rows] = {};
            for (ushort t = 0; t < Rows; ++t) {
                for (ushort i = 0; i < 8; ++i) {
                    values[t][i] = float(x[min(start + t, count - 1) * K + k + i]);
                    sums[t] += values[t][i];
                }
            }
            for (ushort j = 0; j < 4; ++j) {
                uint offset = (first + j) * K + k;
                float scale = float(scales[offset / 64]);
                float bias = float(biases[offset / 64]);
                const device uchar *w = reinterpret_cast<const device uchar *>(weight) + offset;
                float dots[Rows] = {};
                for (ushort i = 0; i < 8; ++i) {
                    float q = float(w[i]);
                    for (ushort t = 0; t < Rows; ++t) dots[t] += values[t][i] * q;
                }
                for (ushort t = 0; t < Rows; ++t)
                    acc[t][j] += scale * dots[t] + sums[t] * bias;
            }
        }
        for (ushort t = 0; t < Rows; ++t) {
            for (ushort j = 0; j < 4; ++j) {
                float logit = simd_sum(acc[t][j]);
                if (lane == 0 && start + t < count) output[(start + t) * V + first + j] = T(logit);
            }
        }
        """)

func nemoSharedVerificationProjection(_ layer: Linear, _ hidden: MLXArray) -> MLXArray? {
    guard Device.defaultDevice().deviceType == .gpu, hidden.ndim == 3, hidden.dim(0) == 1,
        (2 ... 5).contains(hidden.dim(1)), hidden.dtype == .bfloat16,
        type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear
    else { return nil }
    return sharedProjection(q, hidden, tile: hidden.dim(1))
}

package func nemoSharedDecodeProjection(
    _ q: QuantizedLinear, _ hidden: MLXArray, tile: Int = 4
) -> MLXArray? {
    guard Device.defaultDevice().deviceType == .gpu, hidden.ndim == 3,
        tile == 4 || tile == 8, (2 ... 16).contains(hidden.dim(0)), hidden.dim(1) == 1,
        hidden.dtype == .bfloat16
    else { return nil }
    return sharedProjection(q, hidden, tile: min(tile, hidden.dim(0)))
}

private func sharedProjection(_ q: QuantizedLinear, _ hidden: MLXArray, tile: Int) -> MLXArray? {
    guard q.mode == .affine, q.bits == 8, q.groupSize == 64, q.bias == nil,
        q.globalScale == nil, let biases = q.biases, q.weight.ndim == 2,
        q.weight.dtype == .uint32, q.scales.dtype == hidden.dtype, biases.dtype == hidden.dtype
    else { return nil }
    let rows = hidden.dim(0) * hidden.dim(1)
    let k = hidden.dim(2)
    let v = q.weight.dim(0)
    guard k > 0, k.isMultiple(of: 256), v > 0, v.isMultiple(of: 8),
        k <= Int(Int32.max) / v, q.weight.dim(1) == k / 4,
        q.scales.shape == [v, k / 64], biases.shape == q.scales.shape
    else { return nil }
    return nemoSharedHead(
        [hidden, q.weight, q.scales, biases],
        template: [("K", k), ("V", v), ("Rows", tile), ("T", hidden.dtype)],
        grid: (v / 8 * 64, (rows + tile - 1) / tile, 1), threadGroup: (64, 1, 1),
        outputShapes: [[hidden.dim(0), hidden.dim(1), v]], outputDTypes: [hidden.dtype])[0]
}
