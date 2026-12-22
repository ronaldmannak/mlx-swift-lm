// Copyright © 2026 PicoMLX

import MLX
import MLXNN

// Keep the affine Q8 and Q6 decode reduction (eight values per lane, 32 lanes).
// Verification rows reuse the same packed weights and quantization parameters.
private let sharedVerificationHead = MLXFast.metalKernel(
    name: "shared_verify_affine",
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
                    if constexpr (Bits == 8) sums[t] += values[t][i];
                }
                if constexpr (Bits == 6) {
                    // Preserve MLX qmv_fast's two four-element sums per lane.
                    for (ushort i = 0; i < 8; i += 4) {
                        sums[t] += values[t][i] + values[t][i+1] + values[t][i+2] + values[t][i+3];
                    }
                }
            }
            for (ushort j = 0; j < 4; ++j) {
                uint offset = (first + j) * K + k;
                float scale = float(scales[offset / 64]);
                float bias = float(biases[offset / 64]);
                const device uchar *w = reinterpret_cast<const device uchar *>(weight) + (offset / 8) * Bits;
                float dots[Rows] = {};
                if constexpr (Bits == 8) {
                    for (ushort i = 0; i < 8; ++i) {
                        float q = float(w[i]);
                        for (ushort t = 0; t < Rows; ++t) dots[t] += values[t][i] * q;
                    }
                } else {
                    // Q6 packs four values in three bytes. Retain the split
                    // products for the two values spanning byte boundaries.
                    for (ushort i = 0; i < 8; i += 4, w += 3) {
                        for (ushort t = 0; t < Rows; ++t) {
                            dots[t] += (w[0] & 63) * values[t][i];
                            dots[t] += (w[0] & 192) * (values[t][i+1] / 64.0f);
                            dots[t] += (w[1] & 15) * (values[t][i+1] * 4.0f);
                            dots[t] += (w[1] & 240) * (values[t][i+2] / 16.0f);
                            dots[t] += (w[2] & 3) * (values[t][i+2] * 16.0f);
                            dots[t] += (w[2] & 252) * (values[t][i+3] / 4.0f);
                        }
                    }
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

private func sharedProjection(_ q: QuantizedLinear, _ hidden: MLXArray, tile: Int) -> MLXArray? {
    guard q.mode == .affine, q.bits == 8 || q.bits == 6, q.groupSize == 64, q.bias == nil,
        q.globalScale == nil, let biases = q.biases, q.weight.ndim == 2,
        q.weight.dtype == .uint32, q.scales.dtype == hidden.dtype, biases.dtype == hidden.dtype
    else { return nil }
    let rows = hidden.dim(0) * hidden.dim(1)
    let k = hidden.dim(2)
    let v = q.weight.dim(0)
    guard k > 0, k.isMultiple(of: 256), v > 0, v.isMultiple(of: 8),
        k <= Int(Int32.max) / v, q.weight.dim(1) == (k / 32) * q.bits,
        q.scales.shape == [v, k / 64], biases.shape == q.scales.shape
    else { return nil }
    return sharedVerificationHead(
        [hidden, q.weight, q.scales, biases],
        template: [("Bits", q.bits), ("K", k), ("V", v), ("Rows", tile), ("T", hidden.dtype)],
        grid: (v / 8 * 64, (rows + tile - 1) / tile, 1), threadGroup: (64, 1, 1),
        outputShapes: [[hidden.dim(0), hidden.dim(1), v]], outputDTypes: [hidden.dtype])[0]
}

// Based on PicoMLX's NemoSharedHead at 11327453. Keep the verification block in a
// single dispatch, sharing each load over at most four rows to limit registers.
package enum Qwen4Verification {
    @TaskLocal package static var shareWeights = false
}

package func qwen4Projection(_ layer: Linear, _ x: MLXArray, decodeOrder: Bool, bits: Int = 8)
    -> MLXArray
{
    if decodeOrder, Qwen4Verification.shareWeights,
        let output = sharedVerificationProjection(layer, x, bits: bits)
    {
        return output
    }
    return decodeOrderProjection(layer, x, decodeOrder: decodeOrder)
}

func sharedVerificationProjection(_ layer: Linear, _ x: MLXArray, bits: Int) -> MLXArray? {
    guard x.ndim == 3, x.dim(0) == 1, (2 ... 16).contains(x.dim(1)), x.dtype == .bfloat16,
        type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear, q.bits == bits,
        Device.defaultDevice().deviceType == .gpu
    else { return nil }
    return sharedProjection(q, x, tile: min(4, x.dim(1)))
}
