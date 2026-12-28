// Copyright © 2026 PicoMLX

import MLX
import MLXNN

// Keep the one-token affine reduction (16 values per lane for Q4, 8 for Q6 and Q8).
// Verification rows reuse the same packed weights and quantization parameters.
private enum VerificationProjectionKernel {
    private static let body = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup * 4;
        const uint start = threadgroup_position_in_grid.y * Rows;
        constexpr ushort Values = Bits == 4 ? 16 : 8;
        float acc[Rows][4] = {};
        for (uint k = lane * Values; k < K; k += 32 * Values) {
            float values[Rows][Values];
            float sums[Rows] = {};
            for (ushort t = 0; t < Rows; ++t) {
                for (ushort i = 0; i < Values; ++i) {
                    values[t][i] = float(x[min(start + t, count - 1) * K + k + i]);
                    if constexpr (Bits == 8) sums[t] += values[t][i];
                }
                if constexpr (Bits == 4 || Bits == 6) {
                    // Match qmv_fast's groups of four and its scaled Q4 operands.
                    for (ushort i = 0; i < Values; i += 4) {
                        sums[t] += values[t][i] + values[t][i+1] + values[t][i+2] + values[t][i+3];
                        if constexpr (Bits == 4) {
                            values[t][i+1] /= 16.0f;
                            values[t][i+2] /= 256.0f;
                            values[t][i+3] /= 4096.0f;
                        }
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
                } else if constexpr (Bits == 4) {
                    const uint word = offset / 8;
                    const ushort4 packed = as_type<ushort4>(uint2(weight[word], weight[word + 1]));
                    for (ushort i = 0; i < Values; i += 4) {
                        const ushort q = packed[i / 4];
                        for (ushort t = 0; t < Rows; ++t) {
                            dots[t] += values[t][i] * (q & 0x000f) + values[t][i+1] * (q & 0x00f0)
                                + values[t][i+2] * (q & 0x0f00) + values[t][i+3] * (q & 0xf000);
                        }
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
        """

    private static let dense = "const uint count = x_shape[0] * x_shape[1];\n" + body

    static let single = MLXFast.metalKernel(
        name: "shared_verify_affine",
        inputNames: ["x", "weight", "scales", "biases"],
        outputNames: ["output"], source: dense, ensureRowContiguous: true)

    // Each grid plane runs the same reduction on its own checkpoint buffers. Store
    // both BF16 results before the existing SwiGLU, just as in separate dispatches.
    static let pair = MLXFast.metalKernel(
        name: "paired_verify_affine",
        inputNames: ["x", "gateW", "gateS", "gateB", "upW", "upS", "upB"],
        outputNames: ["gateOut", "upOut"],
        source: """
            const bool up = threadgroup_position_in_grid.z == 1;
            const device uint *weight = up ? upW : gateW;
            const device T *scales = up ? upS : gateS;
            const device T *biases = up ? upB : gateB;
            device T *output = up ? upOut : gateOut;

            """ + dense, ensureRowContiguous: true)

    // One plane per (assignment, projection). Route order is already the order
    // needed by the combine kernel, so no sort or repeated input rows are needed.
    static let routed = MLXFast.metalKernel(
        name: "qwen4_verify_routed_pair",
        inputNames: ["hidden", "ids", "gateW", "gateS", "gateB", "upW", "upS", "upB"],
        outputNames: ["gateOut", "upOut"],
        source: """
            constexpr uint count = 1;
            const uint plane = threadgroup_position_in_grid.z;
            const bool up = plane >= Routes;
            const uint route = up ? plane - Routes : plane;
            const uint expert = ids[route];
            const device T *x = hidden + (route / 8) * K;
            const device uint *weight = (up ? upW : gateW) + expert * V * (K / 8);
            const device T *scales = (up ? upS : gateS) + expert * V * (K / 64);
            const device T *biases = (up ? upB : gateB) + expert * V * (K / 64);
            device T *output = (up ? upOut : gateOut) + route * V;

            """ + body, ensureRowContiguous: true)
}

/// Project valid top-eight IDs from the resident router in their original order.
func routedQwen4Verification(_ mlp: SwitchGLU, _ x: MLXArray, indices: MLXArray) -> MLXArray? {
    let experts = mlp.numExperts
    func inputs(_ layer: SwitchLinear, k: Int, v: Int)
        -> (weight: MLXArray, scales: MLXArray, biases: MLXArray)?
    {
        guard type(of: layer) == QuantizedSwitchLinear.self,
            let q = layer as? QuantizedSwitchLinear, q.mode == .affine, q.bits == 4,
            q.groupSize == 64, q.bias == nil, let biases = q.biases,
            q.weight.shape == [experts, v, k / 8], q.weight.dtype == .uint32,
            q.scales.shape == [experts, v, k / 64], q.scales.dtype == .bfloat16,
            biases.shape == q.scales.shape, biases.dtype == .bfloat16
        else { return nil }
        return (q.weight, q.scales, biases)
    }
    // With at most 24 assignments and at least 8 experts, MLX's sorted gather
    // also uses one-row qmv_fast (fewer than four assignments per expert on average).
    guard Qwen4Verification.routedQ4, Qwen4Verification.chatQ4,
        x.ndim == 3, x.dim(0) == 1, (2 ... 3).contains(x.dim(1)),
        x.dim(2) == 2048, x.dtype == .bfloat16, Device.defaultDevice().deviceType == .gpu,
        indices.shape == [1, x.dim(1), 8], indices.dtype == .uint32,
        type(of: mlp) == SwitchGLU.self, mlp.inputDims == 2048, mlp.hiddenDims == 512,
        (8 ... 256).contains(experts),
        let activate = mlp.activationProduct,
        let gate = inputs(mlp.gateProj, k: 2048, v: 512),
        let up = inputs(mlp.upProj, k: 2048, v: 512),
        inputs(mlp.downProj, k: 512, v: 2048) != nil
    else { return nil }

    let routes = indices.size
    let pair = VerificationProjectionKernel.routed(
        [x, indices, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases],
        template: [
            ("Bits", 4), ("K", 2048), ("V", 512), ("Rows", 1), ("Routes", routes), ("T", x.dtype),
        ],
        grid: (512 / 8 * 64, 1, 2 * routes), threadGroup: (64, 1, 1),
        outputShapes: [[routes, 1, 512], [routes, 1, 512]], outputDTypes: [x.dtype, x.dtype])
    Qwen4Verification.observeRoutes?(routes)
    let hidden = activate(pair[0], pair[1])
    return mlp.downProj(hidden, indices.flattened()).reshaped(1, x.dim(1), 8, 2048)
}

func pairedQwen4Verification(_ gate: Linear, _ up: Linear, _ x: MLXArray)
    -> (gate: MLXArray, up: MLXArray)?
{
    func inputs(_ layer: Linear) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray)? {
        guard type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear,
            q.mode == .affine, q.bits == 4, q.groupSize == 64, q.bias == nil,
            q.globalScale == nil, let biases = q.biases,
            q.weight.shape == [512, 256], q.weight.dtype == .uint32,
            q.scales.shape == [512, 32], q.scales.dtype == .bfloat16,
            biases.shape == [512, 32], biases.dtype == .bfloat16
        else { return nil }
        return (q.weight, q.scales, biases)
    }
    guard Qwen4Verification.pairQ4, Qwen4Verification.chatQ4,
        x.ndim == 3, x.dim(0) == 1, (2 ... 3).contains(x.dim(1)),
        x.dim(2) == 2048, x.dtype == .bfloat16, Device.defaultDevice().deviceType == .gpu,
        let a = inputs(gate), let b = inputs(up)
    else { return nil }
    let rows = x.dim(1)
    let outputs = VerificationProjectionKernel.pair(
        [x, a.weight, a.scales, a.biases, b.weight, b.scales, b.biases],
        template: [("Bits", 4), ("K", 2048), ("V", 512), ("Rows", rows), ("T", x.dtype)],
        grid: (512 / 8 * 64, 1, 2), threadGroup: (64, 1, 1),
        outputShapes: [[1, rows, 512], [1, rows, 512]], outputDTypes: [x.dtype, x.dtype])
    Qwen4Verification.observeOutput?(x.dim(2))
    return (outputs[0], outputs[1])
}

/// DFlash2 reuses the one-token Q4 reduction for two dense rows. Unsupported
/// layouts must not enter the default multi-row matrix kernel.
package func dflash2Projection(_ layer: Linear, _ x: MLXArray) -> MLXArray {
    guard x.ndim == 3, x.dim(0) == 1, x.dim(1) == 2 else { return layer(x) }
    guard x.dtype == .bfloat16, Device.defaultDevice().deviceType == .gpu,
        type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear,
        q.bits == 4, x.dim(2).isMultiple(of: 512),
        let shared = sharedProjection(q, x, tile: 2, dflash2: true)
    else { return decodeOrderProjection(layer, x, decodeOrder: true) }
    DFlash2Profile.projectionCounter?.count.withLock { $0 += 1 }
    return shared
}

private func sharedProjection(
    _ q: QuantizedLinear, _ hidden: MLXArray, tile: Int, dflash2: Bool = false
) -> MLXArray? {
    guard q.mode == .affine, q.bits == 8 || q.bits == 6 || q.bits == 4, q.groupSize == 64,
        q.bias == nil, q.globalScale == nil, let biases = q.biases, q.weight.ndim == 2,
        q.weight.dtype == .uint32, q.scales.dtype == hidden.dtype, biases.dtype == hidden.dtype
    else { return nil }
    let rows = hidden.dim(0) * hidden.dim(1)
    let k = hidden.dim(2)
    let v = q.weight.dim(0)
    guard k > 0, k.isMultiple(of: 256), v > 0, v.isMultiple(of: 8),
        k <= Int(Int32.max) / v, q.weight.dim(1) == (k / 32) * q.bits,
        q.scales.shape == [v, k / 64], biases.shape == q.scales.shape
    else { return nil }
    if q.bits == 4 && !dflash2 {
        // The 35B-A3B attention and DeltaNet outputs use eight 512-value qmv_fast
        // steps. The shared expert down projection uses one. Neither has a tail.
        let sharedOutput = v == 2048 && (k == 4096 || k == 512) && Qwen4Verification.expandedQ4
        guard (2 ... 3).contains(rows), k == 2048 || sharedOutput else { return nil }
        if sharedOutput { Qwen4Verification.observeOutput?(k) }
    }
    return VerificationProjectionKernel.single(
        [hidden, q.weight, q.scales, biases],
        template: [("Bits", q.bits), ("K", k), ("V", v), ("Rows", tile), ("T", hidden.dtype)],
        grid: (v / 8 * 64, (rows + tile - 1) / tile, 1), threadGroup: (64, 1, 1),
        outputShapes: [[hidden.dim(0), hidden.dim(1), v]], outputDTypes: [hidden.dtype])[0]
}

// Based on PicoMLX's NemoSharedHead at 11327453. Keep the verification block in a
// single dispatch, sharing each load over at most four rows to limit registers.
package enum Qwen4Verification {
    @TaskLocal package static var shareWeights = false
    @TaskLocal package static var chatQ4 = false
    @TaskLocal static var observeLayer: (@Sendable (Int, Int, String, Double) -> Void)?
    @TaskLocal package static var expandedQ4 = false
    @TaskLocal package static var pairQ4 = false
    @TaskLocal package static var routedQ4 = false
    @TaskLocal package static var observeRoutes: (@Sendable (Int) -> Void)?
    @TaskLocal package static var observeOutput: (@Sendable (Int) -> Void)?
}

package func qwen4Projection(_ layer: Linear, _ x: MLXArray, decodeOrder: Bool, bits: Int = 8)
    -> MLXArray
{
    if decodeOrder, Qwen4Verification.chatQ4,
        let output = sharedVerificationProjection(layer, x, bits: 4)
    {
        return output
    }
    if decodeOrder, Qwen4Verification.shareWeights, bits != 4,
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
