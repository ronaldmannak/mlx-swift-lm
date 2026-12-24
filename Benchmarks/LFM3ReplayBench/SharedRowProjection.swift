import MLX

/// Diagnostic Metal implementation for the pinned OptiQ affine checkpoint only.
enum SharedRowProjection {
    private static let kernel = MLXFast.metalKernel(
        name: "lfm3_shared_rows", inputNames: ["x", "w", "sc", "bi"], outputNames: ["out"],
        source: """
            // Keep the pinned qmv_fast reduction order. One lane loads 64 packed bits
            // per output channel, which all R input rows reuse.
            constexpr int V = 64 / Bits;
            constexpr int O = 4;
            int n0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * O;
            int m0 = threadgroup_position_in_grid.x * R;
            int lane = thread_index_in_simdgroup;
            float acc[O][R] = {};
            for (int z = 0; z < K; z += 32 * V) {
                int k = z + lane * V;
                float scales[O], bias[O];
                uint2 packed[O];
            #pragma clang loop unroll(full)
                for (int j = 0; j < O; j++) {
                    auto p = (n0 + j) * K + k;
                    scales[j] = float(sc[p / 64]);
                    bias[j] = float(bi[p / 64]);
                    packed[j] = ((const device uint2 *)w)[p / V];
                }
            #pragma clang loop unroll(full)
                for (int t = 0; t < R; t++) {
                    float a[V], total = 0;
                    for (int h = 0; h < V; h++) a[h] = float(x[(m0 + t) * K + k + h]);
                    if constexpr (Bits == 4) {
                        for (int h = 0; h < V; h += 4) {
                            total += a[h] + a[h + 1] + a[h + 2] + a[h + 3];
                            a[h + 1] *= 0.0625f;
                            a[h + 2] *= 0.00390625f;
                            a[h + 3] *= 0.000244140625f;
                        }
                    } else {
                        for (int h = 0; h < V; h++) total += a[h];
                    }
            #pragma clang loop unroll(full)
                    for (int j = 0; j < O; j++) {
                        float dp = 0;
                        // Four-bit groups use powers of sixteen to match the one-row dot product.
                        if constexpr (Bits == 4) {
                            ushort4 ws = as_type<ushort4>(packed[j]);
                            for (int l = 0; l < 4; l++) {
                                int h = 4 * l;
                                dp += a[h] * (ws[l] & 15) + a[h + 1] * (ws[l] & 240) +
                                      a[h + 2] * (ws[l] & 3840) + a[h + 3] * (ws[l] & 61440);
                            }
                        } else {
                            uchar4 lo = as_type<uchar4>(packed[j].x), hi = as_type<uchar4>(packed[j].y);
                            for (int l = 0; l < 4; l++) dp += a[l] * lo[l];
                            for (int l = 0; l < 4; l++) dp += a[4 + l] * hi[l];
                        }
                        acc[j][t] += scales[j] * dp + total * bias[j];
                    }
                }
            }
            for (int j = 0; j < O; j++)
                for (int t = 0; t < R; t++) {
                    float r = simd_sum(acc[j][t]);
                    if (lane == 0)
                        out[(m0 + t) * N + n0 + j] = T(r);
                }
            """, ensureRowContiguous: true)

    static func project(
        _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray?, bits: Int
    ) -> MLXArray? {
        let rows = x.dim(1)
        let channels = weight.dim(0)
        let columns = x.dim(2)
        guard let biases, [.bfloat16, .float16].contains(x.dtype),
            weight.dtype == .uint32, scales.dtype == x.dtype, biases.dtype == x.dtype,
            bits == 4 || bits == 8, rows == 2 || rows.isMultiple(of: 4),
            columns.isMultiple(of: 512), channels.isMultiple(of: 8),
            weight.shape == [channels, columns / (32 / bits)],
            scales.shape == [channels, columns / 64], biases.shape == scales.shape
        else { return nil }
        let perGroup = min(4, rows)
        return kernel(
            [x, weight, scales, biases],
            template: [
                ("T", x.dtype), ("K", columns), ("N", channels), ("Bits", bits), ("R", perGroup),
            ],
            grid: (64 * (rows / perGroup), channels / 8, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1, rows, channels]], outputDTypes: [x.dtype])[0]
    }
}
