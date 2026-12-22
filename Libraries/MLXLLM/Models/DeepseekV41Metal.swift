import MLX

/// Metal operations for long, streamed DeepSeek prompts on Apple silicon.
enum DeepseekV41Metal {
    // The block reduction assumes the 32-lane SIMD groups of Apple GPUs.
    static var available: Bool {
        #if arch(arm64) && canImport(Metal)
        return Device.defaultDevice().deviceType == .gpu
        #else
        return false
        #endif
    }

    static func canRound(_ x: MLXArray) -> Bool {
        x.dtype == .bfloat16 && x.dim(-1).isMultiple(of: 32)
            && x.size > 0 && x.size <= Int(Int32.max) && available
    }

    // Each SIMD group owns one 32-value block. E4M3 has three fraction bits and
    // a subnormal step of 2^-9. Round to the nearest even multiple of the step.
    // The integer scale matches deepseekV41BlockScale with a limit of 448.
    private static let roundBlock = """
        float peak = max(simd_max(abs(v)), 1e-4f);
        float scale = as_type<float>(((as_type<uint>(peak) + 0x1fffffu) & 0x7f800000u) - (8u << 23));
        float bin = as_type<float>(as_type<uint>(v) & 0x7f800000u);
        float step = max(bin * 0.125f, scale * (1.0f / 512.0f));
        out[i] = bfloat(rint(v / step) * step);
        """

    private static let roundKernel = MLXFast.metalKernel(
        name: "deepseek_v41_round_blocks", inputNames: ["values"], outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            float v = float(values[i]);
            """ + roundBlock)

    // Apply the router weight in float32, then round to BF16 before choosing the block scale.
    private static let weightedKernel = MLXFast.metalKernel(
        name: "deepseek_v41_weighted_blocks", inputNames: ["gate", "up", "scores", "cap"],
        outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            float g = float(gate[i]);
            float u = float(up[i]);
            if (cap[0] > 0) {
                g = min(g, cap[0]);
                u = clamp(u, -cap[0], cap[0]);
            }
            float p = 1.0f / (1.0f + metal::precise::exp(abs(g)));
            float hidden = g * (g < 0 ? p : 1.0f - p) * u;
            float v = float(bfloat(hidden * scores[i / WIDTH]));
            """ + roundBlock)

    static func round(_ x: MLXArray) -> MLXArray {
        roundKernel(
            [x], grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [x.shape], outputDTypes: [.bfloat16])[0]
    }

    static func weighted(_ x: MLXArray, up: MLXArray, scores: MLXArray, limit: Float) -> MLXArray {
        weightedKernel(
            [x, up, scores, MLXArray([limit])], template: [("WIDTH", x.dim(-1))],
            grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [x.shape], outputDTypes: [.bfloat16])[0]
    }

    // Match MLX's separate multiply and sum operations in tiled mode. Compile
    // the fast kernels separately so their original contraction rules still apply.
    private static let orderedMath = """
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        """

    private static let expandKernel = makeExpand(ordered: false)
    private static let orderedExpandKernel = makeExpand(ordered: true)

    private static func makeExpand(ordered: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: ordered ? "deepseek_v41_expand_ordered" : "deepseek_v41_expand",
            inputNames: ["x", "residual", "post", "comb"], outputNames: ["out"],
            source: """
                \(ordered ? orderedMath : "")
                uint i = thread_position_in_grid.x;
                uint t = i / WIDTH;
                uint base = t * 4 * WIDTH + i % WIDTH;
                float4 injected = float(x[i]) * float4(post[4*t], post[4*t+1], post[4*t+2], post[4*t+3]);
                float4 result = \(ordered ? "0.0f" : "injected");
                for (uint r = 0; r < 4; ++r) {
                    uint k = 16*t + 4*r;
                    float4 coeff = float4(comb[k], comb[k+1], comb[k+2], comb[k+3]);
                    result += float(residual[base + r*WIDTH]) * coeff;
                }
                \(ordered ? "result += injected;" : "")
                for (uint r = 0; r < 4; ++r) out[base + r*WIDTH] = bfloat(result[r]);
                """)
    }

    static func expand(
        _ x: MLXArray, _ residual: MLXArray, _ post: MLXArray, _ comb: MLXArray, ordered: Bool
    ) -> MLXArray {
        let kernel = ordered ? orderedExpandKernel : expandKernel
        return kernel(
            [x, residual, post, comb], template: [("WIDTH", x.dim(-1))],
            grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [residual.shape], outputDTypes: [.bfloat16])[0]
    }

    private static let collapseKernel = makeCollapse(ordered: false)
    private static let orderedCollapseKernel = makeCollapse(ordered: true)

    private static func makeCollapse(ordered: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: ordered ? "deepseek_v41_collapse_ordered" : "deepseek_v41_collapse",
            inputNames: ["streams", "pre"], outputNames: ["out"],
            source: """
                \(ordered ? orderedMath : "")
                uint i = thread_position_in_grid.x;
                uint t = i / WIDTH;
                uint base = t * 4 * WIDTH + i % WIDTH;
                float value = 0;
                for (uint r = 0; r < 4; ++r) value += float(streams[base + r*WIDTH]) * float(pre[4*t+r]);
                out[i] = bfloat(value);
                """)
    }

    static func collapse(_ streams: MLXArray, _ pre: MLXArray, ordered: Bool) -> MLXArray {
        var shape = streams.shape
        shape.remove(at: shape.count - 2)
        let kernel = ordered ? orderedCollapseKernel : collapseKernel
        return kernel(
            [streams, pre], template: [("WIDTH", streams.dim(-1))],
            grid: (streams.size / 4, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [shape], outputDTypes: [.bfloat16])[0]
    }

    private static let gatherKernel = MLXFast.metalKernel(
        name: "deepseek_v41_gather_rows", inputNames: ["keys", "positions"], outputNames: ["out"],
        source: """
            uint col = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            uint batch = thread_position_in_grid.z;
            int pos = positions[batch * threads_per_grid.y + row];
            uint index = (batch * threads_per_grid.y + row) * WIDTH + col;
            uint key = uint(clamp(pos, 0, keys_shape[1] - 1));
            out[index] = keys[(size_t(batch) * keys_shape[1] + key) * WIDTH + col];
            """)

    static func gather(_ keys: MLXArray, positions: MLXArray) -> MLXArray {
        let (batch, length, width) = positions.shape3
        let dim = keys.dim(-1)
        return gatherKernel(
            [keys, positions], template: [("WIDTH", dim)],
            grid: (dim, length * width, batch), threadGroup: (min(256, dim), 1, 1),
            outputShapes: [[batch * length, width, dim]], outputDTypes: [.bfloat16])[0]
    }

    // Router scores have already been applied. Sum in the original route order.
    private static let sumKernel = MLXFast.metalKernel(
        name: "deepseek_v41_sum_routes", inputNames: ["rows", "order"], outputNames: ["out"],
        source: """
            uint col = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;
            uint width = threads_per_grid.x;
            float total = 0;
            for (uint j = 0; j < K; ++j) {
                uint row = order[token * K + j];
                total += float(rows[size_t(row) * width + col]);
            }
            out[size_t(token) * width + col] = total;
            """)

    static func sum(_ rows: MLXArray, inverse: MLXArray, k: Int) -> MLXArray {
        let width = rows.dim(-1)
        let tokens = inverse.size / k
        return sumKernel(
            [rows, inverse], template: [("K", k)],
            grid: (width, tokens, 1), threadGroup: (min(256, width), 1, 1),
            outputShapes: [[tokens, width]], outputDTypes: [.float32])[0]
    }

    private static let maskKernel = MLXFast.metalKernel(
        name: "deepseek_v41_mask_sinks", inputNames: ["scores", "valid", "sinks"],
        outputNames: ["out"],
        source: """
            uint k = thread_position_in_grid.x;
            uint h = thread_position_in_grid.y;
            uint b = thread_position_in_grid.z;
            uint width = threads_per_grid.x - 1;
            uint row = b * threads_per_grid.y + h;
            float value = k == 0 ? sinks[h] : (valid[b * width + k - 1]
                ? scores[row * width + k - 1] : -FLT_MAX);
            out[row * (width + 1) + k] = value;
            """)

    static func mask(_ scores: MLXArray, valid: MLXArray, sinks: MLXArray) -> MLXArray {
        let (batch, heads, width) = scores.shape3
        return maskKernel(
            [scores, valid, sinks], grid: (width + 1, heads, batch),
            threadGroup: (128, 1, 1), outputShapes: [[batch, heads, width + 1]],
            outputDTypes: [.float32])[0]
    }
}
