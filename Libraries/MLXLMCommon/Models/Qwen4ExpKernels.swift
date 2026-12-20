// Copyright © 2026 Apple Inc.
//
// Metal kernels of the Qwen4Exp decode and MoE paths. Each one repeats the arithmetic of the
// mlx operations it replaces: the same dtype at every step, the same order of every sum and
// no fused multiply-add where mlx rounds in between, so the outputs match them bit for bit.

import Foundation
import MLX
import MLXNN

private final class Qwen4ExpKernels: Sendable {
    static let shared = Qwen4ExpKernels()

    let hyperConnectionDown: MLXFast.MLXFastKernel
    let hyperConnectionUp: MLXFast.MLXFastKernel
    let gatedDeltaNet: MLXFast.MLXFastKernel
    let batchedDeltaInput: MLXFast.MLXFastKernel
    let batchedDeltaOutput: MLXFast.MLXFastKernel
    let moeCombine: MLXFast.MLXFastKernel
    let moeCombineInject: MLXFast.MLXFastKernel

    private init() {
        hyperConnectionDown = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_down",
            inputNames: ["h", "norm_weight", "w", "scales", "biases", "eps"],
            outputNames: ["normed", "down"], source: hyperConnectionDownSource,
            header: mlxOperationsHeader)
        hyperConnectionUp = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_up",
            inputNames: ["down", "normed", "w", "scales", "biases"],
            outputNames: ["mixed"], source: hyperConnectionUpSource, header: mlxOperationsHeader)
        gatedDeltaNet = MLXFast.metalKernel(
            name: "qwen4_exp_gated_delta_net",
            inputNames: [
                "qkv", "z", "b", "a", "conv_state", "conv_w", "a_log", "dt_bias", "state_in",
                "norm_w", "scales", "params",
            ],
            outputNames: ["y", "new_conv_state", "state_out"], source: gatedDeltaNetSource,
            header: mlxOperationsHeader)
        batchedDeltaInput = MLXFast.metalKernel(
            name: "qwen4_exp_batched_delta_input",
            inputNames: [
                "qkv", "b", "a", "conv_state", "conv_w", "a_log", "dt_bias", "scales", "params",
            ],
            outputNames: ["q", "k", "v", "decay", "rate", "new_conv_state"],
            source: batchedDeltaInputSource, header: mlxOperationsHeader)
        batchedDeltaOutput = MLXFast.metalKernel(
            name: "qwen4_exp_batched_delta_output",
            inputNames: ["raw_y", "norm_w", "z", "params"], outputNames: ["y"],
            source: batchedDeltaOutputSource, header: mlxOperationsHeader)
        let combine = ["sorted", "inverse", "logits", "shared_gate", "shared"]
        moeCombine = MLXFast.metalKernel(
            name: "qwen4_exp_moe_combine", inputNames: combine, outputNames: ["out"],
            source: moeCombineSource + moeCombineStore, header: mlxOperationsHeader)
        moeCombineInject = MLXFast.metalKernel(
            name: "qwen4_exp_moe_combine_inject", inputNames: combine + ["hyper", "inject"],
            outputNames: ["out"], source: moeCombineSource + moeCombineInjectStore,
            header: mlxOperationsHeader)
    }
}

/// mlx's `Sigmoid` and `LogAddExp` (kernels/unary_ops.h, binary_ops.h), and its 4-bit
/// `load_vector` and `qdot` (kernels/quantized.h).
private let mlxOperationsHeader = """
        template <typename T> inline T mlx_sigmoid(T x) {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
        }

        template <typename T> inline T mlx_logaddexp(T x, T y) {
            if (metal::isnan(x) || metal::isnan(y)) {
                return metal::numeric_limits<T>::quiet_NaN();
            }
            constexpr T inf = metal::numeric_limits<T>::infinity();
            T maxval = metal::max(x, y);
            T minval = metal::min(x, y);
            return (minval == -inf || maxval == inf)
                ? maxval : (maxval + log1p(metal::exp(minval - maxval)));
        }

        // mlx's 4-bit load_vector and qdot (kernels/quantized.h), for the same sums.
        template <typename T, int V>
        inline float load_vector4(const threadgroup T* x, thread float* x_thread) {
            float sum = 0;
            for (int i = 0; i < V; i += 4) {
                sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
                x_thread[i] = x[i];
                x_thread[i + 1] = x[i + 1] / 16.0f;
                x_thread[i + 2] = x[i + 2] / 256.0f;
                x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
            return sum;
        }

        template <int V>
        inline float qdot4(
            const device uint8_t* w, const thread float* x_thread, float scale, float bias,
            float sum) {
            const device uint16_t* ws = (const device uint16_t*)w;
            float accum = 0;
            for (int i = 0; i < V / 4; i++) {
                accum +=
                    (x_thread[4 * i] * (ws[i] & 0x000f) + x_thread[4 * i + 1] * (ws[i] & 0x00f0)
                     + x_thread[4 * i + 2] * (ws[i] & 0x0f00)
                     + x_thread[4 * i + 3] * (ws[i] & 0xf000));
            }
            return scale * accum + sum * bias;
        }
    """

/// Whether the decode kernels run for arrays of `dtype` on the default device.
private func runsDecodeKernels(_ dtype: DType) -> Bool {
    Device.defaultDevice().deviceType == .gpu && (dtype == .bfloat16 || dtype == .float16)
}

// MARK: - Hyper-connections

/// Grouped RMSNorm of `h` [G * D] times `norm_weight` (mlx's rms_single_row), then the 4-bit
/// down projection [N] (mlx's qmv_fast). 8 rows per threadgroup of 256 threads.
private let hyperConnectionDownSource = """
        constexpr int HC = G * D;
        constexpr int WORDS = HC / 8;
        // mlx's rms_single_row: per group, D / 4 threads square 4 values each, then a
        // simd_sum per simdgroup and one over the simdgroups. Each pass replays 256 of them.
        constexpr int READS = 4;
        constexpr int PASSES = HC / READS / 256;
        constexpr int SIMDS = D / READS / 32;
        threadgroup T normed_tg[HC];
        threadgroup float partial[HC / READS / 32];
        threadgroup float inv_rms[G];

        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tg = threadgroup_position_in_grid.x;

        for (int p = 0; p < PASSES; p++) {
            int v = p * 256 + tid;
            float acc = 0.0f;
            for (int i = 0; i < READS; i++) {
                float x = static_cast<float>(h[v * READS + i]);
                acc += x * x;
            }
            acc = simd_sum(acc);
            if (lane == 0) partial[p * 8 + sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < G) {
            float acc = simd_sum(lane < SIMDS ? partial[sg * SIMDS + lane] : 0.0f);
            if (lane == 0) inv_rms[sg] = metal::precise::rsqrt(acc / D + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = tid; k < HC; k += 256) {
            T n = static_cast<T>(static_cast<float>(h[k]) * inv_rms[k / D]);
            T out = n * norm_weight[k];
            normed_tg[k] = out;
            if (tg == 0) normed[k] = out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // mlx's qmv_fast: per lane, 16 values of every 512, then a simd_sum. One row per
        // simdgroup.
        int row = tg * 8 + sg;
        if (row < N) {
            constexpr int V = 16;
            constexpr int BLOCK = V * 32;
            const device uint8_t* ws = (const device uint8_t*)(w + row * WORDS) + lane * 8;
            const device T* sl = scales + row * (HC / GS) + lane / (GS / V);
            const device T* bl = biases + row * (HC / GS) + lane / (GS / V);
            thread float x_thread[V];
            float result = 0;
            for (int k = 0; k < HC; k += BLOCK) {
                float sum = load_vector4<T, V>(normed_tg + k + lane * V, x_thread);
                result += qdot4<V>(ws, x_thread, float(sl[0]), float(bl[0]), sum);
                ws += BLOCK / 2;
                sl += BLOCK / GS;
                bl += BLOCK / GS;
            }
            result = simd_sum(result);
            if (lane == 0) down[row] = static_cast<T>(result);
        }
    """

/// silu(down[:LR] / G), the 4-bit up projection [G * D] (mlx's qmv_impl), then the mean over
/// the G streams of sigmoid(up) * normed. One simdgroup per output column.
private let hyperConnectionUpSource = """
        constexpr int WORDS = LR / 8;
        constexpr int GROUPS = LR / GS;
        threadgroup T gate_tg[LR];
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        for (int i = tid; i < LR; i += 256) {
            T t = down[i] / static_cast<T>(G);
            gate_tg[i] = t * mlx_sigmoid(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // mlx's qmv_impl for K <= 256: per lane, the 8 values from lane * 8, then a simd_sum.
        constexpr int V = 8;
        int d = threadgroup_position_in_grid.x * 8 + sg;
        bool active = lane * V < LR;
        thread float x_thread[V];
        float sum = active ? load_vector4<T, V>(gate_tg + lane * V, x_thread) : 0.0f;
        T total = 0;
        for (int s = 0; s < G; s++) {
            int row = s * D + d;
            float result = 0;
            if (active) {
                const device uint8_t* wl = (const device uint8_t*)(w + row * WORDS) + lane * 4;
                int g = row * GROUPS + lane / (GS / V);
                result = qdot4<V>(wl, x_thread, float(scales[g]), float(biases[g]), sum);
            }
            T up = static_cast<T>(simd_sum(result));
            T product = mlx_sigmoid(up) * normed[row];
            total = s == 0 ? product : static_cast<T>(total + product);
        }
        if (lane == 0) mixed[d] = total * static_cast<T>(1.0f / G);
    """

/// Whether ``qwen4ExpHyperConnection(_:normWeight:eps:down:up:streams:lowrank:)`` runs for
/// one row of `hyper` with these projections.
func qwen4ExpSupportsHyperConnection(
    _ hyper: MLXArray, normWeight: MLXArray, down: Linear, up: Linear, streams: Int,
    lowrank: Int
) -> Bool {
    let width = hyper.dim(-1)
    let d = width / max(streams, 1)
    guard runsDecodeKernels(hyper.dtype), hyper.size == width, normWeight.dtype == hyper.dtype,
        [1, 2, 4, 8].contains(streams), d * streams == width, d % 128 == 0, d <= 4096,
        width % 1024 == 0, lowrank % 8 == 0, lowrank <= 256,
        let down = down as? QuantizedLinear, let up = up as? QuantizedLinear
    else { return false }
    return [down, up].allSatisfy { linear in
        type(of: linear) == QuantizedLinear.self && linear.mode == .affine && linear.bits == 4
            && [32, 64, 128].contains(linear.groupSize) && linear.bias == nil
            && linear.biases != nil && linear.scales.dtype == hyper.dtype
            && linear.biases?.dtype == hyper.dtype
    } && down.shape.1 == width && down.shape.0 >= lowrank && up.shape == (width, lowrank)
        && lowrank % up.groupSize == 0
}

/// The hyper-connection mixer of one row in two kernels instead of eight.
///
/// - Parameters:
///   - hyper: `[streams * d]`, the streams of one token.
///   - down: the 4-bit down projection, `lowrank` gate rows then the inject rows.
/// - Returns: the mixed streams `[d]` and the down projection.
func qwen4ExpHyperConnection(
    _ hyper: MLXArray, normWeight: MLXArray, eps: Float, down: Linear, up: Linear,
    streams: Int, lowrank: Int
) -> (mixed: MLXArray, down: MLXArray) {
    let down = down as! QuantizedLinear
    let up = up as! QuantizedLinear
    let width = hyper.dim(-1)
    let d = width / streams
    let rows = down.shape.0
    let dtype = hyper.dtype
    let first = Qwen4ExpKernels.shared.hyperConnectionDown(
        [
            hyper.reshaped(width), normWeight, down.weight, down.scales, down.biases!,
            MLXArray([eps]),
        ],
        template: [("T", dtype), ("G", streams), ("D", d), ("N", rows), ("GS", down.groupSize)],
        grid: (256 * ((rows + 7) / 8), 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[width], [rows]],
        outputDTypes: [dtype, dtype])
    let mixed = Qwen4ExpKernels.shared.hyperConnectionUp(
        [first[1], first[0], up.weight, up.scales, up.biases!],
        template: [("T", dtype), ("G", streams), ("D", d), ("LR", lowrank), ("GS", up.groupSize)],
        grid: (256 * (d / 8), 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[d]],
        outputDTypes: [dtype])[0]
    return (mixed, first[1])
}

/// Keep both projections on MLX's native matrix path at batch widths. Replaying a
/// single-row quantized dot for every slot would change the reduction order on NAX.
enum Qwen4ExpBatchHC {
    static func supports(_ hyper: MLXArray, weight: MLXArray, streams: Int) -> Bool {
        guard hyper.ndim == 3, hyper.dim(0) >= 8, hyper.dim(1) == 1, streams == 4,
            runsDecodeKernels(hyper.dtype), weight.dtype == hyper.dtype,
            weight.shape == [hyper.dim(2)]
        else { return false }
        let width = hyper.dim(2)
        return width > 0 && width <= streams * 4096 && width.isMultiple(of: streams * 128)
    }

    // One group per stream. Preserve MLX's four values per lane, two-level
    // reduction and separate rounding before multiplication by the learned weight.
    private static let normKernel = MLXFast.metalKernel(
        name: "qwen4_exp_batch_hc_norm", inputNames: ["h", "weight", "epsilon"],
        outputNames: ["normed"],
        source: """
            uint stream = threadgroup_position_in_grid.y;
            uint base = thread_position_in_threadgroup.x * 4;
            uint index = stream * D + base;
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            threadgroup float partial[32];
            threadgroup float scale;
            float v[4];
            float acc = 0;
            for (int i = 0; i < 4; ++i) {
                v[i] = float(h[index + i]);
                acc += v[i] * v[i];
            }
            acc = simd_sum(acc);
            if (lane == 0) partial[sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float total = simd_sum(lane < D / 128 ? partial[lane] : 0.0f);
                if (lane == 0) scale = metal::precise::rsqrt(total / D + epsilon[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < 4; ++i) {
                T n = static_cast<T>(v[i] * scale);
                normed[index + i] = n * weight[(stream % 4) * D + base + i];
            }
            """)

    // Four ordered products and the mean, matching the strided MLX column sum.
    private static let mixKernel = MLXFast.metalKernel(
        name: "qwen4_exp_batch_hc_mix", inputNames: ["up", "normed"], outputNames: ["mixed"],
        source: """
            uint col = thread_position_in_grid.x;
            uint slot = thread_position_in_grid.y;
            T total = 0;
            for (int s = 0; s < 4; ++s) {
                #pragma clang fp contract(off)
                uint index = (slot * 4 + s) * D + col;
                T product = mlx_sigmoid(up[index]) * normed[index];
                total = total + product;
            }
            mixed[slot * D + col] = total * static_cast<T>(0.25f);
            """, header: mlxOperationsHeader)

    static func norm(_ hyper: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let d = hyper.dim(-1) / 4
        return normKernel(
            [hyper, weight, MLXArray([eps])], template: [("T", hyper.dtype), ("D", d)],
            grid: (d / 4, hyper.dim(0) * 4, 1), threadGroup: (d / 4, 1, 1),
            outputShapes: [hyper.shape], outputDTypes: [hyper.dtype])[0]
    }

    static func mix(_ up: MLXArray, normed: MLXArray) -> MLXArray {
        let d = normed.dim(-1) / 4
        return mixKernel(
            [up, normed], template: [("T", normed.dtype), ("D", d)],
            grid: (d, normed.dim(0), 1), threadGroup: (128, 1, 1),
            outputShapes: [[normed.dim(0), 1, d]], outputDTypes: [normed.dtype])[0]
    }
}

// MARK: - Gated DeltaNet decode

// Shared by single-row decode and batched preparation.
private let deltaInputSource = """
        constexpr int C = 2 * HK * DK + HV * DV;
        constexpr int R = HV / HK;
        uint h = threadgroup_position_in_grid.x;
        uint kh = h / R;
        // Same arithmetic as single-row decode, with one independent state per slot.
        uint slot = BATCHED ? threadgroup_position_in_grid.y : 0;
        uint head = slot * HV + h;
        uint history = slot * (KS - 1) * C;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;

        threadgroup T raw[2 * DK + DV];
        threadgroup float qf[DK];
        threadgroup float kf[DK];
        threadgroup float gb[2];

        // The conv over the cached steps and this token, then silu (mlx's depthwise_conv_1d).
        // The q and k channels of a key head are shared: its first value head stores their
        // new conv state.
        if (tid < 2 * DK + DV) {
            int c = tid < DK ? kh * DK + tid
                : tid < 2 * DK ? HK * DK + kh * DK + (tid - DK)
                               : 2 * HK * DK + h * DV + (tid - 2 * DK);
            float acc = 0.0;
            for (int t = 0; t < KS; t++) {
                T x = t < KS - 1 ? conv_state[history + t * C + c] : qkv[slot * C + c];
                acc += static_cast<float>(x) * conv_w[c * KS + t];
            }
            T conv = static_cast<T>(acc);
            raw[tid] = conv * mlx_sigmoid(conv);
            if (tid >= 2 * DK || h % R == 0) {
                for (int t = 0; t < KS - 1; t++) {
                    new_conv_state[history + t * C + c] = t < KS - 2
                        ? conv_state[history + (t + 1) * C + c] : qkv[slot * C + c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // q and k: RMSNorm without weight (mlx's rms_single_row, 4 values per lane), times
        // their scales. The decay and the update rate of the head.
        if (sg < 2) {
            const threadgroup T* x = raw + sg * DK;
            float acc = 0;
            float xs[DK / 32];
            for (int i = 0; i < DK / 32; i++) {
                xs[i] = x[lane * (DK / 32) + i];
                acc += xs[i] * xs[i];
            }
            acc = simd_sum(acc);
            float inv = metal::precise::rsqrt(simd_sum(lane == 0 ? acc : 0.0f) / DK + params[0]);
            T scale = scales[sg];
            threadgroup float* out = sg == 0 ? qf : kf;
            for (int i = 0; i < DK / 32; i++) {
                out[lane * (DK / 32) + i] = static_cast<float>(scale * static_cast<T>(xs[i] * inv));
            }
        } else if (sg == 2 && lane == 0) {
            T sp = mlx_logaddexp(static_cast<T>(a[head] + dt_bias[h]), static_cast<T>(0));
            gb[0] = metal::precise::exp(
                -metal::precise::exp(static_cast<float>(a_log[h])) * static_cast<float>(sp));
            gb[1] = static_cast<float>(mlx_sigmoid(b[head]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

    """

private let batchedDeltaInputSource =
    deltaInputSource + """
            if (tid < DK && h % R == 0) {
                uint i = (slot * HK + kh) * DK + tid;
                q[i] = qf[tid];
                k[i] = kf[tid];
            }
            if (tid < DV) v[head * DV + tid] = raw[2 * DK + tid];
            if (tid == 0) {
                decay[head] = gb[0];
                rate[head] = gb[1];
            }
        """

private let deltaOutputSource = """
        // The gated RMSNorm of the head: rms_single_row with weight, then out * sigmoid(z)
        // in float32.
        if (sg == 0) {
            float acc = 0;
            for (int i = 0; i < DV / 32; i++) {
                float x = yt[lane * (DV / 32) + i];
                acc += x * x;
            }
            acc = simd_sum(acc);
            float inv = metal::precise::rsqrt(simd_sum(lane == 0 ? acc : 0.0f) / DV + params[1]);
            for (int i = 0; i < DV / 32; i++) {
                int r = lane * (DV / 32) + i;
                T o = norm_w[r] * static_cast<T>(static_cast<float>(yt[r]) * inv);
                float zg = mlx_sigmoid(static_cast<float>(z[head * DV + r]));
                y[head * DV + r] = static_cast<T>(static_cast<float>(o) * zg);
            }
        }
    """

private let gatedDeltaNetSource =
    deltaInputSource + """
            threadgroup T yt[DV];
            // mlx's gated_delta_seq for one step in float32: 4 dk values per lane, one dv row
            // per simdgroup pass.
            constexpr int NPT = DK / 32;
            float g = gb[0];
            float beta = gb[1];
            for (int r = sg; r < DV; r += 32) {
                const device float* is = state_in + (head * DV + r) * DK;
                device float* os = state_out + (head * DV + r) * DK;
                float state[NPT];
                for (int i = 0; i < NPT; ++i) state[i] = is[NPT * lane + i];
                float kv_mem = 0.0f;
                for (int i = 0; i < NPT; ++i) {
                    auto s_idx = NPT * lane + i;
                    state[i] = state[i] * g;
                    kv_mem += state[i] * kf[s_idx];
                }
                kv_mem = simd_sum(kv_mem);
                auto delta = (static_cast<float>(raw[2 * DK + r]) - kv_mem) * beta;
                float out = 0.0f;
                for (int i = 0; i < NPT; ++i) {
                    auto s_idx = NPT * lane + i;
                    state[i] = state[i] + kf[s_idx] * delta;
                    out += state[i] * qf[s_idx];
                }
                out = simd_sum(out);
                if (lane == 0) yt[r] = static_cast<T>(out);
                for (int i = 0; i < NPT; ++i) os[NPT * lane + i] = state[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

        """ + deltaOutputSource

private let batchedDeltaOutputSource = """
        uint head = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        constexpr uint sg = 0;
        const device T* yt = raw_y + head * DV;
    """ + deltaOutputSource

/// Whether ``qwen4ExpGatedDeltaNetDecode(qkv:z:b:a:convState:convWeight:aLog:dtBias:state:normWeight:keyHeads:valueHeads:keyHeadDim:valueHeadDim:normEps:)``
/// runs: one token whose unfused step takes mlx's fused gated delta kernel.
func qwen4ExpSupportsGatedDeltaNetDecode(
    qkv: MLXArray, convState: MLXArray, state: MLXArray, convWeight: MLXArray,
    parameters: [MLXArray], keyHeads: Int, valueHeads: Int, keyHeadDim: Int,
    valueHeadDim: Int, sigmoidGate: Bool, allowBatch: Bool = false
) -> Bool {
    let dtype = qkv.dtype
    let kernelSize = convWeight.dim(1)
    let batch = qkv.dim(0)
    let channels = 2 * keyHeads * keyHeadDim + valueHeads * valueHeadDim
    return runsDecodeKernels(dtype) && sigmoidGate
        && (batch == 1 || (allowBatch && batch > 1))
        && qkv.shape == [batch, 1, channels] && convWeight.shape == [channels, kernelSize, 1]
        && valueHeads % keyHeads == 0
        && hasFastGatedDelta(
            keyHeads: keyHeads, keyDim: keyHeadDim, valueHeads: valueHeads,
            valueDim: valueHeadDim)
        && convState.dtype == dtype && kernelSize >= 2
        && convState.shape == [batch, kernelSize - 1, channels]
        && convWeight.dtype == dtype && state.dtype == .float32
        && state.shape == [batch, valueHeads, valueHeadDim, keyHeadDim]
        && parameters.allSatisfy { $0.dtype == dtype }
}

/// The Gated DeltaNet step of one token, from the input projections to the input of the
/// output projection. Batches fuse the steps before and after the native recurrence.
///
/// - Returns: the gated output `[batch * valueHeads * valueHeadDim]`, the conv state and the
///   recurrent state.
func qwen4ExpGatedDeltaNetDecode(
    qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray, convState: MLXArray,
    convWeight: MLXArray, aLog: MLXArray, dtBias: MLXArray, state: MLXArray,
    normWeight: MLXArray, keyHeads: Int, valueHeads: Int, keyHeadDim: Int,
    valueHeadDim: Int, normEps: Float
) -> (y: MLXArray, convState: MLXArray, state: MLXArray) {
    let dtype = qkv.dtype
    let kernelSize = convWeight.dim(1)
    let batch = qkv.dim(0)
    // As the unfused step scales q and k and sets the epsilon of their norms.
    let invScale = pow(Float(keyHeadDim), -0.5)
    let scales = MLXArray([invScale * invScale, invScale]).asType(dtype)
    let params = MLXArray([1e-6 * invScale * invScale, normEps])
    if batch > 1 {
        // MLX caches the chunk size chosen on the first update. After a long
        // prefill even one-token steps can use the chunked recurrence.
        let kernels = Qwen4ExpKernels.shared
        let qkShape = [batch, 1, keyHeads, keyHeadDim]
        let valueShape = [batch, 1, valueHeads, valueHeadDim]
        let threads = 2 * keyHeadDim + valueHeadDim
        let prepared = kernels.batchedDeltaInput(
            [qkv, b, a, convState, convWeight, aLog, dtBias, scales, params],
            template: [
                ("T", dtype), ("HK", keyHeads), ("HV", valueHeads), ("DK", keyHeadDim),
                ("DV", valueHeadDim), ("KS", kernelSize), ("BATCHED", 1),
            ],
            grid: (threads * valueHeads, batch, 1), threadGroup: (threads, 1, 1),
            outputShapes: [qkShape, qkShape, valueShape, a.shape, b.shape, convState.shape],
            outputDTypes: [.float32, .float32, dtype, .float32, .float32, dtype])
        let (raw, next) = MLXFast.gatedDeltaUpdate(
            queries: prepared[0], keys: prepared[1], values: prepared[2],
            gamma: prepared[3], beta: prepared[4], initialState: state)
        let output = kernels.batchedDeltaOutput(
            [raw.asType(dtype), normWeight, z, params],
            template: [("T", dtype), ("DV", valueHeadDim)],
            grid: (32 * batch * valueHeads, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[batch * valueHeads * valueHeadDim]], outputDTypes: [dtype])
        return (output[0], prepared[5], next)
    }
    let out = Qwen4ExpKernels.shared.gatedDeltaNet(
        [
            qkv.reshaped(-1), z.reshaped(-1), b.reshaped(-1), a.reshaped(-1),
            convState.reshaped(-1), convWeight.reshaped(-1), aLog, dtBias, state, normWeight,
            scales, params,
        ],
        template: [
            ("T", dtype), ("HK", keyHeads), ("HV", valueHeads), ("DK", keyHeadDim),
            ("DV", valueHeadDim), ("KS", kernelSize), ("BATCHED", 0),
        ],
        grid: (1024 * valueHeads, batch, 1),
        threadGroup: (1024, 1, 1),
        outputShapes: [
            [batch * valueHeads * valueHeadDim], convState.shape, state.shape,
        ],
        outputDTypes: [dtype, dtype, .float32])
    return (out[0], out[1], out[2])
}

// MARK: - Batched MoE routing

/// One simdgroup per slot, with the whole decode batch in one threadgroup.
/// Select the eight highest logits in stable descending order, then rank the
/// assignments by (expert, route) to get the permutations of both stable sorts.
struct Qwen4ExpBatchRoutes {
    let selected: MLXArray
    let scores: MLXArray
    let experts: MLXArray
    let rows: MLXArray
    let inverse: MLXArray

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_batch_routes", inputNames: ["logits"],
        outputNames: ["selected", "scores", "experts", "rows", "inverse"],
        source: """
            uint slot = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            uint count = logits_shape[0] * 8;
            threadgroup uint routes[256];
            uint keys[8];
            for (uint j = 0; j < 8; ++j) {
                float x = logits[slot * 256 + j * 32 + lane];
                // MLX sorts -logits with NaNs last and equal signed zeros.
                uint bits = (x == 0.0f) ? 0u : as_type<uint>(x);
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                keys[j] = metal::isnan(x) ? 1u : key;
            }
            for (uint k = 0; k < 8; ++k) {
                uint best = 0, id = 256;
                for (uint j = 0; j < 8; ++j) {
                    if (keys[j] > best) {
                        best = keys[j];
                        id = j * 32 + lane;
                    }
                }
                uint winner = simd_max(best);
                uint expert = simd_min(best == winner ? id : 256u);
                if (lane == expert % 32) keys[expert / 32] = 0;
                if (lane == 0) {
                    uint i = slot * 8 + k;
                    selected[i] = expert;
                    scores[i] = logits[slot * 256 + expert];
                    routes[i] = expert * 256 + i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // At most 256 assignments. Each lane compares at most eight ranks.
            for (uint k = 0; k < 8; ++k) {
                uint i = slot * 8 + k;
                uint key = routes[i];
                uint rank = 0;
                for (uint j = lane; j < count; j += 32) rank += uint(routes[j] < key);
                rank = simd_sum(rank);
                if (lane == 0) {
                    inverse[i] = rank;
                    experts[rank] = key / 256;
                    rows[rank] = slot;
                }
            }
            """)

    static func pack(_ logits: MLXArray, k: Int) -> Self? {
        guard logits.ndim == 3, (2 ... 32).contains(logits.dim(0)),
            logits.dim(1) == 1, logits.dim(2) == 256, k == 8, logits.dtype == .float32,
            Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let batch = logits.dim(0)
        let flat = [batch * k]
        let shape = [batch, 1, k]
        let out = kernel(
            [logits], grid: (batch * 32, 1, 1), threadGroup: (batch * 32, 1, 1),
            outputShapes: [shape, shape, flat, flat, flat],
            outputDTypes: [.uint32, .float32, .uint32, .uint32, .uint32])
        return Self(
            selected: out[0], scores: out[1], experts: out[2], rows: out[3], inverse: out[4])
    }

    /// Feed the same sorted rows to MLX's native expert projections. The existing
    /// combine/inject kernel consumes the inverse permutation without an unsort.
    func project(_ x: MLXArray, using mlp: SwitchGLU) -> (output: MLXArray, inverseOrder: MLXArray)
    {
        let flat = x.reshaped(-1, 1, x.dim(-1))[rows]
        let up = mlp.upProj(flat, experts, sortedIndices: true)
        let gate = mlp.gateProj(flat, experts, sortedIndices: true)
        let activated = compiledSiluProduct(gate, up)
        return (mlp.downProj(activated, experts, sortedIndices: true), inverse)
    }
}

// MARK: - MoE combine

/// One thread per (token, feature): mlx's softmax_single_row of the top-k logits (4 per lane,
/// fast::exp), then the weighted sum of the expert rows in route order and the gated shared
/// expert. The product and the sum are separate mlx operations: no fused multiply-add.
private let moeCombineSource = """
        uint f = thread_position_in_grid.x;
        uint t = thread_position_in_grid.y;
        auto x = logits + t * K;
        float maxval = Limits<float>::finite_min;
        for (int j = 0; j < K; j++) {
            maxval = (maxval < x[j]) ? x[j] : maxval;
        }
        float e[K];
        float lanes[K / 4];
        for (int l = 0; l < K / 4; l++) {
            float normalizer = 0;
            for (int i = 0; i < 4; i++) {
                e[4 * l + i] = fast::exp(x[4 * l + i] - maxval);
                normalizer += e[4 * l + i];
            }
            lanes[l] = normalizer;
        }
        float total = lanes[0];
        for (int l = 1; l < K / 4; l++) total += lanes[l];
        float inv = 1 / total;

        float acc = 0.0f;
        for (int j = 0; j < K; j++) {
            #pragma clang fp contract(off)
            uint row = inverse[t * K + j];
            acc += static_cast<float>(sorted[row * D + f]) * (e[j] * inv);
        }
        T gated = mlx_sigmoid(shared_gate[t]) * shared[t * D + f];
        T y = static_cast<T>(acc) + gated;
    """

private let moeCombineStore = """
        out[t * D + f] = y;
    """

/// The hyper-connection inject, as its compiled elementwise kernel rounds it.
private let moeCombineInjectStore = """
        for (int s = 0; s < G; s++) {
            #pragma clang fp contract(off)
            T scale = static_cast<T>(2) * mlx_sigmoid(inject[t * G + s] / static_cast<T>(G));
            out[(t * G + s) * D + f] = hyper[(t * G + s) * D + f] + y * scale;
        }
    """

/// Whether ``qwen4ExpMoECombine(sorted:inverseOrder:logits:sharedGate:shared:residual:)``
/// runs. With 4 or 8 routes, mlx's softmax adds at most two lane sums, in an order that does
/// not change the result.
func qwen4ExpSupportsMoECombine(
    sorted: MLXArray, inverseOrder: MLXArray, logits: MLXArray, sharedGate: MLXArray,
    shared: MLXArray
) -> Bool {
    let hidden = shared.dim(-1)
    let tokens = shared.size / hidden
    let k = logits.dim(-1)
    return runsDecodeKernels(shared.dtype) && sorted.dtype == shared.dtype
        && sharedGate.dtype == shared.dtype && [4, 8].contains(k) && logits.dtype == .float32
        && logits.size == tokens * k && sharedGate.size == tokens
        && sorted.size == tokens * k * hidden && inverseOrder.size == tokens * k
        && hidden % 256 == 0
}

/// Whether ``qwen4ExpMoECombine(sorted:inverseOrder:logits:sharedGate:shared:residual:)`` can
/// inject its output into these hyper-connection streams.
func qwen4ExpSupportsMoECombineInject(
    shared: MLXArray, hyper: MLXArray, inject: MLXArray, streams: Int
) -> Bool {
    hyper.dtype == shared.dtype && inject.dtype == shared.dtype && streams > 0
        && hyper.size == shared.size * streams
        && inject.size * shared.dim(-1) == shared.size * streams
}

/// The MoE output in one kernel instead of the softmax, the unsort gather, the float32
/// `[tokens, k, hidden]` product, its sum and the shared expert gate.
///
/// - Parameters:
///   - sorted: the expert rows `[routes, 1, hidden]`, in the order `inverseOrder` undoes.
///   - logits: float32 `[..., k]`, the top-k router logits.
///   - residual: the hyper-connection streams `[..., streams * hidden]` and their inject
///     `[..., streams]`.
/// - Returns: `y = (unsorted * softmax(logits)).sum(-2) + sigmoid(sharedGate) * shared`,
///   shaped as `shared`; with `residual`, the streams with `y` injected.
func qwen4ExpMoECombine(
    sorted: MLXArray, inverseOrder: MLXArray, logits: MLXArray, sharedGate: MLXArray,
    shared: MLXArray, residual: (hyper: MLXArray, inject: MLXArray, streams: Int)? = nil
) -> MLXArray {
    let hidden = shared.dim(-1)
    let tokens = shared.size / hidden
    var inputs = [
        sorted.reshaped(-1, hidden), inverseOrder.asType(.uint32).reshaped(-1),
        logits.reshaped(-1), sharedGate.reshaped(-1), shared.reshaped(-1, hidden),
    ]
    var template: [(String, any KernelTemplateArg)] = [
        ("T", shared.dtype), ("K", logits.dim(-1)), ("D", hidden),
    ]
    let streams = residual?.streams ?? 1
    if let residual {
        inputs += [residual.hyper.reshaped(-1), residual.inject.reshaped(-1)]
        template.append(("G", streams))
    }
    let kernels = Qwen4ExpKernels.shared
    return (residual == nil ? kernels.moeCombine : kernels.moeCombineInject)(
        inputs, template: template,
        grid: (hidden, tokens, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[tokens, streams * hidden]],
        outputDTypes: [shared.dtype]
    )[0].reshaped(residual?.hyper.shape ?? shared.shape)
}
