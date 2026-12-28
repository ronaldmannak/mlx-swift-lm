// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon

#if canImport(Metal)
import Metal
#endif

/// Split online softmax over a chronological prefix followed by at most 16 proposal rows.
/// A SIMD group owns one (query, head, key partition). No score matrix is stored.
package enum MuseSpanAttention {
    private static let partial = MLXFast.metalKernel(
        name: "muse_span_partials",
        inputNames: [
            "queries", "keys", "values", "depths", "allowed", "factor", "windowSize", "parts",
        ],
        outputNames: ["state"],
        source: """
            int lane = thread_index_in_simdgroup;
            int group = threadgroup_position_in_grid.x;
            int width = queries_shape[2];
            int partsN = parts;
            int part = group % partsN;
            int row = (group / partsN) % width;
            int h = group / (partsN * width);
            int kv = h / (queries_shape[1] / keys_shape[1]);
            int prefix = keys_shape[2] - width;
            int begin = max(0, prefix + depths[row] + 1 - windowSize);
            int end = prefix + row + 1;
            int span = (end - begin + partsN - 1) / partsN;
            int lo = begin + part * span, hi = min(end, lo + span);
            float4 query;
            int qi = h*queries_strides[1] + row*queries_strides[2];
            for (int j=0;j<4;j++) query[j]=float(queries[qi+(4*lane+j)*queries_strides[3]]);
            float4 numerator = 0;
            float mx = -INFINITY, denom = 0;
            for (int i=lo;i<hi;i++) {
                if (i >= prefix && !allowed[row*width+i-prefix]) continue;
                int ki = kv*keys_strides[1] + i*keys_strides[2];
                int vi = kv*values_strides[1] + i*values_strides[2];
                float4 key, val;
                for (int j=0;j<4;j++) {
                    key[j] = float(keys[ki+(4*lane+j)*keys_strides[3]]);
                    val[j] = float(values[vi+(4*lane+j)*values_strides[3]]);
                }
                float score = simd_sum(dot(query,key))*factor;
                float peak = max(mx,score);
                float old = exp(mx-peak), fresh = exp(score-peak);
                numerator = numerator*old + fresh*val;
                denom = denom*old + fresh;
                mx = peak;
            }
            int addr = group*130;
            for (int j=0;j<4;j++) state[addr+lane*4+j] = numerator[j];
            if (lane == 0) {
                state[addr+128] = mx;
                state[addr+129] = denom;
            }
            """, ensureRowContiguous: false)

    private static let merge = MLXFast.metalKernel(
        name: "muse_merge_spans", inputNames: ["state"], outputNames: ["result"],
        source: """
            int lane = thread_index_in_simdgroup;
            int row = threadgroup_position_in_grid.x;
            int count = state_shape[1];
            int start = row*count*130;
            float mx = -INFINITY;
            for (int i=lane;i<count;i+=32) mx = max(mx,state[start+i*130+128]);
            mx = simd_max(mx);
            float4 num = 0;
            float den = 0;
            for (int i=0;i<count;i++) {
                int addr = start+i*130;
                float scale = exp(state[addr+128]-mx);
                for (int j=0;j<4;j++) num[j] += scale*state[addr+lane*4+j];
                den += scale*state[addr+129];
            }
            for (int j=0;j<4;j++) result[row*128+lane*4+j] = half(num[j]/den);
            """)

    static func supported(_ q: MLXArray) -> Bool {
        Device.defaultDevice().deviceType == .gpu && q.dim(0) == 1 && q.dtype == .float16
            && (2 ... 16).contains(q.dim(2)) && q.dim(-1) == 128
    }

    static func apply(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float,
        depths: MLXArray, visible: MLXArray, window: Int?
    ) -> MLXArray {
        let rows = q.dim(1) * q.dim(2)
        let parts = min(128, max(4, (k.dim(2) + 127) / 128))
        let scratch = partial(
            [
                q, k, v, depths, visible, MLXArray(scale),
                MLXArray(Int32(window ?? Int(Int32.max))), MLXArray(Int32(parts)),
            ],
            grid: (rows * parts * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, parts, 130]], outputDTypes: [.float32])[0]
        return merge(
            [scratch], grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [q.shape], outputDTypes: [.float16])[0]
    }
}

extension MuseSpanAttention {
    // This cooperative tensor layout is specific to Apple10. Keep the native
    // attention path for other devices, group sizes and cache formats.
    package static let hasTensorOps: Bool = {
        #if canImport(Metal) && compiler(>=6.2)
        if #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) {
            return MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true
        }
        #endif
        return false
    }()

    // Schedule adjacent queries against the same KV partition to reuse cache lines.
    // One simdgroup covers a query's 16 heads sharing a KV head. QK and PV
    // both use 16 x 32 x 16 tiles. The last tile can cross from committed
    // history into a separate, nonchronological block of proposals.
    private static let grouped = MLXFast.metalKernel(
        name: "muse_grouped_verify",
        inputNames: [
            "query", "historyK", "historyV", "newK", "newV", "depth", "visible",
            "prefixCount", "origin", "limit", "multiplier", "partCount",
        ],
        outputNames: ["state"],
        source: """
            const int lane = thread_index_in_simdgroup;
            const int part = threadgroup_position_in_grid.y;
            const int row = threadgroup_position_in_grid.x;
            const int bank = threadgroup_position_in_grid.z;
            const int width = query_shape[2];
            const int prefix = prefixCount;
            const int total = prefix + width;
            const int first = max(0, prefix + depth[row*depth_strides[0]] + 1 - int(limit));
            const int start = origin;
            const int capacity = historyK_shape[2];
            const int parts = partCount;
            const int tiles = (total + 31) / 32;
            const int begin = 32 * ((part * tiles) / parts);
            const int stop = 32 * (((part + 1) * tiles) / parts);
            // Apple10 fragment layout, as in MLX steel/attn/nax.h.
            const int x = 4 * ((lane & 1) + ((lane >> 2) & 2));
            const int y = ((lane >> 1) & 3) + ((lane >> 2) & 4);
            H8 q[8];
            F8 acc[8];
            float high[2] = {-1e30f, -1e30f};
            float mass[2] = {};
            #pragma clang loop unroll(full)
            for (int d = 0; d < 8; ++d) {
                acc[d] = F8(0);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    int h = bank * 16 + y + (i / 4) * 8;
                    q[d][i] = query[h * query_strides[1] + row * query_strides[2]
                                      + (d * 16 + x + i % 4)*query_strides[3]];
                }
            }
            for (int base = begin; base < stop; base += 32) {
                int ks[4], vs[4];
                const device half* kp[4];
                const device half* vp[4];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    // Out-of-range lanes load a valid, masked row.
                    int t = min(base + y + 8*j, total-1);
                    if (t < prefix) {
                        ks[j] = historyK_strides[3]; vs[j] = historyV_strides[3];
                        int slot = start + t;
                        if (slot >= capacity) slot -= capacity;
                        kp[j] = historyK + bank*historyK_strides[1] + slot*historyK_strides[2] + x*ks[j];
                        vp[j] = historyV + bank*historyV_strides[1] + slot*historyV_strides[2] + x*vs[j];
                    } else {
                        ks[j] = newK_strides[3]; vs[j] = newV_strides[3];
                        kp[j] = newK + bank*newK_strides[1] + (t-prefix)*newK_strides[2] + x*ks[j];
                        vp[j] = newV + bank*newV_strides[1] + (t-prefix)*newV_strides[2] + x*vs[j];
                    }
                }
                F8 s[2] = {F8(0), F8(0)};
                #pragma clang loop unroll(full)
                for (int d = 0; d < 8; ++d) {
                    H8 k[2];
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        half4 line = muse_read(kp[j],16*d,ks[j]);
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; ++i) k[j/2][(j%2)*4+i] = line[i];
                    }
                    muse_dot<true>(q[d], k[0], k[1], s[0], s[1]);
                }
                H8 weights[2];
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    float logits[8];
                    float peak = high[r];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 8; ++c) {
                        int pos = base + x + (c/4)*16 + c%4;
                        bool valid = pos < prefix ? pos >= first :
                            (pos < total && visible[row*visible_strides[0] + (pos-prefix)*visible_strides[1]]);
                        float z = valid ? s[c/4][4*r+c%4] * multiplier : -INFINITY;
                        logits[c] = z;
                        peak = max(peak, z);
                    }
                    peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
                    peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
                    float carry = exp2(high[r] - peak);
                    float sum = 0;
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 8; ++c) {
                        float w = exp2(logits[c] - peak);
                        weights[c/4][4*r+c%4] = half(w);
                        sum += w;
                    }
                    sum += simd_shuffle_xor(sum, ushort(1));
                    sum += simd_shuffle_xor(sum, ushort(8));
                    high[r] = peak;
                    mass[r] = mass[r]*carry + sum;
                    #pragma clang loop unroll(full)
                    for (int d = 0; d < 8; ++d)
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) acc[d][4*r+j] *= carry;
                }
                #pragma clang loop unroll(full)
                for (int block = 0; block < 2; ++block) {
                    #pragma clang loop unroll(full)
                    for (int d = 0; d < 8; d += 2) {
                        H8 v[2];
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            int t = block*2 + j%2;
                            half4 line = muse_read(vp[t],(d+j/2)*16,vs[t]);
                            #pragma clang loop unroll(full)
                            for (int i = 0; i < 4; ++i) v[j/2][(j%2)*4+i] = line[i];
                        }
                        muse_dot<false>(weights[block], v[0], v[1], acc[d], acc[d+1]);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                int head = bank * 16 + y + 8*r;
                int dst = ((head*width + row)*parts + part)*130;
                #pragma clang loop unroll(full)
                for (int d = 0; d < 8; ++d)
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) state[dst+16*d+x+j] = acc[d][4*r+j];
                if (x == 0) {
                    state[dst+128] = high[r] * 0.69314718056f;
                    state[dst+129] = mass[r];
                }
            }
            """,
        header: """
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using H8 = metal::vec<half, 8>;
            using F8 = metal::vec<float, 8>;
            inline half4 muse_read(const device half* src, int offset, int stride) {
                if (stride == 1) return half4(*reinterpret_cast<const device packed_half4*>(src + offset));
                return half4(src[offset*stride],src[(offset+1)*stride],
                             src[(offset+2)*stride],src[(offset+3)*stride]);
            }
            template<bool transpose>
            inline void muse_dot(H8 lhs, H8 lo, H8 hi, thread F8& a, thread F8& b) {
                using namespace mpp::tensor_ops;
                constexpr auto desc = matmul2d_descriptor(
                    16, 32, 16, false, transpose, true,
                    matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<desc, metal::execution_simdgroup> op;
                auto l = op.template get_left_input_cooperative_tensor<half,half,float>();
                auto r = op.template get_right_input_cooperative_tensor<half,half,float>();
                auto dst = op.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(l)>,metal::remove_addrspace_t<decltype(r)>,float>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    l[i] = lhs[i];
                    r[i] = lo[i]; r[i+8] = hi[i];
                    dst[i] = a[i]; dst[i+8] = b[i];
                }
                op.run(l,r,dst);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) { a[i] = dst[i]; b[i] = dst[i+8]; }
            }
            """, ensureRowContiguous: false)

    package static func groupedOutput(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
        history: (MLXArray, MLXArray), prefix: Int, origin: Int,
        scale: Float, depths: MLXArray, visible: MLXArray, window: Int?, groups: Int = 320
    ) -> MLXArray? {
        let width = q.dim(2)
        let (hk, hv) = history
        guard hasTensorOps, supported(q), k.dim(1) > 0, q.dim(1) == k.dim(1) * 16,
            k.shape == [1, k.dim(1), width, 128], v.shape == k.shape,
            hk.shape == [1, k.dim(1), hk.dim(2), 128], hv.shape == hk.shape,
            prefix > 0, prefix <= hk.dim(2), origin >= 0, origin < hk.dim(2),
            [q, k, v, hk, hv].allSatisfy({ $0.dtype == .float16 }),
            depths.dtype == .int32, depths.shape == [width], visible.dtype == .bool,
            visible.shape == [width, width]
        else { return nil }
        let parts = min((prefix + width + 31) / 32, max(1, groups / (width * k.dim(1))))
        let rows = width * q.dim(1)
        let state = grouped(
            [
                q, hk, hv, k, v, depths, visible, MLXArray(Int32(prefix)), MLXArray(Int32(origin)),
                MLXArray(Int32(window ?? Int(Int32.max))), MLXArray(scale * 1.44269504),
                MLXArray(Int32(parts)),
            ],
            grid: (32 * width, parts, k.dim(1)), threadGroup: (32, 1, 1),
            outputShapes: [[rows, parts, 130]], outputDTypes: [.float32])[0]
        return merge(
            [state], grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [q.shape], outputDTypes: [.float16])[0]
    }
}
