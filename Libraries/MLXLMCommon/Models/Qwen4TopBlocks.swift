// Copyright © 2026 PicoMLX. All rights reserved.

import MLX

/// Stable top-512 on a [batch, queries, blocks] float32 QSA score sheet.
enum Qwen4TopBlocks {
    static func select(_ scores: MLXArray) -> MLXArray {
        precondition(scores.ndim == 3 && scores.dtype == .float32 && scores.dim(2) >= 512)
        var values = scores
        var indices: MLXArray?
        // Keep multiple tiles in flight even for one decode row. No block
        // outside a tile's first 512 can belong to the global first 512.
        while values.dim(2) > 2048 {
            let threads = indices == nil ? 256 : 512
            let capacity = threads * 16
            let tiles = (values.dim(2) + capacity - 1) / capacity
            let shape = [values.dim(0), values.dim(1), tiles * 512]
            let kernel = indices == nil ? first : merge
            let inputs = indices.map { [values, $0] } ?? [values]
            let result = kernel(
                inputs, template: [("TGS", threads)],
                grid: (tiles * threads, shape[0] * shape[1], 1), threadGroup: (threads, 1, 1),
                outputShapes: [shape, shape], outputDTypes: [DType.float32, .int32])
            values = result[0]
            indices = result[1]
        }

        // MLX can stable-sort up to 2,048 floats in one threadgroup.
        let order = argSort(-values, axis: -1)[.ellipsis, ..<512]
        return indices.map { takeAlong($0, order, axis: -1) } ?? order.asType(.int32)
    }

    private static let first = makeKernel(merge: false)
    private static let merge = makeKernel(merge: true)

    private static func makeKernel(merge: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: merge ? "qwen4_merge_blocks" : "qwen4_select_blocks",
            inputNames: merge ? ["scores", "ids"] : ["scores"],
            outputNames: ["outScores", "outIDs"],
            source: #"""
                const uint tile = threadgroup_position_in_grid.x;
                const uint tiles = threadgroups_per_grid.x;
                const uint row = threadgroup_position_in_grid.y;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint width = scores_shape[2];
                const uint start = (width / tiles) * tile + min(tile, width % tiles);
                const uint end = start + width / tiles + uint(tile < width % tiles);
                const uint base = start + tid * 16;
                const ulong input = ulong(row) * width;
                const ulong output = (ulong(row) * tiles + tile) * 512;

                // Smaller keys win. Both zero signs tie, and NaNs sort last.
                uint key[16];
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    uint bits = base + i < end ? as_type<uint>(scores[input + base + i]) : 0;
                    uint mag = bits & 0x7fffffffu;
                    key[i] = mag > 0x7f800000u ? 0xffffffffu :
                        (mag == 0 ? 0x7fffffffu : (bits >> 31 ? bits : ~bits & 0x7fffffffu));
                }

                // Refine the cutoff digit by digit. Only one histogram bucket
                // can straddle rank 512, so the rest need no further work.
                threadgroup atomic_uint bins[2048];
                threadgroup uint sums[16];
                threadgroup uint3 winner;
                constexpr uint stride = 2048 / TGS;
                uint threshold = 0, mask = 0, need = 512;
                for (uint pass = 0; pass < 3; ++pass) {
                    uint shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
                    uint digitMask = pass == 2 ? 1023u : 2047u;
                    for (uint i = tid; i < 2048; i += TGS)
                        atomic_store_explicit(&bins[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint i = 0; i < 16; ++i) {
                        if (base + i < end && (key[i] & mask) == threshold) {
                            uint digit = (key[i] >> shift) & digitMask;
                            atomic_fetch_add_explicit(&bins[digit], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint n = 0;
                    for (uint i = 0; i < stride; ++i)
                        n += atomic_load_explicit(&bins[tid * stride + i], memory_order_relaxed);
                    uint total = simd_sum(n);
                    if (lane == 0) sums[sg] = total;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint prior = simd_prefix_exclusive_sum(lane < TGS / 32 ? sums[lane] : 0u);
                    uint rank = simd_shuffle(prior, sg) + simd_prefix_exclusive_sum(n);
                    if (rank < need && rank + n >= need) {
                        for (uint i = 0; i < stride; ++i) {
                            uint digit = tid * stride + i;
                            uint count = atomic_load_explicit(&bins[digit], memory_order_relaxed);
                            if (rank + count >= need) {
                                winner = uint3(digit, need - rank, count);
                                break;
                            }
                            rank += count;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    threshold |= winner.x << shift;
                    mask |= digitMask << shift;
                    need = winner.y;
                    if (need == winner.z) break;
                }

                // Scan strictly better and tied counts together. Each fits in
                // 16 bits. Compaction preserves source order across all tiles.
                uint counts = 0;
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    key[i] &= mask;
                    if (base + i < end)
                        counts += uint(key[i] < threshold) + (uint(key[i] == threshold) << 16);
                }
                uint total = simd_sum(counts);
                if (lane == 0) sums[sg] = total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint prior = simd_prefix_exclusive_sum(lane < TGS / 32 ? sums[lane] : 0u);
                uint rank = simd_shuffle(prior, sg) + simd_prefix_exclusive_sum(counts);
                uint tied = rank >> 16;
                uint dest = (rank & 65535u) + min(tied, need);
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    if (base + i < end &&
                        (key[i] < threshold || (key[i] == threshold && tied++ < need))) {
                        outScores[output + dest] = scores[input + base + i];
                        outIDs[output + dest] = \#(merge ? "ids[input + base + i]" : "int(base + i)");
                        ++dest;
                    }
                }
                """#)
    }
}
