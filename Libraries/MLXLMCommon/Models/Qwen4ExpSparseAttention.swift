// Copyright © 2026 Apple Inc.
//
// Port of the fused sparse prefill attention of mlx-lm (mlx_lm/kernels/sparse_attention.py,
// ml-explore/mlx-lm 9e1accb7), adapted for Qwen4 GQA and split prefix/tail storage.

import Foundation
import MLX

/// Attention of each query over its own selected key rows without a
/// gathered `[L, picks, ...]` copy of the keys.
///
/// One threadgroup per (query, group of the heads that read one kv head) runs an online
/// softmax in float32 over blocks of the selected rows, reading them by index straight from
/// the caches. Two variants differ only in their matrix fragments: Metal 4 tensor ops on M5
/// and later (macOS 26.2+), and `simdgroup_matrix` on every Apple GPU.
package enum Qwen4ExpSparseAttention {
    struct Variant: Sendable {
        let name: String
        let header: String
        let qkUnroll: Int
        let pvUnroll: Int
    }

    // Loop unroll counts tuned at GLM-5.3 sizes (tensor_ops on M5 Ultra, simdgroup_matrix on
    // M3 Ultra).
    static let tensorOps = Variant(
        name: "tensor_ops", header: tensorOpsHeader, qkUnroll: 4, pvUnroll: 2)
    static let simdgroupMatrix = Variant(
        name: "simdgroup_matrix", header: simdgroupMatrixHeader, qkUnroll: 2, pvUnroll: 1)

    /// The variant this device runs, or `nil` without a Metal GPU.
    static let defaultVariant: Variant? = {
        let architecture = GPU.deviceInfo().architecture
        guard architecture.hasPrefix("applegpu_g") else { return nil }
        // The condition mlx uses for its NAX kernels (generation 18 for p GPUs).
        let generation = Int(architecture.dropFirst("applegpu_g".count).prefix { $0.isNumber }) ?? 0
        let minimum = architecture.hasSuffix("p") ? 18 : 17
        let version = ProcessInfo.processInfo.operatingSystemVersion
        let tensorOpsOS =
            version.majorVersion > 26 || (version.majorVersion == 26 && version.minorVersion >= 2)
        return generation >= minimum && tensorOpsOS ? tensorOps : simdgroupMatrix
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels = [String: MLXFast.MLXFastKernel]()

    private static func kernel(_ variant: Variant, split: Bool, ranges: Bool = false)
        -> MLXFast.MLXFastKernel
    {
        lock.withLock {
            let name = variant.name + (split ? "_split" : "") + (ranges ? "_range" : "")
            if let kernel = kernels[name] { return kernel }
            func unroll(_ count: Int) -> String {
                #"_Pragma("clang loop unroll_count(\#(count))")"#
            }
            let source =
                kernelSource
                .replacingOccurrences(of: "QK_UNROLL", with: unroll(variant.qkUnroll))
                .replacingOccurrences(of: "PV_UNROLL", with: unroll(variant.pvUnroll))
            let header =
                (split ? "#define QSA_SPLIT\n" : "")
                + (ranges ? "#define QSA_RANGE\n" : "") + rowHeader + "\n"
            let kernel = MLXFast.metalKernel(
                name: "sparse_gqa_\(name)_u\(variant.qkUnroll)_\(variant.pvUnroll)",
                inputNames: ranges
                    ? ["scores", "v", "idx", "scale", "keysUsed"]
                    : ["q", "kv", "v", "idx", "scale"] + (split ? ["pk", "pv"] : []),
                outputNames: ["out"], source: source,
                header: header + sharedHeader + "\n" + variant.header + "\n",
                ensureRowContiguous: !split && !ranges)
            kernels[name] = kernel
            return kernel
        }
    }

    /// Whether ``attention(queries:keys:values:indices:scale:logicalKeyCount:)`` runs for these sizes.
    static func supports(heads: Int, kvHeads: Int, dimensions: Int, dtype: DType) -> Bool {
        defaultVariant != nil && Device.defaultDevice().deviceType == .gpu
            && (dtype == .bfloat16 || dtype == .float16)
            && group(heads: heads, kvHeads: kvHeads) != nil
            && simdgroups(dimensions) != nil
    }

    /// Each simdgroup accumulates `dimensions / WN` value columns, 32 at a time.
    private static func simdgroups(_ dimensions: Int) -> Int? {
        [8, 4, 2].first { dimensions % (32 * $0) == 0 }
    }

    /// The heads of one threadgroup: all heads of a kv head, at most 16.
    private static func group(heads: Int, kvHeads: Int) -> Int? {
        guard kvHeads > 0, heads % kvHeads == 0 else { return nil }
        let group = Swift.min(heads / kvHeads, 16)
        return heads > 0 && heads % (kvHeads * group) == 0 ? group : nil
    }

    // MLX-Serve 20c93352, src/plugins/qwen4_exp/qsa/gather.zig. Only the
    // one-segment NAX prefill is eligible. At 2,048 selected tokens plus the
    // query's partial block the padded position list fits in 4.5 KiB of threadgroup memory.
    static func usesRangePrefill(
        queries: MLXArray, keys: MLXArray, picks: Int, split: Bool, logicalKeyCount: Int? = nil
    ) -> Bool {
        Qwen4ServingOptions.current.rangePrefill && !split
            && defaultVariant?.name == tensorOps.name && Device.defaultDevice().deviceType == .gpu
            && queries.dtype == .bfloat16 && queries.dim(0) == 16 && queries.dim(2) == 256
            && keys.dim(0) == 2 && (logicalKeyCount ?? keys.dim(1)) >= 32768
            && queries.dim(1) >= 512
            && (1 ... 2052).contains(picks)
    }

    // Qwen4 adaptation of oMLX #6050. Accumulate the four heads before writing a score.
    private static let permitsTF32 = {
        guard let value = ProcessInfo.processInfo.environment["MLX_ENABLE_TF32"] else {
            return true
        }
        return value == "1"
    }()

    /// Small private products can use a different reduction order in MLX.
    static func scoresOnlyPrefix(keys: MLXArray, prefix: MLXArray?) -> Bool {
        prefix != nil && keys.dim(1) < 64
    }

    static func supportsIndexer(
        queries: MLXArray, keys: MLXArray, ratio: Int, prefix: MLXArray? = nil
    ) -> Bool {
        if let prefix {
            guard prefix.dtype == .float32, prefix.ndim == 3, prefix.dim(0) == 1,
                prefix.dim(1) >= 64, prefix.dim(2) == 128, keys.ndim == 3,
                !scoresOnlyPrefix(keys: keys, prefix: prefix)
                    || Qwen4ServingOptions.current.naxShortPrefillScoring
            else { return false }
        }
        return Qwen4ServingOptions.current.naxPrefillScoring && permitsTF32
            && defaultVariant?.name == tensorOps.name && Device.defaultDevice().deviceType == .gpu
            && ratio == 4 && queries.dtype == .bfloat16 && keys.dtype == .bfloat16
            && queries.ndim == 4 && queries.dim(0) == 1 && queries.dim(1) == 4
            && queries.dim(2) >= 32 && queries.dim(3) == 128
            && keys.ndim == 3 && keys.dim(0) == 1 && keys.dim(1) > 0 && keys.dim(2) == 128
    }

    /// One causal FP32 score per query and complete four-token block.
    /// A split bank holds the original BF16 values widened to FP32, in both segments.
    static func indexerScores(
        queries: MLXArray, keys: MLXArray, offset: Int, prefix: MLXArray? = nil
    ) -> MLXArray {
        let rows = queries.dim(2)
        let shared = prefix?.dim(1) ?? 0
        let blocks = shared + keys.dim(1)
        #if QWEN4_HTTP_BENCH
        if prefix != nil { _ = traceCachedScoring }
        #endif
        if let prefix, scoresOnlyPrefix(keys: keys, prefix: prefix) {
            // The prefix already has the exact widened BF16 keys the kernel reads.
            let bank = indexerScores(queries: queries, keys: prefix, offset: offset)
            let k = expandedDimensions(keys, axis: 1).swappedAxes(-1, -2)
            let dots = matmul(queries.asType(.float32), k)
            let tail = maximum(dots, 0).sum(axis: 1) / Float(128).squareRoot()
            let positions = MLXArray.arange(0, rows, dtype: .int32) + Int32(offset)
            let visible =
                MLXArray.arange(shared, blocks, dtype: .int32)
                .< expandedDimensions(floorDivide(positions + 1, 4), axis: 1)
            let masked = MLX.where(visible, tail, MLXArray(-Float.infinity))
            return concatenated([bank, masked], axis: -1)
        }
        var inputs = [
            queries, keys, MLXArray([Int32(offset)]), MLXArray([Float(128).squareRoot()]),
        ]
        if let prefix { inputs.append(prefix) }
        #if QWEN4_HTTP_BENCH
        _ = traceScoring
        #endif
        let kernel = prefix == nil ? indexerKernel : splitIndexerKernel
        return kernel(
            inputs, template: [("T", DType.bfloat16), ("K", keys.dtype)],
            grid: ((blocks + 63) / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, rows, blocks]], outputDTypes: [.float32])[0]
    }

    #if QWEN4_HTTP_BENCH
    private static let traceCachedScoring: Void = print("QWEN4_HTTP cached NAX indexer active")
    private static let traceScoring: Void = print("QWEN4_HTTP NAX indexer active")
    #endif

    private static let indexerKernel = makeIndexerKernel(split: false)
    private static let splitIndexerKernel = makeIndexerKernel(split: true)

    private static func makeIndexerKernel(split: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: split ? "qwen4_split_indexer_scores" : "qwen4_indexer_scores",
            inputNames: ["q", "bank", "offset", "divisor"] + (split ? ["prefix"] : []),
            outputNames: ["scores"],
            source: #"""
                using F = SmlaFrag;
                using Tile = SmlaTile<F, 32>;
                #ifdef QSA_INDEXER_SPLIT
                const int shared = prefix_shape[1];
                #else
                constexpr int shared = 0;
                #endif
                const int rows = q_shape[2], blocks = shared + bank_shape[1];
                const int sg = simdgroup_index_in_threadgroup;
                const int row = int(threadgroup_position_in_grid.y) * 64 + (sg / 2) * 32;
                const int col = int(threadgroup_position_in_grid.x) * 64 + (sg % 2) * 32;
                if (row >= rows || col >= blocks) return;

                // Two 16 x 32 tiles share the same keys. Clamp partial loads, mask writes below.
                const short2 pos = smla_coord<F>(thread_index_in_simdgroup);
                const short fn = pos.x, fm = pos.y;
                Tile sum[2] = {};
                if (col < (offset[0] + min(row + 32, rows)) / 4) {
                  metal::array<SmlaRow<K>, 4> k;
                  SMLA_UNROLL for (short n = 0; n < 4; ++n) {
                    int p = min(col + F::key(n, fn, fm), blocks - 1);
                    // Select each key separately. The bank boundary can bisect a 32-key tile.
                    #ifdef QSA_INDEXER_SPLIT
                    if (p < shared) {
                      k[n] = {prefix + long(p) * 128 + fn, 1};
                      continue;
                    }
                    #endif
                    k[n] = {bank + long(p - shared) * 128 + fn, 1};
                  }
                  for (short h = 0; h < 4; ++h) {
                    Tile dot[2] = {};
                    SMLA_UNROLL for (short t = 0; t < 2; ++t) {
                      metal::array<const device T*, 2> a;
                      SMLA_UNROLL for (short i = 0; i < 2; ++i) {
                        int s = min(row + 16 * t + fm + 8 * i, rows - 1);
                        a[i] = q + (h * rows + s) * 128 + fn;
                      }
                      SMLA_UNROLL for (short d = 0; d < 128; d += 16) {
                        smla_score_step<F, T>(dot[t], a, k, d);
                      }
                      SMLA_UNROLL for (short i = 0; i < 2; ++i) {
                        SMLA_UNROLL for (short j = 0; j < Tile::kCols; ++j) {
                          const float x = dot[t].at(i, j);
                          sum[t].at(i, j) += x <= 0.f ? 0.f : x;
                        }
                      }
                    }
                  }
                }
                SMLA_UNROLL for (short t = 0; t < 2; ++t) {
                  SMLA_UNROLL for (short i = 0; i < 2; ++i) {
                    const int s = row + 16 * t + fm + 8 * i;
                    if (s >= rows) continue;
                    const int visible = (offset[0] + s + 1) / 4;
                    SMLA_UNROLL for (short j = 0; j < Tile::kCols; ++j) {
                      const int p = col + Tile::col(j, fn);
                      if (p < blocks) {
                        scores[long(s) * blocks + p] = p < visible ? sum[t].at(i, j) / divisor[0] : -INFINITY;
                      }
                    }
                  }
                }
                """#,
            header: (split ? "#define QSA_INDEXER_SPLIT\n" : "") + rowHeader + "\n" + sharedHeader
                + "\n" + tensorOpsHeader + "\n")
    }

    // Partition only independent dot products. Four local softmax states would
    // change the maxima, rescaling points and P.V rounding after compaction.
    private static let rangeScores = MLXFast.metalKernel(
        name: "qwen4_range_scores", inputNames: ["q", "kv", "idx", "keysUsed"],
        outputNames: ["scores"], source: rangeScoreSource,
        header: rowHeader + "\n" + sharedHeader + "\n" + tensorOpsHeader + "\n",
        ensureRowContiguous: false)

    /// The attention `[heads, L, d]` of `queries` `[heads, L, d]` over the rows `indices`
    /// `[L, picks]` (int32; entries outside `[0, N)` are skipped) of `keys` and `values`
    /// `[kvHeads, N, d]`. Query head `h` reads kv head `h / (heads / kvHeads)`.
    static func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, indices: MLXArray, scale: Float,
        logicalKeyCount: Int? = nil
    ) -> MLXArray {
        attention(
            queries: queries, prefix: nil, keys: keys, values: values, indices: indices,
            scale: scale, logicalKeyCount: logicalKeyCount)
    }

    /// Each logical pick addresses the immutable prefix or the private suffix. One softmax
    /// covers all picks, in the same order as a contiguous cache.
    static func attention(
        queries: MLXArray, prefixKeys: MLXArray, prefixValues: MLXArray, keys: MLXArray,
        values: MLXArray, indices: MLXArray, scale: Float
    ) -> MLXArray {
        attention(
            queries: queries, prefix: (prefixKeys, prefixValues), keys: keys, values: values,
            indices: indices, scale: scale)
    }

    private static func attention(
        queries: MLXArray, prefix: (MLXArray, MLXArray)?, keys: MLXArray, values: MLXArray,
        indices: MLXArray, scale: Float, logicalKeyCount: Int? = nil
    ) -> MLXArray {
        let (heads, length, dimensions) = (queries.dim(0), queries.dim(1), queries.dim(2))
        let kvHeads = keys.dim(0)
        let variant = defaultVariant!
        let group = group(heads: heads, kvHeads: kvHeads)!
        let wn = simdgroups(dimensions)!
        let ranges = usesRangePrefill(
            queries: queries, keys: keys, picks: indices.dim(-1), split: prefix != nil,
            logicalKeyCount: logicalKeyCount)
        var indices = indices.asType(.int32)
        let block = 32 * wn
        if indices.dim(-1) % block != 0 {
            let pad = block - indices.dim(-1) % block
            indices = concatenated(
                [indices, MLXArray.full([length, pad], values: MLXArray(Int32(-1)))], axis: -1)
        }
        let template: [(String, any KernelTemplateArg)] = [
            ("T", queries.dtype), ("R", dimensions), ("TOPK", indices.dim(-1)),
            ("WN", wn), ("G", group), ("KVH", kvHeads),
        ]
        if ranges {
            let used = MLXArray([Int32(logicalKeyCount ?? keys.dim(1))])
            let rangeKernel = kernel(variant, split: false, ranges: true)
            func run(_ q: MLXArray, _ picks: MLXArray) -> MLXArray {
                let count = q.dim(1)
                let picks = contiguous(picks)
                let scores = rangeScores(
                    [contiguous(q), keys, picks, used],
                    template: template, grid: (block * count * kvHeads * 4, 1, 1),
                    threadGroup: (block, 1, 1),
                    outputShapes: [[heads, count, picks.dim(-1)]], outputDTypes: [.float32])[0]
                return rangeKernel(
                    [scores, values, picks, MLXArray([scale]), used],
                    template: template, grid: (block, count * kvHeads, 1),
                    threadGroup: (block, 1, 1),
                    outputShapes: [[heads, count, dimensions]], outputDTypes: [queries.dtype])[0]
            }
            // At most 72 MiB of FP32 scores per dispatch, even with padded picks.
            let limit = 512
            if length <= limit { return run(queries, indices) }
            let parts = stride(from: 0, to: length, by: limit).map { start in
                let rows = start ..< min(start + limit, length)
                return run(queries[0..., rows, 0...], indices[rows])
            }
            return concatenated(parts, axis: 1)
        }
        // Only queries and picks need to be contiguous. Cache views can have slack after
        // each head, so letting MLX pack all the inputs would duplicate the prefix.
        let inputs: [MLXArray]
        if let (pk, pv) = prefix {
            inputs = [
                contiguous(queries), keys, values, contiguous(indices), MLXArray([scale]), pk, pv,
            ]
        } else {
            inputs = [queries, keys, values, indices, MLXArray([scale])]
        }
        return kernel(variant, split: prefix != nil)(
            inputs, template: template,
            grid: (32 * wn, length * (heads / group), 1),
            threadGroup: (32 * wn, 1, 1),
            outputShapes: [[heads, length, dimensions]],
            outputDTypes: [queries.dtype])[0]
    }

    private static let gatherKernel = MLXFast.metalKernel(
        name: "qwen4_gather_split_kv", inputNames: ["pk", "pv", "k", "v", "idx"],
        outputNames: ["outK", "outV"],
        source: #"""
            const int c = thread_position_in_grid.x;
            const int pick = thread_position_in_grid.y;
            const int head = thread_position_in_grid.z;
            const int n = pk_shape[1];
            const int r = idx[pick * idx_strides[1]];
            const int row = uint(r) < uint(n + k_shape[1]) ? r : 0;
            const long dst = (long(head) * idx_shape[1] + pick) * k_shape[2] + c;
            outK[dst] = smla_row(pk, pk_strides, k, k_strides, n, head, row, c).base[0];
            outV[dst] = smla_row(pv, pv_strides, v, v_strides, n, head, row, c).base[0];
            """#,
        header: rowHeader, ensureRowContiguous: false)

    /// One decode query. Gather the selected K/V pairs together, leaving masking and
    /// batched attention to the existing SDPA call.
    static func gather(
        prefixKeys: MLXArray, prefixValues: MLXArray, keys: MLXArray, values: MLXArray,
        indices: MLXArray
    ) -> (MLXArray, MLXArray) {
        let (heads, picks, dimensions) = (keys.dim(0), indices.dim(1), keys.dim(2))
        let shape = [heads, picks, dimensions]
        let result = gatherKernel(
            [prefixKeys, prefixValues, keys, values, indices.asType(.int32)],
            grid: (dimensions, picks, heads), threadGroup: (min(256, dimensions), 1, 1),
            outputShapes: [shape, shape], outputDTypes: [keys.dtype, values.dtype])
        return (result[0], result[1])
    }

    private static let gatherBatchKernel = MLXFast.metalKernel(
        name: "qwen4_gather_shared_batch_kv", inputNames: ["pk", "pv", "k", "v", "idx", "pad"],
        outputNames: ["outK", "outV"],
        source: #"""
            const int c = thread_position_in_grid.x * VALUES;
            const int pick = thread_position_in_grid.y;
            const int bh = thread_position_in_grid.z;
            const int b = bh / KVH;
            const int h = bh % KVH;
            const int n = pk_shape[2];
            const int r = idx[b * idx_strides[0] + pick * idx_strides[2]];
            const int left = pad[b * pad_strides[0]];
            const int row = uint(r) >= uint(n + k_shape[2] - left) ? 0 : (r < n ? r : r + left);
            const long dst = (long(bh) * idx_shape[2] + pick) * k_shape[3] + c;
            const auto kr = smla_row(pk, pk_strides + 1, k + b * k_strides[0], k_strides + 1,
                                     n, h, row, c);
            const auto vr = smla_row(pv, pv_strides + 1, v + b * v_strides[0], v_strides + 1,
                                     n, h, row, c);
            #pragma unroll
            for (int i = 0; i < VALUES; ++i) {
                outK[dst + i] = kr.read(i);
                outV[dst + i] = vr.read(i);
            }
            """#,
        header: rowHeader, ensureRowContiguous: false)

    /// One shared prefix [1, H, L, D] and left-padded tails [B, H, T, D].
    /// Logical picks [B, 1, K] address the unpadded histories. Write directly to the
    /// [B, H, K, D] layout expected by batched SDPA.
    static func gatherBatch(
        prefixKeys: MLXArray, prefixValues: MLXArray, keys: MLXArray, values: MLXArray,
        indices: MLXArray, leftPadding: MLXArray
    ) -> (MLXArray, MLXArray) {
        let (batch, heads, dimensions) = (keys.dim(0), keys.dim(1), keys.dim(3))
        let picks = indices.dim(2)
        let shape = [batch, heads, picks, dimensions]
        // A single SIMD group covers one 256-wide row, including strided cache views.
        let elements = dimensions == 256 ? 8 : 1
        let threads = dimensions / elements
        let result = gatherBatchKernel(
            [
                prefixKeys, prefixValues, keys, values, indices.asType(.int32),
                leftPadding.asType(.int32),
            ],
            template: [("KVH", heads), ("VALUES", elements)],
            grid: (threads, picks, batch * heads),
            threadGroup: (min(256, threads), elements == 8 ? 4 : 1, 1),
            outputShapes: [shape, shape], outputDTypes: [keys.dtype, values.dtype])
        return (result[0], result[1])
    }
}

// MARK: - Metal source

private let rowHeader = #"""
    #include <metal_stdlib>
    using namespace metal;

    template <typename T>
    struct SmlaRow {
      const device T* base;
      long stride;
      METAL_FUNC T read(long index) const { return base[index * stride]; }
    };

    template <typename T>
    METAL_FUNC SmlaRow<T> smla_row(
        const device T* prefix, const constant int64_t* ps,
        const device T* tail, const constant int64_t* ts,
        int prefix_length, long head, long row, long col) {
      if (row < prefix_length) {
        return {prefix + head * ps[0] + row * ps[1] + col * ps[2], ps[2]};
      }
      return {tail + head * ts[0] + (row - prefix_length) * ts[1] + col * ts[2], ts[2]};
    }
    """#

// Shared by both variants. A variant defines SmlaFrag: the fragment size and lane layout,
// which rows and columns of the cache a lane loads for Q.K^T, and the matrix products.
private let sharedHeader = #"""
    #include <metal_simdgroup>
    #include <metal_simdgroup_matrix>

    #define SMLA_UNROLL _Pragma("clang loop unroll(full)")
    #define SMLA_CONST static constant constexpr const

    // Lane layout of the fragments: a lane holds rows fm + 8 * i (i < F::kRows) and columns fn + j (j < F::kCols)
    // of an F::kSize x F::kSize fragment, as value i * F::kCols + j.
    template <typename F>
    METAL_FUNC short2 smla_coord(ushort lane) {
      const short qid = lane >> 2;
      const short fm = (qid & 4) | ((lane >> 1) & 3);
      const short fn = ((qid & 2) | (lane & 1)) * F::kCols;
      return short2{fn, fm};
    }

    // The lane's part of a 16 x COLS float32 tile (the scores s or the output o) whose rows are
    // the threadgroup's heads (G used, the others padding). Each lane holds 2 rows and
    // COLS / 4 columns of it:
    // lane row r < 2 is head fm + 8 * r and lane column c < kCols is value c % F::kCols of
    // fragment column c / F::kCols.
    template <typename F, short COLS>
    struct SmlaTile {
      SMLA_CONST short kM = 16 / F::kSize;  // fragments along the heads
      SMLA_CONST short kN = COLS / F::kSize;  // fragments along the columns
      SMLA_CONST short kCols = COLS / 4;  // columns per lane

      typename F::template frag<float> f[kM][kN];

      // The lane's value at its row r and column c: finds the fragment and the element within it.
      METAL_FUNC thread float& at(short r, short c) {
        thread float* v = reinterpret_cast<thread float*>(&f[r / F::kRows][c / F::kCols]);
        return v[(r % F::kRows) * F::kCols + c % F::kCols];
      }

      // The tile column (pick or latent column) that the lane's column c corresponds to.
      METAL_FUNC static short col(short c, short fn) {
        return (c / F::kCols) * F::kSize + fn + c % F::kCols;
      }
    };

    // One step of Q.K^T, dims c .. c + kStep: s[16 x 32] += q[16 x kStep] * k^T[kStep x 32].
    //   s: the score tile, 16 heads x the simdgroup's 32 picks.
    //   q: the lane's 2 query rows (heads fm, fm + 8), offset by F::q_offset to its first dim.
    //   k: the lane's F::kKeys pick rows of the cache, offset by F::k_offset to its first dim.
    //   c: the first dim of the step, the same for all lanes.
    // Each lane loads only its own values; F::score puts them into fragments.
    template <typename F, typename T, typename K = T>
    METAL_FUNC void smla_score_step(
        thread SmlaTile<F, 32>& s,
        const thread metal::array<const device T*, 2>& q,
        const thread metal::array<SmlaRow<K>, F::kKeys>& k,
        int c) {
      vec<T, F::kQVals> qv[2];
      vec<T, F::kKVals> kv[F::kKeys];
      SMLA_UNROLL for (short i = 0; i < 2; i++) {
        SMLA_UNROLL for (short j = 0; j < F::kQVals; j++) qv[i][j] = q[i][c + j];
      }
      SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
        SMLA_UNROLL for (short j = 0; j < F::kKVals; j++) kv[n][j] = T(k[n].read(c + j));
      }
      F::score(s, qv, kv);
    }
    """#

// Metal 4 tensor ops: one 16x32x16 matmul2d per step.
private let tensorOpsHeader = #"""
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

    struct SmlaFrag {
      // 16x16 fragments: a lane holds rows fm, fm + 8 and columns fn .. fn + 3, 8 values.
      SMLA_CONST short kSize = 16;
      SMLA_CONST short kRows = 2;
      SMLA_CONST short kCols = 4;
      template <typename U>
      using frag = vec<U, kRows * kCols>;

      // Q.K^T in steps of 16 dims. The lane loads dims fn .. fn + 3 of its 2 query rows and of
      // 4 picks: rows fm and fm + 8 of both 16-pick fragments.
      SMLA_CONST short kStep = 16;
      SMLA_CONST short kKeys = 4;  // picks per lane
      SMLA_CONST short kQVals = 4;  // dims per query row
      SMLA_CONST short kKVals = 4;  // dims per pick
      // Score column (of the simdgroup's 32 picks) of the lane's pick n.
      METAL_FUNC static short key(short n, short fn, short fm) {
        return (n / 2) * 16 + fm + 8 * (n % 2);
      }
      METAL_FUNC static short q_offset(short fn) { return fn; }
      METAL_FUNC static short k_offset(short fn, short fm) { return fn; }

      // Latent column (in the simdgroup's slice) of lane column c of the output tile.
      METAL_FUNC static short out_col(short c, short fn) {
        return SmlaTile<SmlaFrag, 32>::col(c, fn);
      }

      // c[16 x 32] += a[16 x 16] * b[16 x 32]: one matmul2d by the whole simdgroup, each lane
      // passing its 8 values of every fragment. b and c come as two 16x16 fragments along the
      // columns (b0, b1 and c0, c1).
      template <bool TB, typename AT, typename BT>
      METAL_FUNC static void mma(
          thread frag<float>& c0,
          thread frag<float>& c1,
          const thread frag<AT>& a,
          const thread frag<BT>& b0,
          const thread frag<BT>& b1) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, TB, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
        auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
        auto cc = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ca)>,
            metal::remove_addrspace_t<decltype(cb)>,
            float>();
        SMLA_UNROLL for (short i = 0; i < 8; i++) {
          ca[i] = a[i];
          cb[i] = b0[i];
          cb[8 + i] = b1[i];
          cc[i] = c0[i];
          cc[8 + i] = c1[i];
        }
        op.run(ca, cb, cc);
        SMLA_UNROLL for (short i = 0; i < 8; i++) {
          c0[i] = cc[i];
          c1[i] = cc[8 + i];
        }
      }

      // s[16 x 32] += q[16 x 16] * k^T[16 x 32]: one product.
      //   s: the score tile, 16 heads x the simdgroup's 32 picks.
      //   q: dims fn .. fn + 3 of the lane's 2 query rows (heads fm, fm + 8).
      //   k: the same 4 dims of the lane's 4 picks (rows fm, fm + 8 of both pick fragments).
      template <typename T>
      METAL_FUNC static void score(
          thread SmlaTile<SmlaFrag, 32>& s,
          const thread vec<T, 4> (&q)[2],
          const thread vec<T, 4> (&k)[4]) {
        // Fragments: a is all 16 heads; b0, b1 are picks 0-15 and 16-31, as rows of k.
        frag<T> a, b0, b1;
        SMLA_UNROLL for (short i = 0; i < 2; i++) {
          SMLA_UNROLL for (short j = 0; j < 4; j++) {
            a[i * 4 + j] = q[i][j];
            b0[i * 4 + j] = k[i][j];
            b1[i * 4 + j] = k[2 + i][j];
          }
        }
        mma<true>(s.f[0][0], s.f[0][1], a, b0, b1);
      }

      // o[16 x 32] += p[16 x 16] * v[16 x 32]: 32 latent columns from 16 picks, one product.
      //   o:  the output tile, 16 heads x the simdgroup's latent columns; updates its fragment
      //       columns n0, n0 + 1.
      //   p:  the probabilities of the 16 heads for the 16 picks, one fragment.
      //   v:  the 16 picks' rows of the latent cache, 32 columns as 2 fragments.
      template <typename T, short N>
      METAL_FUNC static void accumulate(
          thread frag<float> (&o)[1][N],
          short n0,
          const thread frag<float> (&p)[1],
          const thread frag<T> (&v)[2]) {
        mma<false>(o[0][n0], o[0][n0 + 1], p[0], v[0], v[1]);
      }
    };
    """#

// simdgroup_matrix: 8x8x8 products.
private let simdgroupMatrixHeader = #"""
    struct SmlaFrag {
      // 8x8 fragments: a lane holds row fm and columns fn, fn + 1, 2 values.
      SMLA_CONST short kSize = 8;
      SMLA_CONST short kRows = 1;
      SMLA_CONST short kCols = 2;
      template <typename U>
      using frag = vec<U, kRows * kCols>;

      // Q.K^T in steps of 8 dims. The lane loads dims fn, fn + 1 of its 2 query rows (its
      // values of Q) and dim fm of 8 picks, which are its score columns (its values of K^T:
      // row fm, columns fn, fn + 1 of each 8-pick fragment).
      SMLA_CONST short kStep = 8;
      SMLA_CONST short kKeys = 8;  // picks per lane
      SMLA_CONST short kQVals = 2;  // dims per query row
      SMLA_CONST short kKVals = 1;  // dims per pick
      // Score column (of the simdgroup's 32 picks) of the lane's pick n.
      METAL_FUNC static short key(short n, short fn, short fm) {
        return SmlaTile<SmlaFrag, 32>::col(n, fn);
      }
      METAL_FUNC static short q_offset(short fn) { return fn; }
      METAL_FUNC static short k_offset(short fn, short fm) { return fm; }

      // Latent column (in the simdgroup's slice) of lane column c of the output tile.
      METAL_FUNC static short out_col(short c, short fn) {
        return SmlaTile<SmlaFrag, 32>::col(c, fn);
      }

      // c[8 x 8] += a[8 x 8] * b[8 x 8]: one simdgroup_matrix product by the whole simdgroup,
      // each lane passing its 2 values of a, b and c.
      METAL_FUNC static void mma(
          thread frag<float>& c,
          const thread frag<float>& a,
          const thread frag<float>& b) {
        simdgroup_matrix<float, 8, 8> ma, mb, mc;
        reinterpret_cast<thread frag<float>&>(ma.thread_elements()) = a;
        reinterpret_cast<thread frag<float>&>(mb.thread_elements()) = b;
        reinterpret_cast<thread frag<float>&>(mc.thread_elements()) = c;
        simdgroup_multiply_accumulate(mc, ma, mb, mc);
        c = reinterpret_cast<thread frag<float>&>(mc.thread_elements());
      }

      // s[16 x 32] += q[16 x 8] * k^T[8 x 32]: 2 x 4 products.
      //   s: the score tile, 16 heads x the simdgroup's 32 picks.
      //   q: dims fn, fn + 1 of the lane's 2 query rows (heads fm, fm + 8).
      //   k: dim fm of the lane's 8 picks.
      template <typename T>
      METAL_FUNC static void score(
          thread SmlaTile<SmlaFrag, 32>& s,
          const thread vec<T, 2> (&q)[2],
          const thread vec<T, 1> (&k)[8]) {
        // Fragments: a[i] is heads 8i .. 8i + 7, b[n] picks 8n .. 8n + 7 (two per lane).
        frag<float> a[2], b[4];
        SMLA_UNROLL for (short i = 0; i < 2; i++) a[i] = frag<float>(q[i]);
        SMLA_UNROLL for (short n = 0; n < 4; n++) {
          b[n] = frag<float>(float(k[2 * n][0]), float(k[2 * n + 1][0]));
        }
        // One product per (head fragment i, pick fragment n).
        SMLA_UNROLL for (short i = 0; i < 2; i++) {
          SMLA_UNROLL for (short n = 0; n < 4; n++) mma(s.f[i][n], a[i], b[n]);
        }
      }

      // o[16 x 32] += p[16 x 8] * v[8 x 32]: 32 latent columns from 8 picks, 2 x 4 products.
      //   o:  the output tile, 16 heads x the simdgroup's latent columns; updates its fragment
      //       columns n0 .. n0 + 3.
      //   p:  the probabilities of the 16 heads for the 8 picks, one fragment per 8 heads.
      //   v:  the 8 picks' rows of the latent cache, 32 columns as 4 fragments.
      template <typename T, short N>
      METAL_FUNC static void accumulate(
          thread frag<float> (&o)[2][N],
          short n0,
          const thread frag<float> (&p)[2],
          const thread frag<T> (&v)[4]) {
        // One product per (latent fragment n, head fragment i).
        SMLA_UNROLL for (short n = 0; n < 4; n++) {
          const frag<float> b = frag<float>(v[n]);
          SMLA_UNROLL for (short i = 0; i < 2; i++) mma(o[i][n0 + n], p[i], b);
        }
      }
    };
    """#

// Traverse all queries of one KV head and address range together. Compact
// original positions so duplicate or unsorted picks scatter to distinct slots.
private let rangeScoreSource = #"""
      using F = SmlaFrag;
      using ScoreTile = SmlaTile<F, 32>;
      constexpr int BLK = 32 * WN;
      const ushort lane = thread_index_in_simdgroup;
      const short g = simdgroup_index_in_threadgroup;
      const int tile = threadgroup_position_in_grid.x;
      const int L = q_shape[1];
      const int qi = tile % L;
      const uint slice = (tile / L) % 4;
      const long kvh = (tile / L) / 4;
      const short2 sc = smla_coord<F>(lane);
      const short fn = sc.x, fm = sc.y;
      threadgroup ushort positions[TOPK];
      threadgroup int counts[WN];
      const device int* source = idx + long(qi) * TOPK;
      const uint used = min(uint(kv_shape[1]), uint(keysUsed[0]));
      const uint blocks = (used + 3) / 4;
      const uint lo = (slice * blocks / 4) * 4;
      const uint hi = min(used, ((slice + 1) * blocks / 4) * 4);
      const int start = g * (TOPK / WN) + lane;
      const int end = (g + 1) * (TOPK / WN);
      int count = 0;
      for (int i = start; i < end; i += 32) {
        const uint id = uint(source[i]);
        count += int(id >= lo && id < hi);
      }
      count = simd_sum(count);
      if (lane == 0) counts[g] = count;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int slots = 0;
      int base = 0;
      SMLA_UNROLL for (short w = 0; w < WN; ++w) {
        if (w < g) base += counts[w];
        slots += counts[w];
      }
      for (int i = start; i < end; i += 32) {
        const uint id = uint(source[i]);
        const int keep = int(id >= lo && id < hi);
        const int dst = base + simd_prefix_exclusive_sum(keep);
        if (keep) positions[dst] = ushort(i);
        base += simd_sum(keep);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const long head = kvh * G + fm;
      const long row = head * L + qi;
      metal::array<const device T*, 2> qrow;
      qrow[0] = q + row * R + F::q_offset(fn);
      qrow[1] = qrow[0];
      for (int k0 = 32 * g; k0 < slots; k0 += BLK) {
        metal::array<SmlaRow<T>, F::kKeys> kr;
        SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
          const int j = k0 + F::key(n, fn, fm);
          const long r = j < slots ? source[positions[j]] : 0;
          const long base = kvh * kv_strides[0] + r * kv_strides[1];
          kr[n] = SmlaRow<T>{kv + base + F::k_offset(fn, fm) * kv_strides[2], kv_strides[2]};
        }
        ScoreTile s;
        s.f[0][0] = 0;
        s.f[0][1] = 0;
        #pragma clang loop unroll_count(4)
        for (int c = 0; c < R; c += F::kStep) {
          smla_score_step<F, T>(s, qrow, kr, c);
        }
        SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; ++c) {
          const int j = k0 + ScoreTile::col(c, fn);
          if (j < slots) scores[row * TOPK + positions[j]] = s.at(0, c);
        }
      }
    """#

// q [H, L, R], kv and v [KVH, suffix, R], optional pk and pv [KVH, prefix, R].
// idx [L, TOPK] addresses the combined rows. Out-of-range picks are masked.
private let kernelSource = #"""
      using F = SmlaFrag;
      using ScoreTile = SmlaTile<F, 32>;
      using OutTile = SmlaTile<F, R / WN>;
      constexpr int LATW = R / WN;
      constexpr int BLK = 32 * WN;
      constexpr short FE = F::kSize * F::kSize;
      constexpr short FV = FE / 32;
      constexpr short TM = ScoreTile::kM;

      const ushort lane = thread_index_in_simdgroup;
      const short g = simdgroup_index_in_threadgroup;
      const int L = idx_shape[0];
    #ifdef QSA_SPLIT
      const uint N = pk_shape[1] + kv_shape[1];
    #elif defined(QSA_RANGE)
      const uint N = min(uint(v_shape[1]), uint(keysUsed[0]));
    #else
      const uint N = kv_shape[1];
    #endif
    #ifdef QSA_RANGE
      constexpr int nhg = KVH;
    #else
      const int nhg = q_shape[0] / G;
    #endif
      const int tgid = threadgroup_position_in_grid.y;
      const int qi = tgid / nhg;
      const int h0 = (tgid % nhg) * G;
      const long kvh = (tgid % nhg) * KVH / nhg;
      const short2 sc = smla_coord<F>(lane);
      const short fn = sc.x, fm = sc.y;

    #ifndef QSA_RANGE
      metal::array<const device T*, 2> qrow;
      SMLA_UNROLL for (short i = 0; i < 2; i++) {
        const short hr = fm + 8 * i;
        const long row = (long)(h0 + (hr < G ? hr : 0)) * L + qi;
        qrow[i] = q + row * R + F::q_offset(fn);
      }
    #endif
      // Online softmax state for the lane's 2 heads, carried over all blocks: the unnormalized
      // output o (each block adds its picks' P.V, after rescaling o to the new row max), the
      // row max m (of the scores in log2 units) and the row sum l. Set once, here.
      OutTile o;
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) o.f[i][n] = 0;
      }
      float2 m = float2(-FLT_MAX);
      float2 l = 0;
      threadgroup float pbuf[BLK * 16];
      threadgroup float2 mbuf[WN * 32];
      threadgroup float2 lbuf[WN * 32];
      const device int* ip = idx + (long)qi * TOPK;
      constexpr int limit = TOPK;
      const float sl2 = scale[0] * M_LOG2E_F;

      for (int kb = 0; kb < limit; kb += BLK) {
        const int k0 = kb + 32 * g;
    #ifdef QSA_RANGE
        // Qwen4 uses eight heads per KV head. Only the first eight rows of
        // the 16-row tile are live. No score was written for a masked pick.
        ScoreTile s;
        const device float* src = scores + (long(h0 + fm) * L + qi) * TOPK;
        SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; ++c) {
          const int j = k0 + ScoreTile::col(c, fn);
          const float score = uint(ip[j]) < N ? src[j] : 0.f;
          s.at(0, c) = score;
          s.at(1, c) = 0.f;
        }
    #else
        metal::array<SmlaRow<T>, F::kKeys> kr;
        SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
          const int r = ip[k0 + F::key(n, fn, fm)];
          const long row = uint(r) < N ? r : 0;
    #ifdef QSA_SPLIT
          kr[n] = smla_row(pk, pk_strides, kv, kv_strides, pk_shape[1], kvh, row, F::k_offset(fn, fm));
    #else
          kr[n] = SmlaRow<T>{kv + (kvh * N + row) * R + F::k_offset(fn, fm), 1};
    #endif
        }
        // s holds only this block's scores, so it starts at zero in every block (the steps
        // below add into it, one step of dims at a time).
        ScoreTile s;
        SMLA_UNROLL for (short i = 0; i < TM; i++) {
          SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
        }
        QK_UNROLL for (int c = 0; c < R; c += F::kStep) {
          smla_score_step<F, T>(s, qrow, kr, c);
        }

    #endif
        bool valid[ScoreTile::kCols];
        SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
          valid[c] = uint(ip[k0 + ScoreTile::col(c, fn)]) < N;
        }
        float2 rmax = float2(-FLT_MAX);
        SMLA_UNROLL for (short r = 0; r < 2; r++) {
          SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
            s.at(r, c) = valid[c] ? s.at(r, c) * sl2 : -FLT_MAX;
            rmax[r] = max(rmax[r], s.at(r, c));
          }
          rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(1)));
          rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(8)));
        }
        mbuf[g * 32 + lane] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 mn = m;
        SMLA_UNROLL for (short w = 0; w < WN; w++) mn = max(mn, mbuf[w * 32 + lane]);
        const float2 fac = float2(fast::exp2(m[0] - mn[0]), fast::exp2(m[1] - mn[1]));
        m = mn;
        float2 rs = 0;
        SMLA_UNROLL for (short r = 0; r < 2; r++) {
          SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
            const float p = valid[c] ? fast::exp2(s.at(r, c) - mn[r]) : 0.f;
            s.at(r, c) = p;
            rs[r] += p;
          }
          rs[r] += simd_shuffle_xor(rs[r], ushort(1));
          rs[r] += simd_shuffle_xor(rs[r], ushort(8));
        }
        SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) {
          SMLA_UNROLL for (short i = 0; i < TM; i++) {
            threadgroup float* pw = pbuf + ((g * ScoreTile::kN + n) * TM + i) * FE + lane * FV;
            SMLA_UNROLL for (short e = 0; e < FV; e++) pw[e] = s.f[i][n][e];
          }
        }
        lbuf[g * 32 + lane] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 rsum = 0;
        SMLA_UNROLL for (short w = 0; w < WN; w++) rsum += lbuf[w * 32 + lane];
        l = l * fac + rsum;
        SMLA_UNROLL for (short r = 0; r < 2; r++) {
          SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) o.at(r, c) *= fac[r];
        }

        PV_UNROLL for (short t = 0; t < BLK / F::kSize; t++) {
          typename F::template frag<float> p[TM];
          SMLA_UNROLL for (short i = 0; i < TM; i++) {
            const threadgroup float* pr = pbuf + (t * TM + i) * FE + lane * FV;
            SMLA_UNROLL for (short e = 0; e < FV; e++) p[i][e] = pr[e];
          }
          SmlaRow<T> vr[F::kRows];
          SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
            const int r = ip[kb + t * F::kSize + fm + 8 * i];
            const long row = uint(r) < N ? r : 0;
    #ifdef QSA_SPLIT
            vr[i] = smla_row(pv, pv_strides, v, v_strides, pk_shape[1], kvh, row, g * LATW);
    #elif defined(QSA_RANGE)
            const long vbase = kvh * v_strides[0] + row * v_strides[1];
            vr[i] = SmlaRow<T>{v + vbase + g * LATW * v_strides[2], v_strides[2]};
    #else
            vr[i] = SmlaRow<T>{v + (kvh * N + row) * R + g * LATW, 1};
    #endif
          }
          SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
            typename F::template frag<T> v[8 / F::kCols];
            SMLA_UNROLL for (short c = 0; c < 8; c++) {
              SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
                v[c / F::kCols][i * F::kCols + c % F::kCols] = vr[i].read(F::out_col(c0 + c, fn));
              }
            }
            F::accumulate(o.f, c0 / F::kCols, p, v);
          }
        }
      }

      SMLA_UNROLL for (short r = 0; r < 2; r++) {
        if (fm + 8 * r >= G) {
          continue;
        }
        const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
        device T* orow = out + ((long)(h0 + fm + 8 * r) * L + qi) * R + g * LATW;
        SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
          orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
        }
      }
    """#
