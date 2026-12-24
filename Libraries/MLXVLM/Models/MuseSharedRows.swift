// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXNN

/// Projects tokens so that each gets the same bits alone, in a block, or beside other requests.
/// MLX picks kernels by the number of rows, and they round differently, which can change a
/// greedy token.
enum MuseSharedRows {
    /// The kernel is as fast as MLX's up to this many rows, and much slower beyond it.
    static let maximumRows = 4

    private struct Shape: Hashable {
        let inputs: Int
        let outputs: Int
        let groupSize: Int
        let rows: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var matches = [Shape: Bool]()

    private static let kernel = MLXFast.metalKernel(
        name: "muse_shared_rows", inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["out"],
        source: """
            // Lane and step order match MLX's one-row qmv_fast kernel.
            int first = threadgroup_position_in_grid.x * 4;
            int lane = thread_index_in_simdgroup;
            float acc[4][R] = {};
            for (int k = lane * 16; k < K; k += 512) {
                ushort4 packed[4];
            #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++)
                    packed[j] = as_type<ushort4>(((const device uint2 *)w)[((first + j) * K + k) / 16]);
                float dots[4][R] = {};
                float sums[R] = {};
                // Hold four inputs per row at a time to save registers.
            #pragma clang loop unroll(full)
                for (int l = 0; l < 4; l++) {
                    half4 q[4];
            #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++)
                        q[j] = half4((ushort4(packed[j][l]) >> ushort4(0, 4, 8, 12)) & 15);
            #pragma clang loop unroll(full)
                    for (int t = 0; t < R; t++) {
                        half4 v = ((const device half4 *)(x + t * K + k))[l];
                        sums[t] += float(v.x) + float(v.y) + float(v.z) + float(v.w);
            #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; j++)
                            dots[j][t] += (float(v.x) * float(q[j].x) + float(v.y) * float(q[j].y) +
                                           float(v.z) * float(q[j].z) + float(v.w) * float(q[j].w));
                    }
                }
            #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) {
                    int group = ((first + j) * K + k) / G;
                    float scale = float(scales[group]), bias = float(biases[group]);
            #pragma clang loop unroll(full)
                    for (int t = 0; t < R; t++) acc[j][t] += scale * dots[j][t] + sums[t] * bias;
                }
            }
            for (int j = 0; j < 4; j++)
                for (int t = 0; t < R; t++) {
                    float sum = simd_sum(acc[j][t]);
                    if (lane == 0) out[t * N + first + j] = half(sum);
                }
            """)

    /// MLX's few-row tensor-unit kernel always computes 16 rows, so a token gets the same bits
    /// in any block of 4 to 16 rows. Smaller blocks are padded to reach it.
    static let blockRows = 4 ... 16

    /// The tensor units need an M5 or newer and OS 26.2, as in MLX's `is_nax_available`.
    static let supportsBlocks: Bool = {
        guard #available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *) else { return false }
        let name = GPU.deviceInfo().architecture
        guard let kind = name.last, let generation = Int(name.dropLast().suffix(2))
        else { return false }
        return generation >= (kind == "p" ? 18 : 17)
    }()

    /// Projects one token of each request, or one request's block, so that a token's bits do not
    /// depend on what shares the pass.
    static func projectBlock(_ layer: Linear, _ x: MLXArray) -> MLXArray {
        guard usesBlockKernel(layer, x.dtype) else {
            // MLX has no such kernel for small layers, so give each token its one-row result.
            guard x.dim(1) > 1 else { return layer(x) }
            return split(x, by: maximumRows) { project(layer, $0) ?? layer($0) }
        }
        let rows = x.reshaped(1, -1, x.dim(2))
        return split(rows, by: blockRows.upperBound) { part in
            let missing = blockRows.lowerBound - part.dim(1)
            guard missing > 0 else { return layer(part) }
            let padding = MLXArray.zeros([1, missing, part.dim(2)], dtype: part.dtype)
            return layer(concatenated([part, padding], axis: 1))[0..., ..<part.dim(1), 0...]
        }.reshaped(x.dim(0), x.dim(1), -1)
    }

    private static func split(
        _ x: MLXArray, by size: Int, _ body: (MLXArray) -> MLXArray
    ) -> MLXArray {
        guard x.dim(1) > size else { return body(x) }
        return concatenated(
            stride(from: 0, to: x.dim(1), by: size).map {
                body(x[0..., $0 ..< min($0 + size, x.dim(1)), 0...])
            }, axis: 1)
    }

    /// The conditions under which MLX runs the tensor-unit kernel for 4 to 16 rows.
    private static func usesBlockKernel(_ layer: Linear, _ dtype: DType) -> Bool {
        guard let q = layer as? QuantizedLinear, q.mode == .affine, q.bits == 4,
            dtype == .float16, q.scales.dtype == .float16, q.weight.ndim == 2
        else { return false }
        let (inputs, outputs) = (q.weight.dim(1) * 8, q.weight.dim(0))
        return inputs >= 1024 && inputs.isMultiple(of: 128)
            && outputs >= 512 && outputs.isMultiple(of: 32)
    }

    /// Checks once for each layer shape that a block gives the bits of its tokens alone.
    static func repeatsBlocks(_ layer: Linear) -> Bool {
        guard let q = layer as? QuantizedLinear, q.weight.ndim == 2, q.mode == .affine,
            q.bits == 4, q.scales.dtype == .float16
        else { return false }
        let shape = Shape(
            inputs: q.weight.dim(1) * 8, outputs: q.weight.dim(0), groupSize: q.groupSize,
            rows: blockRows.upperBound)
        return remember(shape) {
            let x = MLXRandom.normal(
                [1, shape.rows, shape.inputs], dtype: .float16, key: MLXRandom.key(7))
            let alone = split(x, by: 1) { projectBlock(q, $0) }
            return arrayEqual(projectBlock(q, x), alone).item(Bool.self)
        }
    }

    /// Returns `nil` when the layer or the chip needs MLX's own kernel.
    static func project(_ layer: Linear, _ x: MLXArray) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, x.ndim == 3, x.dim(0) == 1,
            (2 ... maximumRows).contains(x.dim(1)), x.dtype == .float16,
            type(of: layer) == QuantizedLinear.self || type(of: layer) == MuseRowLinear.self,
            let q = layer as? QuantizedLinear, q.mode == .affine, q.bits == 4, q.bias == nil,
            q.globalScale == nil, let biases = q.biases, q.weight.ndim == 2,
            q.weight.dtype == .uint32, q.scales.dtype == .float16, biases.dtype == .float16
        else { return nil }
        let shape = Shape(
            inputs: x.dim(2), outputs: q.weight.dim(0), groupSize: q.groupSize, rows: x.dim(1))
        guard shape.inputs > 0, shape.inputs.isMultiple(of: 512),
            shape.outputs.isMultiple(of: 8), shape.groupSize.isMultiple(of: 16),
            shape.inputs <= Int(Int32.max) / shape.outputs,
            q.weight.dim(1) == shape.inputs / 8,
            q.scales.shape == [shape.outputs, shape.inputs / shape.groupSize],
            biases.shape == q.scales.shape, matchesOneRow(q, shape)
        else { return nil }
        return apply(q, x, shape)
    }

    private static func apply(_ q: QuantizedLinear, _ x: MLXArray, _ shape: Shape) -> MLXArray {
        kernel(
            [x, q.weight, q.scales, q.biases!],
            template: [
                ("K", shape.inputs), ("N", shape.outputs), ("G", shape.groupSize),
                ("R", shape.rows),
            ],
            grid: (32 * (shape.outputs / 4), 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, shape.rows, shape.outputs]], outputDTypes: [.float16])[0]
    }

    /// MLX picks its one-row kernel by chip, so compare once for each shape before relying on it.
    private static func matchesOneRow(_ q: QuantizedLinear, _ shape: Shape) -> Bool {
        remember(shape) {
            let x = MLXRandom.normal(
                [1, shape.rows, shape.inputs], dtype: .float16, key: MLXRandom.key(7))
            let alone = concatenated(
                (0 ..< shape.rows).map { q(x[0..., $0 ..< ($0 + 1), 0...]) }, axis: 1)
            return arrayEqual(apply(q, x, shape), alone).item(Bool.self)
        }
    }

    /// Runs the check without the lock, because one check can start another.
    private static func remember(_ shape: Shape, _ check: () -> Bool) -> Bool {
        if let known = lock.withLock({ matches[shape] }) { return known }
        let result = check()
        lock.withLock { matches[shape] = result }
        return result
    }
}
