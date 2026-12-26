// Copyright © 2026 Apple Inc.
//
// Port of omlx/patches/hy_v4/exact.py (jundot/omlx, Apache-2.0).

import Foundation
import MLX
import MLXNN

/// Checks a block of drafts with the arithmetic of one-token decode, so that greedy text does not
/// depend on the drafts. MLX picks kernels by the number of rows, and they round differently.
enum HyV4FlashExact {
    /// Whether the running pass gives each token the bits it gets alone.
    @TaskLocal static var isOn = false

    /// `layer(x)`
    static func project(_ layer: Linear, _ x: MLXArray) -> MLXArray {
        guard isOn else { return layer(x) }
        guard type(of: layer) == Linear.self, layer.bias == nil else {
            return eachRow(x) { layer($0) }
        }
        return multiply(x, layer.weight)
    }

    /// `matmul(x, weight.T)`
    static func multiply(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        guard isOn else { return matmul(x, weight.T) }
        let rows = x.reshaped(-1, x.dim(-1))
        guard rows.dim(0) > 1, sharesRows(weight, x.dtype) else {
            return eachRow(x) { matmul($0, weight.T) }
        }
        let parts = stride(from: 0, to: rows.dim(0), by: maximumRows).map {
            apply(rows[$0 ..< min($0 + maximumRows, rows.dim(0))], weight)
        }
        return concatenated(parts).reshaped(x.shape.dropLast() + [weight.dim(0)])
    }

    /// `body` on each row of the last axis by itself.
    static func eachRow(_ x: MLXArray, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        guard isOn else { return body(x) }
        let rows = x.reshaped(-1, x.dim(-1))
        let results = concatenated((0 ..< rows.dim(0)).map { body(rows[$0 ..< $0 + 1]) })
        return results.reshaped(x.shape.dropLast() + [results.dim(-1)])
    }

    // MARK: - Reading the weights once

    /// More rows need more registers than the GPU can give every thread.
    private static let maximumRows = 5

    private struct Shape: Hashable {
        let outputs: Int
        let inputs: Int
        let dtype: DType
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var matches = [Shape: Bool]()

    private static let kernel = MLXFast.metalKernel(
        name: "hy_v4_exact_rows", inputNames: ["x", "w"], outputNames: ["out"],
        source: """
            // Lane and step order match MLX's one-row gemv kernel.
            int first = threadgroup_position_in_grid.x * 32 + simdgroup_index_in_threadgroup * 4;
            int lane = thread_index_in_simdgroup;
            float acc[R][4] = {};
            for (int k = lane * 4; k < K; k += 128) {
                float v[R][4];
            #pragma clang loop unroll(full)
                for (int r = 0; r < R; r++)
            #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; i++) v[r][i] = float(x[r * K + k + i]);
            #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) {
                    const device T *row = w + size_t(first + j) * K + k;
                    float m[4];
            #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; i++) m[i] = float(row[i]);
            #pragma clang loop unroll(full)
                    for (int r = 0; r < R; r++)
            #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; i++) acc[r][j] += m[i] * v[r][i];
                }
            }
            for (int r = 0; r < R; r++)
                for (int j = 0; j < 4; j++) {
                    for (ushort step = 16; step >= 1; step >>= 1)
                        acc[r][j] += simd_shuffle_down(acc[r][j], step);
                    if (lane == 0) out[r * N + first + j] = T(acc[r][j]);
                }
            """)

    private static func apply(_ rows: MLXArray, _ weight: MLXArray) -> MLXArray {
        let (outputs, inputs) = weight.shape2
        return kernel(
            [rows, weight],
            template: [
                ("T", weight.dtype), ("R", rows.dim(0)), ("K", inputs), ("N", outputs),
            ],
            grid: (outputs * 8, 1, 1), threadGroup: (min(outputs * 8, 256), 1, 1),
            outputShapes: [[rows.dim(0), outputs]], outputDTypes: [weight.dtype])[0]
    }

    /// The shapes for which MLX's one-row kernel adds in the order above. MLX may change its
    /// kernels, so each shape is also compared once.
    static func sharesRows(_ weight: MLXArray, _ dtype: DType) -> Bool {
        let (outputs, inputs) = weight.shape2
        guard Device.defaultDevice().deviceType == .gpu, weight.dtype == dtype,
            [.bfloat16, .float16, .float32].contains(dtype),
            inputs > 64, inputs.isMultiple(of: 4), inputs < 16 * outputs,
            outputs.isMultiple(of: 4)
        else { return false }
        let shape = Shape(outputs: outputs, inputs: inputs, dtype: dtype)
        if let known = lock.withLock({ matches[shape] }) { return known }
        let x = MLXRandom.normal(
            [maximumRows, inputs], dtype: .float32, key: MLXRandom.key(7)
        ).asType(dtype)
        let alone = concatenated(
            (0 ..< maximumRows).map { matmul(x[$0 ..< $0 + 1], weight.T) })
        let result = arrayEqual(apply(x, weight), alone).item(Bool.self)
        lock.withLock { matches[shape] = result }
        return result
    }
}
