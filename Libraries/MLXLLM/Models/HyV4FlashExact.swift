// Copyright © 2026 Apple Inc.
//
// Port of omlx/patches/hy_v4/exact.py (jundot/omlx, Apache-2.0).

import Foundation
import MLX
import MLXNN

#if os(macOS) && canImport(Metal)
import Metal
#endif

/// Checks a block of drafts with the arithmetic of one-token decode, so that greedy text does not
/// depend on the drafts. MLX picks kernels by the number of rows, and they round differently.
enum HyV4FlashExact {
    /// Whether the running pass gives each token the bits it gets alone.
    @TaskLocal static var isOn = false

    /// Only independent, single-token streams may share the eight-row kernel.
    @TaskLocal static var eightRowDecode = false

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
        if eightRowDecode, rows.dim(0) == 8, let projected = projectEight(rows, weight) {
            return projected.reshaped(x.shape.dropLast() + [weight.dim(0)])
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

    /// The general kernel holds all input rows in registers.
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

    // Specialize for eight rows. Keep only one row of input values live at a time.
    private static let eight = MLXFast.metalKernel(
        name: "hy_exact_eight", inputNames: ["x", "w"], outputNames: ["out"],
        source: """
            int first = threadgroup_position_in_grid.x * 16 + simdgroup_index_in_threadgroup * 4;
            int lane = thread_index_in_simdgroup;
            float acc[8][4] = {};
            for (int k = lane * 4; k < K; k += 128) {
                float m[4][4];
            #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) {
                    const device T *row = w + size_t(first + j) * K + k;
            #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; i++) m[j][i] = float(row[i]);
                }
            #pragma clang loop unroll(full)
                for (int r = 0; r < 8; r++) {
                    float v[4];
            #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; i++) v[i] = float(x[r * K + k + i]);
            #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++)
            #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; i++) acc[r][j] += m[j][i] * v[i];
                }
            }
            for (int r = 0; r < 8; r++)
                for (int j = 0; j < 4; j++) {
                    for (ushort step = 16; step >= 1; step >>= 1)
                        acc[r][j] += simd_shuffle_down(acc[r][j], step);
                    if (lane == 0) out[r * N + first + j] = T(acc[r][j]);
                }
            """)

    // The 128-thread kernel has been checked on Apple family 10. Other devices use the split.
    static let eightRowDevice: Device? = {
        #if os(macOS) && arch(arm64) && canImport(Metal) && compiler(>=6.2)
        if #available(macOS 26, *),
            MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true
        {
            return Device(.gpu)
        }
        #endif
        return nil
    }()

    nonisolated(unsafe) private static var eightMatches = [Shape: Bool]()

    /// Called after the general projection has passed its own eligibility check.
    static func projectEight(_ rows: MLXArray, _ weight: MLXArray) -> MLXArray? {
        let (outputs, inputs) = weight.shape2
        guard rows.dim(0) == 8, rows.dim(1) == inputs, rows.dtype == weight.dtype,
            inputs.isMultiple(of: 4), outputs.isMultiple(of: 16),
            weight.dtype == .bfloat16 || weight.dtype == .float32,
            Device.defaultDevice() == eightRowDevice
        else { return nil }

        func run(_ x: MLXArray) -> MLXArray? {
            eight(
                [x, weight],
                template: [("T", weight.dtype), ("K", inputs), ("N", outputs)],
                grid: (outputs * 8, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[8, outputs]], outputDTypes: [weight.dtype]
            ).first
        }

        let shape = Shape(outputs: outputs, inputs: inputs, dtype: weight.dtype)
        // Only GPU zero is eligible. Use the split in other requests while checking this shape.
        let known: Bool? = lock.withLock {
            if let verdict = eightMatches[shape] { return verdict }
            eightMatches[shape] = false
            return nil
        }
        if let known { return known ? run(rows) : nil }

        // Probe with independent inputs so a failed check cannot invalidate the live decode.
        let x = MLXRandom.normal([8, inputs], key: MLXRandom.key(31)).asType(weight.dtype)
        guard let candidate = try? withError({ run(x) }) else { return nil }
        let alone = concatenated((0 ..< 8).map { matmul(x[$0 ..< $0 + 1], weight.T) })
        do {
            try checkedEval(candidate, alone)
        } catch {
            return nil
        }
        guard candidate.asData(access: .copy).data == alone.asData(access: .copy).data else {
            return nil
        }
        lock.withLock { eightMatches[shape] = true }
        return run(rows)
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
