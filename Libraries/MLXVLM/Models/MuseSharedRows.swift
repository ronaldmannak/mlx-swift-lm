// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXNN

/// Scores each draft token with the same rounding as a single ordinary decode step.
enum MuseSharedRows {
    /// Each SIMD group shares weights across at most four rows to limit register use.
    static let maximumRows = 4

    private struct Shape: Hashable {
        let inputs: Int
        let outputs: Int
        let groupSize: Int
        let rows: Int
        // A single tile and a multi-tile grid have separate one-row parity checks.
        var reuseSums = false
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var matches = [Shape: Bool]()

    // Each lane uses the same 16 inputs for every output group. Preserve the
    // four additions per step and accumulate in FP32 before applying the bias.
    private static let laneSums = MLXFast.metalKernel(
        name: "muse_shared_lane_sums", inputNames: ["x"], outputNames: ["out"],
        source: """
                const int i = thread_position_in_grid.x;
                float sum = 0;
            #pragma clang loop unroll(full)
                for (int l = 0; l < 4; ++l) {
                    half4 v = ((const device half4 *)(x + i * 16))[l];
                    sum += float(v.x) + float(v.y) + float(v.z) + float(v.w);
                }
                out[i] = sum;
            """)

    private static let kernel = makeKernel(reuseSums: false)
    private static let sharedKernel = makeKernel(reuseSums: true)

    private static func makeKernel(reuseSums: Bool) -> MLXFast.MLXFastKernel {
        let compute =
            reuseSums ? "" : "sums[t] += float(v.x) + float(v.y) + float(v.z) + float(v.w);"
        let read = reuseSums ? "partials[((start + t) * K + k) / 16]" : "sums[t]"
        return MLXFast.metalKernel(
            name: reuseSums ? "muse_shared_rows_sums" : "muse_shared_rows",
            inputNames: ["x", "w", "scales", "biases"] + (reuseSums ? ["partials"] : []),
            outputNames: ["out"],
            source: """
                // Lane and step order match MLX's one-row qmv_fast kernel.
                int first = threadgroup_position_in_grid.x * 4;
                int start = threadgroup_position_in_grid.y * R;
                int lane = thread_index_in_simdgroup;
                float acc[4][R] = {};
                for (int k = lane * 16; k < K; k += 512) {
                    ushort4 packed[4];
                #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++)
                        packed[j] = as_type<ushort4>(((const device uint2 *)w)[((first + j) * K + k) / 16]);
                    float dots[4][R] = {};
                    \(reuseSums ? "" : "float sums[R] = {};")
                    // Hold four inputs per row at a time to save registers.
                #pragma clang loop unroll(full)
                    for (int l = 0; l < 4; l++) {
                        half4 q[4];
                #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; j++)
                            q[j] = half4((ushort4(packed[j][l]) >> ushort4(0, 4, 8, 12)) & 15);
                #pragma clang loop unroll(full)
                        for (int t = 0; t < R; t++) {
                            half4 v = ((const device half4 *)(x + (start + t) * K + k))[l];
                            \(compute)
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
                        for (int t = 0; t < R; t++) acc[j][t] += scale * dots[j][t] + \(read) * bias;
                    }
                }
                for (int j = 0; j < 4; j++)
                    for (int t = 0; t < R; t++) {
                        float sum = simd_sum(acc[j][t]);
                        if (lane == 0) out[(start + t) * N + first + j] = half(sum);
                    }
                """)
    }

    static let maximumBlockSize = 16

    /// The tensor units need an M5 or newer and OS 26.2, as in MLX's `is_nax_available`.
    static let supportsBlocks: Bool = {
        guard #available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *) else { return false }
        let name = GPU.deviceInfo().architecture
        guard let kind = name.last, let generation = Int(name.dropLast().suffix(2))
        else { return false }
        return generation >= (kind == "p" ? 18 : 17)
    }()

    /// Padding even one row can select a different MLX kernel and change the greedy answer.
    /// Share weights only where the small kernel matches an unpadded projection.
    static func projectBlock(_ layer: Linear, _ x: MLXArray) -> MLXArray {
        guard x.dim(1) > 1 else { return layer(x) }
        // Dispatch full tiles together. Keep the unpadded split for uneven or unsupported blocks.
        if x.dim(1) > maximumRows, let result = project(layer, x) { return result }
        return split(x, by: maximumRows) { part in
            project(layer, part) ?? split(part, by: 1) { layer($0) }
        }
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

    private static let dimensions = [
        (6656, 202048), (19968, 6656), (6656, 19968),
        (6656, 4096), (6656, 256), (4096, 6656),
    ]

    // Use correctly shaped lazy inputs. Never evaluate the result or update matches.
    static func projectionHints() -> [@Sendable () -> MLXArray] {
        // The single-tile path reads shared lane sums. The full block uses
        // a different kernel with inline sums. Both are checked at load time.
        var hints: [@Sendable () -> MLXArray] = [{
            let x = MLXArray.zeros([1, maximumRows, dimensions[0].0], dtype: .float16)
            return sharedLaneSums(x, lanes: maximumRows * (dimensions[0].0 / 16))
        }]
        for (k, n) in dimensions {
            for reuse in [true, false] {
                hints.append {
                    let rows = reuse ? maximumRows : maximumBlockSize
                    let x = MLXArray.zeros([1, rows, k], dtype: .float16)
                    let w = MLXArray.zeros([n, k / 8], dtype: .uint32)
                    let scale = MLXArray.zeros([n, k / 128], dtype: .float16)
                    return projection(
                        [x, w, scale, scale],
                        Shape(
                            inputs: k, outputs: n, groupSize: 128, rows: maximumRows,
                            reuseSums: reuse))
                }
            }
        }
        return hints
    }

    /// Checks once for each layer shape that a block gives the bits of its tokens alone.
    static func repeatsBlocks(_ layer: Linear) -> Bool {
        guard let q = layer as? QuantizedLinear, q.weight.ndim == 2, q.mode == .affine,
            q.bits == 4, q.scales.dtype == .float16
        else { return false }
        let shape = Shape(
            inputs: q.weight.dim(1) * 8, outputs: q.weight.dim(0), groupSize: q.groupSize,
            rows: maximumBlockSize)
        return remember(shape) {
            let x = MLXRandom.normal(
                [1, shape.rows, shape.inputs], dtype: .float16, key: MLXRandom.key(7))
            let alone = split(x, by: 1) { q($0) }
            // Check the single-tile kernel at setup too, before the first draft round.
            let tile = projectBlock(q, x[0..., ..<maximumRows, 0...])
            return
                (arrayEqual(tile, alone[0..., ..<maximumRows, 0...])
                .&& arrayEqual(projectBlock(q, x), alone)).item(Bool.self)
        }
    }

    /// Returns `nil` when the layer or the chip needs MLX's own kernel.
    static func project(_ layer: Linear, _ x: MLXArray) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, x.ndim == 3, x.dim(0) == 1,
            (2 ... maximumBlockSize).contains(x.dim(1)), x.dtype == .float16,
            x.dim(1) <= maximumRows || x.dim(1).isMultiple(of: maximumRows),
            type(of: layer) == QuantizedLinear.self || type(of: layer) == MuseRowLinear.self,
            let q = layer as? QuantizedLinear, q.mode == .affine, q.bits == 4, q.bias == nil,
            q.globalScale == nil, let biases = q.biases, q.weight.ndim == 2,
            q.weight.dtype == .uint32, q.scales.dtype == .float16, biases.dtype == .float16
        else { return nil }
        // The measured Glimmer projections share sums for single tiles and their tails.
        let inputs = x.dim(2)
        let outputs = q.weight.dim(0)
        let reuseSums =
            x.dim(1) <= maximumRows && q.groupSize == 128
            && dimensions.contains { $0.0 == inputs && $0.1 == outputs }
        let shape = Shape(
            inputs: inputs, outputs: outputs, groupSize: q.groupSize,
            rows: min(x.dim(1), maximumRows), reuseSums: reuseSums)
        guard shape.inputs > 0, shape.inputs.isMultiple(of: 512),
            shape.outputs > 0, shape.outputs.isMultiple(of: 8), shape.groupSize.isMultiple(of: 16),
            shape.inputs <= Int(Int32.max) / max(shape.outputs, x.dim(1)),
            q.weight.dim(1) == shape.inputs / 8,
            q.scales.shape == [shape.outputs, shape.inputs / shape.groupSize],
            biases.shape == q.scales.shape, matchesOneRow(q, shape)
        else { return nil }
        return apply(q, x, shape)
    }

    private static func apply(_ q: QuantizedLinear, _ x: MLXArray, _ shape: Shape) -> MLXArray {
        projection([x, q.weight, q.scales, q.biases!], shape)
    }

    private static func sharedLaneSums(_ x: MLXArray, lanes: Int) -> MLXArray {
        return laneSums(
            [x], grid: (lanes, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[lanes]], outputDTypes: [.float32])[0]
    }

    private static func projection(_ inputs: [MLXArray], _ shape: Shape) -> MLXArray {
        let rows = inputs[0].dim(1)
        var arguments = inputs
        if shape.reuseSums {
            arguments.append(sharedLaneSums(inputs[0], lanes: rows * (shape.inputs / 16)))
        }
        return (shape.reuseSums ? sharedKernel : kernel)(
            arguments,
            template: [
                ("K", shape.inputs), ("N", shape.outputs), ("G", shape.groupSize),
                ("R", shape.rows),
            ],
            grid: (32 * (shape.outputs / 4), rows / shape.rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, rows, shape.outputs]], outputDTypes: [.float16])[0]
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

#if canImport(Metal)
extension MuseGlimmerDFlashRegistration {
    /// Compiler-only projections for the managed Glimmer 1.5 30B INT4 target.
    @_spi(Pico)
    public static func projectionHints() -> [@Sendable () -> MLXArray] {
        MuseSharedRows.projectionHints()
    }
}
#endif
