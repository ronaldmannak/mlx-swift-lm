// Copyright © 2026 PicoMLX
// Derived from Tencent's HYV4FlashRotaryEmbedding (Transformers #50903, Apache-2.0).

import MLX

/// The frequencies interleave T/H/W as in Qwen, but Hy4 rotates adjacent channels in float32.
struct HyV4FlashRotation {
    private let cosine: MLXArray
    private let sine: MLXArray

    init(positions: MLXArray, width: Int, theta: Float) {
        // Both Hy4.1 attention types use sections [12, 10, 10].
        let axes = MLXArray((0 ..< width / 2).map { Int32($0 < 30 ? $0 % 3 : 0) })
        let exponent = MLXArray(stride(from: 0, to: width, by: 2)).asType(.float32) / Float(width)
        let frequency = 1 / pow(MLXArray(theta), exponent)
        let angle = take(positions, axes, axis: -1).asType(.float32) * frequency
        cosine = cos(angle).expandedDimensions(axis: 1)
        sine = sin(angle).expandedDimensions(axis: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let pairs = x.asType(.float32).reshaped(Array(x.shape.dropLast()) + [-1, 2])
        let even = pairs[.ellipsis, 0]
        let odd = pairs[.ellipsis, 1]
        return stacked([even * cosine - odd * sine, odd * cosine + even * sine], axis: -1)
            .reshaped(x.shape).asType(x.dtype)
    }
}

/// Share rotations across all layers of each kind. The sparse indexer also needs the start
/// of each compression group, which can fall in the previous prefill chunk or media turn.
struct HyV4FlashRotations {
    let sparse: HyV4FlashRotation
    let sliding: HyV4FlashRotation
    let pooled: HyV4FlashRotation

    init(_ args: HyV4FlashConfiguration, history: MLXArray, length: Int) {
        let end = history.dim(1)
        let start = end - length
        let current = history[0..., start...]
        sparse = .init(
            positions: current, width: args.sparseHeads.rope, theta: args.sparseRopeTheta)
        sliding = .init(
            positions: current, width: args.slidingHeads.rope, theta: args.slidingRopeTheta)
        let rows = MLXArray(Int32(start) ..< Int32(end))
        let starts = maximum(rows - (args.indexRatio - 1), 0)
        pooled = .init(
            positions: take(history, starts, axis: 1), width: args.sparseHeads.rope,
            theta: args.sparseRopeTheta)
    }
}
