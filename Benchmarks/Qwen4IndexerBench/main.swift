// Copyright © 2026 PicoMLX. All rights reserved.

// Compile with the three MLXLMCommon sources listed in docs/qwen4-throughput.md.
// Keeping this standalone lets the scorer and block selector stay internal.

import Foundation
import MLX

// Time the last 512 queries against a full bank, using each scorer's 128 MiB cap.
let rows = 512
let trials = 10
let clock = ProcessInfo.processInfo
for length in [32768, 131072, 524288, 1_000_000] {
    let width = length / 4
    let startOffset = length - rows
    let q = MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(69))
        .asType(.bfloat16).swappedAxes(1, 2)
    let keys = MLXRandom.normal([1, width, 128], key: MLXRandom.key(70)).asType(.bfloat16)
    eval(q, keys)
    precondition(Qwen4ExpSparseAttention.supportsIndexer(queries: q, keys: keys, ratio: 4))

    func select(_ fused: Bool) -> MLXArray {
        let n = (128 << 20) / (4 * (fused ? 1 : 4) * width)
        let k =
            fused ? keys : expandedDimensions(keys.asType(.float32), axis: 1).swappedAxes(-1, -2)
        let picks = stride(from: 0, to: rows, by: n).map { start in
            let count = min(n, rows - start)
            let query = q[0..., 0..., start ..< (start + count), 0...]
            let offset = startOffset + start
            let scores: MLXArray
            if fused {
                scores = Qwen4ExpSparseAttention.indexerScores(
                    queries: query, keys: k, offset: offset)
            } else {
                let dots = matmul(query.asType(.float32), k)
                let sums = maximum(dots, 0).sum(axis: 1) / Float(128).squareRoot()
                let positions = MLXArray.arange(0, count, dtype: .int32) + Int32(offset)
                let visible =
                    MLXArray.arange(0, width, dtype: .int32)
                    .< expandedDimensions(floorDivide(positions + 1, 4), axis: 1)
                scores = MLX.where(visible, sums, MLXArray(-Float.infinity))
            }
            return Qwen4TopBlocks.select(scores)
        }
        return picks.count == 1 ? picks[0] : concatenated(picks, axis: 1)
    }
    let reference = select(false)
    let candidate = select(true)
    eval(reference, candidate)
    let differences = (reference .!= candidate).asType(.int32).sum().item(Int.self)
    let tail = Qwen4ExpSparseAttention.indexerScores(
        queries: contiguous(q)[0..., 0..., (-1)..., 0...], keys: keys, offset: length - 1)
    let equalTail = arrayEqual(Qwen4TopBlocks.select(tail), candidate[0..., (-1)..., 0...]).item(
        Bool.self)
    print("check", length, reference.size, differences, equalTail)
    fflush(stdout)
    precondition(differences == 0 && equalTail, "Block selection changed")
    for trial in 0 ..< trials {
        for fused in trial.isMultiple(of: 2) ? [false, true] : [true, false] {
            let start = clock.systemUptime
            let result = select(fused)
            eval(result)
            let elapsed = clock.systemUptime - start
            print("timed", length, trial, fused, elapsed * 1000)
        }
    }
    fflush(stdout)
}
