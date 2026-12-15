// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private func nextBlock(turn: Int, reply: [Int]) -> [Int] {
    // Keep each addition at 512 tokens, including the previous assistant response.
    let start = reply + [248046, 198, 248045, 846, 198]
    let end = [
        3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068, 248069,
    ]
    let count = 512 - start.count - end.count
    let content = (0 ..< count).map { ($0 * 1877 + turn * 512 + 317) % 100_000 }
    return start + content + end
}

private func inputHash(_ tokens: [Int]) -> String {
    SHA256.hash(data: tokens.map(Int32.init).withUnsafeBytes { Data($0) })
        .map { String(format: "%02x", $0) }.joined()
}

private func validate(_ result: Completion, count: Int, steps: Int, vocabulary: Int) throws {
    // Balanced prefill leaves one final token for prompts longer than one step.
    let ends =
        count == 512 ? [512] : Array(stride(from: 512, to: count, by: 512)) + [count - 1, count]
    guard result.progress == ends, result.ids.allSatisfy({ (0 ..< vocabulary).contains($0) }),
        result.dtype == .bfloat16, result.logits.count == steps + 1,
        result.logits.allSatisfy({ $0.count == vocabulary * 2 })
    else {
        print("Unexpected progress or logits", result.progress, result.dtype, result.logits.count)
        throw BenchError.incompleteBatch
    }
}

private func diagnose(_ root: Completion, _ candidate: Completion) {
    if let index = root.ids.indices.first(where: { root.ids[$0] != candidate.ids[$0] }) {
        print("First token mismatch", index, root.ids[index], candidate.ids[index])
    }
    if let row = root.logits.indices.first(where: { root.logits[$0] != candidate.logits[$0] }) {
        let a = root.logits[row]
        let b = candidate.logits[row]
        if let byte = a.indices.first(where: { a[$0] != b[$0] }) {
            print(
                "First logit mismatch at row", row, "vocabulary index", byte / 2, "byte", byte,
                a[byte], b[byte])
        }
    }
}

// QWEN4_BENCH_INCREMENTAL=1 Qwen4PrefixBench MODEL_DIR PREFIX_TOKENS 1 48 ROUNDS shared
func benchmarkIncremental(
    _ model: Qwen4ExpModel, root: Qwen4SharedPrefix, steps: Int, rounds: Int
) throws {
    eval(root.makeCache().flatMap { $0.innerState() })
    let verifyPositions =
        ProcessInfo.processInfo.environment["QWEN4_BENCH_INCREMENTAL_VERIFY"] == "1"
    var references = [Int: (ids: [Int], hash: String)]()
    for round in -1 ..< rounds {
        var checkpoint = root
        var history = [Int]()
        var reply = [Int]()
        // Warm both prompt shapes and the first capture. Restart each conversation at the root.
        for turn in 1 ... (round == -1 ? 2 : 16) {
            let block = nextBlock(turn: turn, reply: reply)
            guard checkpoint.tokenCount == root.tokenCount + max(0, history.count - 512),
                checkpoint.canResume(
                    promptTokenCount: root.tokenCount + history.count + block.count,
                    prefill: .init()),
                block.count == 512
            else {
                throw BenchError.badCheckpoint
            }
            history += block
            // Replay the last block whole. Its original 511+1 split changes recurrent state.
            let tail = Array(history.suffix(1024))
            if verifyPositions, round == 0 {
                let count = try checkAllPositions(
                    model, root, history, baseline: .init(), candidate: .init(),
                    resumingFrom: checkpoint)
                guard count == tail.count * model.vocabularySize else {
                    throw BenchError.variantDrift
                }
                print("Projected", turn, count)
            }
            let fullHash = inputHash(history)
            let incrementalFirst = round >= 0 && (round + turn).isMultiple(of: 2)
            let order = [incrementalFirst, !incrementalFirst]
            print("Conversation round", round, "turn", turn)
            fflush(nil)
            let pair = try order.map { incremental in
                let input = incremental ? tail : history
                let result = try complete(
                    model, incremental ? checkpoint : root, input, steps,
                    captureContinuation: incremental && turn > 1)
                try validate(
                    result, count: input.count, steps: steps, vocabulary: model.vocabularySize)
                return result
            }
            let baseline = pair[incrementalFirst ? 1 : 0]
            let candidate = pair[incrementalFirst ? 0 : 1]
            let idsMatch = baseline.ids == candidate.ids
            let logitsMatch = baseline.logits == candidate.logits
            let hashes = pair.map(\.logitsSHA256)
            for (index, trial) in pair.enumerated() {
                let incremental = order[index]
                try emit([
                    "mode": incremental ? "incremental" : "root", "round": round, "turn": turn,
                    "prefix": root.tokenCount, "suffix": history.count, "suffix_sha256": fullHash,
                    "cached": trial.cached, "prefilled": trial.progress.last!,
                    "captured": trial.snapshot?.tokenCount ?? 0,
                    "input_sha256": incremental ? inputHash(tail) : fullHash,
                    "ids": trial.ids, "identical_ids": idsMatch, "identical_logits": logitsMatch,
                    "logit_dtype": String(describing: trial.dtype),
                    "logit_rows": trial.logits.count,
                    "vocabulary": model.vocabularySize, "logits_sha256": hashes[index],
                    "progress": trial.progress, "prefill_s": trial.prefill, "first_s": trial.first,
                    "elapsed_s": trial.elapsed, "peak_bytes": trial.peak,
                    "active_bytes": trial.active,
                ])
            }
            guard idsMatch, logitsMatch else {
                diagnose(baseline, candidate)
                throw BenchError.variantDrift
            }
            if let previous = references[turn], previous != (baseline.ids, hashes[0]) {
                print("Different tokens or logits from earlier round", round, "turn", turn)
                throw BenchError.variantDrift
            }
            references[turn] = (baseline.ids, hashes[0])
            if turn > 1 {
                guard let saved = candidate.snapshot else { throw BenchError.badCheckpoint }
                checkpoint = saved
            }
            reply = baseline.ids
        }
    }
}
