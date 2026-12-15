// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private func nextBlock(turn: Int, reply: [Int], size: Int) -> [Int] {
    // Each addition includes the actual previous assistant response.
    let start = reply + [248046, 198, 248045, 846, 198]
    let end = [
        3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068, 248069,
    ]
    let count = size - start.count - end.count
    let content = (0 ..< count).map { ($0 * 1877 + turn * 512 + 317) % 100_000 }
    return start + content + end
}

private func inputHash(_ tokens: [Int]) -> String {
    SHA256.hash(data: tokens.map(Int32.init).withUnsafeBytes { Data($0) })
        .map { String(format: "%02x", $0) }.joined()
}

private func validate(_ result: Completion, total: Int, skipped: Int, steps: Int, vocabulary: Int)
    throws
{
    var ends = [Int]()
    if total > 512 {
        ends = PrefillParameters().chunkRanges(total: total).compactMap {
            $0.upperBound > skipped ? $0.upperBound - skipped : nil
        }
    }
    ends.append(total - skipped)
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

func incrementalSchedule(_ raw: String?, prefixCount: Int, steps: Int) throws -> [Int] {
    let sizes =
        try raw?.split(separator: ",", omittingEmptySubsequences: false).map {
            guard let value = Int($0), (67 ... 8192).contains(value) else { throw BenchError.usage }
            return value
        } ?? Array(repeating: 512, count: 16)
    guard sizes.count == 16, prefixCount + sizes.reduce(0, +) + steps <= 1_048_576
    else { throw BenchError.usage }
    return sizes
}

// QWEN4_BENCH_INCREMENTAL=1 Qwen4PrefixBench MODEL_DIR PREFIX_TOKENS 1 48 ROUNDS shared
func benchmarkIncremental(
    _ model: Qwen4ExpModel, root: Qwen4SharedPrefix, steps: Int, rounds: Int, sizes: [Int],
    explicitSchedule: Bool
) throws {
    eval(root.makeCache().flatMap { $0.innerState() })
    let verifyPositions =
        ProcessInfo.processInfo.environment["QWEN4_BENCH_INCREMENTAL_VERIFY"] == "1"
    var fixed = Qwen4ServingOptions()
    fixed.naxShortPrefillScoring = false
    var references = [Int: (ids: [Int], hash: String)]()
    for round in -1 ..< rounds {
        var saved = [Qwen4SharedPrefix]()
        var history = [Int]()
        var reply = [Int]()
        // Warm both prompt shapes and the first capture. Restart each conversation at the root.
        for turn in 1 ... (round == -1 ? 2 : 16) {
            let size = sizes[turn - 1]
            let block = nextBlock(turn: turn, reply: reply, size: size)
            history += block
            let total = history.count
            let width =
                total <= 512 ? total : PrefillParameters().chunkLength(forChunking: total - 1)!
            let checkpoint =
                saved.last {
                    $0.canResumeInBatch(promptTokenCount: root.tokenCount + total, prefill: .init())
                } ?? root
            let skip = checkpoint.tokenCount - root.tokenCount
            let tail = Array(history.dropFirst(skip))
            // With no explicit schedule, retain the original 512-token
            // benchmark's warm-up and checkpoint policy for historical replay.
            let boundary = total > 512 ? (total - 1) / width * width : total
            let capture = boundary > skip && total > 256 && (explicitSchedule || total > 512)
            let captureAt = capture ? root.tokenCount + boundary : nil
            if verifyPositions, round == 0 {
                let count = try checkAllPositions(
                    model, root, history, baseline: fixed, candidate: .init(),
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
                let result = try Qwen4ServingOptions.$current.withValue(
                    incremental ? .init() : fixed
                ) {
                    try complete(
                        model, incremental ? checkpoint : root, input, steps,
                        captureAt: incremental ? captureAt : nil)
                }
                try validate(
                    result, total: total, skipped: incremental ? skip : 0, steps: steps,
                    vocabulary: model.vocabularySize)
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
                    "addition": size, "width": width,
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
            if capture {
                guard let next = candidate.snapshot, next.continuationWidth == width,
                    next.rootTokenCount == root.tokenCount
                else { throw BenchError.badCheckpoint }
                saved.removeAll { $0.continuationWidth == width }
                saved.append(next)
                if saved.count > 4 { saved.removeFirst() }
            }
            reply = baseline.ids
        }
    }
}
