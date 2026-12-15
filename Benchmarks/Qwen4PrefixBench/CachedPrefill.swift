// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Synchronization

// Keep device handles until after timing. Capture the exact logits consumed by greedy sampling.
private final class RecordingSampler: LogitSampler {
    var draws = [MLXArray]()

    func sample(logits: MLXArray) -> MLXArray {
        draws.append(logits)
        return argMax(logits, axis: -1)
    }
}

private struct Completion {
    let ids: [Int]
    let logits: [Data]
    let dtype: DType
    let prefill: Double
    let first: Double
    let elapsed: Double
    let peak: Int
    let progress: [Int]
}

private func complete(
    _ model: Qwen4ExpModel, _ prefix: Qwen4SharedPrefix, _ prompt: [Int], _ steps: Int
) throws -> Completion {
    let sampler = RecordingSampler()
    let hit = Mutex<Int?>(nil)
    var batch = BatchTokenIterator(
        model: model, sampler: sampler, maxTokens: steps,
        prefill: .init(stepSize: 512, prefix: { count in hit.withLock { $0 = count } }),
        cacheEvaluationPolicy: .attentionDependencies)
    var ids = [Int]()
    var progress = [Int]()
    var first = 0.0
    var prefill = 0.0
    Memory.peakMemory = 0
    let start = now()
    let id = batch.insert(prompt: prompt, cache: prefix.makeCache())
    while let events = try batch.next() {
        let t = now() - start
        for event in events {
            switch event {
            case .prefill(_, let count, let total):
                guard total == prompt.count, count > (progress.last ?? 0), count <= total else {
                    throw BenchError.incompleteBatch
                }
                progress.append(count)
                if count == total { prefill = t }
            case .token(_, let token):
                if ids.isEmpty { first = t }
                ids.append(token)
                batch.recordEmittedToken(id: id, token: token)
            case .failed(_, let error): throw error
            case .finished: break
            }
        }
    }
    batch.synchronizeGeneration()
    let elapsed = now() - start
    let peak = Memory.peakMemory
    guard hit.withLock({ $0 }) == prefix.tokenCount, prefill > 0, first >= prefill,
        ids.count == steps, sampler.draws.count >= steps, let dtype = sampler.draws.first?.dtype,
        sampler.draws.allSatisfy({ $0.shape == [1, model.vocabularySize] && $0.dtype == dtype })
    else { throw BenchError.incompleteBatch }
    let logits = sampler.draws.map { $0.asData().data }
    return Completion(
        ids: ids, logits: logits, dtype: dtype, prefill: prefill, first: first,
        elapsed: elapsed, peak: peak, progress: progress)
}

// A separate untimed pass projects every suffix position. Normal prefill elides most of these.
private func checkAllPositions(
    _ model: Qwen4ExpModel, _ prefix: Qwen4SharedPrefix, _ suffix: [Int],
    baseline: Qwen4ServingOptions, candidate: Qwen4ServingOptions
) throws -> Int {
    let left = prefix.makeCache()
    let right = prefix.makeCache()
    let input = LMInput.Text(tokens: MLXArray(suffix.map(Int32.init)))
    var ranges = model.prefillChunks(for: input, prefill: .init(stepSize: 512))
    ranges.append((ranges.last?.upperBound ?? 0) ..< suffix.count)
    var count = 0
    for range in ranges {
        let x = input.tokens[range].reshaped(1, -1)
        let a = Qwen4ServingOptions.$current.withValue(baseline) { model(x, cache: left) }
        eval(a, left)
        let b = Qwen4ServingOptions.$current.withValue(candidate) { model(x, cache: right) }
        eval(b, right)
        guard a.shape == [1, range.count, model.vocabularySize], a.shape == b.shape,
            a.dtype == b.dtype,
            arrayEqual(a.view(dtype: .uint8), b.view(dtype: .uint8)).item(Bool.self)
        else {
            print("Logit mismatch at suffix range", range)
            throw BenchError.variantDrift
        }
        count += a.size
    }
    return count
}

func benchmarkCached(
    _ model: Qwen4ExpModel, prefix: Qwen4SharedPrefix, sizes: String, steps: Int, rounds: Int
) throws {
    var baseline = Qwen4ServingOptions()
    baseline.naxPrefillScoring = false
    let candidate = Qwen4ServingOptions()
    let lengths = sizes.components(separatedBy: ",").compactMap(Int.init)
    guard !lengths.isEmpty, lengths.count == sizes.components(separatedBy: ",").count,
        lengths.allSatisfy({ $0 >= 512 && $0 <= 1_048_576 - prefix.tokenCount - steps })
    else { throw BenchError.usage }
    eval(prefix.makeCache().flatMap { $0.innerState() })
    for (i, size) in lengths.enumerated() {
        // A synthetic previous answer and the next user turn, with a fixed chat suffix.
        let ending = [
            248046, 198, 248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30,
            248046, 198, 248045, 74455, 198, 248068, 248069,
        ]
        let suffix = (0 ..< size - ending.count).map { ($0 * 1877 + size + 317) % 100000 } + ending
        let suffixHash = SHA256.hash(data: suffix.map(Int32.init).withUnsafeBytes { Data($0) })
            .map { String(format: "%02x", $0) }.joined()
        print("Checking suffix", size)
        fflush(nil)
        let checked = try checkAllPositions(
            model, prefix, suffix, baseline: baseline, candidate: candidate)
        try emit([
            "prefix": prefix.tokenCount, "suffix": size, "full_prefill_logits": checked,
            "suffix_sha256": suffixHash, "prefix_bytes": prefix.memoryBytes,
        ])
        var reference: Completion?
        // Warm the iterator and decode kernels once per process. Compare this pair too.
        for round in (i == 0 ? -1 : 0) ..< rounds {
            for enabled in round <= 0 || round.isMultiple(of: 2) ? [false, true] : [true, false] {
                print("Cached trial", size, round, enabled)
                fflush(nil)
                let result = try Qwen4ServingOptions.$current.withValue(
                    enabled ? candidate : baseline
                ) {
                    try complete(model, prefix, suffix, steps)
                }
                if reference == nil { reference = result }
                let ref = reference!
                let match = ref.logits == result.logits && ref.dtype == result.dtype
                var hash = SHA256()
                for row in result.logits { hash.update(data: row) }
                try emit([
                    "prefix": prefix.tokenCount, "suffix": size, "round": round,
                    "nax": enabled, "ids": result.ids, "identical_ids": ref.ids == result.ids,
                    "identical_logits": match, "logit_dtype": String(describing: result.dtype),
                    "logit_rows": result.logits.count, "vocabulary": model.vocabularySize,
                    "logits_sha256": hash.finalize().map { String(format: "%02x", $0) }.joined(),
                    "progress": result.progress, "prefill_s": result.prefill,
                    "first_s": result.first, "elapsed_s": result.elapsed, "peak_bytes": result.peak,
                ])
                guard match, ref.ids == result.ids, ref.progress == result.progress else {
                    throw BenchError.variantDrift
                }
            }
        }
    }
}
