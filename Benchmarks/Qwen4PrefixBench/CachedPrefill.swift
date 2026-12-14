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

struct Completion {
    let ids: [Int]
    let logits: [Data]
    let dtype: DType
    let prefill: Double
    let first: Double
    let elapsed: Double
    let active: Int
    let peak: Int
    let progress: [Int]
    let cached: Int
    let snapshot: Qwen4SharedPrefix?

    var logitsSHA256: String {
        var hash = SHA256()
        for row in logits { hash.update(data: row) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

func complete(
    _ model: Qwen4ExpModel, _ prefix: Qwen4SharedPrefix, _ prompt: [Int], _ steps: Int,
    captureContinuation: Bool = false
) throws -> Completion {
    let sampler = RecordingSampler()
    let hits = Mutex<[Int]>([])
    var batch = BatchTokenIterator(
        model: model, sampler: sampler, maxTokens: steps,
        prefill: .init(stepSize: 512, prefix: { count in hits.withLock { $0.append(count) } }),
        cacheEvaluationPolicy: .attentionDependencies)
    var ids = [Int]()
    var progress = [Int]()
    var first = 0.0
    var prefill = 0.0
    var snapshot: Qwen4SharedPrefix?
    let active = Memory.activeMemory
    Memory.peakMemory = 0
    let start = now()
    let id = batch.insert(prompt: prompt, cache: prefix.makeCache())
    let captureIDs: Set<Int> = captureContinuation ? [id] : []
    while let step = try batch.next(capturingPromptCachesFor: captureIDs, finalCachesFor: []) {
        for row in step.promptCaches {
            let expected = prefix.tokenCount + prompt.count
            guard captureContinuation, row.id == id, snapshot == nil,
                row.processedPositionCount == expected,
                let saved = row.qwen4Continuation, saved.tokenCount == expected - 512
            else { throw BenchError.badCheckpoint }
            // Charge lazy snapshot work to the turn that creates it.
            eval(saved.makeCache().flatMap { $0.innerState() })
            snapshot = saved
        }
        let t = now() - start
        for event in step.events {
            guard event.id == id else { throw BenchError.incompleteBatch }
            switch event {
            case .prefill(_, let count, let total):
                guard total == prompt.count, count > (progress.last ?? 0), count <= total else {
                    throw BenchError.incompleteBatch
                }
                progress.append(count)
                if count == total {
                    guard !captureContinuation || snapshot != nil else {
                        throw BenchError.badCheckpoint
                    }
                    prefill = t
                }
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
    let reported = hits.withLock { $0 }
    guard reported == [prefix.tokenCount], prefill > 0, first >= prefill,
        ids.count == steps, sampler.draws.count >= steps, let dtype = sampler.draws.first?.dtype,
        sampler.draws.allSatisfy({ $0.shape == [1, model.vocabularySize] && $0.dtype == dtype })
    else { throw BenchError.incompleteBatch }
    let logits = sampler.draws.map { $0.asData().data }
    return Completion(
        ids: ids, logits: logits, dtype: dtype, prefill: prefill, first: first,
        elapsed: elapsed, active: active, peak: peak, progress: progress, cached: reported[0],
        snapshot: snapshot)
}

// A separate untimed pass projects every suffix position. Normal prefill elides most of these.
func checkAllPositions(
    _ model: Qwen4ExpModel, _ prefix: Qwen4SharedPrefix, _ suffix: [Int],
    baseline: Qwen4ServingOptions, candidate: Qwen4ServingOptions,
    resumingFrom checkpoint: Qwen4SharedPrefix? = nil
) throws -> Int {
    let left = prefix.makeCache()
    let right = (checkpoint ?? prefix).makeCache()
    let skipped = (checkpoint ?? prefix).tokenCount - prefix.tokenCount
    let input = LMInput.Text(tokens: MLXArray(suffix.map(Int32.init)))
    var ranges = model.prefillChunks(for: input, prefill: .init(stepSize: 512))
    ranges.append((ranges.last?.upperBound ?? 0) ..< suffix.count)
    var count = 0
    for range in ranges {
        // Recompute the skipped history only on the fixed-root side. Compare
        // every position evaluated on the resumed side, including replay.
        if range.upperBound <= skipped {
            Qwen4ServingOptions.$current.withValue(baseline) {
                model.prefillChunk(input, range: range, cache: left)
            }
            eval(left)
            continue
        }
        guard range.lowerBound >= skipped else { throw BenchError.badCheckpoint }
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
                try emit([
                    "prefix": prefix.tokenCount, "suffix": size, "round": round,
                    "nax": enabled, "ids": result.ids, "identical_ids": ref.ids == result.ids,
                    "identical_logits": match, "logit_dtype": String(describing: result.dtype),
                    "logit_rows": result.logits.count, "vocabulary": model.vocabularySize,
                    "logits_sha256": result.logitsSHA256,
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
