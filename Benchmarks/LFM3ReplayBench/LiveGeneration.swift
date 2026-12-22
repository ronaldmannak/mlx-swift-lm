// Single-request greedy decoding. Each method starts with an empty cache.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

struct LiveRun: Encodable {
    var ids = [Int]()
    var arrivals = [Double]()
    var totalMS = 0.0
    var peakBytes = 0
    var rounds = 0
    var proposed = 0
    var accepted = 0
    var rejected = 0
    var tails = 0

    init() {}

    init(_ control: Control) {
        ids = control.ids
        arrivals = control.arrivals
        totalMS = control.totalMS
        peakBytes = control.peakBytes
    }
}

/// A block always consumes its anchor. The last emitted token becomes the next anchor.
struct VerificationCheckpoint {
    let count: Int
    let offset: Int
    private var rings = [(Int, RotatingKVCache)]()

    init(cache: [KVCache], count: Int, exact: Bool) {
        self.count = count
        offset = cache[0].offset
        // Exact verification uses single-query writes near the sliding window.
        // Those writes can overwrite rows that a rejected suffix would still need.
        if exact {
            for (i, entry) in cache.enumerated() {
                if let ring = entry as? RotatingKVCache, ring.offset + count > ring.maxSize! {
                    rings.append((i, ring.copy() as! RotatingKVCache))
                }
            }
        }
    }

    func commit(_ kept: Int, cache: inout [KVCache]) {
        precondition((1 ... count).contains(kept))
        let drop = count - kept
        if drop > 0 {
            for (i, saved) in rings {
                // Reapply just the committed K/V writes in the original physical order.
                let verified = cache[i] as! RotatingKVCache
                let (keys, values) = verified.logicalView(tail: count)!
                for row in 0 ..< kept {
                    let range = row ..< row + 1
                    _ = saved.update(
                        keys: keys[.ellipsis, range, 0...], values: values[.ellipsis, range, 0...])
                }
                cache[i] = saved
            }
            // Native block attention retains the previous window through the anchor.
            for entry in cache where entry.offset != offset + kept {
                precondition(entry.offset == offset + count && entry.maxTrimCount >= drop)
                let trimmed = entry.trim(drop)
                precondition(trimmed == drop)
            }
        }
        precondition(cache.allSatisfy { $0.offset == offset + kept })
    }
}

struct VerifiedPrefix {
    let emitted: [Int]
    let accepted: Int

    init(proposed: [Int32], predicted: [Int32], eos: Int) {
        precondition(predicted.count == proposed.count + 1)
        var matched = 0
        for (guess, choice) in zip(proposed, predicted) {
            if guess != choice { break }
            matched += 1
            if choice == eos { break }
        }
        accepted = matched
        let stopped = matched > 0 && predicted[matched - 1] == eos
        emitted = predicted.prefix(matched + (stopped ? 0 : 1)).map(Int.init)
    }
}

func liveVerification(
    block: MLXArray, cache: [KVCache], target: LFM3Model, layers: [Int], verifier: RowVerifier?
) -> (logits: MLXArray, features: MLXArray) {
    if let verifier {
        let result = verifier.forward(block, cache: cache, layers: layers, mode: .grouped)
        return (result.logits, result.features)
    }
    let result = target.replayHidden(block, cache: cache, layers: layers)
    return (target.projectLogits(result.hidden), result.features)
}

private func generateLive(
    _ job: Job, target: LFM3Model, draft: DFlash2DraftModel, verifier: RowVerifier?
) throws -> LiveRun {
    var run = LiveRun()
    let input = job.input
    let width = verifier == nil ? 15 : 7
    Memory.peakMemory = 0
    let start = clockMS()
    var cache = try LFM3DFlash2Replay.liveCache(target, parameters: job.parameters)
    let (first, features) = capturePrompt(
        job, input: input, target: target, cache: cache, layers: draft.targetLayerIds)
    run.ids.append(first)
    run.arrivals.append(clockMS() - start)
    let lane = Lane(width: width, draft: draft, prompt: features)
    while run.ids.count < job.limit, let anchor = run.ids.last, anchor != job.eos {
        let count = min(width, job.limit - run.ids.count - 1)
        let token = MLXArray([Int32(anchor)]).reshaped(1, 1)
        if count == 0 {
            let logits = target.nextTokenLogits(.init(tokens: token), cache: cache, state: nil)
                .logits
            let id = argMax(logits, axis: -1)
            eval(id, cache)
            run.ids.append(id.item(Int.self))
            run.arrivals.append(clockMS() - start)
            run.tails += 1
            break
        }

        // Send draft IDs straight to the target. Read both sets of choices once per round.
        let guesses = lane.proposalTokens(anchor, draft: draft, target: target)[0..., ..<count]
        let block = concatenated([token, guesses], axis: 1)
        let checkpoint = VerificationCheckpoint(
            cache: cache, count: count + 1, exact: verifier != nil)
        precondition(lane.position == checkpoint.offset)
        let verification = liveVerification(
            block: block, cache: cache, target: target, layers: draft.targetLayerIds,
            verifier: verifier)
        let predicted = argMax(verification.logits, axis: -1).asType(.int32)
        eval(guesses, predicted, verification.features, cache)
        let prefix = VerifiedPrefix(
            proposed: guesses.asArray(Int32.self), predicted: predicted.asArray(Int32.self),
            eos: job.eos)
        let kept = prefix.emitted.count
        checkpoint.commit(kept, cache: &cache)
        // The drafter has consumed only committed rows. Feed the next prefix on its next call.
        lane.pending.append(verification.features[0..., ..<kept, 0...])
        run.rounds += 1
        run.proposed += count
        run.accepted += prefix.accepted
        if kept < count + 1 { run.rejected += 1 }
        run.ids.append(contentsOf: prefix.emitted)
        run.arrivals.append(contentsOf: repeatElement(clockMS() - start, count: kept))
    }
    eval(cache)
    Stream.defaultStream.synchronize()
    run.totalMS = clockMS() - start
    run.peakBytes = Memory.peakMemory
    precondition(run.ids.last == job.eos || run.ids.count == job.limit)
    precondition(cache.allSatisfy { $0.offset == job.prompt.count + run.ids.count - 1 })
    return run
}

private struct LiveSample: Encodable {
    let trial: Int
    let job: Job
    let order: [String]
    let modes: [String: LiveRun]
    let start, end: Double
    let thermalBefore, thermalAfter: Int
}

func runLive(target: LFM3Model, draft: DFlash2DraftModel, jobs: [Job], trials: Int) throws {
    let verifier = try RowVerifier(target, shared: true)
    let orders = [
        ["ordinary", "fast", "exact"], ["fast", "exact", "ordinary"],
        ["exact", "ordinary", "fast"], ["exact", "fast", "ordinary"],
        ["ordinary", "exact", "fast"], ["fast", "ordinary", "exact"],
    ]
    // Warm each full workload, including all tail shapes, before rotating the measured order.
    for trial in 0 ... trials {
        let indices = trial.isMultiple(of: 2) ? Array(jobs.indices.reversed()) : Array(jobs.indices)
        for i in indices {
            let job = jobs[i]
            let order = orders[(trial + i) % orders.count]
            let start = Date().timeIntervalSince1970
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            var modes = [String: LiveRun]()
            for mode in order {
                modes[mode] = try autoreleasepool {
                    if mode == "ordinary" {
                        return LiveRun(try control(job, target))
                    }
                    return try generateLive(
                        job, target: target, draft: draft,
                        verifier: mode == "exact" ? verifier : nil)
                }
            }
            guard modes["ordinary"]!.ids == modes["exact"]!.ids else {
                let index = zip(modes["ordinary"]!.ids, modes["exact"]!.ids)
                    .prefix { $0 == $1 }.count
                throw ModelFactoryError.invalidConfiguration(
                    "Exact mismatch at output \(index) for \(job.name) in trial \(trial)")
            }
            if trial == 0 { continue }
            let sample = LiveSample(
                trial: trial, job: job, order: order, modes: modes,
                start: start, end: Date().timeIntervalSince1970, thermalBefore: thermal,
                thermalAfter: ProcessInfo.processInfo.thermalState.rawValue)
            FileHandle.standardOutput.write(try JSONEncoder().encode(sample) + Data([10]))
        }
    }
}
