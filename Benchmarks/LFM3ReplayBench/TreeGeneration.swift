// Greedy decoding with draft trees, one change at a time.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// Each mode adds one change to the mode before it.
private enum TreeMode: String, CaseIterable {
    case ordinary
    /// The live benchmark's fast mode: a chain and a CPU wait per round.
    case fast
    /// The same chain, accepted on the GPU with the next round already queued.
    case queued
    /// Plus the tree.
    case tree
}

private struct TreeSample: Encodable {
    let trial: Int
    let name: String
    let order: [String]
    let modes: [String: LiveRun]
    let thermalBefore, thermalAfter: Int
}

private func generateTree(
    _ job: Job, target: LFM3Model, draft: DFlash2DraftModel, chain: Bool
) throws -> LiveRun {
    var run = LiveRun()
    let input = job.input
    Memory.peakMemory = 0
    let start = clockMS()
    let cache = try LFM3DFlash2Replay.liveCache(target, parameters: job.parameters)
    let (first, features) = capturePrompt(
        job, input: input, target: target, cache: cache, layers: draft.targetLayerIds)
    run.ids.append(first)
    run.arrivals.append(clockMS() - start)
    if first != job.eos, job.limit > 1 {
        var decoder = try LFM3TreeDecoder(
            anchor: first, features: features, cache: cache, target: target, drafter: draft,
            chain: chain)
        while run.ids.last != job.eos, run.ids.count < job.limit {
            let emitted = autoreleasepool { decoder.next() }
            run.rounds += 1
            run.proposed += 15
            run.accepted += emitted.count - 1
            for id in emitted where run.ids.last != job.eos && run.ids.count < job.limit {
                run.ids.append(id)
                run.arrivals.append(clockMS() - start)
            }
        }
    }
    Stream.defaultStream.synchronize()
    run.totalMS = clockMS() - start
    run.peakBytes = Memory.peakMemory
    return run
}

func runTrees(
    target: LFM3Model, draft: DFlash2DraftModel, jobs: [Job], trials: Int
) throws {
    let modes = TreeMode.allCases
    // Trial 0 warms every workload up and isn't reported.
    for trial in 0 ... trials {
        for (i, job) in jobs.enumerated() {
            let shift = (trial + i) % modes.count
            var order = Array(modes[shift...] + modes[..<shift])
            if trial.isMultiple(of: 2) { order.reverse() }
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            var runs = [String: LiveRun]()
            for mode in order {
                runs[mode.rawValue] = try autoreleasepool {
                    switch mode {
                    case .ordinary:
                        LiveRun(try control(job, target))
                    case .fast:
                        try generateLive(job, target: target, draft: draft, verifier: nil)
                    case .queued, .tree:
                        try generateTree(
                            job, target: target, draft: draft, chain: mode == .queued)
                    }
                }
            }
            if trial == 0 { continue }
            let sample = TreeSample(
                trial: trial, name: job.name, order: order.map(\.rawValue), modes: runs,
                thermalBefore: thermal,
                thermalAfter: ProcessInfo.processInfo.thermalState.rawValue)
            FileHandle.standardOutput.write(try JSONEncoder().encode(sample) + Data([10]))
        }
    }
}
