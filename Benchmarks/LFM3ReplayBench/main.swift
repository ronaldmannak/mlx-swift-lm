// Greedy replay, live generation and cache audits for the LFM3 benchmark.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

func clockMS() -> Double { ProcessInfo.processInfo.systemUptime * 1000 }

struct Job: Codable {
    let name: String
    let prompt: [Int]
    var limit: Int
    let thinking: Bool
    let eos: Int
    let thinkEnd: Int

    var input: LMInput { LMInput(tokens: MLXArray(prompt.map(Int32.init))) }
    var parameters: GenerateParameters { GenerateParameters(maxTokens: limit, temperature: 0) }
}

struct Control: Codable {
    var ids = [Int]()
    var arrivals = [Double]()
    var totalMS = 0.0
    var peakBytes = 0
}

func control(_ job: Job, _ target: LFM3Model) throws -> Control {
    var run = Control()
    let input = job.input
    Memory.peakMemory = 0
    let start = clockMS()
    var iterator = try TokenIterator(input: input, model: target, parameters: job.parameters)
    while let id = iterator.next() {
        run.ids.append(id)
        run.arrivals.append(clockMS() - start)
        if id == job.eos { break }
    }
    iterator.synchronizeGeneration()
    run.totalMS = clockMS() - start
    run.peakBytes = Memory.peakMemory
    if let failure = iterator.failure { throw failure }
    precondition(run.ids.last == job.eos || run.ids.count == job.limit)
    return run
}

struct Round: Codable {
    let anchor: Int
    let proposed: [Int]
    let verified: [Int]
    let accepted: Int
    let emitted: Int
    let draftMS: Double
    let verifyMS: Double
}

struct Replay: Codable {
    let firstMS: Double
    var serial: [Int]
    var allMatches = [Int]()
    var rounds = [Int: [Round]]()
    var peakBytes = 0
}

/// Width zero scores every anchor without contributing to the time estimate.
final class Lane {
    let width: Int
    var state: DFlash2DrafterState
    var pending: [MLXArray]
    var next = 0
    var position = 0

    init(width: Int, draft: DFlash2DraftModel, prompt: MLXArray) {
        self.width = width
        state = draft.makeState()
        pending = [prompt]
    }

    func propose(_ anchor: Int, draft: DFlash2DraftModel, target: LFM3Model) -> [Int] {
        proposalTokens(anchor, draft: draft, target: target).asArray(Int32.self).map(Int.init)
    }

    func proposalTokens(_ anchor: Int, draft: DFlash2DraftModel, target: LFM3Model) -> MLXArray {
        let features = pending.count == 1 ? pending[0] : concatenated(pending, axis: 1)
        let rows = features.dim(1)
        let block = [Int32(anchor)] + Array(repeating: Int32(draft.maskTokenId), count: 15)
        let request = DFlash2ProposalRequest(
            block: MLXArray(block).reshaped(1, 16), targetHidden: features,
            contextPosition: position, validRows: MLXArray(Int32(rows)), temperature: 0)
        let proposal = draft.propose(request, embedding: target.model.embedTokens, state: &state) {
            target.projectLogits($0)
        }
        for cache in state.contextCaches { cache.resolve(newest: rows, valid: rows) }
        position += rows
        pending.removeAll(keepingCapacity: true)
        precondition(proposal.tokens.size == 15)
        return proposal.tokens.asType(.int32).reshaped(1, 15)
    }
}

func matches(_ ids: [Int], _ output: ArraySlice<Int>) -> Int {
    zip(ids, output).prefix { $0 == $1 }.count
}

func measureRound(
    _ lane: Lane, job: Job, output: [Int], target: LFM3Model, draft: DFlash2DraftModel,
    cache: [KVCache], verifier: RowVerifier?
) -> Round {
    let i = lane.next
    let count = min(lane.width, job.limit - i - 2)
    // Only the serial target consumes the saved output. Discard all verifier state.
    let disposable = cache.map { $0.copy() }
    eval(disposable)
    let start = clockMS()
    let ids =
        count == 0 ? [] : Array(lane.propose(output[i], draft: draft, target: target).prefix(count))
    let middle = clockMS()
    let block = MLXArray(([output[i]] + ids).map(Int32.init)).reshaped(1, count + 1)
    let predicted: MLXArray
    if count == 0 {
        let logits = target.nextTokenLogits(.init(tokens: block), cache: disposable, state: nil)
            .logits
        predicted = argMax(logits, axis: -1)
        eval(predicted, disposable)
    } else if let verifier {
        let result = verifier.forward(
            block, cache: disposable, layers: draft.targetLayerIds, mode: .grouped)
        predicted = argMax(result.logits, axis: -1)
        eval(predicted, disposable, result.features)
    } else {
        let result = target.replayHidden(block, cache: disposable, layers: draft.targetLayerIds)
        predicted = argMax(target.projectLogits(result.hidden), axis: -1)
        eval(predicted, disposable, result.features)
    }
    let verified = predicted.asType(.int32).asArray(Int32.self).map(Int.init)
    let finish = clockMS()
    let accepted = matches(ids, output[(i + 1)...])
    let emitted = min(accepted + 1, output.count - i - 1)
    lane.next += emitted
    return Round(
        anchor: i, proposed: ids, verified: verified, accepted: accepted, emitted: emitted,
        draftMS: count == 0 ? 0 : middle - start, verifyMS: finish - middle)
}

func capturePrompt(
    _ job: Job, input: LMInput, target: LFM3Model, cache: [KVCache], layers: [Int]
) -> (Int, MLXArray) {
    let chunks = target.prefillChunks(for: input.text, prefill: job.parameters.prefill)
    let prompt = input.text.tokens.expandedDimensions(axis: 0)
    var taps = [MLXArray]()
    for range in chunks {
        let chunk = target.replayHidden(
            prompt[0..., range], cache: cache, layers: layers)
        taps.append(chunk.features)
        eval(cache, chunk.features)
    }
    let offset = chunks.last?.upperBound ?? 0
    let last = target.replayHidden(
        prompt[0..., offset...], cache: cache, layers: layers)
    taps.append(last.features)
    let features = taps.count == 1 ? last.features : concatenated(taps, axis: 1)
    let projection = quantizedVocabularyProjectionInput(
        last.hidden, projection: target.model.embedTokens)
    let first = argMax(target.projectLogits(projection)[0, -1])
    eval(first, cache, features)
    return (first.item(Int.self), features)
}

func replay(
    _ job: Job, output: [Int], target: LFM3Model, draft: DFlash2DraftModel, reverse: Bool,
    verifier: RowVerifier?
) throws -> Replay {
    let input = job.input
    Memory.peakMemory = 0
    let start = clockMS()
    let cache = try target.newCache(parameters: job.parameters)
    let (token, features) = capturePrompt(
        job, input: input, target: target, cache: cache, layers: draft.targetLayerIds)
    var result = Replay(firstMS: clockMS() - start, serial: [token])
    let widths = reverse ? [15, 7, 3, 1] : [1, 3, 7, 15]
    let lanes = ([0] + widths).map { Lane(width: $0, draft: draft, prompt: features) }
    for width in widths { result.rounds[width] = [] }
    for i in output.dropLast().indices {
        autoreleasepool {
            // No lane has seen the current anchor's hidden states yet.
            for lane in lanes where lane.next == i {
                if lane.width == 0 {
                    let ids = lane.propose(output[i], draft: draft, target: target)
                    result.allMatches.append(matches(ids, output[(i + 1)...]))
                    lane.next += 1
                } else {
                    let round = measureRound(
                        lane, job: job, output: output, target: target, draft: draft, cache: cache,
                        verifier: verifier)
                    result.rounds[lane.width, default: []].append(round)
                }
                precondition(lane.position == job.prompt.count + i || i == job.limit - 2)
            }
            let step = target.replayHidden(
                MLXArray([Int32(output[i])]).reshaped(1, 1), cache: cache,
                layers: draft.targetLayerIds)
            let next = argMax(target.projectLogits(step.hidden))
            eval(next, step.features, cache)
            result.serial.append(next.item(Int.self))
            for lane in lanes { lane.pending.append(step.features) }
        }
    }
    precondition(lanes.allSatisfy { $0.next == output.count - 1 })
    result.peakBytes = Memory.peakMemory
    return result
}

struct Sample: Codable {
    let job: Job
    let trial: Int
    let bits: Int
    let targetBytes: Int
    let draftBytes: Int
    let standalonePeakBytes: Int
    let loadPeakBytes: Int
    let control: Control
    let replay: Replay
    let thermal: Int
    var verification: String? = nil
}

// Re-evaluate changed greedy choices outside the timed path. A small margin
// is diagnostic information and never changes the exact-match requirement.
struct Difference: Encodable {
    struct Scores: Encodable {
        let top: Int
        let topTwoGap: Float
        let controlMinusBlock: Float

        init(_ logits: MLXArray, expected: Int, actual: Int) {
            let scores = logits.asType(.float32).asArray(Float.self)
            let best = scores.indices.max { scores[$0] < scores[$1] }!
            top = scores.firstIndex(of: scores[best])!
            let runnerUp = scores.indices.lazy.filter { $0 != best }.map { scores[$0] }.max()!
            topTwoGap = scores[best] - runnerUp
            controlMinusBlock = scores[expected] - scores[actual]
        }
    }
    let bits: Int
    let job: String
    let width: Int
    let anchor: Int
    let index: Int
    let expected: Int
    let actual: Int
    let serial: Scores
    let block: Scores
    let singleRowProjection: Scores
    let hiddenMaxDelta: Float
}

func diagnose(_ sample: Sample, target: LFM3Model) throws {
    let ids = sample.control.ids
    var failures = [Int: [(Int, Round, Int)]]()
    for (width, rounds) in sample.replay.rounds {
        for round in rounds {
            for row in 0 ..< round.emitted where round.verified[row] != ids[round.anchor + 1 + row]
            {
                failures[round.anchor, default: []].append((width, round, row))
            }
        }
    }
    guard let end = failures.keys.max() else { return }
    let job = sample.job
    let cache = try target.newCache(parameters: job.parameters)
    let input = job.input
    let chunks = target.prefillChunks(for: input.text, prefill: job.parameters.prefill)
    let prompt = input.text.tokens.expandedDimensions(axis: 0)
    let taps = [2, 6, 10, 18, 22]
    let remainder = (chunks.last?.upperBound ?? 0) ..< job.prompt.count
    for range in chunks + [remainder] {
        let part = target.replayHidden(prompt[0..., range], cache: cache, layers: taps)
        eval(part.features, part.hidden, cache)
    }
    for i in 0 ... end {
        try autoreleasepool {
            for (width, round, row) in failures[i] ?? [] {
                let expected = ids[i + row + 1]
                let actual = round.verified[row]
                let tokens = [ids[i]] + round.proposed
                let blockCache = cache.map { $0.copy() }
                let verification = target.replayHidden(
                    MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count), cache: blockCache,
                    layers: taps)
                let block = target.projectLogits(verification.hidden)
                eval(block, verification.features, blockCache)
                let serialCache = cache.map { $0.copy() }
                var serialHidden: MLXArray?
                for id in ids[i ... (i + row)] {
                    let step = target.replayHidden(
                        MLXArray([Int32(id)]).reshaped(1, 1), cache: serialCache, layers: taps)
                    serialHidden = step.hidden
                    eval(step.hidden, step.features, serialCache)
                }
                guard let serialHidden else { preconditionFailure("Empty verification prefix") }
                let serial = target.projectLogits(serialHidden)
                let selected = verification.hidden[0..., row ..< (row + 1), 0...]
                let reprojected = target.projectLogits(selected)
                let delta = Difference(
                    bits: sample.bits, job: job.name, width: width, anchor: i, index: i + row + 1,
                    expected: expected, actual: actual,
                    serial: .init(serial[0, 0], expected: expected, actual: actual),
                    block: .init(block[0, row], expected: expected, actual: actual),
                    singleRowProjection: .init(
                        reprojected[0, 0], expected: expected, actual: actual),
                    hiddenMaxDelta: abs(serialHidden - selected).max().item(Float.self))
                FileHandle.standardOutput.write(try JSONEncoder().encode(delta) + Data([10]))
            }
            let step = target.replayHidden(
                MLXArray([Int32(ids[i])]).reshaped(1, 1), cache: cache, layers: taps)
            eval(step.hidden, step.features, cache)
        }
    }
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count >= 4 || (args.count == 3 && args[2] == "--audit-rollback") else {
        throw ModelFactoryError.invalidConfiguration(
            "Usage: LFM3ReplayBench TARGET DRAFT JOBS.json BITS TRIAL [--grouped | --shared | --live | --tree] or TARGET --audit-rollback or TARGET (--diagnose | --audit | --audit-shared) TRACE..."
        )
    }
    let directory = URL(fileURLWithPath: args[1])
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let target = LFM3Model(try JSONDecoder().decode(LFM3Configuration.self, from: data))
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    try loadWeights(
        modelDirectory: directory, model: target, perLayerQuantization: base.perLayerQuantization)
    target.train(false)
    eval(target)
    if args[2] == "--audit" || args[2] == "--audit-shared" {
        try VerificationAudit(target, shared: args[2] == "--audit-shared").run(
            files: Array(args.dropFirst(3)))
        return
    }
    if args[2] == "--diagnose" {
        for file in args.dropFirst(3) {
            let data = try Data(contentsOf: URL(fileURLWithPath: file))
            for line in data.split(separator: 10) {
                try diagnose(JSONDecoder().decode(Sample.self, from: line), target: target)
            }
        }
        return
    }
    if args[2] == "--audit-rollback" {
        try auditRollback(target: target)
        return
    }
    let live = args.count == 7 && args[6] == "--live"
    let grouped = args.count == 7 && args[6] == "--grouped"
    let shared = args.count == 7 && args[6] == "--shared"
    let tree = args.count == 7 && args[6] == "--tree"
    guard args.count == 6 || grouped || shared || live || tree, let bits = Int(args[4]),
        [16, 8, 4].contains(bits),
        let trial = Int(args[5]), trial > 0
    else {
        throw ModelFactoryError.invalidConfiguration(
            "Expected BITS (16, 8 or 4) and positive TRIAL")
    }
    let jobs = try JSONDecoder().decode(
        [Job].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    guard var warmup = jobs.first,
        jobs.allSatisfy({ job in
            job.limit > 0 && !job.prompt.isEmpty && job.eos == 124900
                && job.prompt.allSatisfy { (0 ..< 128000).contains($0) }
        })
    else { throw ModelFactoryError.invalidConfiguration("Invalid workload") }
    if live || tree {
        guard bits == 4 else {
            throw ModelFactoryError.invalidConfiguration("Live and tree runs require 4 bits")
        }
        let draft = try LFM3DFlash2Replay.load(
            directory: URL(fileURLWithPath: args[2]), bits: bits, target: target)
        if tree {
            try runTrees(target: target, draft: draft, jobs: jobs, trials: trial)
        } else {
            try runLive(target: target, draft: draft, jobs: jobs, trials: trial)
        }
        return
    }
    var standalonePeakBytes = [String: Int]()
    for job in jobs {
        var short = job
        short.limit = 2
        _ = try control(short, target)
        standalonePeakBytes[job.name] = try control(job, target).peakBytes
    }
    Memory.peakMemory = 0
    let draft = try LFM3DFlash2Replay.load(
        directory: URL(fileURLWithPath: args[2]), bits: bits == 16 ? nil : bits, target: target)
    let loadPeak = Memory.peakMemory
    let targetBytes = target.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
    let draftBytes = draft.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
    let verifier = (grouped || shared) ? try RowVerifier(target, shared: shared) : nil
    warmup.limit = 18
    let warm = try control(warmup, target)
    _ = try replay(
        warmup, output: warm.ids, target: target, draft: draft, reverse: false, verifier: verifier)
    for job in jobs.dropFirst() {
        var short = job
        short.limit = 5
        let ids = try control(short, target).ids
        _ = try replay(
            short, output: ids, target: target, draft: draft, reverse: false, verifier: verifier)
    }
    let reverse = trial.isMultiple(of: 2)
    for job in reverse ? Array(jobs.reversed()) : jobs {
        try autoreleasepool {
            let reference = try control(job, target)
            let measured = try replay(
                job, output: reference.ids, target: target, draft: draft, reverse: reverse,
                verifier: verifier)
            let baseline = reverse ? try control(job, target) : reference
            precondition(reference.ids == baseline.ids, "Greedy control changed")
            let sample = Sample(
                job: job, trial: trial, bits: bits, targetBytes: targetBytes,
                draftBytes: draftBytes,
                standalonePeakBytes: standalonePeakBytes[job.name]!, loadPeakBytes: loadPeak,
                control: baseline, replay: measured,
                thermal: ProcessInfo.processInfo.thermalState.rawValue,
                verification: shared ? "metalProbe" : (grouped ? "grouped" : "native"))
            FileHandle.standardOutput.write(try JSONEncoder().encode(sample) + Data([10]))
        }
    }
}

try run()
