import BenchmarkHelpers
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

private struct InvalidRun: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

private struct MemoryPoint: Codable, Sendable {
    let physical, peakPhysical: UInt64
    let active, peakActive, cached: Int

    init() throws {
        var usage = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &usage) { ptr in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
            }
        }
        guard result == 0, usage.ri_lifetime_max_phys_footprint > 0 else {
            throw InvalidRun("No Darwin footprint counters")
        }
        physical = usage.ri_phys_footprint
        peakPhysical = usage.ri_lifetime_max_phys_footprint
        let snapshot = MLX.Memory.snapshot()
        active = snapshot.activeMemory
        peakActive = snapshot.peakMemory
        cached = snapshot.cacheMemory
    }
}

private struct Row: Codable, Sendable {
    let id: Int
    let submitMS: Double
    let inputHash, outputHash: String
    let tokenMS: [Double]
    let progress: [Int]
}

private struct Window: Codable, Sendable {
    let ids: [Int]
    let startMS, endMS: Double
    let memory: MemoryPoint
}

private struct Trace: Codable, Sendable {
    let model: String
    let context, step, limitBytes: Int
    let interleaved: Bool
    let rows: [Row]
    let windows: [Window]
    let wallMS: Double
    let warm, done: MemoryPoint
}

private func digest(_ ids: [Int]) -> String {
    SHA256.hash(data: Data(ids.map(String.init).joined(separator: ",").utf8))
        .map { String(format: "%02x", $0) }.joined()
}

// Fixed token IDs independent of the tokenizer, sampler and arrival schedule.
private func run(model: any LanguageModel, name: String, length: Int, interleave: Bool) throws
    -> Trace
{
    let prompts = (0 ..< 5).map { row in
        (0 ..< length).map { i in 128 + (i * 7919 + row * 101) % 30_000 }
    }
    let budgets = length == 32768 ? [352, 512, 512, 512, 192] : [192, 352, 352, 352, 160]
    let step = 512
    var parameters = PrefillParameters(stepSize: step)
    parameters.interleaveQwen35Text = interleave
    _ = try batchGenerate(
        model: model, prompts: [Array(prompts[0].prefix(128))], maxTokens: 8, prefill: parameters)
    var batch = BatchTokenIterator(
        model: model, prefill: parameters, cacheEvaluationPolicy: .attentionDependencies)
    defer { batch.synchronizeGeneration() }
    var ids = [Int]()
    var indices = [Int: Int]()
    var ended = Set<Int>()
    var submitted = [Double]()
    var outputs = Array(repeating: [Int](), count: 5)
    var times = Array(repeating: [Double](), count: 5)
    var progress = Array(repeating: [Int](), count: 5)
    var windows = [Window]()
    MLX.Stream.gpu.synchronize()
    let warm = try MemoryPoint()
    let origin = DispatchTime.now().uptimeNanoseconds
    func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - origin) / 1e6 }

    // All tokens in a returned batch become visible together. Include any time
    // the iterator spends admitting another row before it returns those tokens.
    func advance() throws {
        guard let events = try batch.next(), !events.isEmpty else {
            throw InvalidRun("No progress")
        }
        let returned = ms()
        for event in events {
            guard let i = indices[event.id], !ended.contains(i) else {
                throw InvalidRun("Unknown row")
            }
            switch event {
            case .failed(_, let error): throw error
            case .prefill(_, let processed, let total):
                guard total == length else { throw InvalidRun("Wrong prompt length") }
                progress[i].append(processed)
            case .token(let id, let token):
                outputs[i].append(token)
                times[i].append(returned)
                batch.recordEmittedToken(id: id, token: token)
            case .finished:
                guard times[i].count == budgets[i] else { throw InvalidRun("Unexpected stop") }
                ended.insert(i)
            }
        }
    }

    func join(_ i: Int) throws {
        submitted.append(ms())
        let id = batch.insert(prompt: prompts[i], maxTokens: budgets[i])
        ids.append(id)
        indices[id] = i
        while times[i].count < 8 { try advance() }
    }

    func measure(_ active: [Int]) throws {
        let live = Set(active.map { ids[$0] })
        guard batch.pendingIDs.isEmpty, Set(batch.ids) == live else {
            throw InvalidRun("Expected four simultaneous readers")
        }
        let before = times.map(\.count)
        batch.synchronizeGeneration()
        let start = ms()
        for _ in 0 ..< 64 { try advance() }
        batch.synchronizeGeneration()
        let end = ms()
        guard Set(batch.ids) == live, active.allSatisfy({ times[$0].count == before[$0] + 64 })
        else {
            throw InvalidRun("Reader did not advance on every step")
        }
        windows.append(Window(ids: active, startMS: start, endMS: end, memory: try MemoryPoint()))
    }

    for i in 0 ..< 4 { try join(i) }
    try measure([0, 1, 2, 3])
    while !ended.contains(0) { try advance() }
    guard ended == [0] else { throw InvalidRun("More than one row retired") }
    try join(4)
    try measure([1, 2, 3, 4])
    while ended.count != 5 { try advance() }
    batch.synchronizeGeneration()
    let wall = ms()
    let done = try MemoryPoint()
    let expected =
        interleave ? parameters.chunkRanges(total: length).map(\.upperBound) + [length] : []
    guard batch.ids.isEmpty, progress.allSatisfy({ $0 == expected }) else {
        throw InvalidRun("Unexpected prefill mode or chunk sequence")
    }
    let rows = ids.indices.map { i in
        Row(
            id: i, submitMS: submitted[i], inputHash: digest(prompts[i]),
            outputHash: digest(outputs[i]),
            tokenMS: times[i], progress: progress[i])
    }
    return Trace(
        model: name, context: length, step: step, limitBytes: MLX.Memory.cacheLimit,
        interleaved: interleave, rows: rows, windows: windows, wallMS: wall, warm: warm, done: done)
}

let args = CommandLine.arguments
guard args.count == 5, let length = Int(args[2]), [1024, 8192, 32768].contains(length),
    ["ordinary", "resumable"].contains(args[3])
else {
    throw InvalidRun(
        "Usage: qwenprefill MODEL_DIR 1024|8192|32768 ordinary|resumable OUTPUT.json|check")
}
MLX.Memory.cacheLimit = 8 << 30
let directory = URL(fileURLWithPath: args[1], isDirectory: true)
let container = try await VLMModelFactory.shared.loadContainer(
    from: directory, using: NoOpTokenizerLoader())
private let trace = try await container.perform { context in
    try run(
        model: context.model, name: directory.lastPathComponent,
        length: length, interleave: args[3] == "resumable")
}
if args[4] != "check" {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(trace).write(to: URL(fileURLWithPath: args[4]), options: .withoutOverwriting)
}
