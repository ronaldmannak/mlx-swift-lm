// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

#if os(macOS)
import Darwin
#endif

private enum Reader: String {
    case parallel, mapped, bank, mappedBank, bankUncached

    func load(_ config: DeepseekV41Configuration, directory: URL, budget: Int) throws
        -> DeepseekV41Model
    {
        var options = DeepseekV41Model.ExpertOptions()
        options.frequency = ProcessInfo.processInfo.environment["DEEPSEEK_FREQUENCY"] == "1"
        options.adaptive = ProcessInfo.processInfo.environment["DEEPSEEK_ADAPTIVE"] == "1"
        options.persistent = self == .bank || self == .mappedBank || self == .bankUncached
        options.uncached = self == .bankUncached
        let env = ProcessInfo.processInfo.environment
        options.leanDecode = env["DEEPSEEK_LEAN"] == "1"
        options.overlapShared = env["DEEPSEEK_OVERLAP"] == "1"
        options.seedPrompt = env["DEEPSEEK_SEED"] == "1"
        options.shareEngramInputs = env["DEEPSEEK_ENGRAM"] == "1"
        return try DeepseekV41Model(
            config, streamingExpertsAt: directory, expertCacheBytes: budget,
            prefill: .fast, mapExpertPages: self == .mapped || self == .mappedBank, options: options
        )
    }
}

private func now() -> Double { ProcessInfo.processInfo.systemUptime }

private struct Usage {
    let disk: UInt64
    let footprint: UInt64

    static func sample() -> Self? {
        #if os(macOS)
        var info = rusage_info_v2()
        let result = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V2, $0)
            }
        }
        guard result == 0 else { return nil }
        return Self(disk: info.ri_diskio_bytesread, footprint: info.ri_phys_footprint)
        #else
        return nil
        #endif
    }
}

private struct Trial {
    let directory: URL
    let reader: Reader
    let cacheMiB: Int
    let outputCount: Int
    let prompts: [[Int]]
    let config: DeepseekV41Configuration
    let step = 4096

    init(_ args: [String]) throws {
        guard (5 ... 7).contains(args.count), let mode = Reader(rawValue: args[2]),
            let mib = Int(args[3]), (0 ... 65536).contains(mib),
            let output = Int(args[4]), (3 ... 4096).contains(output),
            let length = Int(args.count > 5 ? args[5] : "4096"), (1 ... 16384).contains(length)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DeepSeekExpertBench MODEL parallel|mapped|bank|mappedBank|bankUncached CACHE_MiB OUTPUT_TOKENS [PROMPT_TOKENS [PROMPTS.json]]"
            )
        }
        directory = URL(fileURLWithPath: args[1], isDirectory: true)
        reader = mode
        cacheMiB = mib
        outputCount = output
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        config = try JSONDecoder().decode(DeepseekV41Configuration.self, from: data)
        if args.count == 7 {
            prompts = try JSONDecoder().decode(
                [[Int]].self, from: Data(contentsOf: URL(fileURLWithPath: args[6])))
        } else {
            // Synthetic ID streams make route comparisons independent of tokenizers.
            func prompt(_ count: Int, seed: UInt32) -> [Int] {
                var state = seed
                return (0 ..< count).map { _ in
                    state = state &* 1_664_525 &+ 1_013_904_223
                    return 256 + Int(state >> 8) % 32000
                }
            }
            prompts = [prompt(length, seed: 1214), prompt(32, seed: 73), prompt(48, seed: 571)]
        }
        let vocab = config.vocabSize
        guard prompts.count == 3, prompts[0].count == length,
            prompts.allSatisfy({ row in
                (1 ... 16384).contains(row.count) && row.allSatisfy { (0 ..< vocab).contains($0) }
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected three nonempty in-vocabulary ID arrays, first of length \(length)")
        }
    }

    func report(_ workload: String, _ fields: [String: Any]) throws {
        var record = fields
        record["workload"] = workload
        record["reader"] = reader.rawValue
        record["frequency"] = ProcessInfo.processInfo.environment["DEEPSEEK_FREQUENCY"] == "1"
        record["adaptive"] = ProcessInfo.processInfo.environment["DEEPSEEK_ADAPTIVE"] == "1"
        record["cacheMiB"] = cacheMiB
        record["peakMLXBytes"] = Memory.peakMemory
        record["activeMLXBytes"] = Memory.activeMemory
        record["allocatorCacheBytes"] = Memory.cacheMemory
        let json = try JSONSerialization.data(withJSONObject: record, options: .sortedKeys)
        FileHandle.standardOutput.write(json + Data([10]))
    }

    func run(wiredMiB: Int?, wiredLimit: Int?) throws {
        Memory.cacheLimit = 1 << 30
        let start = now()
        let model = try reader.load(config, directory: directory, budget: cacheMiB << 20)
        try loadWeights(modelDirectory: directory, model: model)
        model.train(false)
        eval(model)
        var load: [String: Any] = [
            "loadSeconds": now() - start, "stepSize": step, "outputLimit": outputCount,
            "prefill": "fast", "promptTokens": prompts.map(\.count),
        ]
        load["wiredMiB"] = wiredMiB
        load["wiredLimitBytes"] = wiredLimit
        if ProcessInfo.processInfo.environment["DEEPSEEK_PARITY"] != "1" {
            try report("load", load)
        }
        try measure(model, workload: "single", inputs: [prompts[0]])
        // New KV state, same expert cache.
        try measure(model, workload: "pair", inputs: Array(prompts.dropFirst()))
        if ProcessInfo.processInfo.environment["DEEPSEEK_REPEAT"] == "1" {
            try measure(model, workload: "repeat", inputs: [prompts[0]])
        }
    }

    private func measure(_ model: DeepseekV41Model, workload: String, inputs: [[Int]]) throws {
        var batch = BatchTokenIterator(
            model: model, maxTokens: outputCount, prefill: .init(stepSize: step))
        defer { batch.synchronizeGeneration() }
        var tokens = Array(repeating: [Int](), count: inputs.count)
        var ttft = Array(repeating: 0.0, count: inputs.count)
        var steadyTokens = 0
        var steadySeconds = 0.0
        var firstUsage: Usage?
        var firstStats: (hits: Int, misses: Int)?
        let counters = model.streamedExpertCounters
        let before = model.streamedExpertLookups
        Memory.peakMemory = 0
        let initial = Usage.sample()
        let start = now()
        let ids = batch.insert(prompts: inputs)

        while true {
            let stepStart = now()
            guard let events = try batch.next() else { break }
            let returned = now()
            var decoded = 0
            var admitting = false
            for event in events {
                switch event {
                case .failed(_, let error): throw error
                case .prefill: admitting = true
                case .finished: break
                case .token(let id, let token):
                    guard let row = ids.firstIndex(of: id) else {
                        throw ModelFactoryError.invalidConfiguration("Unknown batch row")
                    }
                    if tokens[row].isEmpty {
                        ttft[row] = returned - start
                        admitting = true
                    }
                    tokens[row].append(token)
                    decoded += 1
                }
            }
            // A row may decode while another prefills. Count only full-width steady steps.
            if !admitting && decoded == inputs.count {
                steadyTokens += decoded
                steadySeconds += returned - stepStart
            }
            if firstStats == nil && tokens.allSatisfy({ !$0.isEmpty }) {
                firstUsage = Usage.sample()
                firstStats = model.streamedExpertLookups
            }
        }
        batch.synchronizeGeneration()
        let wall = now() - start
        let final = Usage.sample()
        guard tokens.allSatisfy({ $0.count == outputCount }), steadyTokens > 0,
            steadySeconds > 0, let before, let firstStats, let after = model.streamedExpertLookups
        else {
            throw ModelFactoryError.invalidConfiguration("Incomplete streamed decode")
        }
        let counts = zip(model.streamedExpertCounters, counters).map { $0 - $1 }
        if ProcessInfo.processInfo.environment["DEEPSEEK_PARITY"] == "1" {
            try report(workload, ["tokenIDs": tokens, "slotsByLayer": model.streamedExpertSlots])
            return
        }
        var fields: [String: Any] = [
            "hitBlocks": counts[0], "bankDrains": counts[1], "seededRows": counts[2],
            "promptTokens": inputs.map(\.count), "outputTokens": tokens.map(\.count),
            "slotsByLayer": model.streamedExpertSlots,
            "tokenIDs": tokens, "ttftSeconds": ttft, "wallSeconds": wall,
            "steadyTokens": steadyTokens, "steadySeconds": steadySeconds,
            "decodeTPS": Double(steadyTokens) / steadySeconds,
            "hits": after.hits - before.hits, "misses": after.misses - before.misses,
            "hitsAfterFirstTokens": after.hits - firstStats.hits,
            "missesAfterFirstTokens": after.misses - firstStats.misses,
        ]
        // First-token boundaries include any overlapping lookahead or admission work.
        if let initial, let firstUsage, let final,
            initial.disk <= firstUsage.disk && firstUsage.disk <= final.disk
        {
            fields["diskBytes"] = final.disk - initial.disk
            fields["diskBytesAfterFirstTokens"] = final.disk - firstUsage.disk
            fields["footprintAtFirstTokens"] = firstUsage.footprint
            fields["endFootprintBytes"] = final.footprint
        }
        try report(workload, fields)
    }
}

private struct CascadePrompt: Decodable {
    let name: String
    let ids: [Int32]
}

// TokenIterator returns the previous sample while scheduling another. Retain
// the last pending sample so the benchmark never launches an extra forward.
private final class CascadeSample: LogitProcessor {
    private(set) var latest: MLXArray?

    func prompt(_ prompt: MLXArray) { latest = nil }
    func process(logits: MLXArray) -> MLXArray { logits }
    func didSample(token: MLXArray) { latest = token }

    func copy() -> CascadeSample {
        let result = CascadeSample()
        result.latest = latest
        return result
    }
}

private func cascadeSuite(_ args: [String]) throws {
    guard args.count == 6, let slots = Int(args[4]), slots == 0 || (6 ... 128).contains(slots),
        let count = Int(args[5]), (2 ... 4096).contains(count),
        Device.defaultDevice().deviceType == .gpu
    else {
        throw ModelFactoryError.invalidConfiguration(
            "DeepSeekExpertBench cascadeSuite MODEL PROMPTS.json SLOTS TOKENS")
    }
    let directory = URL(fileURLWithPath: args[2], isDirectory: true)
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(NemotronHConfiguration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    let prompts = try JSONDecoder().decode(
        [CascadePrompt].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    guard !prompts.isEmpty,
        prompts.allSatisfy({ prompt in
            (2 ... 4096).contains(prompt.ids.count)
                && prompt.ids.allSatisfy { (0 ..< config.vocabSize).contains(Int($0)) }
        })
    else { throw ModelFactoryError.invalidConfiguration("Invalid Cascade prompts") }

    let full = try NemotronHModel.streamedExpertBytes(directory: directory)
    guard config.nRoutedExperts == 128, full == 23 * 128 * 2 * 2688 * 1856 * 36 / 64 else {
        throw ModelFactoryError.invalidConfiguration("Expected Cascade 3 30B affine 4-bit")
    }
    let parity = ProcessInfo.processInfo.environment["CASCADE_PARITY"] == "1"
    func clock() -> Double { parity ? 0 : now() }
    Memory.cacheLimit = 1 << 30
    let start = clock()
    let model: NemotronHModel
    if slots == 0 {
        model = NemotronHModel(config)
        try loadWeights(
            modelDirectory: directory, model: model, perLayerQuantization: base.perLayerQuantization
        )
    } else if let setting = ProcessInfo.processInfo.environment["PICO_CASCADE_POLICY"] {
        guard let policy = CascadeCache(rawValue: setting) else {
            throw ModelFactoryError.invalidConfiguration("Unknown Cascade policy")
        }
        model = try NemotronHModel.streaming(
            directory: directory, cacheBytes: full / 128 * slots, strategy: policy)
    } else {
        model = try NemotronHModel.streaming(directory: directory, cacheBytes: full / 128 * slots)
    }
    model.train(false)
    eval(model)
    let load = clock() - start
    for prompt in prompts {
        Memory.peakMemory = 0
        let before = model.cascadeStats
        let sample = CascadeSample()
        let begin = clock()
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.ids)), model: model, processor: sample,
            sampler: ArgMaxSampler(), maxTokens: count - 1)
        iterator.synchronizeGeneration()
        let ready = clock()
        var ids = [Int]()
        ids.reserveCapacity(count)
        while let id = iterator.next() { ids.append(id) }
        iterator.synchronizeGeneration()
        if let error = iterator.failure { throw error }
        guard ids.count == count - 1, let last = sample.latest else {
            throw ModelFactoryError.invalidConfiguration("Incomplete Cascade generation")
        }
        ids.append(last.item(Int.self))
        let end = clock()
        let after = model.cascadeStats
        var result: [String: Any] = [
            "name": prompt.name, "ids": ids, "requests": after[0] - before[0],
            "misses": after[1] - before[1], "allocated": after[2], "fullLayers": after[3],
            "prefillLoads": after[4] - before[4], "hits": after[5] - before[5],
            "waits": after[6] - before[6],
        ]
        if !parity {
            result["ttft"] = ready - begin
            result["tps"] = Double(count - 1) / (end - ready)
            result["peak"] = Memory.peakMemory
            result["load"] = load
        }
        let json = try JSONSerialization.data(withJSONObject: result, options: .sortedKeys)
        FileHandle.standardOutput.write(Data("cascade ".utf8) + json + Data([10]))
    }
}

@main private enum Benchmark {
    static func main() async {
        do {
            if CommandLine.arguments.dropFirst().first == "cascadeSuite" {
                return try cascadeSuite(CommandLine.arguments)
            }
            let trial = try Trial(CommandLine.arguments)
            guard let raw = ProcessInfo.processInfo.environment["DEEPSEEK_WIRED_MIB"] else {
                return try trial.run(wiredMiB: nil, wiredLimit: nil)
            }
            guard let mib = Int(raw), (1 ... (Int.max >> 20)).contains(mib) else {
                throw ModelFactoryError.invalidConfiguration("Invalid DEEPSEEK_WIRED_MIB")
            }
            let ticket = MLX.WiredMemoryTicket(
                size: mib << 20, policy: MLX.WiredSumPolicy(), manager: .shared, kind: .active)
            let limit = await ticket.start()
            do {
                try trial.run(wiredMiB: mib, wiredLimit: limit)
            } catch {
                _ = await ticket.end()
                throw error
            }
            _ = await ticket.end()
        } catch {
            FileHandle.standardError.write(Data("DeepSeekExpertBench: \(error)\n".utf8))
            exit(1)
        }
    }
}
