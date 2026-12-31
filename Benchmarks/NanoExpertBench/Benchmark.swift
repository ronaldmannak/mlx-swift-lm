import Foundation
import MLX
import MLXLLM
import MLXLMCommon

@main struct Bench {
    static func main() async throws {
        guard let raw = ProcessInfo.processInfo.environment["MLX_NEMO_WIRED_MIB"] else {
            return try await execute()
        }
        guard let mib = Int(raw), mib > 0, mib <= Int.max >> 20 else {
            throw ModelFactoryError.invalidConfiguration("Invalid MLX_NEMO_WIRED_MIB")
        }
        let ticket = MLX.WiredMemoryTicket(
            size: mib << 20, policy: MLX.WiredSumPolicy(), manager: .shared, kind: .active)
        print("wired", await ticket.start())
        do {
            try await execute()
        } catch {
            _ = await ticket.end()
            throw error
        }
        _ = await ticket.end()
    }

    static func execute() async throws {
        let args = CommandLine.arguments
        if args.dropFirst().first == "parity" {
            try NanoParity.run(Array(args.dropFirst(2)))
            return
        }
        guard (7 ... 9).contains(args.count), let limit = Int(args[3]), limit >= 2,
            let repeats = Int(args[4]), repeats > 0, let mib = Int(args[6]),
            (0 ... 65536).contains(mib), ["resident", "demand", "early"].contains(args[5])
        else {
            throw ModelFactoryError.invalidConfiguration(
                "NanoExpertBench MODEL PROMPTS.json TOKENS REPEATS resident|demand|early CACHE_MiB [DEPTHS] [eos]"
            )
        }
        let dir = URL(fileURLWithPath: args[1])
        let data = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let model: any LanguageModel
        Memory.cacheLimit = 512 << 20
        let start = Date()
        let env = ProcessInfo.processInfo.environment
        let flashCachePolicy = try env["MLX_NEMO_FLASH_CACHE"].map { raw in
            guard args[5] != "resident", let policy = NemoFlashCachePolicy(rawValue: raw) else {
                throw ModelFactoryError.invalidConfiguration(
                    "Expected equal, adaptive, equalMLX, adaptiveMLX or frequencyMLX for streaming Flash"
                )
            }
            return policy
        }
        if let flashCachePolicy { print("flash_cache", flashCachePolicy.rawValue) }
        let setting = env["MLX_NEMO_PACK_FLASH"] ?? ""
        let calibrate = env["MLX_NEMO_PACK_CALIBRATE"] == "1"
        let adaptive: NemoFlashPacking?
        if calibrate || env["MLX_NEMO_PACK_BUDGET_MIB"] != nil {
            guard setting.isEmpty, args[5] != "resident",
                let path = env["MLX_NEMO_PACK_DIR"], !path.isEmpty,
                let budget = Int(env["MLX_NEMO_PACK_BUDGET_MIB"] ?? "0")
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Adaptive Flash needs streaming, a packing directory, an integer MiB budget and no manual layers"
                )
            }
            adaptive = try NemoFlashPacking(
                directory: URL(fileURLWithPath: path), budgetMiB: budget,
                calibrate: calibrate, build: env["MLX_NEMO_PACK_BUILD"] == "1")
        } else {
            adaptive = nil
        }
        if args[5] != "resident" {
            let layers = try setting.split(separator: ",").map { item in
                guard let layer = Int(item), layer >= 0 else {
                    throw ModelFactoryError.invalidConfiguration("Expected Flash layer numbers")
                }
                return layer
            }
            model = try NemoChonkModel.streaming(
                directory: dir, cacheBytes: mib << 20, prefetch: args[5] == "early",
                packLayers: Set(layers), adaptive: adaptive, flashCachePolicy: flashCachePolicy)
        } else {
            model = try await LLMTypeRegistry.shared.createModel(
                configuration: data, modelType: base.modelType)
            try await loadWeights(
                modelDirectory: dir, model: model, perLayerQuantization: base.perLayerQuantization)
        }
        // Direct checkpoint loading bypasses ModelContext and its inference mode.
        model.train(false)
        let stageFile = URL(fileURLWithPath: "forecast.json")
        if let mode = env["PICO_NANO_STAGE"], let nano = model as? NemoChonkModel {
            var routes = [Int: [[Int]]]()
            if mode == "oracle" || mode == "legacy" {
                routes = try JSONDecoder().decode(
                    [Int: [[Int]]].self, from: Data(contentsOf: stageFile))
            }
            try nano.configureStaging(
                mode, layout: env["PICO_NANO_SPARES"] ?? "uniform", trace: routes)
        }
        let checkOnly = env["PICO_NANO_PARITY"] == "1" || env["PICO_FLASH_PARITY"] == "1"
        if !checkOnly { print("loaded", Date().timeIntervalSince(start), Memory.activeMemory) }
        if ProcessInfo.processInfo.environment["MLX_NEMO_PACK_BUILD"] == "1" { return }
        let dataSet = try Data(contentsOf: URL(fileURLWithPath: args[2]))
        let batches: [[[Int]]]
        if let single = try? JSONDecoder().decode([[Int]].self, from: dataSet) {
            batches = [single]
        } else {
            batches = try JSONDecoder().decode([[[Int]]].self, from: dataSet)
        }
        let stopAtEOS = args.count == 9 && args[8] == "eos"
        let depths = (args.count > 7 ? args[7] : "0").split(
            separator: ",", omittingEmptySubsequences: false)
        guard !batches.isEmpty,
            depths.allSatisfy({ ["0", "1", "2", "3", "4", "auto", "lookup"].contains($0) }),
            args.count < 9 || stopAtEOS
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected depths 0...4, lookup or auto separated by commas and optional eos")
        }
        var head: NemoChonkPredictor?
        if calibrate
            && (depths != ["0"] || repeats != 1 || batches.count != 1 || batches[0].count != 1)
        {
            throw ModelFactoryError.invalidConfiguration("Calibrate a single greedy Flash decode")
        }
        for depth in depths {
            let policy: NemoChonkDraftPolicy? =
                depth == "lookup"
                ? .fixed(4)
                : depth == "0" ? nil : Int(depth).map(NemoChonkDraftPolicy.fixed) ?? .adaptive
            if policy != nil && head == nil {
                guard let target = model as? NemoChonkModel else {
                    throw ModelFactoryError.invalidConfiguration("Expected a NemoChonk target")
                }
                let loadStart = Date()
                head = try NemoChonkPredictor(
                    target: target, directory: dir,
                    useQ4Draft: ProcessInfo.processInfo.environment["MLX_NEMO_Q4_DRAFT"] == "1")
                if !checkOnly {
                    print("head_loaded", Date().timeIntervalSince(loadStart), Memory.activeMemory)
                }
            }
            for (index, prompts) in batches.enumerated() {
                print("batch", index, "depth", depth)
                try run(
                    model: model, head: head, prompts: prompts, policy: policy, limit: limit,
                    repeats: repeats, stopAtEOS: stopAtEOS, usePromptLookup: depth == "lookup")
            }
        }
        if env["PICO_NANO_STAGE"] == "trace", let nano = model as? NemoChonkModel {
            try JSONEncoder().encode(nano.routeLog).write(to: stageFile)
        }
        if let adaptive, adaptive.calibrate, let target = model as? NemoChonkModel {
            try target.savePackingProfile(adaptive, cacheBytes: mib << 20)
        }
    }

    static func run(
        model: any LanguageModel, head: NemoChonkPredictor?, prompts: [[Int]],
        policy: NemoChonkDraftPolicy?,
        limit: Int, repeats: Int, stopAtEOS: Bool, usePromptLookup: Bool
    ) throws {
        guard let first = prompts.first, !first.isEmpty, prompts.count <= (stopAtEOS ? 1 : 2),
            prompts.allSatisfy({
                $0.count == first.count && $0.allSatisfy { (0 ..< 262144).contains($0) }
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected one or two equal-length token rows")
        }

        let env = ProcessInfo.processInfo.environment
        let checkOnly = env["PICO_NANO_PARITY"] == "1" || env["PICO_FLASH_PARITY"] == "1"
        let profile = env["PICO_NANO_PROFILE"] == "1"
        for _ in 0 ..< repeats {
            let cache = try model.newCache(parameters: nil)
            let rows = prompts.count
            var x = MLXArray(prompts.flatMap { $0 }).reshaped(rows, -1)
            var output = [[Int]]()
            let nemo = model as? NemoChonkModel

            let initialFlash = nemo?.flashCacheCounters
            let initialCounts = nemo?.stageCounts
            let initialLayers = nemo?.stagingByLayer
            let initialBytes = nemo?.stagedExpertBytes
            let initialStats = nemo?.expertStatistics
            let begin = Date()
            var first = begin

            var visible: Double?
            var inReasoning = false
            let iterator: NemoChonkMTPGreedyIterator?
            if let policy, let head {
                iterator = try NemoChonkMTPGreedyIterator(
                    predictor: head, prompts: prompts, policy: policy,
                    usePromptLookup: usePromptLookup)
            } else {
                iterator = nil
            }
            for i in 0 ..< limit {
                if let iterator {
                    guard let step = iterator.next() else {
                        throw ModelFactoryError.invalidConfiguration("Nano iterator ended early")
                    }
                    output.append(step)
                } else {
                    let y = model.nextTokenLogits(.init(tokens: x), cache: cache, state: nil).logits
                    x = argMax(y[0..., -1, 0...], axis: -1).reshaped(rows, 1)
                    eval(x)
                    output.append(x.asArray(Int.self))
                }
                if i == 0 {
                    if profile {
                        nemo?.startExpertProfile()
                        iterator?.startVerificationProfile()
                    }
                    first = Date()
                }
                if stopAtEOS, let token = output.last?.first {
                    if token == 2 { break }
                    if token == 34 {
                        inReasoning = true
                    } else if token == 35 {
                        inReasoning = false
                    } else if !inReasoning, visible == nil {
                        visible = Date().timeIntervalSince(begin)
                    }
                }
            }
            let syncStart = profile ? DispatchTime.now().uptimeNanoseconds : 0
            Stream.gpu.synchronize()
            let end = Date()
            if profile {
                let sync = DispatchTime.now().uptimeNanoseconds - syncStart
                var samples = nemo?.finishExpertProfile() ?? [:]
                samples[-1] = iterator?.finishVerificationProfile() ?? [:]
                samples[-1]?["sync"] = [1, sync]
                print(
                    "profile_ns", String(decoding: try JSONEncoder().encode(samples), as: UTF8.self)
                )
            }
            if let nano = nemo, let initialCounts, let initialLayers {
                let deltas = zip(nano.stagingByLayer, initialLayers).map { now, start in
                    [now[0]] + zip(now.dropFirst(), start.dropFirst()).map { $0 - $1 }
                }
                print("stage_layers", deltas)
                print("stage_counts", zip(nano.stageCounts, initialCounts).map { $0 - $1 })
            }
            if checkOnly {
                print("parity_tokens", output)
                continue
            }
            let seconds = end.timeIntervalSince(first)
            if let iterator {
                print(
                    "rounds", iterator.rounds, "proposed", iterator.proposed, "accepted",
                    iterator.accepted)
                print("rounds_by_depth", iterator.roundsByDepth)
                if usePromptLookup {
                    print(
                        "lookup_rounds", iterator.promptLookupRounds,
                        "lookup_accepted", iterator.promptLookupAccepted)
                }
            }
            if let visible { print("visible", visible) }
            if let nemo, let initialBytes, let initialStats {
                if let initialFlash {
                    print(
                        "flash_counts", zip(nemo.flashCacheCounters, initialFlash).map { $0 - $1 })
                }
                print("by_layer", nemo.benchmarkExpertLayers())
                print("direct_total", nemo.directExpertStatistics)
                let packed = nemo.packedExpertStatistics
                if packed.records > 0 { print("packed_total", packed) }
                let stats = nemo.expertStatistics
                let bytes = nemo.stagedExpertBytes
                print(
                    "stats",
                    (
                        requests: stats.requests - initialStats.requests,
                        misses: stats.misses - initialStats.misses, allocated: stats.allocated
                    ))
                print(
                    "staged_bytes",
                    (
                        prefill: bytes.prefill - initialBytes.prefill,
                        decode: bytes.decode - initialBytes.decode
                    ))
            }
            print(
                "ttft", first.timeIntervalSince(begin), "decode",
                Double(rows * (output.count - 1)) / max(1e-9, seconds), "peak", Memory.peakMemory,
                "tokens", output)
        }
    }
}
