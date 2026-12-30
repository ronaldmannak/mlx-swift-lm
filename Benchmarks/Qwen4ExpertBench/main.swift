// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
@_spi(Pico) import MLXLMCommon

private enum Mode: String {
    case resident, eager, sync, trace, streamed, staged, persistent, adaptive
}
private enum Failure: Error {
    case usage, invalidPrompt, unsupportedCheckpoint, incompleteGeneration
}

private struct Routes: Encodable {
    let layer: Int
    let ids: [Int32]
}

private func now() -> Double { ProcessInfo.processInfo.systemUptime }

private func diskReads() -> UInt64 {
    var usage = rusage_info_v4()
    let status = withUnsafeMutablePointer(to: &usage) {
        $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
            proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
        }
    }
    precondition(status == 0)
    return usage.ri_diskio_bytesread
}

private func flag(_ value: String?, default fallback: Bool) throws -> Bool {
    switch value {
    case nil: return fallback
    case "0": return false
    case "1": return true
    default: throw Failure.usage
    }
}

private struct Draft {
    enum Chat: String { case off, fixed, early }
    let head: Qwen4MTPHead
    let depth: Int
    let fixed: Bool
    let chat: Chat
    let parameters: GenerateParameters

    init?(environment env: [String: String], mode: Mode, limit: Int, step: Int) throws {
        guard let path = env["QWEN4_BENCH_MTP_HEAD"] else {
            guard env["QWEN4_BENCH_DRAFT"] == nil, env["QWEN4_BENCH_CHAT"] == nil,
                env["QWEN4_BENCH_FIXED_DRAFT"] == nil, env["QWEN4_BENCH_ORDINARY_TPS"] == nil,
                env["QWEN4_BENCH_FAST_RETIREMENT"] == nil
            else { throw Failure.usage }
            return nil
        }
        let fixed = try flag(env["QWEN4_BENCH_FIXED_DRAFT"], default: true)
        guard !path.isEmpty, mode == .resident || mode == .adaptive,
            let depth = Int(env["QWEN4_BENCH_DRAFT"] ?? "2"), (1 ... 3).contains(depth),
            let chat = Chat(rawValue: env["QWEN4_BENCH_CHAT"] ?? "off"),
            chat == .off || (fixed && depth <= 2)
        else { throw Failure.usage }

        // Let the final verifier block run at the requested width even if only a
        // prefix will be emitted. Only emitted tokens count toward throughput.
        var parameters = GenerateParameters(
            maxTokens: limit + 16, temperature: 0, prefill: .init(stepSize: step))
        parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 8))
        parameters.qwen4ChatDraftCount = chat == .off ? nil : depth
        parameters.qwen4ChatEarlyExit = chat == .early
        if let value = env["QWEN4_BENCH_ORDINARY_TPS"] {
            guard chat == .early, let rate = Double(value), rate.isFinite, rate > 0 else {
                throw Failure.usage
            }
            parameters.qwen4ChatOrdinaryTokensPerSecond = rate
        }
        let fast = try flag(env["QWEN4_BENCH_FAST_RETIREMENT"], default: false)
        guard !fast || parameters.qwen4ChatOrdinaryTokensPerSecond != nil else {
            throw Failure.usage
        }
        parameters.qwen4ChatFastRetirement = fast

        let directory = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let head = Qwen4MTPHead(config, deltaNorms: true)
        try loadWeights(
            modelDirectory: directory, model: head, perLayerQuantization: base.perLayerQuantization)
        head.train(false)
        self.head = head
        self.depth = depth
        self.fixed = fixed
        self.chat = chat
        self.parameters = parameters
    }
}

private struct Output {
    var tokens = [Int]()
    var times = [Double]()
    var first = 0.0
    var firstReads: UInt64 = 0
    var firstStats = [String: Int]()

    mutating func append(_ token: Int, pages: Qwen4ExpertPages?) {
        if tokens.isEmpty {
            firstReads = diskReads()
            firstStats = pages?.cacheStatistics ?? [:]
            first = now()
        }
        times.append(now() - first)
        tokens.append(token)
    }
}

// Each request owns its KV cache and drafter state. The model, head and expert
// banks survive repeated requests. Cache counters and peak memory are cumulative.
private func measure(
    model: Qwen4ExpModel, pages: Qwen4ExpertPages?, draft: Draft?,
    prompt: [Int], step: Int, limit: Int
) throws -> [String: Any] {
    var output = Output()
    var rounds = [[Int]]()
    var proposed = 0
    var accepted = 0
    var stoppedEarly = false
    let startStats = pages?.cacheStatistics ?? [:]
    let startReads = diskReads()
    let request = now()
    let drained: Double
    if let draft {
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            mainModel: model, drafter: draft.head, parameters: draft.parameters,
            blockSize: draft.depth + 1, blockSizing: draft.fixed ? .fixed : .adaptive)
        guard iterator.blockSize == draft.depth + 1 else { throw Failure.unsupportedCheckpoint }
        for _ in 0 ..< limit {
            guard let token = iterator.next(), iterator.passthroughReason == nil else {
                throw Failure.incompleteGeneration
            }
            if iterator.proposedCount != proposed {
                let width = iterator.proposedCount - proposed
                guard !draft.fixed || width == draft.depth else {
                    throw Failure.incompleteGeneration
                }
                rounds.append([output.tokens.count, width, iterator.acceptedCount - accepted])
                proposed = iterator.proposedCount
                accepted = iterator.acceptedCount
            }
            output.append(token, pages: pages)
        }
        stoppedEarly = iterator.qwen4ChatStoppedEarly
        guard !rounds.isEmpty, !stoppedEarly || draft.chat == .early else {
            throw Failure.incompleteGeneration
        }
        iterator.synchronizeGeneration()
        drained = now()
    } else {
        var batch = BatchTokenIterator(
            model: model, maxTokens: limit, prefill: .init(stepSize: step))
        _ = batch.insert(prompt: prompt)
        while let events = try batch.next() {
            for event in events {
                switch event {
                case .token(_, let token): output.append(token, pages: pages)
                case .failed(_, let error): throw error
                default: break
                }
            }
        }
        batch.synchronizeGeneration()
        drained = now()
    }
    let endReads = diskReads()
    guard output.tokens.count == limit, drained > output.first else {
        throw Failure.incompleteGeneration
    }
    let decode = drained - output.first
    // Most blocks end when the last token arrives. Charge the final drain to
    // the last block when the response contains an exact multiple of 128.
    let blocks = stride(from: 128, through: limit, by: 128).map { n in
        let from = n == 128 ? 0 : output.times[n - 129]
        let to = n == limit ? decode : output.times[n - 1]
        return Double(n == 128 ? 127 : 128) / (to - from)
    }
    let hash = SHA256.hash(data: try JSONEncoder().encode(output.tokens))
    var result: [String: Any] = [
        "tokenIDs": output.tokens, "times": output.times,
        "tokenSHA256": hash.map { String(format: "%02x", $0) }.joined(),
        "startStats": startStats, "firstStats": output.firstStats,
        "ttft": output.first - request, "requestSeconds": drained - request,
        "firstInterval": output.times[1] - output.times[0],
        "finalDrainSeconds": decode - output.times[limit - 1],
        "decodeSeconds": decode, "decodeTPS": Double(limit - 1) / decode,
        "blockTPS": blocks, "readBytes": endReads - output.firstReads,
        "prefillReadBytes": output.firstReads - startReads,
        "requestReadBytes": endReads - startReads,
        "peakMLXBytes": Memory.peakMemory, "endCacheBytes": Memory.cacheMemory,
        "depth": draft?.depth ?? 0, "fixedDraft": draft?.fixed ?? false,
        "chat": draft?.chat.rawValue ?? "off", "stoppedEarly": stoppedEarly,
        "rounds": rounds, "proposed": proposed, "accepted": accepted,
    ]
    if let draft {
        result["fastRetirement"] = draft.parameters.qwen4ChatFastRetirement
        result["ordinaryTPS"] = draft.parameters.qwen4ChatOrdinaryTokensPerSecond
    }
    if let stats = pages?.cacheStatistics {
        result["expertCache"] = stats
    }
    return result
}

private func run() throws {
    let args = CommandLine.arguments
    let env = ProcessInfo.processInfo.environment
    guard args.count == 6, let mode = Mode(rawValue: args[2]),
        let step = Int(args[3]), step > 0, step <= 16_384,
        let limit = Int(args[4]), (2 ... 4096).contains(limit),
        let repeats = Int(env["QWEN4_BENCH_REPEATS"] ?? "1"), repeats >= 1,
        mode != .trace || repeats == 1,
        let lookup = Qwen4ExpertPages.LookupMode(rawValue: env["QWEN4_BENCH_LOOKUP"] ?? "cpu"),
        mode == .adaptive || lookup == .cpu
    else { throw Failure.usage }
    let directory = URL(fileURLWithPath: args[1])
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    guard ["qwen4_moe", "qwen4_moe_text"].contains(config.modelType) else {
        throw Failure.unsupportedCheckpoint
    }
    let ngram = env["QWEN4_BENCH_NGRAM"] ?? "file"
    let storage: Qwen4NGramPolicy
    switch ngram {
    case "file":
        guard let plan = try Qwen4NGramPlan.prepare(in: directory) else {
            throw Failure.unsupportedCheckpoint
        }
        storage = .fileBacked(plan)
    case "resident": storage = .resident
    default: throw Failure.usage
    }
    let prompt = try JSONDecoder().decode(
        [Int].self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    guard !prompt.isEmpty, prompt.allSatisfy({ (0 ..< config.text.vocabularySize).contains($0) })
    else { throw Failure.invalidPrompt }

    if let value = env["QWEN4_BENCH_MLX_CACHE_MIB"] {
        guard let mib = Int(value), (0 ... 65536).contains(mib) else { throw Failure.usage }
        Memory.cacheLimit = mib << 20
    }
    let retention = try flag(env["QWEN4_BENCH_RETAIN_PREFILL"], default: true)
    let start = now()
    let pages: Qwen4ExpertPages?
    let decode: Qwen4ExpertPages.DecodeMode?
    switch mode {
    case .streamed: decode = .mapped
    case .staged: decode = .staged
    case .persistent: decode = .persistent
    case .adaptive:
        let value = env["QWEN4_BENCH_EXPERT_CACHE_MIB"] ?? "2160"
        guard let mib = Int(value), (0 ... (Qwen4ExpertPlan.maximumCacheBytes >> 20)).contains(mib)
        else { throw Failure.usage }
        decode = .adaptive(budget: mib << 20)
    default: decode = nil
    }
    // Run the production planner for matched CPU and automatic comparisons.
    if case .adaptive(let budget) = decode, retention, ngram == "file",
        lookup == .cpu || lookup == .automatic
    {
        var plan = try Qwen4ExpertPlan.prepare(in: directory, cacheBytes: budget)
        plan.allowsGPUExpertLookup = lookup == .automatic
        let resolved = ModelConfiguration(directory: directory).resolved(
            modelDirectory: directory, tokenizerDirectory: directory)
        pages = try plan.open(resolved, data: data)
    } else if let decode {
        guard let quantization = base.perLayerQuantization else {
            throw Failure.unsupportedCheckpoint
        }
        pages = try Qwen4ExpertPages(
            directory: directory, configuration: config, quantization: quantization,
            decode: decode, retainPrefill: retention, lookup: lookup)
    } else {
        pages = nil
    }
    let model = Qwen4ExpModel(config, pages: pages)
    try loadWeights(
        modelDirectory: directory, model: model,
        perLayerQuantization: base.perLayerQuantization, qwen4NGramPolicy: storage)
    model.train(false)
    let draft = try Draft(environment: env, mode: mode, limit: limit, step: step)
    var routes = [Routes]()
    if mode != .resident && pages == nil {
        model.qwen4Backbone.observeExpertRoutes { layer, selected in
            if mode == .eager { return }
            if mode == .sync {
                _ = selected.asArray(Int32.self)
            } else {
                routes.append(Routes(layer: layer, ids: selected.asArray(Int32.self)))
            }
        }
    }
    let loaded = now()
    var records = [[String: Any]]()
    for index in 0 ..< repeats {
        var result = try measure(
            model: model, pages: pages, draft: draft, prompt: prompt, step: step, limit: limit)
        result["requestIndex"] = index
        result["mode"] = mode.rawValue
        result["step"] = step
        result["input"] = prompt.count
        result["output"] = limit
        result["layers"] = config.text.hiddenLayers
        result["experts"] = config.text.numExperts
        result["topK"] = config.text.numExpertsPerTok
        // Production model preparation includes full-bank priming in loadWeights.
        result["loadSeconds"] = index == 0 ? loaded - start : 0.0
        result["primeSeconds"] = 0.0
        result["retainPrefill"] = retention
        result["lookup"] = lookup.rawValue
        result["ngram"] = ngram
        if mode == .trace {
            result["routes"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(routes))
        }
        records.append(result)
    }
    let payload: Any = repeats == 1 ? records[0] as Any : records as Any
    let output = try JSONSerialization.data(withJSONObject: payload, options: .sortedKeys)
    FileHandle.standardOutput.write(output + Data([10]))
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("Qwen4ExpertBench: \(error)\n".utf8))
    exit(1)
}
