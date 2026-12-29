// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

#if os(macOS)
import Darwin

private func diskBytes() -> UInt64? {
    var usage = rusage_info_v2()
    let rc = withUnsafeMutablePointer(to: &usage) { p in
        p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
            proc_pid_rusage(getpid(), RUSAGE_INFO_V2, $0)
        }
    }
    return rc == 0 ? usage.ri_diskio_bytesread : nil
}
#else
private func diskBytes() -> UInt64? { nil }
#endif

private enum Mode: String {
    case resident, eager, sync, trace, stream, verify, multi
}
private enum Failure: Error {
    case usage, invalidPrompt, unsupportedCheckpoint, incompleteGeneration
}

private struct Routes: Encodable {
    let layer: Int
    let ids: [Int32]
}

private func now() -> Double { ProcessInfo.processInfo.systemUptime }

/// All requests arrive together. Admit one at a time up to a fixed cap so
/// the same workload can exercise different decode widths and refills.
private struct MultiTrial {
    private struct Workload: Decodable {
        let prompts: [[Int]]
        let limits: [Int]
    }

    let prompts: [[Int]]
    let limits: [Int]
    let cacheMiB: Int
    let maxWidth: Int
    let timed = ProcessInfo.processInfo.environment["INKLING_MULTI_PARITY"] != "1"

    init(data: Data, limit: Int, cache: String, width: String) throws {
        let decoder = JSONDecoder()
        if let rows = try? decoder.decode([[Int]].self, from: data) {
            prompts = rows
            limits = Array(repeating: limit, count: rows.count)
        } else {
            let workload = try decoder.decode(Workload.self, from: data)
            prompts = workload.prompts
            limits = workload.limits
        }
        guard !prompts.isEmpty, Set(prompts).count == prompts.count,
            limits.count == prompts.count, limits.allSatisfy({ (2 ... limit).contains($0) })
        else { throw Failure.invalidPrompt }
        guard let cacheMiB = Int(cache), let maxWidth = Int(width),
            (1 ... 16).contains(maxWidth)
        else { throw Failure.usage }
        self.cacheMiB = cacheMiB
        self.maxWidth = maxWidth
    }

    func measure(
        _ model: Inkling2Model, pages: Inkling2ExpertPages?, step: Int,
        loadSeconds: Double, loadedBytes: Int
    ) throws {
        var batch = BatchTokenIterator(
            model: model, prefill: .init(stepSize: step),
            cacheEvaluationPolicy: .attentionDependencies)
        defer { batch.synchronizeGeneration() }
        var tokens = Array(repeating: [Int](), count: prompts.count)
        var admission = Array(repeating: 0.0, count: prompts.count)
        var first = admission
        var completion = admission
        var active = [Int: Int]()
        var next = 0
        var histogram = [String: Int]()
        var peakWidth = 0
        var steadyTokens = 0
        var steadySeconds = 0.0
        let initialDisk = timed ? diskBytes() : nil
        let start = timed ? now() : 0
        while true {
            if next < prompts.count, active.count < maxWidth, batch.pendingIDs.isEmpty {
                if timed { admission[next] = now() - start }
                let id = batch.insert(prompt: prompts[next], maxTokens: limits[next])
                active[id] = next
                next += 1
            }
            var steady = batch.pendingIDs.isEmpty
            let before = timed ? now() : 0
            guard let events = try batch.next() else { break }
            let returned = timed ? now() : 0
            var width = 0
            for event in events {
                guard let row = active[event.id] else { throw Failure.incompleteGeneration }
                switch event {
                case .prefill:
                    steady = false
                case .token(_, let token):
                    if tokens[row].isEmpty {
                        first[row] = returned - start
                        steady = false
                    }
                    tokens[row].append(token)
                    width += 1
                case .finished:
                    steady = false
                    completion[row] = returned - start
                    active.removeValue(forKey: event.id)
                case .failed(_, let error): throw error
                }
            }
            if width > 0 {
                histogram[String(width), default: 0] += 1
                peakWidth = max(peakWidth, width)
            }
            // Mixed prefill, startup, departures and the draining tail all count
            // towards wall time. Only uninterrupted full batches count here.
            if steady, width == maxWidth {
                steadyTokens += width
                steadySeconds += returned - before
            }
        }
        batch.synchronizeGeneration()
        let wall = timed ? now() - start : 0
        let finalDisk = timed ? diskBytes() : nil
        guard active.isEmpty, tokens.map(\.count) == limits else {
            throw Failure.incompleteGeneration
        }
        let hashes = try tokens.map { row in
            SHA256.hash(data: try JSONEncoder().encode(row)).map { String(format: "%02x", $0) }
                .joined()
        }
        var result: [String: Any] = [
            "mode": "multi", "readMode": pages == nil ? "resident" : "positional",
            "step": step, "cacheMiB": cacheMiB, "maxWidth": maxWidth, "users": prompts.count,
            "promptTokens": prompts.map(\.count), "outputTokens": limits, "tokenSHA256": hashes,
            "peakWidth": peakWidth, "stepsByWidth": histogram, "steadyTokens": steadyTokens,
            "peakMLXBytes": Memory.peakMemory, "mlxCacheLimit": Memory.cacheLimit,
            "loadedMLXBytes": loadedBytes, "endMLXBytes": Memory.activeMemory,
        ]
        if let pages { result["reader"] = pages.statistics }
        if timed {
            result["loadSeconds"] = loadSeconds
            result["admissionSeconds"] = admission
            result["ttftSeconds"] = first
            result["completionSeconds"] = completion
            result["wallSeconds"] = wall
            result["aggregateTPS"] = Double(limits.reduce(0, +)) / wall
            result["steadySeconds"] = steadySeconds
            if steadySeconds > 0 { result["decodeTPS"] = Double(steadyTokens) / steadySeconds }
            if let initialDisk, let finalDisk, finalDisk >= initialDisk {
                result["diskBytes"] = finalDisk - initialDisk
            }
        }
        let output = try JSONSerialization.data(withJSONObject: result, options: .sortedKeys)
        FileHandle.standardOutput.write(output + Data([10]))
    }
}

private func run() throws {
    let args = CommandLine.arguments
    guard args.count >= 6, let mode = Mode(rawValue: args[2]),
        args.count == (mode == .multi ? 8 : mode == .stream ? 7 : 6),
        let ceiling = Int(args[3]), ceiling > 0, ceiling <= 16_384,
        let limit = Int(args[4]), (2 ... 4096).contains(limit)
    else { throw Failure.usage }
    let directory = URL(fileURLWithPath: args[1])
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(Inkling2Configuration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    guard config.modelType == "inkling2_loop", config.text.loop != nil,
        let quantization = base.perLayerQuantization
    else { throw Failure.unsupportedCheckpoint }
    let input = try Data(contentsOf: URL(fileURLWithPath: args[5]))
    let multi =
        mode == .multi
        ? try MultiTrial(data: input, limit: limit, cache: args[6], width: args[7]) : nil
    let prompts = try multi?.prompts ?? [JSONDecoder().decode([Int].self, from: input)]
    guard let prompt = prompts.max(by: { $0.count < $1.count }),
        prompts.allSatisfy({ row in
            !row.isEmpty
                && row.allSatisfy { (0 ..< config.text.unpaddedVocabularySize).contains($0) }
        })
    else { throw Failure.invalidPrompt }

    if let value = ProcessInfo.processInfo.environment["INKLING_BENCH_MLX_CACHE_MIB"] {
        guard let mib = Int(value), (0 ... 65536).contains(mib) else { throw Failure.usage }
        Memory.cacheLimit = mib << 20
    }
    let timed = multi?.timed ?? true
    let start = timed ? now() : 0
    let pages: Inkling2ExpertPages?
    let io =
        mode == .multi
        ? "positional" : ProcessInfo.processInfo.environment["INKLING_BENCH_IO"] ?? "mapped"
    if mode == .stream || (multi?.cacheMiB ?? 0) != 0 {
        guard let readMode = Inkling2ExpertPages.ReadMode(rawValue: io) else { throw Failure.usage }
        guard let mib = Int(args[6]),
            (27 ... Inkling2ExpertPlan.maximumCacheBytes >> 20).contains(mib)
        else { throw Failure.usage }
        pages = try Inkling2ExpertPages(
            directory: directory, configuration: config,
            quantization: quantization, cacheBytes: mib << 20, readMode: readMode)
    } else {
        pages = nil
    }
    let model = Inkling2Model(config, pages: pages)
    try loadWeights(modelDirectory: directory, model: model, perLayerQuantization: quantization)
    model.train(false)
    if mode == .verify {
        return try verifyInkling(
            model, directory: directory, config: data, prompt: prompt, count: limit,
            repeats: ceiling)
    }
    var routes = [Routes]()
    if mode != .resident && mode != .stream && mode != .multi {
        model.model.languageModel.observeExpertRoutes { layer, selected in
            if mode == .eager { return }
            if mode == .sync {
                _ = selected.asArray(Int32.self)
            } else {
                routes.append(Routes(layer: layer, ids: selected.asArray(Int32.self)))
            }
        }
    }
    let loaded = timed ? now() : 0
    let loadedBytes = Memory.activeMemory
    var step = ceiling
    if let pages {
        let physical = Int(clamping: ProcessInfo.processInfo.physicalMemory)
        let budget = min(
            physical, GPU.maxRecommendedWorkingSetBytes() ?? physical, Memory.memoryLimit)
        let text = config.text
        let length = prompt.count + limit
        let kvPerRow = model.model.languageModel.layerVisits.reduce(0) { bytes, layer in
            let sliding = text.isSliding(layer)
            let tokens = sliding ? min(text.slidingWindow, length) : length
            let width =
                sliding ? text.slidingKVHeads * text.slidingHeadDim : text.kvHeads * text.headDim
            return bytes + 4 * tokens * width
        }
        let kv = kvPerRow * min(prompts.count, multi?.maxWidth ?? 1)
        step = try Inkling2ExpertPages.prefillStep(
            ceiling: ceiling,
            // The full grant can already be included in loadedBytes.
            available: budget - loadedBytes + pages.loadedExpertBytes - Memory.cacheMemory - kv,
            decodeBytes: pages.decodeBudget, prefillBytes: pages.prefillResidentBytes,
            scratchBytes: pages.scratchBytes)
    }
    if let multi {
        return try multi.measure(
            model, pages: pages, step: step, loadSeconds: loaded - start, loadedBytes: loadedBytes)
    }
    var batch = BatchTokenIterator(
        model: model, maxTokens: limit, prefill: .init(stepSize: step))
    let initialDisk = diskBytes()
    var firstDisk: UInt64?
    let request = now()
    _ = batch.insert(prompt: prompt)
    var first = 0.0
    var tokens = [Int]()
    var marks = [Double]()
    while let events = try batch.next() {
        for event in events {
            switch event {
            case .token(_, let token):
                if tokens.isEmpty {
                    first = now()
                    firstDisk = diskBytes()
                }
                tokens.append(token)
                if tokens.count % 128 == 0 { marks.append(now()) }
            case .failed(_, let error): throw error
            default: break
            }
        }
    }
    batch.synchronizeGeneration()
    let end = now()
    let finalDisk = diskBytes()
    guard tokens.count == limit else { throw Failure.incompleteGeneration }
    let hash = SHA256.hash(data: try JSONEncoder().encode(tokens))
    var result: [String: Any] = [
        "mode": mode.rawValue, "step": step, "input": prompt.count, "output": tokens.count,
        "layers": config.text.hiddenLayers, "visits": model.model.languageModel.layerVisits,
        "experts": config.text.routedExperts,
        "topK": config.text.expertsPerToken,
        "loadSeconds": loaded - start, "ttft": first - request,
        "decodeTPS": Double(limit - 1) / (end - first),
        // Speed of each full block of 128 tokens. The first blocks include filling the cache.
        "blockTPS": zip([first] + marks, marks).enumerated().map { i, t in
            Double(i == 0 ? 127 : 128) / (t.1 - t.0)
        },
        "peakMLXBytes": Memory.peakMemory, "endCacheBytes": Memory.cacheMemory,
        "tokenSHA256": hash.map { String(format: "%02x", $0) }.joined(),
    ]
    result["mlxCacheLimit"] = Memory.cacheLimit
    result["loadedMLXBytes"] = loadedBytes
    result["endMLXBytes"] = Memory.activeMemory
    if let pages {
        result["reader"] = pages.statistics
        result["readMode"] = io
    }
    if let initialDisk, let firstDisk, let finalDisk, initialDisk <= firstDisk,
        firstDisk <= finalDisk
    {
        result["prefillDiskBytes"] = firstDisk - initialDisk
        result["decodeDiskBytes"] = finalDisk - firstDisk
    }
    if mode == .trace {
        result["routes"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(routes))
    }
    let output = try JSONSerialization.data(withJSONObject: result, options: .sortedKeys)
    FileHandle.standardOutput.write(output + Data([10]))
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("Inkling2ExpertBench: \(error)\n".utf8))
    exit(1)
}
