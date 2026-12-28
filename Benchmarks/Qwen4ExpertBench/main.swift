// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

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

private func run() throws {
    let args = CommandLine.arguments
    guard args.count == 6, let mode = Mode(rawValue: args[2]),
        let step = Int(args[3]), step > 0, step <= 16_384,
        let limit = Int(args[4]), (2 ... 4096).contains(limit)
    else { throw Failure.usage }
    let directory = URL(fileURLWithPath: args[1])
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    guard ["qwen4_moe", "qwen4_moe_text"].contains(config.modelType),
        let plan = try Qwen4NGramPlan.prepare(in: directory)
    else { throw Failure.unsupportedCheckpoint }
    let prompt = try JSONDecoder().decode(
        [Int].self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    guard !prompt.isEmpty, prompt.allSatisfy({ (0 ..< config.text.vocabularySize).contains($0) })
    else { throw Failure.invalidPrompt }

    if let value = ProcessInfo.processInfo.environment["QWEN4_BENCH_MLX_CACHE_MIB"] {
        guard let mib = Int(value), (0 ... 65536).contains(mib) else { throw Failure.usage }
        Memory.cacheLimit = mib << 20
    }
    let retention = ProcessInfo.processInfo.environment["QWEN4_BENCH_RETAIN_PREFILL"] ?? "1"
    guard retention == "0" || retention == "1" else { throw Failure.usage }
    let start = now()
    let pages: Qwen4ExpertPages?
    let decode: Qwen4ExpertPages.DecodeMode?
    switch mode {
    case .streamed: decode = .mapped
    case .staged: decode = .staged
    case .persistent: decode = .persistent
    case .adaptive:
        let value = ProcessInfo.processInfo.environment["QWEN4_BENCH_EXPERT_CACHE_MIB"] ?? "2160"
        guard let mib = Int(value), mib >= 0, mib << 20 <= Qwen4ExpertPlan.maximumCacheBytes else {
            throw Failure.usage
        }
        decode = .adaptive(budget: mib << 20)
    default: decode = nil
    }
    if let decode {
        guard let quantization = base.perLayerQuantization else {
            throw Failure.unsupportedCheckpoint
        }
        pages = try Qwen4ExpertPages(
            directory: directory, configuration: config, quantization: quantization,
            decode: decode, retainPrefill: retention == "1")
    } else {
        pages = nil
    }
    let model = Qwen4ExpModel(config, pages: pages)
    try loadWeights(
        modelDirectory: directory, model: model,
        perLayerQuantization: base.perLayerQuantization, qwen4NGramPolicy: .fileBacked(plan))
    model.train(false)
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
    var batch = BatchTokenIterator(
        model: model, maxTokens: limit, prefill: .init(stepSize: step))
    let request = now()
    _ = batch.insert(prompt: prompt)
    var first = 0.0
    var tokens = [Int]()
    var marks = [Double]()
    while let events = try batch.next() {
        for event in events {
            switch event {
            case .token(_, let token):
                if tokens.isEmpty { first = now() }
                tokens.append(token)
                if tokens.count % 128 == 0 { marks.append(now()) }
            case .failed(_, let error): throw error
            default: break
            }
        }
    }
    batch.synchronizeGeneration()
    let end = now()
    guard tokens.count == limit else { throw Failure.incompleteGeneration }
    let hash = SHA256.hash(data: try JSONEncoder().encode(tokens))
    var result: [String: Any] = [
        "mode": mode.rawValue, "step": step, "input": prompt.count, "output": tokens.count,
        "layers": config.text.hiddenLayers, "experts": config.text.numExperts,
        "topK": config.text.numExpertsPerTok,
        "loadSeconds": loaded - start, "ttft": first - request,
        "retainPrefill": retention == "1", "requestSeconds": end - request,
        "decodeTPS": Double(limit - 1) / (end - first),
        // Speed of each full block of 128 tokens. The first blocks include filling the cache.
        "blockTPS": zip([first] + marks, marks).enumerated().map { i, t in
            Double(i == 0 ? 127 : 128) / (t.1 - t.0)
        },
        "peakMLXBytes": Memory.peakMemory, "endCacheBytes": Memory.cacheMemory,
        "tokenSHA256": hash.map { String(format: "%02x", $0) }.joined(),
    ]
    if let stats = pages?.cacheStatistics {
        result["expertCache"] = stats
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
    FileHandle.standardError.write(Data("Qwen4ExpertBench: \(error)\n".utf8))
    exit(1)
}
