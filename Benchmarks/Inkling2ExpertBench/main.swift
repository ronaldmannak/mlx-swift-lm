// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private enum Mode: String {
    case resident, eager, sync, trace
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
    let config = try JSONDecoder().decode(Inkling2Configuration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    guard config.modelType == "inkling2_loop", config.text.loop != nil,
        let quantization = base.perLayerQuantization
    else { throw Failure.unsupportedCheckpoint }
    let prompt = try JSONDecoder().decode(
        [Int].self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    guard !prompt.isEmpty,
        prompt.allSatisfy({ (0 ..< config.text.unpaddedVocabularySize).contains($0) })
    else { throw Failure.invalidPrompt }

    let start = now()
    let model = Inkling2Model(config)
    try loadWeights(modelDirectory: directory, model: model, perLayerQuantization: quantization)
    model.train(false)
    var routes = [Routes]()
    if mode != .resident {
        model.model.languageModel.observeExpertRoutes { layer, selected in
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
    while let events = try batch.next() {
        for event in events {
            switch event {
            case .token(_, let token):
                if tokens.isEmpty { first = now() }
                tokens.append(token)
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
        "layers": config.text.hiddenLayers, "visits": model.model.languageModel.layerVisits,
        "experts": config.text.routedExperts,
        "topK": config.text.expertsPerToken,
        "loadSeconds": loaded - start, "ttft": first - request,
        "decodeTPS": Double(limit - 1) / (end - first),
        "peakMLXBytes": Memory.peakMemory, "endCacheBytes": Memory.cacheMemory,
        "tokenSHA256": hash.map { String(format: "%02x", $0) }.joined(),
    ]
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
