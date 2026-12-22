// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Synchronization

@main
struct MusePrefillBench {
    struct Result: Codable {
        let prompt: String
        let inputs: Int
        let repetition: Int
        let position: Int
        let step: Int
        let nativeWindow: Bool
        let windowCalls: Int
        let chunks: [Int]
        let started: Double
        let firstTokenSeconds: Double
        let firstAnswerSeconds: Double?
        let firstTokenPeakBytes: Int
        let decodeSeconds: Double
        let drainSeconds: Double
        let idleBytes: Int
        let peakBytes: Int
        let thermalBefore: Int
        let thermalAfter: Int
        let ids: [Int]
        let finalLogProbabilities: [String: Float]?
    }

    private static func measure(
        _ model: MuseGlimmer, prompt: String, tokens: [Int32],
        step: Int?, nativeWindow: Bool, count: Int, repetition: Int, position: Int,
        stopAtEOS: Bool = false, scores: Bool = false
    ) throws -> Result {
        model.benchmarkNativeWindow(nativeWindow)
        let input = LMInput(tokens: MLXArray(tokens))
        let progress = Mutex<[Int]>([])
        var parameters = GenerateParameters(maxTokens: count, temperature: 0)
        if scores || ProcessInfo.processInfo.environment["MUSE_PREFILL_SCORES"] == "1" {
            parameters.logProbabilities = 5
        }
        parameters.prefill.stepSize = step
        parameters.prefill.progress = { processed, _ in
            progress.withLock { $0.append(processed) }
        }
        let clock = ProcessInfo.processInfo
        var ids = [Int]()
        ids.reserveCapacity(count)
        Stream.gpu.synchronize()
        Memory.clearCache()
        let thermal = clock.thermalState.rawValue
        let idle = Memory.activeMemory
        Memory.peakMemory = 0
        let started = Date().timeIntervalSince1970
        let start = clock.systemUptime
        var iterator = try TokenIterator(input: input, model: model, parameters: parameters)
        guard let token = iterator.next() else {
            throw ModelFactoryError.invalidConfiguration("Missing first token")
        }
        let first = clock.systemUptime
        let firstPeak = Memory.peakMemory
        var answer: Double?
        ids.append(token)
        while ids.count < count, !(stopAtEOS && (ids.last == 200001 || ids.last == 200008)),
            let token = iterator.next()
        {
            // Muse renders the final recipient as " to=user<|message|>".
            if stopAtEOS, answer == nil, ids.suffix(3).elementsEqual([328, 76976, 200023]),
                token != 200001, token != 200008
            {
                answer = clock.systemUptime - start
            }
            ids.append(token)
        }
        let delivered = clock.systemUptime
        Stream.gpu.synchronize()
        let end = clock.systemUptime
        if let failure = iterator.failure { throw failure }
        let peak = Memory.peakMemory
        let boundaries = progress.withLock { $0 }
        let expected = parameters.prefill.chunkRanges(total: tokens.count).map(\.upperBound)
        let stopped = stopAtEOS && (ids.last == 200001 || ids.last == 200008)
        guard boundaries == expected + [tokens.count], stopped || ids.count == count,
            first > start, end > first
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Unexpected prefill boundaries \(boundaries) or incomplete output")
        }
        let chunks = zip(expected, [0] + expected).map { $0 - $1 }
        if nativeWindow && tokens.count - 1 > model.config.textConfiguration.slidingWindow
            && model.nativeWindowCalls == 0
        {
            throw ModelFactoryError.invalidConfiguration("Native window did not execute")
        }
        let scores = iterator.lastLogProbabilities.map {
            Dictionary(
                uniqueKeysWithValues: $0.materialize().topLogProbabilities.map {
                    (String($0.token), $0.logProbability)
                })
        }
        return Result(
            prompt: prompt, inputs: tokens.count, repetition: repetition, position: position,
            step: parameters.prefill.resolvedStepSize(), nativeWindow: nativeWindow,
            windowCalls: model.nativeWindowCalls, chunks: chunks, started: started,
            firstTokenSeconds: first - start, firstAnswerSeconds: answer,
            firstTokenPeakBytes: firstPeak,
            decodeSeconds: end - first, drainSeconds: end - delivered, idleBytes: idle,
            peakBytes: peak,
            thermalBefore: thermal, thermalAfter: clock.thermalState.rawValue, ids: ids,
            finalLogProbabilities: scores)
    }

    private struct Request: Decodable {
        let prompt: String
        let tokens: [Int32]
        let step: Int
        let nativeWindow: Bool
        let count: Int
        let repetition: Int
        let position: Int
        let stopAtEOS: Bool
        let scores: Bool
        let target: [Int32]?
    }

    private struct Comparison: Encodable {
        let prompt: String
        let inputs: Int
        let started: Double
        let thermalBefore: Int
        let thermalAfter: Int
        let stock: [Float]
        let candidate: [Float]
        let stockTop: [Int32]
        let candidateTop: [Int32]
        let kl: [Float]
    }

    // Predict the same continuation under each ceiling, even after the top choices differ.
    private static func compare(
        _ model: MuseGlimmer, request: Request, target: [Int32]
    ) throws -> Comparison {
        model.benchmarkNativeWindow(false)
        Stream.gpu.synchronize()
        Memory.clearCache()
        let clock = ProcessInfo.processInfo
        let thermal = clock.thermalState.rawValue
        let started = Date().timeIntervalSince1970
        func distribution(_ step: Int?) throws -> MLXArray {
            let cache = try model.newCache(parameters: nil)
            let prepared = try model.prepare(
                LMInput(tokens: MLXArray(request.tokens)), cache: cache, state: nil,
                prefill: PrefillParameters(stepSize: step))
            guard case .logits(let output) = prepared else {
                throw ModelFactoryError.invalidConfiguration("Expected prompt logits")
            }
            let first = output.logits[0, -1, 0...].expandedDimensions(axis: 0)
            eval(first)
            let tail = MLXArray(Array(target.dropLast())).expandedDimensions(axis: 0)
            let rest = model(tail, cache: cache)[0]
            let logits = concatenated([first, rest], axis: 0).asType(.float32)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            eval(logProbs)
            return logProbs
        }
        let stock = try distribution(nil)
        let candidate = try distribution(1024)
        let indices = MLXArray(target).expandedDimensions(axis: -1)
        func selected(_ logProbs: MLXArray) -> [Float] {
            takeAlong(logProbs, indices, axis: -1).asArray(Float.self)
        }
        func top(_ logProbs: MLXArray) -> [Int32] {
            argMax(logProbs, axis: -1).asType(.int32).asArray(Int32.self)
        }
        let kl = sum(exp(stock) * (stock - candidate), axis: -1).asArray(Float.self)
        return Comparison(
            prompt: request.prompt, inputs: request.tokens.count, started: started,
            thermalBefore: thermal, thermalAfter: clock.thermalState.rawValue,
            stock: selected(stock), candidate: selected(candidate),
            stockTop: top(stock), candidateTop: top(candidate), kl: kl)
    }

    // The controller waits for a quiet GPU before sending each JSON line.
    private static func serve(
        _ model: MuseGlimmer, decoder: JSONDecoder, encoder: JSONEncoder
    ) throws {
        try FileHandle.standardOutput.write(contentsOf: Data("ready\n".utf8))
        while let line = readLine() {
            var data = try autoreleasepool {
                let r = try decoder.decode(Request.self, from: Data(line.utf8))
                let config = model.config
                guard r.tokens.count > 1, r.count >= 2, [512, 1024, 2048, 4096].contains(r.step),
                    (r.tokens + (r.target ?? [])).allSatisfy({
                        $0 >= 0 && Int($0) < config.vocabularySize && Int($0) != config.imageTokenId
                            && Int($0) != config.videoTokenId
                    })
                else { throw ModelFactoryError.invalidConfiguration("Invalid benchmark input") }
                if let target = r.target {
                    guard target.count >= 2 else {
                        throw ModelFactoryError.invalidConfiguration("Short continuation")
                    }
                    return try encoder.encode(try compare(model, request: r, target: target))
                }
                return try encoder.encode(
                    try measure(
                        model, prompt: r.prompt, tokens: r.tokens,
                        step: r.step == 512 ? nil : r.step,
                        nativeWindow: r.nativeWindow, count: r.count, repetition: r.repetition,
                        position: r.position, stopAtEOS: r.stopAtEOS, scores: r.scores))
            }
            data.append(10)
            try FileHandle.standardOutput.write(contentsOf: data)
        }
    }

    static func main() async throws {
        var args = CommandLine.arguments
        let window = args.dropFirst().first == "--window"
        if window { args.remove(at: 1) }
        let worker = args.count == 3 && args[1] == "--worker"
        if worker { args.remove(at: 1) }
        guard worker || args.count >= 5, Device.defaultDevice().deviceType == .gpu,
            PrefillParameters.defaultStepSize == 512
        else {
            throw ModelFactoryError.invalidConfiguration(
                "MusePrefillBench --worker MODEL or MusePrefillBench [--window] MODEL REPEATS OUTPUT_TOKENS PROMPT.json ... requires GPU and a 512-token default"
            )
        }
        let directory = URL(fileURLWithPath: args[1])
        let decoder = JSONDecoder()
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try decoder.decode(MuseGlimmerConfiguration.self, from: data)
        let base = try decoder.decode(BaseConfiguration.self, from: data)
        Memory.cacheLimit = 512 << 20
        let model = MuseGlimmer(config)
        try await loadWeights(
            modelDirectory: directory, model: model,
            perLayerQuantization: base.perLayerQuantization)
        model.train(false)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if worker {
            try serve(model, decoder: decoder, encoder: encoder)
            return
        }
        guard let repeats = Int(args[2]), repeats > 0, let count = Int(args[3]), count >= 2 else {
            throw ModelFactoryError.invalidConfiguration("Invalid repetition or output count")
        }
        // Across four runs every setting occupies each position and follows every other once.
        let steps: [Int?] = window ? [2048, 4096, 2048, 4096] : [nil, 1024, 2048, 4096]
        for path in args.dropFirst(4) {
            let url = URL(fileURLWithPath: path)
            let tokens = try decoder.decode([Int32].self, from: Data(contentsOf: url))
            guard tokens.count > 1,
                tokens.allSatisfy({
                    $0 >= 0 && Int($0) < config.vocabularySize && Int($0) != config.imageTokenId
                        && Int($0) != config.videoTokenId
                })
            else { throw ModelFactoryError.invalidConfiguration("Expected Muse text IDs") }
            for repetition in 0 ... repeats {
                let order =
                    repetition == 0
                    ? [0, 1, 2, 3]
                    : [0, 1, 3, 2].map {
                        ($0 + repetition - 1) % steps.count
                    }
                for (position, index) in order.enumerated() {
                    let result = try autoreleasepool {
                        try measure(
                            model, prompt: url.lastPathComponent, tokens: tokens,
                            step: steps[index], nativeWindow: window && index >= 2,
                            count: count, repetition: repetition, position: position)
                    }
                    var line = try encoder.encode(result)
                    line.append(10)
                    try FileHandle.standardOutput.write(contentsOf: line)
                }
            }
        }
    }
}
