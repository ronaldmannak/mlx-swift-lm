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
        step: Int?, nativeWindow: Bool, count: Int, repetition: Int, position: Int
    ) throws -> Result {
        model.benchmarkNativeWindow(nativeWindow)
        let input = LMInput(tokens: MLXArray(tokens))
        let progress = Mutex<[Int]>([])
        var parameters = GenerateParameters(maxTokens: count, temperature: 0)
        if ProcessInfo.processInfo.environment["MUSE_PREFILL_SCORES"] == "1" {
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
        ids.append(token)
        while ids.count < count, let token = iterator.next() {
            ids.append(token)
        }
        let delivered = clock.systemUptime
        Stream.gpu.synchronize()
        let end = clock.systemUptime
        let peak = Memory.peakMemory
        let boundaries = progress.withLock { $0 }
        let expected = parameters.prefill.chunkRanges(total: tokens.count).map(\.upperBound)
        guard boundaries == expected + [tokens.count], ids.count == count,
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
            firstTokenSeconds: first - start,
            decodeSeconds: end - first, drainSeconds: end - delivered, idleBytes: idle,
            peakBytes: peak,
            thermalBefore: thermal, thermalAfter: clock.thermalState.rawValue, ids: ids,
            finalLogProbabilities: scores)
    }

    static func main() async throws {
        var args = CommandLine.arguments
        let window = args.dropFirst().first == "--window"
        if window { args.remove(at: 1) }
        guard args.count >= 5, let repeats = Int(args[2]), repeats > 0,
            let count = Int(args[3]), count >= 2, Device.defaultDevice().deviceType == .gpu,
            PrefillParameters.defaultStepSize == 512
        else {
            throw ModelFactoryError.invalidConfiguration(
                "MusePrefillBench [--window] MODEL REPEATS OUTPUT_TOKENS PROMPT.json ... requires GPU and a 512-token default"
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
