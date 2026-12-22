// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

@main
struct MuseVerificationBench {
    struct Result: Encodable {
        let repetition: Int
        let mode: String
        let promptTokens: Int
        let ids: [Int]
        let firstMismatch: Int?
        let rounds: Int
        let accepted: Int
        let proposed: Int
        let firstTokenSeconds: Double
        let decodeTokensPerSecond: Double
        let thermalState: Int
        let copyRounds: Int
        let copyAccepted: Int
        let plainSteps: Int
    }

    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 6, let count = Int(args[4]), count >= 3,
            let repeats = Int(args[5]), repeats > 0
        else {
            throw ModelFactoryError.invalidConfiguration(
                "MuseVerificationBench TARGET ASSISTANT PROMPT.json TOKENS REPEATS")
        }
        let directory = URL(fileURLWithPath: args[1])
        let assistant = URL(fileURLWithPath: args[2])
        let decoder = JSONDecoder()
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try decoder.decode(MuseGlimmerConfiguration.self, from: data)
        let base = try decoder.decode(BaseConfiguration.self, from: data)
        let prompt = try decoder.decode(
            [Int32].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        guard !prompt.isEmpty, prompt.allSatisfy({ $0 >= 0 && Int($0) < config.vocabularySize })
        else { throw ModelFactoryError.invalidConfiguration("Expected valid Muse text IDs") }
        let input = LMInput(tokens: MLXArray(prompt))
        Memory.cacheLimit = 512 << 20
        let target = MuseGlimmer(config)
        try await loadWeights(
            modelDirectory: directory, model: target,
            perLayerQuantization: base.perLayerQuantization)
        target.train(false)
        let draft = try MuseGlimmerDFlashDraftModel(
            configuration: Data(contentsOf: assistant.appendingPathComponent("config.json")))
        try await loadWeights(modelDirectory: assistant, model: draft, perLayerQuantization: nil)
        draft.train(false)
        try draft.validateCompatibility(with: target)
        guard let maximum = draft.maximumBlockSize, maximum >= 2 else {
            throw ModelFactoryError.invalidConfiguration("Missing assistant block width")
        }

        let edits = ProcessInfo.processInfo.environment["MUSE_BENCH_SAMPLED_EDITS"] == "1"
        let modes =
            edits
            ? ["edit-fixed", "edit-adaptive"]
            : ["ordinary"] + [2, 4, 8, 16].filter { $0 <= maximum }.map(String.init)
                + ["adaptive"]
        var reference = [Int]()
        let clock = ProcessInfo.processInfo
        for repetition in 0 ... repeats {
            for mode in repetition.isMultiple(of: 2) ? modes : Array(modes.reversed()) {
                var ids = [Int]()
                var rounds = 0
                var accepted = 0
                var proposed = 0
                var copyRounds = 0
                var copyAccepted = 0
                var plainSteps = 0
                var parameters = GenerateParameters(
                    maxTokens: count, temperature: edits ? 0.7 : 0, topP: edits ? 0.9 : 1)
                parameters.usePromptLookup = edits
                Stream.gpu.synchronize()
                let start = clock.systemUptime
                var first = start
                var end = start
                func consume<I: TokenIteratorProtocol>(_ iterator: inout I) {
                    while ids.count < count, let token = iterator.next() {
                        ids.append(token)
                        if ids.count == 1 { first = clock.systemUptime }
                    }
                    Stream.gpu.synchronize()
                    end = clock.systemUptime
                }
                if mode == "ordinary" {
                    var iterator = try TokenIterator(
                        input: input, model: target, parameters: parameters)
                    consume(&iterator)
                } else {
                    let width = edits ? min(maximum, 8) : (Int(mode) ?? maximum)
                    parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: width))
                    var iterator = try MTPSpeculativeTokenIterator(
                        input: input, mainModel: target, drafter: draft, parameters: parameters,
                        blockSize: width,
                        blockSizing: mode.hasSuffix("adaptive") ? .adaptive : .fixed)
                    consume(&iterator)
                    rounds = iterator.speculativeDecodingTelemetry?.roundCount ?? 0
                    copyRounds = iterator.promptLookupRounds
                    copyAccepted = iterator.promptLookupAccepted
                    plainSteps =
                        (iterator.speculativeDecodingTelemetry?.targetModelCallCount ?? 0) - rounds
                    accepted = iterator.acceptedCount
                    proposed = iterator.proposedCount
                    guard iterator.passthroughReason == nil, rounds > 0, proposed > 0 else {
                        throw ModelFactoryError.invalidConfiguration(
                            iterator.passthroughReason ?? "No proposals for \(mode)")
                    }
                }
                guard ids.count == count, end > first else {
                    throw ModelFactoryError.invalidConfiguration("Incomplete run for \(mode)")
                }
                if reference.isEmpty { reference = ids }
                let mismatch = edits ? nil : ids.indices.first { reference[$0] != ids[$0] }
                let row = Result(
                    repetition: repetition, mode: mode, promptTokens: prompt.count,
                    ids: ids, firstMismatch: mismatch, rounds: rounds, accepted: accepted,
                    proposed: proposed, firstTokenSeconds: first - start,
                    decodeTokensPerSecond: Double(count - 1) / (end - first),
                    thermalState: clock.thermalState.rawValue, copyRounds: copyRounds,
                    copyAccepted: copyAccepted, plainSteps: plainSteps)
                print(String(decoding: try JSONEncoder().encode(row), as: UTF8.self))
            }
        }
    }
}
