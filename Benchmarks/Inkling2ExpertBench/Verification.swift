// Copyright © 2026 PicoMLX

import CryptoKit
import Foundation
import MLX
import MLXLLM
@_spi(Pico) import MLXLMCommon

/// Alternate on the same loaded checkpoint. Repetition zero warms each path.
func verifyInkling(
    _ model: Inkling2Model, directory: URL, config: Data, prompt: [Int], count: Int, repeats: Int
) throws {
    guard count >= 3, (1 ... 100).contains(repeats),
        ProcessInfo.processInfo.environment["MLX_INKLING2_DECODE_ORDER"] == "1",
        model.decodeBufferOperations != nil
    else {
        throw ModelFactoryError.invalidConfiguration("Expected ordered resident Inkling 2 decode")
    }
    let draft = Inkling2DSparkDraftModel(
        try JSONDecoder().decode(Inkling2DSparkConfiguration.self, from: config))
    try loadWeights(modelDirectory: directory, model: draft, perLayerQuantization: nil)
    draft.train(false)
    let input = LMInput(tokens: MLXArray(prompt))
    let clock = ProcessInfo.processInfo
    var reference: [Int32]?
    var modes = ["ordered", "shared"]
    var threshold: Float?
    if let raw = clock.environment["INKLING_BENCH_MIN_CONFIDENCE"] {
        guard let value = Float(raw), value > 0, value <= 1 else {
            throw ModelFactoryError.invalidConfiguration("Expected confidence in (0, 1]")
        }
        threshold = value
        modes.append("adaptive")
    }
    for repetition in 0 ... repeats {
        for mode in repetition.isMultiple(of: 2) ? modes : Array(modes.reversed()) {
            var p = GenerateParameters(maxTokens: count, temperature: 0)
            p.usePromptLookup = true
            if mode == "adaptive" { p.minimumDSparkConfidence = threshold }
            p.shareInklingVerificationHead = mode != "ordered"
            p.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 4))
            Stream.gpu.synchronize()
            let start = clock.systemUptime
            var it = try MTPSpeculativeTokenIterator(
                input: input, mainModel: model, drafter: draft, parameters: p, blockSize: 4)
            var ids = [Int32]()
            var first = start
            var rounds = [[Int]]()
            while ids.count < count {
                let (proposed, accepted, copied) = (
                    it.proposedCount, it.acceptedCount, it.promptLookupRounds
                )
                guard let token = it.next(), it.passthroughReason == nil else {
                    throw ModelFactoryError.invalidConfiguration("Incomplete Inkling verification")
                }
                if ids.isEmpty { first = clock.systemUptime }
                ids.append(Int32(token))
                if it.proposedCount > proposed {
                    rounds.append([
                        it.proposedCount - proposed, it.acceptedCount - accepted,
                        it.promptLookupRounds - copied,
                    ])
                }
            }
            it.synchronizeGeneration()
            let end = clock.systemUptime
            guard let stats = it.speculativeDecodingTelemetry,
                stats.roundCount > 0 || it.dsparkEditPlainSteps > 0
            else {
                throw ModelFactoryError.invalidConfiguration("No verified proposals")
            }
            let hash = ids.withUnsafeBytes {
                SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
            }
            let row: [String: Any] = [
                "mode": mode, "repetition": repetition, "hash": hash, "steps": ids.count,
                "first": first - start, "seconds": end - start,
                "decode": Double(count - 1) / (end - first),
                "thermal": clock.thermalState.rawValue, "rounds": rounds,
                "minimumConfidence": p.minimumDSparkConfidence ?? 0,
                "declined": it.dsparkEditPlainSteps, "shortened": it.dsparkEditShortenedRounds,
                "calls": stats.targetModelCallCount, "positions": stats.targetVerifiedTokenCount,
                "copyAccepted": it.promptLookupAccepted, "copyRounds": it.promptLookupRounds,
            ]
            FileHandle.standardOutput.write(
                try JSONSerialization.data(withJSONObject: row, options: .sortedKeys) + Data([10]))
            if let reference, reference != ids {
                throw ModelFactoryError.invalidConfiguration(
                    "Generated tokens differ from ordered verification")
            }
            reference = ids
        }
    }
}
