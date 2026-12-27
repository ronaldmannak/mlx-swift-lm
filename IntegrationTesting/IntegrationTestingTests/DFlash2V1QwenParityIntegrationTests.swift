// Copyright © 2026 Apple Inc.

import Foundation
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
import Tokenizers

// Use both pinned snapshots locally. A cold integration run must not download them.
private let requireSnapshots =
    ProcessInfo.processInfo.environment["MLX_TEST_QWEN35_DFLASH_V1"] == "1"
private let targetDirectory = hfSnapshotDir(
    modelId: "mlx-community/Qwen3.5-4B-bf16",
    revision: "491fdc7c087ba7fb48adcb1253f8e76d011db783")
private let drafterDirectory = hfSnapshotDir(
    modelId: "z-lab/Qwen3.5-4B-DFlash",
    revision: "1905b5a05f974e82798be3ea0fd6baf2e4805a1c")

private struct LoadedPair {
    let target: ModelContext
    let drafter: any DFlash2DrafterModel
}

private func loadPair() async throws -> LoadedPair {
    let targetURL = try #require(targetDirectory)
    let drafterURL = try #require(drafterDirectory)
    let loader = #huggingFaceTokenizerLoader()
    return try await TestModelManager.shared.load(
        "dflash-v1:\(targetURL.path)+\(drafterURL.path)"
    ) {
        let target = try await LLMModelFactory.shared.load(from: targetURL, using: loader)
        await DFlash2Registration.register()
        let drafter = try await DFlash2DrafterModelFactory.shared.load(
            from: drafterURL, using: loader)
        return LoadedPair(target: target, drafter: drafter.model)
    }
}

private let prompts: [(name: String, text: String)] = [
    ("math", "Compute 23 * 47 step by step, then check the result by dividing it by 47."),
    (
        "code",
        "Write a Swift function that returns the n-th Fibonacci number iteratively, "
            + "with a short doc comment."
    ),
    ("chat", "Why is the sky blue? Explain briefly."),
]

private let blockSizes = [4, 5, 8, 16]

private func decode(_ iterator: inout some TokenIteratorProtocol) -> [Int] {
    var tokens: [Int] = []
    while let token = iterator.next() {
        tokens.append(token)
    }
    return tokens
}

/// Score the first disagreement after replaying the shared prefix in a fresh cache.
private func nearTie(
    target: any DFlash2TargetModel, prompt: MLXArray, prefix: [Int], plain: Int,
    speculative: Int
) throws -> (gap: Float, plainRank: Int, draftRank: Int) {
    let tokens = concatenated([prompt.asType(.int32), MLXArray(prefix.map { Int32($0) })])
        .expandedDimensions(axis: 0)
    let cache = try target.newCache(parameters: nil)
    let logits = target.dflash2Prefill(tokens, cache: cache, captureLayers: []).logits
    let logProbs = logSoftmax(logits[0, -1, 0...].asType(.float32), axis: -1)
    let gap = (logProbs[plain] - logProbs[speculative]).item(Float.self)
    func rank(_ token: Int) -> Int {
        (logProbs .> logProbs[token]).sum().item(Int.self)
    }
    return (gap, rank(plain), rank(speculative))
}

extension ModelLoadingSuite {
    @Suite(
        .serialized,
        .enabled(if: requireSnapshots || (targetDirectory != nil && drafterDirectory != nil)))
    struct DFlash2V1QwenParityIntegrationTests {}
}

extension ModelLoadingSuite.DFlash2V1QwenParityIntegrationTests {

    /// Every tensor of the checkpoint is a parameter of the loaded drafter.
    @Test
    func drafterLoadsEveryTensor() async throws {
        let pair = try await loadPair()
        let drafter = try #require(pair.drafter as? DFlash2DraftModel)
        #expect(drafter.config.isDFlash2 == false)
        #expect(drafter.blockSize == 16)
        #expect(drafter.maskTokenId == 248077)
        #expect(drafter.targetLayerIds == [1, 5, 9, 13, 17, 21, 25, 29])
        #expect(drafter.contextWindow == .max)

        let directory = try #require(drafterDirectory)
        let checkpoint = try loadArrays(url: directory.appendingPathComponent("model.safetensors"))
        let parameters = Dictionary(uniqueKeysWithValues: drafter.parameters().flattened())
        #expect(Set(checkpoint.keys) == Set(parameters.keys))
        #expect(checkpoint.count == 69)
        for (name, value) in checkpoint {
            let parameter = try #require(parameters[name])
            #expect(parameter.shape == value.shape, Comment(rawValue: name))
            #expect(parameter.dtype == value.dtype, Comment(rawValue: name))
            #expect(arrayEqual(parameter, value).item(Bool.self), Comment(rawValue: name))
        }
    }

    /// Every emitted token must match. Only the first mismatch has a shared
    /// history on which the two choices can be scored together.
    @Test(arguments: prompts)
    func greedyParityWithPlainDecoding(prompt: (name: String, text: String)) async throws {
        let pair = try await loadPair()
        let target = try #require(pair.target.model as? DFlash2TargetModel)
        let parameters = GenerateParameters(maxTokens: 128, temperature: 0)
        let input = try await pair.target.processor.prepare(
            input: UserInput(chat: [.user(prompt.text)]))

        var plain = try TokenIterator(
            input: input, model: pair.target.model, parameters: parameters)
        let expected = decode(&plain)
        try #require(expected.count == 128)

        for blockSize in blockSizes {
            var speculative = try DFlash2SpeculativeTokenIterator(
                input: input, mainModel: pair.target.model, drafter: pair.drafter,
                parameters: parameters, blockSize: blockSize)
            let produced = decode(&speculative)
            speculative.finalizeGeneration()

            let telemetry = try #require(speculative.speculativeDecodingTelemetry)
            let rounds = telemetry.roundCount
            let accepted = telemetry.acceptedDraftTokenCount
            try #require(rounds > 0)
            let meanAcceptance = Double(accepted + rounds) / Double(rounds)
            print(
                "DFlash v1 \(prompt.name) block \(blockSize): \(produced.count) tokens in "
                    + "\(rounds) rounds, \(accepted)/\(telemetry.draftTokenCount) drafts "
                    + "accepted, mean acceptance length "
                    + String(format: "%.2f", meanAcceptance))
            try #require(produced.count == expected.count, "\(prompt.name) block \(blockSize)")
            #expect(accepted > 0, "\(prompt.name) block \(blockSize) accepted no draft")
            if prompt.name == "math" {
                #expect(meanAcceptance >= 2.0, "math block \(blockSize)")
            }

            guard let index = expected.indices.first(where: { expected[$0] != produced[$0] }) else {
                continue
            }
            Issue.record(
                "Greedy DFlash v1 \(prompt.name) block \(blockSize) differs at token \(index)")
            // Keep rank and gap diagnostics even when the logits nearly tie.
            let tie = try nearTie(
                target: target, prompt: input.text.tokens, prefix: Array(expected.prefix(index)),
                plain: expected[index], speculative: produced[index])
            print(
                "DFlash v1 \(prompt.name) block \(blockSize): first divergence at token "
                    + "\(index), plain \(expected[index]) vs DFlash \(produced[index]), "
                    + "log-probability gap \(tie.gap), ranks \(tie.plainRank) and \(tie.draftRank)")
            #expect(tie.plainRank <= 1 && tie.draftRank <= 1, "\(prompt.name) block \(blockSize)")
            #expect(abs(tie.gap) < 0.5, "\(prompt.name) block \(blockSize): gap \(tie.gap)")
        }
    }
}
