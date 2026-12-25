// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
@_spi(Pico) import MLXLLM
@_spi(Pico) import MLXLMCommon
import MLXVLM

// Times coding-agent turns with and without copying from the prompt. See README.md.

private struct Prompt: Decodable {
    let name: String
    let tokens: [Int]
    let maxTokens: Int
    let stop: [Int]
}

private struct Run: Encodable {
    let turn: String
    let mode: String
    let repetition: Int
    let promptTokens: Int
    /// From an unprocessed prompt to the last token, and the part before the first token.
    let totalSeconds: Double
    let firstTokenSeconds: Double
    let peakBytes: Int
    let proposed: Int
    let accepted: Int
    /// The accepted tokens that came from the prompt instead of a draft model.
    let copied: Int
    let ids: [Int]
    let thermal: Int
}

private struct Report: Encodable {
    var model = ""
    var targetSeconds = 0.0
    var targetBytes = 0
    var draftSeconds = 0.0
    var draftBytes = 0
    var runs = [Run]()
}

private struct Usage: Error {}

private func now() -> Double { ProcessInfo.processInfo.systemUptime }

/// One way to answer a turn: its name and a fresh iterator for a prompt.
private typealias Mode = (
    name: String, make: ([Int], GenerateParameters) throws -> any TokenIteratorProtocol
)

private func ordinary(_ model: any LanguageModel) -> Mode {
    ("ordinary", { try TokenIterator(input: input($0), model: model, parameters: $1) })
}

private func input(_ tokens: [Int]) -> LMInput {
    LMInput(tokens: MLXArray(tokens.map { Int32($0) }))
}

private func counts(
    _ iterator: any TokenIteratorProtocol
) -> (proposed: Int, accepted: Int, copied: Int) {
    if let nano = iterator as? NemoChonkRow {
        return (
            nano.iterator.proposed, nano.iterator.accepted, nano.iterator.promptLookupAccepted
        )
    }
    let telemetry = iterator.speculativeDecodingTelemetry
    let accepted = telemetry?.acceptedDraftTokenCount ?? 0
    // Without a draft model, every accepted token is a copy.
    let copied =
        iterator is PromptCopyTokenIterator
        ? accepted : (iterator as? MTPSpeculativeTokenIterator)?.promptLookupAccepted ?? 0
    return (telemetry?.draftTokenCount ?? 0, accepted, copied)
}

/// NemoChonk's own iterator returns a batch of rows.
private struct NemoChonkRow: TokenIteratorProtocol {
    let iterator: NemoChonkMTPGreedyIterator
    let maxTokens: Int?
    let promptPrefillTime: TimeInterval = 0
    private(set) var tokenCount = 0

    mutating func next() -> Int? {
        guard tokenCount < (maxTokens ?? .max), let token = iterator.next()?.first else {
            return nil
        }
        tokenCount += 1
        return token
    }
    mutating func discardGeneratedToken() { tokenCount = Swift.max(0, tokenCount - 1) }
}

private func bench() async throws {
    let args = CommandLine.arguments
    guard args.count == 7, let repeats = Int(args[5]), repeats > 0 else {
        print(
            "VerifiedEditBench qwen4|inkling2|nano|flash|glimmer MODEL DRAFT|- PROMPTS REPEATS OUT")
        throw Usage()
    }
    setvbuf(stdout, nil, _IOLBF, 0)
    let family = args[1]
    let directory = URL(fileURLWithPath: args[2])
    let draftDirectory = args[3] == "-" ? nil : URL(fileURLWithPath: args[3])
    let prompts = try JSONDecoder().decode(
        [Prompt].self, from: Data(contentsOf: URL(fileURLWithPath: args[4])))
    guard let first = prompts.first else { throw Usage() }
    Memory.cacheLimit = 2 << 30

    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    func config(_ directory: URL) throws -> (data: Data, base: BaseConfiguration) {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        return (data, try decoder.decode(BaseConfiguration.self, from: data))
    }
    let (data, base) = try config(directory)
    var report = Report()
    report.model = directory.lastPathComponent
    var start = now()
    let model: any LanguageModel
    // Flash doesn't fit in memory. PicoCore's grant on a 128 GB Mac is about this large.
    let expertCacheBytes = family == "flash" ? 48 << 30 : 0
    if family == "flash" {
        // Loads its weights too, except the experts it reads during a turn.
        model = try NemoChonkModel.streamingFlash(
            directory: directory, cacheBytes: expertCacheBytes, prefetch: true)
    } else if family == "glimmer" {
        model = MuseGlimmer(
            try decoder.decode(MuseGlimmerConfiguration.self, from: data), languageOnly: true)
    } else {
        model = try await LLMTypeRegistry.shared.createModel(
            configuration: data, modelType: base.modelType)
    }
    if family != "flash" {
        try await loadWeights(
            modelDirectory: directory, model: model,
            perLayerQuantization: base.perLayerQuantization)
    }
    model.train(false)
    eval(model)
    report.targetSeconds = now() - start
    report.targetBytes = Memory.activeMemory

    // Each family's modes in the order: ordinary, what PicoCore does today, edits on.
    var modes = [ordinary(model)]
    start = now()
    switch family {
    case "qwen4":
        guard let target = model as? Qwen4ExpModel else { throw Usage() }
        modes.append(
            (
                "copy",
                { tokens, parameters in
                    var parameters = parameters
                    parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 16))
                    return PromptCopyTokenIterator(
                        try TokenIterator(
                            input: input(tokens), model: target, parameters: parameters),
                        prompt: tokens, blockSize: 16)
                }
            ))
        if let draftDirectory {
            let head = try Qwen4MTPHead(
                try decoder.decode(Qwen4ExpConfiguration.self, from: data), deltaNorms: true,
                copyingFrom: target)
            try await loadWeights(
                modelDirectory: draftDirectory, model: head,
                perLayerQuantization: base.perLayerQuantization)
            head.train(false)
            modes.append(
                (
                    "predictor",
                    { tokens, parameters in
                        var parameters = parameters
                        parameters.usePromptLookup = true
                        parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 16))
                        return try MTPSpeculativeTokenIterator(
                            input: input(tokens), mainModel: target, drafter: head,
                            parameters: parameters, blockSize: 16, editPrefix: nil,
                            captureEditPrompt: false, adaptiveQwen4Edits: true)
                    }
                ))
        }
    case "inkling2":
        guard let target = model as? Inkling2Model, let draftDirectory else { throw Usage() }
        let draft = Inkling2DSparkDraftModel(
            try decoder.decode(Inkling2DSparkConfiguration.self, from: data))
        try await loadWeights(
            modelDirectory: draftDirectory, model: draft, perLayerQuantization: nil)
        draft.train(false)
        modes = [
            (
                "ordinary",
                {
                    target.orderedVerification = false
                    return try TokenIterator(input: input($0), model: target, parameters: $1)
                }
            ),
            // Whether the setting an edit needs also changes requests that aren't edits.
            (
                "ordinary-ordered",
                {
                    target.orderedVerification = true
                    return try TokenIterator(input: input($0), model: target, parameters: $1)
                }
            ),
            (
                "predictor",
                { tokens, parameters in
                    target.orderedVerification = true
                    var parameters = parameters
                    parameters.usePromptLookup = true
                    parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 4))
                    return try MTPSpeculativeTokenIterator(
                        input: input(tokens), mainModel: target, drafter: draft,
                        parameters: parameters, blockSize: 4)
                }
            ),
        ]
    case "nano", "flash":
        guard let target = model as? NemoChonkModel, let draftDirectory else { throw Usage() }
        let predictor = try NemoChonkPredictor(
            target: target, directory: draftDirectory, useQ4Draft: family == "nano")
        func drafting(_ name: String, _ policy: NemoChonkDraftPolicy, lookup: Bool) -> Mode {
            (
                name,
                { tokens, parameters in
                    NemoChonkRow(
                        iterator: try NemoChonkMTPGreedyIterator(
                            predictor: predictor, prompts: [tokens], policy: policy,
                            sharedVerification: family == "nano",
                            promptChunkSize: family == "nano"
                                ? parameters.prefill.resolvedStepSize() : nil,
                            usePromptLookup: lookup), maxTokens: parameters.maxTokens)
                }
            )
        }
        modes.append(
            family == "nano"
                ? drafting("fixed-2", .fixed(2), lookup: false)
                : drafting("drafting", .adaptive, lookup: false))
        modes.append(drafting("predictor", .adaptive, lookup: true))
    case "glimmer":
        guard let target = model as? MuseGlimmer, let draftDirectory else { throw Usage() }
        let (draftData, draftBase) = try config(draftDirectory)
        let draft = try MuseGlimmerDFlashDraftModel(configuration: draftData)
        try await loadWeights(
            modelDirectory: draftDirectory, model: draft,
            perLayerQuantization: draftBase.perLayerQuantization)
        draft.train(false)
        guard target.enableExactDrafting() else { throw Usage() }
        for lookup in [false, true] {
            modes.append(
                (
                    lookup ? "predictor" : "drafting",
                    { tokens, parameters in
                        var parameters = parameters
                        parameters.usePromptLookup = lookup
                        return try MTPSpeculativeTokenIterator(
                            input: input(tokens), mainModel: target, drafter: draft,
                            parameters: parameters, blockSize: 8)
                    }
                ))
        }
    default: throw Usage()
    }
    Stream.gpu.synchronize()
    report.draftSeconds = modes.count > 2 ? now() - start : 0
    report.draftBytes = Memory.activeMemory - report.targetBytes
    print("target \(report.targetSeconds) s, \(report.targetBytes) bytes")
    print("draft \(report.draftSeconds) s, \(report.draftBytes) bytes")

    // Keep the weights resident, as an app does. Flash's cache fills during the turns.
    let ticket = MLX.WiredMemoryTicket(
        size: min(Memory.activeMemory + expertCacheBytes + (8 << 30), 100 << 30),
        policy: MLX.WiredSumPolicy(), manager: .shared, kind: .active)
    print("wired", await ticket.start())

    func run(_ mode: Mode, _ prompt: Prompt, _ repetition: Int, limit: Int) throws -> Run {
        var parameters = GenerateParameters(maxTokens: limit, temperature: 0)
        parameters.useModelDecodeCommandBuffers = family != "flash"
        if family == "flash" { parameters.prefill.stepSize = 4096 }
        Memory.clearCache()
        Memory.peakMemory = 0
        Stream.gpu.synchronize()
        let start = now()
        var iterator = try mode.make(prompt.tokens, parameters)
        var ids = [Int]()
        var firstToken = start
        while ids.count < limit, let token = iterator.next() {
            if ids.isEmpty { firstToken = now() }
            ids.append(token)
            if prompt.stop.contains(token) { break }
        }
        Stream.gpu.synchronize()
        let end = now()
        let (proposed, accepted, copied) = counts(iterator)
        return Run(
            turn: prompt.name, mode: mode.name, repetition: repetition,
            promptTokens: prompt.tokens.count, totalSeconds: end - start,
            firstTokenSeconds: firstToken - start, peakBytes: Memory.peakMemory,
            proposed: proposed, accepted: accepted, copied: copied, ids: ids,
            thermal: ProcessInfo.processInfo.thermalState.rawValue)
    }

    // Compile every mode's kernels before anything is timed.
    for mode in modes { _ = try run(mode, first, 0, limit: 64) }
    for repetition in 1 ... repeats {
        for prompt in prompts {
            // Alternate the order, so that a warming Mac doesn't favor one mode.
            for mode in repetition.isMultiple(of: 2) ? modes.reversed() : modes {
                // PicoCore drafts on a streamed model only up to this prompt length.
                if family == "flash", mode.name == "drafting", prompt.tokens.count > 4096 {
                    continue
                }
                let result = try run(mode, prompt, repetition, limit: prompt.maxTokens)
                report.runs.append(result)
                let reference = report.runs.first {
                    $0.turn == prompt.name && $0.mode == "ordinary"
                }
                let same = reference.map { $0.ids == result.ids ? "same" : "DIFFERS" } ?? "-"
                print(
                    prompt.name, mode.name, repetition,
                    String(
                        format: "%.2f s total, %.2f s first token",
                        result.totalSeconds, result.firstTokenSeconds),
                    "\(result.ids.count) tokens, accepted \(result.accepted)/\(result.proposed),",
                    "copied \(result.copied),",
                    same, "thermal \(result.thermal)")
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                try encoder.encode(report).write(to: URL(fileURLWithPath: args[6]))
            }
        }
    }
    _ = await ticket.end()
}

try await bench()
