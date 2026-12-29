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
        let treeRounds: Int
        let adaptiveRounds: Int
        let overlappedRounds: Int
        let seed: UInt64?
        let peakMLXBytes: Int
        let thermalState: Int
        let copyRounds: Int
        let copyAccepted: Int
        let plainSteps: Int
    }

    /// Compare the same target rows and the next logits after committing a sibling.
    static func checkAttention(_ target: MuseGlimmer, prompt: [Int32], width: Int) throws {
        let layout = SampledTreeLayout(width: width, deviceRanges: true)
        let ids = MLXArray(Array(prompt.suffix(width))).reshaped(1, width)
        let path = MLXArray([Int32(0), 1, Int32(layout.primary + 2)])
        let options: MuseDecodeOptions =
            ProcessInfo.processInfo.environment["MUSE_QUALITY_GROUP"] == "1"
            ? [.groupedAttention, .directHistory] : [.spanAttention]
        func score(_ spans: Bool) throws -> (MLXArray, MLXArray) {
            let cache = try target.newCache(parameters: nil)
            eval(target(MLXArray(prompt).reshaped(1, -1), cache: cache))
            let result = MuseDecodeOptions.$verification.withValue(
                spans ? options : []
            ) {
                target.scoreTree(ids, layout: layout, cache: cache, layers: [1, 13, 25, 37, 49])
            }
            for (layer, kv) in zip(cache, result.writes) {
                _ = layer.update(keys: kv.0.take(path, axis: 2), values: kv.1.take(path, axis: 2))
            }
            let next = target(MLXArray([Int32(328)]).reshaped(1, 1), cache: cache)
            let scores = result.output.logits
            eval(scores, next)
            return (scores.asType(.float32), next.asType(.float32))
        }
        let a = try score(false)
        let b = try score(true)
        for (phase, p, q) in [("verify", a.0, b.0), ("commit", a.1, b.1)] {
            let tv = abs(softmax(p, axis: -1) - softmax(q, axis: -1)).sum(axis: -1) * 0.5
            let hits = (argMax(p, axis: -1) .== argMax(q, axis: -1)).asType(.int32).sum().item(
                Int.self)
            let maxTV = tv.max().item(Float.self)
            let delta = abs(p - q).max().item(Float.self)
            guard maxTV.isFinite && delta.isFinite else {
                throw ModelFactoryError.invalidConfiguration("Nonfinite comparison")
            }
            FileHandle.standardError.write(
                Data(
                    "quality \(prompt.count) \(width) \(phase) \(tv.size) \(hits) \(delta) \(tv.mean().item(Float.self)) \(maxTV)\n"
                        .utf8))
        }
    }

    /// Same query, ring, tail and mask for each implementation. Rebuild lazy
    /// expressions on every iteration. Include prefix presentation and joins.
    static func measureAttention() throws {
        let clock = ProcessInfo.processInfo
        MLXRandom.seed(125)
        for width in [8, 16] {
            for prefix in [2047, 16384] {
                let sliding = prefix == 2047
                let window = sliding ? 2048 : nil
                let capacity = sliding ? prefix + 1 : prefix + 256
                let origin = sliding ? 137 : 0
                let layout = SampledTreeLayout(width: width)
                let positions = layout.positions
                let mask = layout.mask(prefix: prefix, window: window)
                let nodes = layout.nodeMask(window: window)
                let q = MLXRandom.normal([1, width, 32, 128]).asType(.float16).swappedAxes(1, 2)
                let k = MLXRandom.normal([1, 2, capacity, 128]).asType(.float16)
                let v = MLXRandom.normal(k.shape).asType(.float16)
                let nk = MLXRandom.normal([1, width, 2, 128]).asType(.float16).swappedAxes(1, 2)
                let nv = MLXRandom.normal(nk.shape).asType(.float16)
                eval([q, k, v, nk, nv, mask, positions, nodes])
                let scale: Float = 1 / Float(128).squareRoot()
                func call(_ mode: String) throws -> MLXArray {
                    func join(_ x: MLXArray, _ delta: MLXArray) -> MLXArray {
                        let h =
                            sliding
                            ? concatenated(
                                [
                                    x[.ellipsis, origin..., 0...],
                                    x[.ellipsis, ..<(origin - 1), 0...],
                                ], axis: 2) : x[.ellipsis, ..<prefix, 0...]
                        return concatenated([h, delta], axis: 2)
                    }
                    let direct = mode.hasPrefix("direct")
                    let hk = direct ? k : join(k, nk)
                    let hv = direct ? v : join(v, nv)
                    if mode == "stock" {
                        return MLXFast.scaledDotProductAttention(
                            queries: q, keys: hk, values: hv,
                            scale: scale, mask: .array(mask))
                    }
                    guard
                        let y = MuseSpanAttention.groupedOutput(
                            q, nk, nv, history: (hk, hv),
                            prefix: prefix, origin: direct ? origin : 0, scale: scale,
                            depths: positions,
                            visible: nodes, window: window, groups: Int(mode.dropFirst(6)) ?? 320)
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "Grouped attention unavailable")
                    }
                    return y
                }
                let reference = try call("stock").asType(.float32)
                eval(reference)
                for mode in [
                    "stock", "group", "direct160", "direct320", "direct480", "direct640",
                    "direct960", "direct1280",
                ] {
                    let error = abs(try call(mode).asType(.float32) - reference).max().item(
                        Float.self)
                    guard error < 0.002 else {
                        throw ModelFactoryError.invalidConfiguration("Attention error \(error)")
                    }
                    var samples = [Double]()
                    for _ in 0 ..< 7 {
                        Stream.gpu.synchronize()
                        let t = clock.systemUptime
                        let runs = try (0 ..< 32).map { _ in try call(mode) }
                        eval(runs)
                        Stream.gpu.synchronize()
                        samples.append((clock.systemUptime - t) * 1e6 / 32)
                    }
                    print("attention", prefix, width, mode, error, samples.sorted()[3])
                }
            }
        }
    }

    static func prefillQuality(
        _ target: MuseGlimmer, _ draft: MuseGlimmerDFlashDraftModel, input: LMInput,
        modes: [String],
        guardRun: Bool
    ) throws {
        var reference: MLXArray?
        var anchor: MLXArray?
        var ids = [Int]()
        for mode in modes {
            if guardRun {
                FileHandle.standardOutput.write(Data("ready\n".utf8))
                guard readLine() == "run" else {
                    throw ModelFactoryError.invalidConfiguration("Memory guard")
                }
            }
            var opts = PrefillParameters()
            let flags = Set(mode.split(separator: "-").map(String.init))
            for f in flags where f.first == "p" {
                if let size = Int(f.dropFirst()) { opts.stepSize = size }
            }
            opts.mtpLastLogitOnly = true
            opts.museWindowAttention = flags.contains("win")
            opts.museFusedNorm = flags.contains("norm")
            let cache = try target.newCache(parameters: nil)
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpTargetLayerIdsKey] = draft.targetLayerIds
            let output = try target.prepare(input, cache: cache, state: state, prefill: opts)
            guard case .logits(let result) = output,
                let taps = result.state?[mtpLastHiddenStatesKey],
                cache.allSatisfy({ $0.offset == input.text.tokens.size })
            else { throw ModelFactoryError.invalidConfiguration("Missing state") }
            var logits = result.logits[0..., -1, 0...]
            var scores = [MLXArray]()
            var picks = [Int]()
            for i in 0 ..< 17 {
                scores.append(logits.asType(.float32))
                let t = argMax(logits, axis: -1).item(Int.self)
                picks.append(t)
                if reference == nil { ids.append(t) }
                if i < 16 {
                    logits =
                        target(MLXArray([Int32(ids[i])]).reshaped(1, 1), cache: cache)[
                            0..., -1, 0...]
                }
            }
            let rows = concatenated(scores, axis: 0)
            let last = taps[0..., -1, 0...].asType(.float32)
            if reference == nil {
                reference = rows
                anchor = last
            }
            let tv =
                abs(softmax(reference!, axis: -1) - softmax(rows, axis: -1)).sum(axis: -1) * 0.5
            let diff = abs(rows - reference!).max().item(Float.self)
            let maxTV = tv.max().item(Float.self)
            let avg = tv.mean().item(Float.self)
            let firstTV = tv[0].item(Float.self)
            let hiddenDelta = abs(last - anchor!).max().item(Float.self)
            guard
                diff.isFinite && maxTV.isFinite && hiddenDelta.isFinite
                    && cache.allSatisfy({ $0.offset == input.text.tokens.size + 16 })
            else {
                throw ModelFactoryError.invalidConfiguration("Nonfinite logits or cache mismatch")
            }
            let row: [String: Any] = [
                "mode": mode, "tokens": input.text.tokens.size, "ids": picks, "taps": taps.dim(1),
                "argmaxMatches": zip(ids, picks).filter({ $0 == $1 }).count, "maxTV": maxTV,
                "meanTV": avg, "firstTV": firstTV,
                "maxLogitDelta": diff, "maxLastHiddenDelta": hiddenDelta,
            ]
            FileHandle.standardOutput.write(
                try JSONSerialization.data(withJSONObject: row) + Data([10]))
        }
    }

    static func main() async throws {
        if ProcessInfo.processInfo.environment["MUSE_MICRO"] == "1" {
            try measureAttention()
            return
        }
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
        let trees = ProcessInfo.processInfo.environment["MUSE_BENCH_TREE"] == "1"
        let exact = ProcessInfo.processInfo.environment["MUSE_EXACT"] == "1"
        let target = MuseGlimmer(config, languageOnly: trees || exact)
        try await loadWeights(
            modelDirectory: directory, model: target,
            perLayerQuantization: base.perLayerQuantization)
        target.train(false)
        let draftData = try Data(contentsOf: assistant.appendingPathComponent("config.json"))
        let draft = try MuseGlimmerDFlashDraftModel(configuration: draftData)
        let draftBase = try decoder.decode(BaseConfiguration.self, from: draftData)
        try await loadWeights(
            modelDirectory: assistant, model: draft,
            perLayerQuantization: draftBase.perLayerQuantization)
        draft.train(false)
        try draft.validateCompatibility(with: target)
        guard let maximum = draft.maximumBlockSize, maximum >= 2 else {
            throw ModelFactoryError.invalidConfiguration("Missing assistant block width")
        }

        let edits = ProcessInfo.processInfo.environment["MUSE_BENCH_SAMPLED_EDITS"] == "1"
        let env = ProcessInfo.processInfo.environment
        let check = env["MUSE_CHECK"] == "1"
        if check && env["MUSE_QUALITY"] == "1" {
            for width in [8, 16] { try checkAttention(target, prompt: prompt, width: width) }
            return
        }
        let modes: [String]
        if exact {
            guard !edits, !trees, target.enableExactDrafting() else {
                throw ModelFactoryError.invalidConfiguration("Exact drafting unavailable")
            }
            modes =
                env["MUSE_MODES"]?.split(separator: ",").map(String.init)
                ?? ["ordinary", "4", "8", "16"]
            guard modes.first == "ordinary",
                modes.dropFirst().allSatisfy({ mode in
                    guard let width = Int(mode) else { return false }
                    return (2 ... min(16, maximum)).contains(width)
                })
            else { throw ModelFactoryError.invalidConfiguration("Invalid exact modes") }
        } else if trees {
            guard maximum >= 8, !edits else {
                throw ModelFactoryError.invalidConfiguration(
                    "Trees require width 8 and no prompt lookup")
            }
            modes =
                env["MUSE_MODES"]?.split(separator: ",").map(String.init)
                ?? [8, 16].filter { $0 <= maximum }.flatMap { ["chain-\($0)", "tree-\($0)"] }
        } else {
            modes =
                edits
                ? ["edit-fixed", "edit-adaptive"]
                : ["ordinary"] + [2, 4, 8, 16].filter { $0 <= maximum }.map(String.init)
                    + ["adaptive"]
        }
        if env["MUSE_PREFILL_QUALITY"] == "1" {
            try prefillQuality(
                target, draft, input: input, modes: modes, guardRun: env["MUSE_GUARD"] == "1")
            return
        }
        var reference = [Int]()
        let clock = ProcessInfo.processInfo
        for repetition in 0 ... repeats {
            for mode in repetition.isMultiple(of: 2) ? modes : Array(modes.reversed()) {
                if env["MUSE_GUARD"] == "1" {
                    FileHandle.standardOutput.write(Data("ready\n".utf8))
                    guard readLine() == "run" else {
                        throw ModelFactoryError.invalidConfiguration("Memory guard")
                    }
                }
                var ids = [Int]()
                var adaptive = 0
                var overlap = 0
                let seed = env["MUSE_SEED"].flatMap { UInt64($0) }.map {
                    $0 + UInt64(repetition) * 17
                }
                var treeRounds = 0
                var rounds = 0
                var accepted = 0
                var proposed = 0
                var copyRounds = 0
                var copyAccepted = 0
                var plainSteps = 0
                var parameters = GenerateParameters(
                    maxTokens: count, temperature: edits ? 0.7 : 0, topP: edits ? 0.9 : 1)
                parameters.usePromptLookup = edits
                if trees {
                    parameters.temperature = 1
                    parameters.topP = 0.95
                    parameters.topK = 64
                    parameters.useMuseDraftTree = mode.hasPrefix("tree-")
                    let flags = mode.split(separator: "-").dropFirst().dropLast()
                    for flag in flags {
                        switch flag {
                        case "win": parameters.prefill.museWindowAttention = true
                        case "norm": parameters.prefill.museFusedNorm = true
                        case "p256", "p512", "p1024", "p1536", "p2048", "p4096", "p8192":
                            parameters.prefill.stepSize = Int(flag.dropFirst())
                        case "range": parameters.museDecodeOptions.insert(.deviceRanges)
                        case "compact": parameters.museDecodeOptions.insert(.compactSampling)
                        case "group": parameters.museDecodeOptions.insert(.groupedAttention)
                        case "direct": parameters.museDecodeOptions.insert(.directHistory)
                        case "span": parameters.museDecodeOptions.insert(.spanAttention)
                        case "grow": parameters.museDecodeOptions.insert(.adaptiveTree)
                        case "overlap": parameters.museDecodeOptions.insert(.overlapDraft)
                        case "all": parameters.museDecodeOptions = .all
                        default: throw ModelFactoryError.invalidConfiguration("Unknown mode")
                        }
                    }
                    if parameters.museDecodeOptions.contains(.directHistory)
                        && !parameters.museDecodeOptions.contains(.groupedAttention)
                    {
                        throw ModelFactoryError.invalidConfiguration("direct requires group")
                    }
                    if parameters.museDecodeOptions.contains(.groupedAttention)
                        && !MuseSpanAttention.hasTensorOps
                    {
                        throw ModelFactoryError.invalidConfiguration("group requires Apple10")
                    }
                    if mode == "ordinary" { parameters.seed = seed }
                    if mode.contains("grow") || mode.contains("all") {
                        guard parameters.useMuseDraftTree else {
                            throw ModelFactoryError.invalidConfiguration(
                                "Adaptive tree requires a tree")
                        }
                    }
                }
                Stream.gpu.synchronize()
                Memory.peakMemory = 0
                let start = check ? 0 : clock.systemUptime
                var first = start
                var end = start
                func consume<I: TokenIteratorProtocol>(_ iterator: inout I) {
                    while ids.count < count, let token = iterator.next() {
                        ids.append(token)
                        if ids.count == 1 { first = check ? 0 : clock.systemUptime }
                    }
                    Stream.gpu.synchronize()
                    end = check ? 0 : clock.systemUptime
                }
                if mode == "ordinary" {
                    var iterator = try TokenIterator(
                        input: input, model: target, parameters: parameters)
                    consume(&iterator)
                } else {
                    let width =
                        edits
                        ? min(maximum, 8)
                        : (mode.split(separator: "-").last.flatMap { Int($0) } ?? maximum)
                    if !trees && !exact {
                        parameters.kvCache = KVCacheConfiguration(
                            rewind: try .init(maxTokens: width))
                    }
                    var iterator = try MuseDecodeOptions.$benchmarkSeed.withValue(seed) {
                        try MTPSpeculativeTokenIterator(
                            input: input, mainModel: target, drafter: draft, parameters: parameters,
                            blockSize: width,
                            blockSizing: mode.hasSuffix("adaptive") ? .adaptive : .fixed)
                    }
                    if !check && env["MUSE_PHASES"] == "1" { iterator.museTimings = [] }
                    consume(&iterator)
                    if let phases = iterator.museTimings {
                        let data = try JSONEncoder().encode(phases)
                        FileHandle.standardError.write(
                            Data("phases \(prompt.count) \(mode) \(repetition) ".utf8) + data
                                + Data([10]))
                    }
                    adaptive = iterator.adaptiveMuseRounds
                    overlap = iterator.overlappedMuseRounds
                    guard !parameters.museDecodeOptions.contains(.adaptiveTree) || adaptive > 0,
                        !parameters.museDecodeOptions.contains(.overlapDraft) || overlap > 0
                    else {
                        throw ModelFactoryError.invalidConfiguration("Unused option for \(mode)")
                    }
                    treeRounds = iterator.sampledTreeRounds
                    guard (treeRounds > 0) == parameters.useMuseDraftTree else {
                        throw ModelFactoryError.invalidConfiguration(
                            "Unexpected tree routing for \(mode)")
                    }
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
                guard ids.count == count, check || end > first,
                    ids.allSatisfy({ $0 >= 0 && $0 < config.vocabularySize })
                else {
                    throw ModelFactoryError.invalidConfiguration("Incomplete run for \(mode)")
                }
                if reference.isEmpty { reference = ids }
                let mismatch = edits || trees ? nil : ids.indices.first { reference[$0] != ids[$0] }
                if exact, let mismatch {
                    throw ModelFactoryError.invalidConfiguration(
                        "Exact mode \(mode) diverged from native at token \(mismatch)")
                }
                let row = Result(
                    repetition: repetition, mode: mode, promptTokens: prompt.count,
                    ids: ids, firstMismatch: mismatch, rounds: rounds, accepted: accepted,
                    proposed: proposed, firstTokenSeconds: first - start,
                    decodeTokensPerSecond: check ? 0 : Double(count - 1) / (end - first),
                    treeRounds: treeRounds, adaptiveRounds: adaptive, overlappedRounds: overlap,
                    seed: seed, peakMLXBytes: Memory.peakMemory,
                    thermalState: clock.thermalState.rawValue, copyRounds: copyRounds,
                    copyAccepted: copyAccepted, plainSteps: plainSteps)
                FileHandle.standardOutput.write(try JSONEncoder().encode(row) + Data([10]))
            }
        }
    }
}
