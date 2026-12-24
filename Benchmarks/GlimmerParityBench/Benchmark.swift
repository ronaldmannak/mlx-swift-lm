// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

/// Checks that DFlash-2 blocks give Muse Glimmer the logits and tokens of ordinary decode.
@main
struct GlimmerParityBench {
    static func seconds(_ body: () throws -> Void) rethrows -> Double {
        Stream.gpu.synchronize()
        let start = ProcessInfo.processInfo.systemUptime
        try body()
        Stream.gpu.synchronize()
        return ProcessInfo.processInfo.systemUptime - start
    }

    static func main() async throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        let args = CommandLine.arguments
        guard args.count == 7, let count = Int(args[5]) else {
            print(
                "GlimmerParityBench TARGET ASSISTANT PROMPTS.json audit|batch|decode TOKENS WIDTH,..."
            )
            exit(2)
        }
        let decoder = JSONDecoder()
        let prompts = try decoder.decode(
            [String: [Int32]].self, from: Data(contentsOf: URL(fileURLWithPath: args[3]))
        ).sorted { $0.key < $1.key }
        let widths = args[6].split(separator: ",").compactMap { Int($0) }
        Memory.cacheLimit = 2 << 30

        func config(_ directory: URL) throws -> (Data, BaseConfiguration) {
            let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
            return (data, try decoder.decode(BaseConfiguration.self, from: data))
        }
        let targetURL = URL(fileURLWithPath: args[1])
        let (targetData, targetBase) = try config(targetURL)
        let target = MuseGlimmer(
            try decoder.decode(MuseGlimmerConfiguration.self, from: targetData), languageOnly: true)
        try await loadWeights(
            modelDirectory: targetURL, model: target,
            perLayerQuantization: targetBase.perLayerQuantization)
        target.train(false)
        if args[4] == "batch" {
            var today = [[[Int]]]()
            for size in widths {
                today.append(try batch(target, prompts, count: count, size: size, name: "today"))
            }
            precondition(target.enableExactDrafting())
            for (size, before) in zip(widths, today) {
                let ids = try batch(target, prompts, count: count, size: size, name: "exact")
                print("  unchanged from today", zip(ids, before).count { $0 == $1 })
            }
            return
        }
        if ProcessInfo.processInfo.environment["PARITY_TODAY"] == nil {
            precondition(target.enableExactDrafting())
        }
        if args[4] == "audit" {
            for (name, prompt) in prompts {
                for width in widths {
                    try RepeatableDecode.$isOn.withValue(true) {
                        try audit(target, name, prompt, count: count, width: width)
                    }
                }
            }
            return
        }
        let draftURL = URL(fileURLWithPath: args[2])
        let (draftData, draftBase) = try config(draftURL)
        let draft = try MuseGlimmerDFlashDraftModel(configuration: draftData)
        try await loadWeights(
            modelDirectory: draftURL, model: draft,
            perLayerQuantization: draftBase.perLayerQuantization)
        draft.train(false)
        try draft.validateCompatibility(with: target)
        var saved = [String: [Int]]()
        // Warm the kernels first.
        for width in [1] + widths {
            _ = try decode(target, draft, prompts[0].value, count: 24, width: width)
        }
        for (index, (name, prompt)) in prompts.enumerated() {
            var runs = [Int: Run]()
            let order = [1] + widths
            for width in index.isMultiple(of: 2) ? order : order.reversed() {
                runs[width] = try decode(target, draft, prompt, count: count, width: width)
            }
            for width in order {
                let run = runs[width]!
                saved["\(name)/\(width)"] = run.ids
                let mismatch = zip(run.ids, runs[1]!.ids).enumerated()
                    .first { $0.element.0 != $0.element.1 }?.offset
                print(
                    "decode", name, "inputs \(prompt.count) width \(width)",
                    String(format: "%.1f tok/s", Double(run.ids.count - 1) / run.seconds),
                    "tokens \(run.ids.count) rounds \(run.rounds) accepted \(run.accepted)",
                    mismatch.map { "DIFFERS at \($0)" } ?? "equal",
                    "thermal \(ProcessInfo.processInfo.thermalState.rawValue)", run.note)
            }
        }
        // Save the tokens to compare them with another engine's.
        if let path = ProcessInfo.processInfo.environment["PARITY_TOKENS"] {
            try JSONEncoder().encode(saved).write(to: URL(fileURLWithPath: path))
        }
    }

    struct Run {
        var ids = [Int]()
        var seconds = 0.0
        var rounds = 0
        var accepted = 0
        var note = ""
    }

    static func decode(
        _ target: MuseGlimmer, _ draft: MuseGlimmerDFlashDraftModel, _ prompt: [Int32], count: Int,
        width: Int
    ) throws -> Run {
        var run = Run()
        let input = LMInput(tokens: MLXArray(prompt))
        let parameters = GenerateParameters(maxTokens: count, temperature: 0)
        func consume<I: TokenIteratorProtocol>(_ iterator: inout I) {
            if let first = iterator.next() { run.ids.append(first) }
            run.seconds = seconds {
                while run.ids.count < count, let id = iterator.next() { run.ids.append(id) }
            }
        }
        if width == 1 {
            var iterator = try TokenIterator(input: input, model: target, parameters: parameters)
            consume(&iterator)
        } else {
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: draft, parameters: parameters,
                blockSize: width, blockSizing: .fixed)
            consume(&iterator)
            run.rounds = iterator.speculativeDecodingTelemetry?.roundCount ?? 0
            run.accepted = iterator.acceptedCount
            run.note = iterator.passthroughReason ?? ""
        }
        return run
    }

    /// Times greedy requests that share each pass, and compares their text with each one alone.
    static func batch(
        _ model: MuseGlimmer, _ prompts: [(key: String, value: [Int32])], count: Int, size: Int,
        name: String
    ) throws -> [[Int]] {
        func run(_ rows: [[Int32]]) throws -> (ids: [[Int]], speed: Double) {
            var iterator = BatchTokenIterator(model: model, maxTokens: count)
            let order = iterator.insert(prompts: rows.map { $0.map(Int.init) })
            var tokens = [Int: [Int]]()
            func consume(_ events: [BatchEvent]) {
                for case .token(let id, let token) in events {
                    tokens[id, default: []].append(token)
                }
            }
            while tokens.count < rows.count, let events = try iterator.next() { consume(events) }
            let before = tokens.values.reduce(0) { $0 + $1.count }
            let time = try seconds {
                while let events = try iterator.next() { consume(events) }
            }
            let made = tokens.values.reduce(0) { $0 + $1.count } - before
            return (order.map { tokens[$0] ?? [] }, Double(made) / time)
        }
        let rows = (0 ..< size).map { prompts[$0 % prompts.count].value }
        _ = try run(rows)  // Warm the kernels first.
        let (ids, speed) = try run(rows)
        let equal = try zip(rows, ids).count { try run([$0]).ids[0] == $1 }
        print(
            name, "\(size) requests", String(format: "%.1f tok/s", speed),
            "same text as alone \(equal)/\(size)")
        return ids
    }

    /// Compares logits bit for bit, through real rounds that also reject tokens.
    static func audit(
        _ model: MuseGlimmer, _ name: String, _ prompt: [Int32], count: Int, width: Int
    ) throws {
        func prefilled() throws -> ([KVCache], MLXArray) {
            let cache = try model.newCache(parameters: nil)
            let result = try model.prepare(
                LMInput(tokens: MLXArray(prompt)), cache: cache, state: nil, prefill: .init())
            guard case .logits(let output) = result else { fatalError("Expected logits") }
            eval(output.logits)
            return (cache, output.logits[0, -1])
        }
        var (cache, last) = try prefilled()
        var tokens = [Int32]()
        var expected = [MLXArray]()
        for _ in 0 ..< count {
            tokens.append(argMax(last).item(Int32.self))
            last = model(MLXArray([tokens[tokens.count - 1]]).reshaped(1, 1), cache: cache)[0, 0]
            expected.append(last)
            eval(last)
        }

        (cache, last) = try prefilled()
        let storage = KVCacheStorage(cache, plan: .disabled)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = [1]
        state[mtpLastHiddenStatesKey] = MLXArray.zeros([1])
        var (position, step, equal, top) = (0, 0, 0, 0)
        while position < count {
            let retained = min(1 + (step * 3) % width, count - position)
            let round = storage.beginRound(maximumPositions: width)!
            let block = (0 ..< width).map { $0 < retained ? tokens[position + $0] : 1000 }
            let logits = model(
                .init(tokens: MLXArray(block).reshaped(1, -1)), cache: round.caches, state: state
            ).logits[0]
            for row in 0 ..< retained {
                let truth = expected[position + row]
                if arrayEqual(logits[row], truth).item(Bool.self) { equal += 1 }
                if argMax(logits[row]).item(Int32.self) == argMax(truth).item(Int32.self) {
                    top += 1
                }
            }
            storage.commit(round, retaining: retained)
            position += retained
            step += 1
        }
        print(
            "audit", name, "inputs \(prompt.count) width \(width)",
            "bit-equal \(equal)/\(count) top-1 \(top)/\(count)")
    }
}
