// Copyright © 2026 PicoMLX. All rights reserved.

import CryptoKit
import Foundation
import MLX
import MLXLLM
@_spi(Pico) import MLXLMCommon

enum BenchError: Error {
    case usage, badCheckpoint, incompleteBatch, variantDrift
    case cacheMismatch(position: Int, layer: Int, tensor: Int)
    case mismatch(round: Int, row: Int, token: Int, expected: Int, actual: Int)
}

func now() -> Double { ProcessInfo.processInfo.systemUptime }

private func measure(
    model: Qwen4ExpModel, rows: Int, steps: Int, firstRow: Int = 0, makeCache: () -> [KVCache]
) throws -> (tokens: [[Int]], seconds: Double, ttft: [Double], peak: Int, grouped: Int) {
    Memory.clearCache()
    Memory.peakMemory = 0
    var batch = BatchTokenIterator(
        model: model, maxTokens: steps, cacheEvaluationPolicy: .attentionDependencies)
    var outputs = [[Int]](repeating: [], count: rows)
    var ttft = [Double](repeating: 0, count: rows)
    var ids = [Int: Int]()
    let start = now()
    for row in 0 ..< rows {
        // Different lengths and contents exercise padding and partial indexer blocks.
        var suffix = [248046, 198, 248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30]
        let request = firstRow + row
        suffix += (0 ... request % 5).map { 2000 + request * 11 + $0 }
        suffix += [248046, 198, 248045, 74455, 198, 248068, 248069]
        let id = batch.insert(prompt: suffix, cache: makeCache())
        ids[id] = row
    }
    while let events = try batch.next() {
        let time = now() - start
        for event in events {
            switch event {
            case .token(let id, let token):
                let row = ids[id]!
                if outputs[row].isEmpty { ttft[row] = time }
                outputs[row].append(token)
            case .failed(_, let error): throw error
            case .finished, .prefill: break
            }
        }
    }
    batch.synchronizeGeneration()
    guard outputs.allSatisfy({ $0.count == steps }) else { throw BenchError.incompleteBatch }
    return (outputs, now() - start, ttft.sorted(), Memory.peakMemory, batch.qwen4GroupedPrefillRows)
}

private func prefill(
    from: Int, to length: Int, model: Qwen4ExpModel, cache: [KVCache], start: Double,
    observe: ((MLXArray) -> Void)? = nil
) {
    for first in stride(from: from, to: length, by: 512) {
        let ids = (first ..< min(first + 512, length)).map { Int32(($0 * 701 + 173) % 100_000) }
        let scores = model.nextTokenLogits(
            LMInput.Text(tokens: MLXArray(ids).reshaped(1, -1)), cache: cache, state: nil)
        eval(scores.logits, cache)
        observe?(scores.logits[0, -1])
        if (first + 512) % 16384 == 0 && length > 262144 {
            print(
                "progress=\(first + 512) elapsed_s=\(now() - start) active=\(Memory.activeMemory)")
            fflush(nil)
        }
    }
}

// Timed separately from decode. Each arm replays the same final chunks and
// rebuilds the pooled indexer on an independent copy of the raw checkpoint.
private func comparePrefill(
    model: Qwen4ExpModel, cache: [KVCache], resume: Int, length: Int, rounds: Int, scoring: Bool
) throws {
    guard scoring || resume > 0, length - resume >= 512 else { throw BenchError.usage }
    var reference: [Data]?
    var drift = false
    for round in 0 ... rounds {
        for enabled in round.isMultiple(of: 2) ? [false, true] : [true, false] {
            Memory.clearCache()
            var options = scoring ? Qwen4ServingOptions() : .disabled
            if scoring {
                options.naxPrefillScoring = enabled
            } else {
                options.rangePrefill = enabled
                options.fastBlockSelection =
                    enabled
                    && ProcessInfo.processInfo.environment["QWEN4_BENCH_COMPARE_SELECT"] == "1"
            }
            let copy = cache.map { $0.copy() }
            var logits = [MLXArray]()
            Memory.peakMemory = 0
            let start = now()
            Qwen4ServingOptions.$current.withValue(options) {
                prefill(from: resume, to: length, model: model, cache: copy, start: start) {
                    logits.append($0)
                }
            }
            let elapsed = now() - start
            let peak = Memory.peakMemory
            let bytes = logits.map { $0.asData().data }
            if reference == nil { reference = bytes }
            drift = drift || reference != bytes
            try emit([
                "round": round, "range": options.rangePrefill, "seconds": elapsed,
                "peak_bytes": peak,
                "nax_scoring": options.naxPrefillScoring,
                "from": resume, "prefix": length, "identical_logits": reference == bytes,
                "fast_block_selection": options.fastBlockSelection,
                "logit_elements": logits.map { $0.size },
                "logits_sha256": bytes.map { buffer in
                    SHA256.hash(data: buffer).map { String(format: "%02x", $0) }.joined()
                },
            ])
        }
    }
    if drift { throw BenchError.variantDrift }
}

// QWEN4_BENCH_EDIT points to rendered int32 little-endian prompt IDs.
// The prefix length is the previous edit checkpoint, or zero for a cold turn.
private func measureEdit(
    _ path: String, model: Qwen4ExpModel, directory: URL, config: Qwen4ExpConfiguration,
    base: BaseConfiguration, length: Int, steps: Int, rounds: Int
) throws {
    let raw = try Data(contentsOf: URL(fileURLWithPath: path))
    guard raw.count.isMultiple(of: 4), raw.count / 4 > max(length, 1),
        raw.count / 4 <= 1_048_576 - steps
    else { throw BenchError.usage }
    let ids = raw.withUnsafeBytes { bytes in
        stride(from: 0, to: raw.count, by: 4).map {
            Int32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0, as: Int32.self))
        }
    }
    guard ids.allSatisfy({ $0 >= 0 && $0 < model.vocabularySize }) else { throw BenchError.usage }
    let head = try Qwen4MTPHead(config, deltaNorms: true, copyingFrom: model)
    try loadWeights(
        modelDirectory: directory, model: head, perLayerQuantization: base.perLayerQuantization)
    head.train(false)
    var p = GenerateParameters(maxTokens: steps + 16, temperature: 0)
    p.usePromptLookup = true
    p.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 16))
    func make(
        _ prompt: [Int32], _ prefix: VerifiedEditPrompt?, _ capture: Bool, adaptive: Bool = false
    ) throws
        -> MTPSpeculativeTokenIterator
    {
        try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), mainModel: model, drafter: head,
            parameters: p, blockSize: 16, editPrefix: prefix, captureEditPrompt: capture,
            adaptiveQwen4Edits: adaptive)
    }
    let prefix = length == 0 ? nil : try make(Array(ids.prefix(length)), nil, true).editPrompt
    var reference: [Int32]?
    if prefix == nil {
        var ordinary = try TokenIterator(
            input: LMInput(tokens: MLXArray(ids)), model: model, parameters: p)
        reference = (0 ..< steps).compactMap { _ in ordinary.next().map { Int32($0) } }
        ordinary.synchronizeGeneration()
    }
    for round in 0 ..< rounds {
        for adaptive in round.isMultiple(of: 2) ? [false, true] : [true, false] {
            var it = try make(ids, prefix, false, adaptive: adaptive)
            guard it.reusedPromptTokens == length else { throw BenchError.badCheckpoint }
            var tokens = [Int32]()
            var timings = [[String: Any]]()
            let start = now()
            for _ in 0 ..< steps {
                let (proposed, accepted, copies) = (
                    it.proposedCount, it.acceptedCount, it.promptLookupRounds
                )
                let plain = it.qwen4EditPlainSteps
                let before = now()
                guard let token = it.next(), it.passthroughReason == nil else {
                    throw BenchError.incompleteBatch
                }
                let ms = (now() - before) * 1000
                tokens.append(Int32(token))
                if it.proposedCount > proposed || it.qwen4EditPlainSteps > plain {
                    timings.append([
                        "drafts": it.proposedCount - proposed,
                        "accepted": it.acceptedCount - accepted,
                        "copy": it.promptLookupRounds > copies, "ms": ms,
                    ])
                }
            }
            it.synchronizeGeneration()
            let elapsed = now() - start
            let data = tokens.withUnsafeBytes { Data($0) }
            try emit([
                "round": round, "seconds": elapsed, "prefix": length, "steps": steps,
                "timings": timings, "adaptive": adaptive, "plainSteps": it.qwen4EditPlainSteps,
                "sha256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
            ])
            if let reference, tokens != reference { throw BenchError.variantDrift }
            reference = tokens
        }
    }
}

private func run() throws {
    try Qwen4ServingOptions.$current.withValue(
        ProcessInfo.processInfo.environment["QWEN4_BENCH_EDIT"] == nil ? .disabled : .init(),
        operation: runBenchmark)
}

private func runBenchmark() throws {
    let args = CommandLine.arguments
    let mode = args.count == 7 ? args[6] : "both"
    guard (6 ... 7).contains(args.count), ["stock", "shared", "both"].contains(mode),
        let length = Int(args[2]), let rows = Int(args[3]),
        let steps = Int(args[4]), let rounds = Int(args[5]),
        length > 0
            || (length == 0 && ProcessInfo.processInfo.environment["QWEN4_BENCH_EDIT"] != nil),
        rows > 0, steps > 0,
        rounds > 0, length <= 1_048_576, steps <= 1_048_576 - length - 24, rows <= 512
    else { throw BenchError.usage }
    if let value = ProcessInfo.processInfo.environment["QWEN4_BENCH_CACHE_MB"] {
        guard let mb = Int(value), (0 ... 8192).contains(mb) else { throw BenchError.usage }
        Memory.cacheLimit = mb << 20
    } else {
        Memory.cacheLimit = 256 << 20
    }
    let directory = URL(fileURLWithPath: args[1])
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    let env = ProcessInfo.processInfo.environment
    let additions = env["QWEN4_BENCH_ADDITIONS"]
    let turnSizes: [Int]?
    if env["QWEN4_BENCH_INCREMENTAL"] == "1" {
        guard mode == "shared", rows == 1, steps == 48,
            env["QWEN4_BENCH_CACHED_SUFFIXES"] == nil
        else { throw BenchError.usage }
        turnSizes = try incrementalSchedule(additions, prefixCount: length, steps: steps)
    } else {
        turnSizes = nil
    }
    let model = Qwen4ExpModel(config)
    var storage = Qwen4NGramPolicy.resident
    if env["QWEN4_BENCH_FILE_BACKED"] == "1" {
        guard let plan = try Qwen4NGramPlan.prepare(in: directory) else {
            throw BenchError.badCheckpoint
        }
        storage = .fileBacked(plan)
    }
    try loadWeights(
        modelDirectory: directory, model: model,
        perLayerQuantization: base.perLayerQuantization, qwen4NGramPolicy: storage)
    model.train(false)
    if let path = env["QWEN4_BENCH_EDIT"] {
        guard rows == 1, args.count == 6, turnSizes == nil else { throw BenchError.usage }
        try measureEdit(
            path, model: model, directory: directory, config: config, base: base, length: length,
            steps: steps, rounds: rounds)
        return
    }
    if let path = env["QWEN4_BENCH_MTP"] {
        guard rows == 1 else { throw BenchError.usage }
        try measureHead(
            URL(fileURLWithPath: path), model: model, length: length, steps: steps, rounds: rounds)
        return
    }
    var cache = try model.newCache(parameters: nil)
    let start = now()
    let folder = env["QWEN4_BENCH_CACHE"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    let fm = FileManager.default
    // Save one layer at a time to bound the temporary working set. Replay a final
    // chunk after restoring to rebuild pooled indexer blocks from the raw keys.
    let checkpoints = [523776, 999424]
    var resume = 0
    var opts = Qwen4ServingOptions.disabled
    opts.rangePrefill = env["QWEN4_BENCH_RANGE"] == "1"
    let verify = env["QWEN4_BENCH_VERIFY_PREFIX"] == "1"
    if verify && (folder == nil || env["QWEN4_BENCH_PREPARE"] == "1") {
        throw BenchError.usage
    }
    if let folder {
        let files = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.path < $1.path }
        let signature = try files.map { url in
            let attr = try fm.attributesOfItem(atPath: url.path)
            return "\(url.lastPathComponent):\(attr[.size]!) \(attr[.modificationDate]!)"
        }.joined(separator: "\n")
        let identity = SHA256.hash(data: data + Data((directory.path + signature).utf8))
            .map { String(format: "%02x", $0) }.joined()
        let root = folder.appendingPathComponent("prefix-v1-" + identity)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        // Replay the whole prompt and compare every cache tensor to ordinary
        // prefill. Only load one expected layer at a time at long contexts.
        for n in (verify ? checkpoints : Array(checkpoints.reversed())) where n < length {
            let dir = root.appendingPathComponent(String(n))
            if !fm.fileExists(atPath: dir.path) {
                if verify { throw BenchError.badCheckpoint }
                continue
            }
            if verify {
                Qwen4ServingOptions.$current.withValue(opts) {
                    prefill(from: resume, to: n, model: model, cache: cache, start: start)
                }
            }
            var comparedBytes = 0
            var tensorCount = 0
            for i in cache.indices {
                let (layers, meta) = try loadPromptCache(
                    url: dir.appendingPathComponent("\(i).safetensors"))
                guard layers.count == 1, meta["position"] == String(n),
                    meta["layer"] == String(i), meta["model"] == identity,
                    type(of: layers[0]) == type(of: cache[i])
                else { throw BenchError.badCheckpoint }
                if verify {
                    let expected = layers[0].state
                    let actual = cache[i].state
                    guard actual.count == expected.count, cache[i].metaState == layers[0].metaState
                    else { throw BenchError.badCheckpoint }
                    for j in actual.indices {
                        let a = actual[j]
                        let b = expected[j]
                        guard a.shape == b.shape, a.dtype == b.dtype,
                            arrayEqual(a.view(dtype: .uint8), b.view(dtype: .uint8)).item(Bool.self)
                        else { throw BenchError.cacheMismatch(position: n, layer: i, tensor: j) }
                        comparedBytes += a.nbytes
                        tensorCount += 1
                    }
                } else {
                    cache[i] = layers[0]
                }
            }
            resume = n
            if verify {
                print(
                    "verified=\(n) layers=\(cache.count) tensors=\(tensorCount) bytes=\(comparedBytes) elapsed_s=\(now() - start)"
                )
            } else {
                print("restored=\(n) elapsed_s=\(now() - start)")
            }
            fflush(nil)
            if !verify { break }
        }
        if env["QWEN4_BENCH_PREPARE"] == "1" {
            guard !opts.rangePrefill else { throw BenchError.usage }
            for n in checkpoints where n > resume && n <= length {
                prefill(from: resume, to: n, model: model, cache: cache, start: start)
                let staging = root.appendingPathComponent(UUID().uuidString)
                try fm.createDirectory(at: staging, withIntermediateDirectories: true)
                for i in cache.indices {
                    try savePromptCache(
                        url: staging.appendingPathComponent("\(i).safetensors"), cache: [cache[i]],
                        metadata: ["position": String(n), "layer": String(i), "model": identity])
                }
                try fm.moveItem(at: staging, to: root.appendingPathComponent(String(n)))
                resume = n
                print("saved=\(n) elapsed_s=\(now() - start)")
                fflush(nil)
            }
            return
        }
    }
    let compareScoring = env["QWEN4_BENCH_COMPARE_SCORING"] == "1"
    let compareRange = env["QWEN4_BENCH_COMPARE_RANGE"] == "1"
    if compareScoring || compareRange {
        guard compareScoring != compareRange else { throw BenchError.usage }
        try comparePrefill(
            model: model, cache: cache, resume: resume, length: length, rounds: rounds,
            scoring: compareScoring)
        return
    }
    let began = now()
    Qwen4ServingOptions.$current.withValue(opts) {
        prefill(from: resume, to: length, model: model, cache: cache, start: start)
    }
    print("range=\(opts.rangePrefill) resume=\(resume) forward_s=\(now()-began)")
    print(
        "prefix=\(length) rows=\(rows) output=\(steps) prefill_s=\(now() - start) active_bytes=\(Memory.activeMemory)"
    )
    fflush(nil)
    let prefix = mode == "stock" ? nil : Qwen4SharedPrefix(cache: cache, tokenCount: length)
    guard mode == "stock" || prefix != nil else { throw BenchError.badCheckpoint }
    if let turnSizes, let prefix {
        try Qwen4ServingOptions.$current.withValue(Qwen4ServingOptions()) {
            try benchmarkIncremental(
                model, root: prefix, steps: steps, rounds: rounds, sizes: turnSizes,
                explicitSchedule: additions != nil)
        }
        return
    }
    if let sizes = env["QWEN4_BENCH_CACHED_SUFFIXES"] {
        guard mode == "shared", rows == 1, let prefix else { throw BenchError.usage }
        try benchmarkCached(model, prefix: prefix, sizes: sizes, steps: steps, rounds: rounds)
        return
    }
    // Compare identical batch shapes, using at most one ordinary KV copy.
    // Never include serial control times in batched throughput.
    if env["QWEN4_BENCH_SERIAL"] == "1" {
        guard !opts.rangePrefill else { throw BenchError.usage }
        var expected: [[Int]]?
        for name in mode == "both" ? ["stock", "shared"] : [mode] {
            var tokens = [[Int]]()
            for row in 0 ..< rows {
                let sample = try measure(model: model, rows: 1, steps: steps, firstRow: row) {
                    name == "stock" ? cache : prefix!.makeCache()
                }
                tokens.append(sample.tokens[0])
                try emit([
                    "mode": "serial", "cache": name, "row": row, "tokens": sample.tokens[0],
                    "peak_bytes": sample.peak, "seconds": sample.seconds,
                ])
            }
            let different = zip(expected ?? tokens, tokens).reduce(0) { count, pair in
                count + zip(pair.0, pair.1).filter { $0 != $1 }.count
            }
            try emit([
                "mode": "serial", "cache": name, "tokens_sha256": try digest(tokens),
                "changed_positions": different,
            ])
            if different > 0 { throw BenchError.variantDrift }
            expected = tokens
        }
        return
    }
    let suite = env["QWEN4_BENCH_VARIANTS"]?.split(separator: ",").map(String.init)
    let referenceDigest = env["QWEN4_BENCH_EXPECT_SHA256"]
    if let referenceDigest {
        guard referenceDigest.count == 64, referenceDigest.allSatisfy(\.isHexDigit) else {
            throw BenchError.usage
        }
    }
    var expected: [[Int]]?
    var repeats = [String: [[Int]]]()
    var drift = false
    var schedule = [(String, Int)]()
    if let suite {
        guard mode == "shared", !suite.isEmpty, !suite.contains("stock"),
            suite.first == "shared" || referenceDigest != nil
        else { throw BenchError.usage }
        if env["QWEN4_BENCH_ALTERNATE"] == "1" {
            // These paths run outside the layer traces. Compare adjacent rounds
            // in both orders without retracing the model between measurements.
            guard suite.allSatisfy({ ["shared", "index", "select", "index+select"].contains($0) })
            else { throw BenchError.usage }
            for round in 0 ... rounds {
                let order = round == 0 || !round.isMultiple(of: 2) ? suite : Array(suite.reversed())
                schedule += order.map { ($0, round) }
            }
        } else {
            // Other flags invalidate the compiled traces, so keep their runs together.
            for name in suite {
                schedule += (0 ... rounds).map { (name, $0) }
            }
        }
    } else {
        for round in 0 ... rounds {
            let order = round.isMultiple(of: 2) ? ["stock", "shared"] : ["shared", "stock"]
            schedule += (mode == "both" ? order : [mode]).map { ($0, round) }
        }
    }
    for (name, round) in schedule {
        var options = Qwen4ServingOptions.disabled
        for feature in name.split(separator: "+") {
            switch feature {
            case "stock" where suite == nil, "shared": break
            case "default" where name == "default": options = Qwen4ServingOptions()
            case "index": options.batchedIndexer = true
            case "select": options.fastBlockSelection = true
            case "gdn": options.gdn = true
            case "hc": options.hyperConnection = true
            case "moe": options.moe = true
            case "group": options.groupedPrefill = true
            default: throw BenchError.usage
            }
        }
        let sample = try Qwen4ServingOptions.$current.withValue(options) {
            try measure(model: model, rows: rows, steps: steps) {
                name == "stock" ? cache : prefix!.makeCache()
            }
        }
        if let expected, suite == nil {
            for row in 0 ..< rows {
                if let token = (0 ..< steps).first(where: {
                    expected[row][$0] != sample.tokens[row][$0]
                }) {
                    throw BenchError.mismatch(
                        round: round, row: row, token: token,
                        expected: expected[row][token], actual: sample.tokens[row][token])
                }
            }
        }
        if expected == nil { expected = sample.tokens }
        let different = zip(expected!.flatMap { $0 }, sample.tokens.flatMap { $0 }).filter {
            $0 != $1
        }.count
        let changed = zip(expected!, sample.tokens).filter { $0 != $1 }.count
        let repeatable = repeats[name] == nil || repeats[name] == sample.tokens
        if repeats[name] == nil { repeats[name] = sample.tokens }
        drift = drift || !repeatable || different > 0
        let sha = try digest(sample.tokens)
        let matchesReference = referenceDigest.map { sha == $0.lowercased() }
        drift = drift || matchesReference == false
        var result: [String: Any] = [
            "round": round, "mode": name, "seconds": sample.seconds,
            "tokens_s": Double(rows * steps) / sample.seconds, "peak_bytes": sample.peak,
            "ttft_ms": sample.ttft.map { $0 * 1000 }, "tokens_sha256": sha,
            "changed_positions": different, "changed_rows": changed,
            "repeatable": repeatable, "grouped_rows": sample.grouped,
        ]
        if let matchesReference { result["matches_reference"] = matchesReference }
        if round == 0 && env["QWEN4_BENCH_TOKENS"] == "1" { result["tokens"] = sample.tokens }
        try emit(result)
    }
    if drift { throw BenchError.variantDrift }
}

private func digest(_ tokens: [[Int]]) throws -> String {
    let bytes = try JSONEncoder().encode(tokens)
    return SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
}

func emit(_ record: [String: Any]) throws {
    print(
        String(
            decoding: try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]),
            as: UTF8.self))
    fflush(nil)
}
private func measureHead(
    _ directory: URL, model: Qwen4ExpModel, length: Int, steps: Int, rounds: Int
) throws {
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
    let quant = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    let head = Qwen4MTPHead(config, deltaNorms: true)
    try loadWeights(
        modelDirectory: directory, model: head, perLayerQuantization: quant.perLayerQuantization)
    head.train(false)
    let prompt = (0 ..< length).map { ($0 * 701 + 173) % 100_000 }
    if ProcessInfo.processInfo.environment["QWEN4_BENCH_MTP_SWEEP"] == "1" {
        // A target-only snapshot lacks the pre-mixer stream the head consumes.
        // Build both histories in one pass, branching before the final chunk.
        let cache = try model.newCache(parameters: nil)
        let history = head.newHistory()
        let start = now()
        let points = length > 524288 ? [524288, length] : [length]
        var first = 0
        var drift = false
        for point in points {
            let boundary = ((point - 1) / 512) * 512
            while first < boundary {
                let ids = MLXArray(prompt[first ..< first + 512].map { Int32($0) }).reshaped(1, -1)
                let shifted = MLXArray(prompt[(first + 1) ... (first + 512)].map { Int32($0) })
                    .reshaped(1, -1)
                let stream = model.qwen4Backbone.forwardStreams(ids, cache: cache)
                let next = head.advance(
                    shifted, embeddings: model.qwen4Backbone.embedTokens(shifted),
                    previous: stream, cache: history)
                eval(cache, history, next)
                first += 512
                if first.isMultiple(of: 16384) {
                    print(
                        "progress=\(first) elapsed_s=\(now() - start) active=\(Memory.activeMemory)"
                    )
                    fflush(nil)
                }
            }
            guard history[0].offset == first, history[1].offset == first else {
                throw BenchError.badCheckpoint
            }
            print("mtp_prefix=\(point) history=\(first) elapsed_s=\(now() - start)")
            fflush(nil)
            do {
                try measureHeadBranch(
                    model, head, prompt: Array(prompt[first ..< point]), steps: steps,
                    rounds: rounds,
                    checkpoint: first == 0 ? nil : (cache, history))
            } catch BenchError.variantDrift {
                drift = true
            }
        }
        if drift { throw BenchError.variantDrift }
    } else {
        try measureHeadBranch(
            model, head, prompt: prompt, steps: steps, rounds: rounds, checkpoint: nil)
    }
}

private func measureHeadBranch(
    _ model: Qwen4ExpModel, _ head: Qwen4MTPHead, prompt: [Int], steps: Int, rounds: Int,
    checkpoint: (cache: [KVCache], history: CacheList)?
) throws {
    var original = BatchTokenIterator(
        model: model, maxTokens: steps,
        prefill: PrefillParameters(stepSize: 512), cacheEvaluationPolicy: .attentionDependencies)
    original.insert(prompt: prompt, cache: checkpoint?.cache)
    var reference = [Int]()
    while let events = try original.next() {
        for event in events {
            switch event {
            case .token(_, let t): reference.append(t)
            case .failed(_, let error): throw error
            default: break
            }
        }
    }
    original.synchronizeGeneration()
    guard reference.count == steps else { throw BenchError.incompleteBatch }
    let iterator = try Qwen4MTPGreedyIterator(
        target: model, head: head, prompt: prompt, draftCount: 4,
        prefillStepSize: 512, scratch: true, checkpoint: checkpoint)
    let expected = iterator.proposals(scratch: false)
    var drift = false
    for round in 0 ... rounds {
        for scratch in round.isMultiple(of: 2) ? [false, true] : [true, false] {
            Memory.clearCache()
            Memory.peakMemory = 0
            let active = Memory.activeMemory
            let start = now()
            var differences = 0
            for _ in 0 ..< 10 {
                let ids = iterator.proposals(scratch: scratch)
                differences += zip(expected, ids).filter { $0 != $1 }.count
            }
            drift = drift || differences > 0
            try emit([
                "round": round, "scratch": scratch, "chain_ms": (now() - start) * 100,
                "peak_extra_bytes": Memory.peakMemory - active,
                "changed_positions": differences, "proposal": expected.map(Int.init),
            ])
        }
    }
    let verified = (0 ..< steps).map { _ in iterator.next()! }
    let differences = zip(reference, verified).filter { $0 != $1 }.count
    try emit([
        "proposed": iterator.proposed, "accepted": iterator.accepted,
        "verified": verified, "target": reference, "changed_positions": differences,
    ])
    guard !drift, differences == 0 else { throw BenchError.variantDrift }
}

private func benchmark(wiredGiB value: String) async throws {
    guard let gib = Int(value), let recommended = GPU.maxRecommendedWorkingSetBytes(),
        gib > 0, gib <= (recommended >> 30)
    else { throw BenchError.usage }
    let ticket = WiredFixedPolicy(limit: gib << 30).ticket(size: gib << 30, kind: .active)
    try await ticket.withWiredLimit {
        print("wired_gib=\(gib)")
        try run()
    }
}

do {
    if let limit = ProcessInfo.processInfo.environment["QWEN4_BENCH_WIRED_GIB"] {
        try await benchmark(wiredGiB: limit)
    } else {
        try run()
    }
} catch {
    let message = error as? BenchError
    if case .usage = message {
        print(
            "Usage: Qwen4PrefixBench MODEL_DIR PREFIX_TOKENS ROWS OUTPUT_TOKENS ROUNDS [both|stock|shared]"
        )
    } else {
        print("Benchmark failed: \(error)")
    }
    exit(EXIT_FAILURE)
}
