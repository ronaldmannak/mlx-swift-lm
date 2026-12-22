// Numerical checks only. Keep these separate from the timed replay.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private typealias Snapshot = (logits: MLXArray, features: MLXArray, hidden: MLXArray)

private struct Comparison: Encodable {
    let name: String
    let bits: Int
    let offset: Int
    let mode: VerificationMode
    let rows: Int
    let width: Int
    let index: Int?
    let expected: Int?
    let actual: Int?
    let layerMax: [Float]
    let hiddenMax: Float
    let logitsMax: Float
    let changedIDs: Int

    init(
        name: String, bits: Int, offset: Int, mode: VerificationMode, width: Int,
        reference: Snapshot, candidate: Snapshot, index: Int? = nil
    ) {
        self.name = name
        self.bits = bits
        self.offset = offset
        self.mode = mode
        self.width = width
        self.index = index
        rows = reference.logits.dim(1)
        let delta = abs(reference.features - candidate.features).reshaped(rows, 24, -1)
        let layers = delta.max(axes: [0, 2]).asType(.float32)
        let hidden = abs(reference.hidden - candidate.hidden).max()
        let logits = abs(reference.logits - candidate.logits).max()
        let a = argMax(reference.logits, axis: -1).asType(.int32)
        let b = argMax(candidate.logits, axis: -1).asType(.int32)
        eval(layers, hidden, logits, a, b)
        layerMax = layers.asArray(Float.self)
        hiddenMax = hidden.item(Float.self)
        logitsMax = logits.item(Float.self)
        let wanted = a.asArray(Int32.self)
        let got = b.asArray(Int32.self)
        changedIDs = zip(wanted, got).filter { $0 != $1 }.count
        expected = index == nil ? nil : Int(wanted[rows - 1])
        actual = index == nil ? nil : Int(got[rows - 1])
    }

    func write() throws {
        FileHandle.standardOutput.write(try JSONEncoder().encode(self) + Data([10]))
    }
}

struct VerificationAudit {
    let target: LFM3Model
    let verifier: RowVerifier

    init(_ target: LFM3Model, shared: Bool) throws {
        self.target = target
        verifier = try RowVerifier(target, shared: shared)
    }

    private func input(_ tokens: [Int]) -> MLXArray {
        MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
    }

    private func prefill(_ prompt: [Int]) throws -> [KVCache] {
        let cache = try target.newCache(parameters: nil)
        let tokens = input(prompt)
        let ranges = target.prefillChunks(for: .init(tokens: tokens[0]), prefill: .init())
        let remainder = (ranges.last?.upperBound ?? 0) ..< prompt.count
        for range in ranges + [remainder] {
            let hidden = target.hiddenStates(tokens[0..., range], cache: cache)
            eval(hidden, cache)
        }
        return cache
    }

    private func sequence(
        _ tokens: [Int], cache: [KVCache], chunk: Int, mode: VerificationMode
    ) -> Snapshot {
        var parts = [Snapshot]()
        for i in stride(from: 0, to: tokens.count, by: chunk) {
            let block = Array(tokens[i ..< min(i + chunk, tokens.count)])
            let result = verifier.forward(
                input(block), cache: cache, layers: Array(0 ..< 24), mode: mode)
            eval(result.logits, result.features, result.hidden, cache)
            parts.append(result)
        }
        func join(_ select: (Snapshot) -> MLXArray) -> MLXArray {
            concatenated(parts.map(select), axis: 1)
        }
        return (join { $0.logits }, join { $0.features }, join { $0.hidden })
    }

    // Preserve the whole proposal, including its rejected suffix. Compare through
    // the first changed prediction using only the inputs valid up to that row.
    func failures(_ sample: Sample) throws {
        let ids = sample.control.ids
        let differences = sample.replay.rounds.flatMap { width, rounds in
            rounds.compactMap { round -> (Int, Round, Int)? in
                guard
                    let row = (0 ..< round.emitted).first(where: {
                        round.verified[$0] != ids[round.anchor + 1 + $0]
                    })
                else { return nil }
                return (width, round, row)
            }
        }.sorted { $0.1.anchor < $1.1.anchor }
        guard !differences.isEmpty else { return }
        let cache = try prefill(sample.job.prompt)
        var consumed = 0
        for (width, round, row) in differences {
            while consumed < round.anchor {
                let hidden = target.hiddenStates(input([ids[consumed]]), cache: cache)
                eval(hidden, cache)
                consumed += 1
            }
            try autoreleasepool {
                let tokens = [ids[round.anchor]] + round.proposed
                let reference = sequence(
                    Array(tokens.prefix(row + 1)), cache: cache.map { $0.copy() }, chunk: 1,
                    mode: .native)
                for mode in [
                    VerificationMode.native, .projections, .attention, .grouped, .singleQuery,
                ] {
                    let test = sequence(
                        tokens, cache: cache.map { $0.copy() }, chunk: tokens.count, mode: mode)
                    let part: Snapshot = (
                        test.logits[0..., 0 ... row], test.features[0..., 0 ... row],
                        test.hidden[0..., 0 ... row]
                    )
                    let comparison = Comparison(
                        name: sample.job.name, bits: sample.bits,
                        offset: sample.job.prompt.count + round.anchor, mode: mode, width: width,
                        reference: reference, candidate: part, index: round.anchor + row + 1)
                    guard comparison.expected == ids[round.anchor + row + 1],
                        mode != .native || comparison.actual == round.verified[row]
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "Cannot reproduce the recorded prefix for \(sample.job.name) at anchor \(round.anchor)"
                        )
                    }
                    try comparison.write()
                }
            }
        }
    }

    // Keep two independent caches across consecutive chunks of the known path.
    // No rejected inputs, cache repair, or proposal timing enter this check.
    func chain(name: String, prompt: [Int], tokens: [Int]) throws {
        guard !tokens.isEmpty else { return }
        let base = try prefill(prompt)
        let reference = sequence(tokens, cache: base.map { $0.copy() }, chunk: 1, mode: .native)
        for chunk in [4, 8, 16] {
            try autoreleasepool {
                let test = sequence(
                    tokens, cache: base.map { $0.copy() }, chunk: chunk, mode: .grouped)
                try Comparison(
                    name: name, bits: 0, offset: prompt.count, mode: .grouped, width: chunk - 1,
                    reference: reference, candidate: test
                ).write()
            }
        }
    }

    func run(files: [String]) throws {
        for (i, file) in files.enumerated() {
            let data = try Data(contentsOf: URL(fileURLWithPath: file))
            for line in data.split(separator: 10) {
                let sample = try JSONDecoder().decode(Sample.self, from: line)
                guard (sample.verification ?? "native") == "native",
                    !sample.control.ids.isEmpty, !sample.job.prompt.isEmpty
                else {
                    throw ModelFactoryError.invalidConfiguration("Expected a native replay trace")
                }
                try failures(sample)
                if i == 0 {
                    try chain(
                        name: sample.job.name, prompt: sample.job.prompt,
                        tokens: Array(sample.control.ids.dropLast()))
                    if sample.job.name == "code" {
                        for offset in [241, 497, 1009] {
                            let ids = sample.control.ids
                            try chain(
                                name: "boundary-\(offset)",
                                prompt: (0 ..< offset).map { ids[$0 % ids.count] },
                                tokens: Array(ids.prefix(48)))
                        }
                    }
                }
            }
        }
    }
}
