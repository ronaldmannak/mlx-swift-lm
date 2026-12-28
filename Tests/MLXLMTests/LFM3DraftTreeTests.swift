// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Draft trees for LFM3: growing them, scoring them in one pass, and generating with them.
@Suite(.serialized)
struct LFM3DraftTreeTests {
    private static let vocabulary = 64
    private static let hidden = 32
    /// The convolution width of the tiny target.
    private static let window = 3

    /// Every layer type, with a sliding window that is shorter than the prompts and trees.
    private func target() throws -> LFM3Model {
        let configuration = try JSONDecoder().decode(
            LFM3Configuration.self,
            from: Data(
                """
                {
                    "model_type": "lfm3", "vocab_size": \(Self.vocabulary),
                    "hidden_size": \(Self.hidden), "intermediate_size": 48,
                    "num_hidden_layers": 6, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 16, "norm_eps": 1e-5,
                    "conv_L_cache": \(Self.window), "sliding_window": 4,
                    "layer_types": [
                        "conv", "sliding_attention", "full_attention", "conv",
                        "sliding_attention", "full_attention"
                    ]
                }
                """.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = LFM3Model(configuration)
            eval(model)
            return model
        }
    }

    private func drafter() -> DFlash2DraftModel {
        var config = DFlash2Configuration()
        config.hiddenSize = Self.hidden
        config.hiddenLayers = 2
        config.attentionHeads = 4
        config.kvHeads = 2
        config.headDim = 16
        config.intermediateSize = 48
        config.vocabularySize = Self.vocabulary
        config.interleavedRoPE = true
        config.layerTypes = ["full_attention", "full_attention"]
        config.isCausal = false
        config.dflash.maskTokenId = 1
        config.dflash.convGroupSize = 4
        config.dflash.selectorRank = 8
        config.dflash.targetLayerIds = [2, 5]
        return withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = DFlash2DraftModel(config)
            eval(model)
            return model
        }
    }

    /// Random log probabilities and distinct candidates for a block of 15 positions.
    private func randomTree(
        seed: UInt64, nodes: Int = 15, chain: Bool = false
    ) -> (tree: DFlash2DraftTree, scores: [[[Float]]], candidates: [[Int32]]) {
        let (scores, order) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (
                logSoftmax(MLXRandom.normal([15, 16, 16]) * 2, axis: -1),
                argSort(MLXRandom.uniform(0 ..< 1, [15, Self.vocabulary]), axis: -1)
            )
        }
        let candidates = order[0..., ..<16].asType(.int32)
        let flat = scores.asArray(Float.self)
        let ids = candidates.asArray(Int32.self)
        return (
            DFlash2DraftTree(
                logProbabilities: scores, candidates: candidates,
                anchor: MLXArray([Int32(9)]), nodes: nodes, window: Self.window, chain: chain),
            (0 ..< 15).map { d in
                (0 ..< 16).map { p in Array(flat[((d * 16 + p) * 16)...].prefix(16)) }
            },
            (0 ..< 15).map { Array(ids[($0 * 16)...].prefix(16)) }
        )
    }

    /// Rows from the anchor to `row`, both included.
    private func path(to row: Int, parents: [Int]) -> [Int] {
        row == 0 ? [0] : path(to: parents[row], parents: parents) + [row]
    }

    @Test(arguments: [(15, false), (5, false), (15, true)])
    func growsTheLikeliestPaths(nodes: Int, chain: Bool) {
        for seed in 0 ..< 8 as Range<UInt64> {
            let (tree, scores, candidates) = randomTree(seed: seed, nodes: nodes, chain: chain)

            // A direct search over every open child.
            struct Row {
                var token: Int32 = 9
                var parent = -1
                var depth = 0
                var slot = 0
                var total: Float = 0
            }
            var rows = [Row()]
            var used = Set<[Int]>()
            for _ in 0 ..< nodes {
                var best: Row?
                for (parent, row) in rows.enumerated()
                where row.depth < 15 && (!chain || parent == rows.count - 1) {
                    for slot in 0 ..< 16 where !used.contains([parent, slot]) {
                        let total = row.total + scores[row.depth][row.slot][slot]
                        if total > best?.total ?? -.infinity {
                            best = Row(
                                token: candidates[row.depth][slot], parent: parent,
                                depth: row.depth + 1, slot: slot, total: total)
                        }
                    }
                }
                used.insert([best!.parent, best!.slot])
                rows.append(best!)
            }

            let parents = rows.map(\.parent)
            #expect(tree.tokens.asArray(Int32.self) == rows.map(\.token))
            #expect(tree.parents.asArray(Int32.self) == parents.map(Int32.init))
            #expect(tree.layout.depths.asArray(Int32.self) == rows.map { Int32($0.depth) })
            let paths = rows.indices.map { path(to: $0, parents: parents) }
            let ancestors: [Bool] = paths.flatMap { path in
                rows.indices.map { path.contains($0) }
            }
            #expect(tree.layout.ancestors.asArray(Bool.self) == ancestors)
            // Two state rows come before the block's rows.
            let windows: [Int32] = paths.flatMap { path -> [Int32] in
                let inputs: [Int] = [0, 1] + path.map { $0 + 2 }
                return inputs.suffix(Self.window).map { Int32($0) }
            }
            #expect(tree.layout.windows.asArray(Int32.self) == windows)
        }
    }

    @Test func acceptsTheTargetsOwnPath() {
        let (tree, _, _) = randomTree(seed: 3)
        let tokens = tree.tokens.asArray(Int32.self)
        let parents = tree.parents.asArray(Int32.self).map(Int.init)
        for row in tokens.indices {
            // The target agrees with the path to `row`, then picks a token nobody drafted.
            let path = path(to: row, parents: parents)
            var choices = [Int32](repeating: -1, count: tokens.count)
            for (parent, child) in zip(path, path.dropFirst()) { choices[parent] = tokens[child] }
            choices[row] = 1000
            let outcome = tree.accept(MLXArray(choices))
            #expect(outcome.path.kept.item(Int.self) == path.count)
            let kept = Array(outcome.path.rows.asArray(Int32.self).prefix(path.count))
            #expect(kept == path.map { Int32($0) })
            #expect(outcome.next.item(Int32.self) == 1000)
            let packed = outcome.packed.asArray(Int32.self)
            #expect(Int(packed[0]) == path.count)
            let emitted: [Int32] = path.dropFirst().map { tokens[$0] } + [1000]
            #expect(Array(packed[1 ... path.count]) == emitted)
        }
    }

    /// Each row of a pass must score as if its path were decoded alone, before and after
    /// a commit, on both sides of the sliding window and past a buffer's first growth.
    @Test(arguments: [2, 3, 5, 19])
    func treeRowsMatchDecodingEachPath(promptLength: Int) throws {
        let model = try target()
        let prompt = (0 ..< promptLength).map { Int32(($0 * 7 + 3) % Self.vocabulary) }
        func logits(after ids: [Int32]) throws -> MLXArray {
            let cache = try model.newCache(parameters: nil)
            var last = model(MLXArray(prompt).expandedDimensions(axis: 0), cache: cache)
            for id in ids {
                last = model(MLXArray([id]).expandedDimensions(axis: 0), cache: cache)
            }
            return last[0, -1]
        }

        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(prompt).expandedDimensions(axis: 0), cache: cache))
        var state = try LFM3TreeState(cache, model: model.model)
        var committed = [Int32]()
        var position = promptLength
        var bounds = position ... position
        for seed in 20 ..< 23 as Range<UInt64> {
            let (tree, _, _) = randomTree(seed: seed)
            let tokens = tree.tokens.asArray(Int32.self)
            let parents = tree.parents.asArray(Int32.self).map(Int.init)
            let pass = state.score(
                tree.tokens, layout: tree.layout, position: MLXArray([Int32(position)]),
                bounds: bounds, model: model.model, capture: [2, 5])
            let scored = model.projectLogits(pass.hidden)[0]
            #expect(pass.features.shape == [1, 16, 2 * Self.hidden])
            for row in tokens.indices {
                let ids = path(to: row, parents: parents).map { tokens[$0] }
                // TF32 rounds a block differently from single tokens, by up to 0.019 here.
                expectClose(
                    scored[row], try logits(after: committed + ids), atol: 1e-4,
                    reducedAtol: 4e-2)
            }

            // Keep a path that branches off, so the committed rows aren't contiguous.
            let row = tokens.indices.last { path(to: $0, parents: parents).count > 2 } ?? 1
            let rows = path(to: row, parents: parents)
            let padded = rows + Array(repeating: 0, count: tokens.count - rows.count)
            state.commit(
                pass,
                path: LFM3TreePath(
                    rows: MLXArray(padded.map(Int32.init)), kept: MLXArray([Int32(rows.count)])),
                at: position)
            committed += rows.map { tokens[$0] }
            bounds = (position + 1) ... (position + tokens.count)
            position += rows.count
        }
    }

    @Test func rejectsMalformedTreeInputs() throws {
        let model = try target()
        let draft = drafter()
        let cache = try model.newCache(parameters: nil)
        let features = MLXArray.zeros([1, 2, 2 * Self.hidden])
        func make(_ input: MLXArray, context: [MLXArray] = [], nodes: Int = 15) throws {
            _ = try LFM3TreeDecoder(
                anchor: 1, features: input, context: context, cache: cache,
                target: model, drafter: draft, nodes: nodes)
        }
        for count in [0, -1, 16] {
            #expect(throws: ModelFactoryError.self) { try make(features, nodes: count) }
        }
        #expect(throws: ModelFactoryError.self) { try make(MLXArray([1])) }
        #expect(throws: ModelFactoryError.self) { try make(features, context: [features]) }
        let malformed = Array(repeating: MLXArray([1]), count: 4)
        #expect(throws: ModelFactoryError.self) { try make(features, context: malformed) }
        var context = draft.projectContext(features, position: 0)
        context[1] = MLXArray.zeros([1, 2, 3, 16])
        #expect(throws: ModelFactoryError.self) { try make(features, context: context) }
    }

    @Test(arguments: [Float(0), 0.6])
    func boundedTreeDoesNotScheduleAnUnusedFinalPass(temperature: Float) throws {
        let model = try target()
        let draft = drafter()
        func make() throws -> LFM3TreeDecoder {
            let cache = try model.newCache(parameters: nil)
            let prompt = MLXArray(Int32(1) ... 11).reshaped(1, -1)
            let rows = model.replayHidden(prompt, cache: cache, layers: draft.targetLayerIds)
            return try LFM3TreeDecoder(
                anchor: 7, features: rows.features, cache: cache, target: model, drafter: draft,
                temperature: temperature, randomState: MLXRandom.RandomState(seed: 5))
        }
        var control = try make()
        var expected = [Int]()
        while expected.count < 25 { expected += control.next() }
        for limit in [1, 4, 16, 25] {
            var tree = try make()
            var actual = [Int]()
            var consumed = 0
            while actual.count < limit {
                let batch = tree.next(remainingTokens: limit - actual.count)
                try #require(!batch.tokens.isEmpty)
                actual += batch.tokens
                consumed += 1
            }
            #expect(actual == Array(expected.prefix(limit)))
            #expect(tree.scheduledRounds == consumed)
            let after = tree.next()
            #expect(after.isEmpty)
        }
        var stopping = try make()
        let first = stopping.next(remainingTokens: 16, stopTokens: [expected[0]])
        #expect(first.tokens == [expected[0]])
        #expect(stopping.scheduledRounds == 1)
    }

    /// Whatever the drafter proposes, output must be the target's own: its likeliest token,
    /// or the one that one-token decoding draws with the same seed. The drafter's context
    /// can come from a saved prompt.
    @Test(arguments: [false, true], [Float(0), 0.6])
    func generatesTheTargetsOwnTokens(chain: Bool, temperature: Float) throws {
        let model = try target()
        let draft = drafter()
        let prompt = (0 ..< 11).map { Int32(($0 * 5 + 2) % Self.vocabulary) }
        let count = 200

        let parameters = GenerateParameters(temperature: temperature, seed: 7)
        let sampler = parameters.sampler()
        var expected = [Int]()
        var rows = [MLXArray]()
        let serial = try model.newCache(parameters: nil)
        var input = MLXArray(prompt).expandedDimensions(axis: 0)
        while expected.count < count {
            rows.append(model(input, cache: serial)[0..., -1, 0...])
            let id = sampler.sample(logits: rows.last!).item(Int.self)
            expected.append(id)
            input = MLXArray([Int32(id)]).expandedDimensions(axis: 0)
        }

        let cache = try model.newCache(parameters: nil)
        let (hidden, features) = model.replayHidden(
            MLXArray(prompt).expandedDimensions(axis: 0), cache: cache,
            layers: draft.targetLayerIds)
        let randomState = MLXRandom.RandomState(seed: 7)
        let last = model.projectLogits(hidden)[0..., -1, 0...]
        let first =
            temperature == 0
            ? argMax(last, axis: -1)
            : categorical(last * (1 / temperature), key: randomState.next())
        var output = [first.item(Int.self)]
        let split = 8
        var decoder = try LFM3TreeDecoder(
            anchor: output[0], features: features[0..., split..., 0...],
            context: draft.projectContext(features[0..., ..<split, 0...], position: 0),
            cache: cache, target: model, drafter: draft, chain: chain,
            temperature: temperature, randomState: randomState)
        while output.count < count { output += decoder.next() }
        guard temperature > 0,
            let index = zip(output, expected).enumerated().first(where: { $1.0 != $1.1 })?.offset
        else {
            #expect(Array(output.prefix(count)) == expected)
            return
        }
        // A draw picks the token whose share of the cumulative probability holds a random
        // number. TF32 moves that share by 0.0006 here, and reading another row's logits by
        // 0.02. Full precision may not move it past the number.
        let keys = MLXRandom.RandomState(seed: 7)
        let key = (0 ... index).map { _ in keys.next() }.last!
        let number = MLXRandom.uniform(0 ..< 1, [1], key: key).item(Float.self)
        let upper = cumsum(softmax(rows[index][0] / temperature)).asArray(Float.self)
        func distance(_ token: Int) -> Float {
            max(0, (token == 0 ? 0 : upper[token - 1]) - number, number - upper[token])
        }
        #expect(distance(expected[index]) < 1e-5)
        #expect(
            distance(output[index]) < MatmulPrecision.tolerance(float32: Float(0), reduced: 2e-3))
    }
}
