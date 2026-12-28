// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// Unit tests for `Gemma4.prepare(_:cache:state:prefill:)` chunked prefill.
///
/// The core property under test is **chunk-size invariance**: prefilling the
/// same prompt with a small step size (many chunks) and a step size
/// larger than the prompt (single pass) must agree on the final logits and
/// leave the KV caches at the same offsets. The synthetic config deliberately
/// covers Gemma 4's tricky structures: sliding-window layers whose rotating
/// caches wrap across chunk boundaries, a global-attention layer, KV-shared
/// tail layers, and per-layer inputs.
struct Gemma4ChunkedPrefillTests {

    /// Tiny Gemma4 built from a sparse JSON config (all other fields take
    /// the decoder defaults). 6 text layers with sliding_window_pattern 3
    /// → [sliding, sliding, full, sliding, sliding, full]; the last 2 are
    /// KV-shared, so 4 caches (3 rotating + 1 standard). sliding_window 8
    /// is much smaller than the test prompt, forcing rotation.
    static func makeTinyModel(width: Int = 64, vocabulary: Int = 200, tied: Bool = true) throws
        -> Gemma4
    {
        let json = """
            {
                "text_config": {
                    "hidden_size": \(width),
                    "num_hidden_layers": 6,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 16,
                    "global_head_dim": 32,
                    "vocab_size": \(vocabulary),
                    "tie_word_embeddings": \(tied),
                    "vocab_size_per_layer_input": 200,
                    "num_kv_shared_layers": 2,
                    "hidden_size_per_layer_input": 8,
                    "sliding_window": 8,
                    "sliding_window_pattern": 3,
                    "max_position_embeddings": 4096
                },
                "vision_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 2,
                    "head_dim": 8,
                    "position_embedding_size": 64
                }
            }
            """
        let config = try JSONDecoder().decode(
            Gemma4Configuration.self, from: Data(json.utf8))
        // Pin the initializer weights. Task-local rather than MLXRandom.seed:
        // tests in this suite run concurrently and share the global RNG.
        let model = withRandomState(MLXRandom.RandomState(seed: 42)) {
            Gemma4(config)
        }
        // Run in f16, as real models do.
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.float16) : $0 }
        return model
    }

    /// Token ids well inside the tiny vocabulary.
    fileprivate static func makePrompt(count: Int) -> [Int] {
        (0 ..< count).map { ($0 * 7 + 3) % 199 }
    }

    private static func prefillLogits(
        model: Gemma4, tokens: [Int], windowSize: Int
    ) throws -> (logits: MLXArray, cacheOffsets: [Int]) {
        let cache = try model.newCache(parameters: nil)
        let input = LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
        let result = try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: windowSize))
        guard case .logits(let output) = result else {
            Issue.record("Expected .logits from Gemma4.prepare, got .tokens")
            return (MLXArray(0), [])
        }
        // Final-position logits regardless of how many positions the last
        // forward covered.
        let logits = output.logits[0..., -1, 0...]
        eval(logits)
        return (logits, cache.map { $0.offset })
    }

    @Test(
        "Chunked and single-pass prefill agree on logits and cache offsets",
        arguments: [3, 5, 8, 16])
    func chunkSizeInvariance(chunkSize: Int) throws {
        let model = try Self.makeTinyModel()
        let tokens = Self.makePrompt(count: 37)

        let chunked = try Self.prefillLogits(
            model: model, tokens: tokens, windowSize: chunkSize)
        let singlePass = try Self.prefillLogits(
            model: model, tokens: tokens, windowSize: 1024)

        #expect(chunked.cacheOffsets == singlePass.cacheOffsets)
        #expect(chunked.cacheOffsets.allSatisfy { $0 == tokens.count })

        // Max absolute difference, not allClose: relative error is meaningless
        // here because logits pass through zero.
        let drift = abs(
            chunked.logits.asType(.float32) - singlePass.logits.asType(.float32)
        ).max()
        eval(drift)
        #expect(
            drift.item(Float.self) < 5e-2,
            """
            Final-position logits differ between windowSize=\(chunkSize) and \
            single-pass prefill by \(drift.item(Float.self)) — chunked prefill \
            must be numerically equivalent under causal masking.
            """)
    }

    @Test("Prompt shorter than windowSize takes the single-chunk path")
    func shortPromptSingleChunk() throws {
        let model = try Self.makeTinyModel()
        let tokens = Self.makePrompt(count: 5)

        let result = try Self.prefillLogits(model: model, tokens: tokens, windowSize: 512)
        #expect(result.cacheOffsets.allSatisfy { $0 == tokens.count })
        #expect(result.logits.shape == [1, 200])
    }

    @Test("A .logits model reports monotone progress ending at (total, total)")
    func logitsModelProgressContract() throws {
        let model = try Self.makeTinyModel()
        let tokens = Self.makePrompt(count: 37)

        final class Log: @unchecked Sendable { var events: [[Int]] = [] }
        let log = Log()
        var prefill = PrefillParameters(stepSize: 8)
        prefill.progress = { log.events.append([$0, $1]) }

        let input = LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
        _ = try model.prepare(
            input, cache: try model.newCache(parameters: nil), state: nil, prefill: prefill)

        #expect(log.events.last == [tokens.count, tokens.count])
        #expect(log.events.map { $0[0] } == log.events.map { $0[0] }.sorted())
        #expect(log.events.allSatisfy { $0[1] == tokens.count })
    }

    @Test("Unbatched (1-D) token input is accepted on the text path")
    func unbatchedTokensAccepted() throws {
        let model = try Self.makeTinyModel()
        let tokens = Self.makePrompt(count: 21)

        let cache = try model.newCache(parameters: nil)
        let input = LMInput(tokens: MLXArray(tokens))  // 1-D, no batch axis
        let result = try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: 6))
        guard case .logits(let output) = result else {
            Issue.record("Expected .logits from Gemma4.prepare")
            return
        }
        eval(output.logits)
        #expect(cache.allSatisfy { $0.offset == tokens.count })

        // And it matches the batched run. Same shapes and same chunking, so the
        // two runs are bitwise equal; the tolerance only covers one f16 ulp,
        // which is ~2e-3 at these logit magnitudes.
        let batched = try Self.prefillLogits(model: model, tokens: tokens, windowSize: 6)
        let drift = abs(
            output.logits[0..., -1, 0...].asType(.float32) - batched.logits.asType(.float32)
        ).max()
        eval(drift)
        #expect(
            drift.item(Float.self) < 5e-3,
            "1-D and [1, N] token inputs must produce identical logits.")
    }
}

private struct Gemma4PrefillFixture {
    let model: Gemma4
    let input: LMInput
    let count: Int
    let chunked: Bool
    let vocabulary: Int

    init(
        count: Int, chunked: Bool, bits: Int?, tied: Bool = true, width: Int = 64,
        vocabulary: Int = 200
    ) throws {
        self.count = count
        self.chunked = chunked
        self.vocabulary = vocabulary
        let model = try Gemma4ChunkedPrefillTests.makeTinyModel(
            width: width, vocabulary: vocabulary, tied: tied)
        if let bits {
            quantize(model: model.languageModel, groupSize: 64, bits: bits) { name, _ in
                name == "model.embed_tokens" || name == "lm_head"
            }
            let projection: Module = model.languageModel.lmHead ?? model.textBackbone.embedTokens
            let probe = MLXArray.zeros([1, count, width], dtype: .float16)
            let projected = quantizedVocabularyProjectionInput(probe, projection: projection)
            if !chunked && count >= 97 { try #require(projected.dim(1) < count) }
        }
        model.train(false)
        self.model = model
        input = LMInput(tokens: MLXArray(Gemma4ChunkedPrefillTests.makePrompt(count: count)))
        eval(model, input.text.tokens)
    }

    struct Trial {
        let last: MLXArray
        let cache: [KVCache]
    }

    func run(optimized: Bool) throws -> Trial {
        let cache = try model.newCache(parameters: nil)
        var prefill = PrefillParameters(stepSize: 512, chunking: chunked ? .balanced : .unchunked)
        prefill.mtpLastLogitOnly = optimized
        guard
            case .logits(let result) = try model.prepare(
                input, cache: cache, state: nil, prefill: prefill),
            result.logits.shape == [1, optimized || chunked ? 1 : count, vocabulary]
        else { throw ProjectionProfile.Failure("Unexpected Gemma 4 prefill output") }
        eval(result.logits, cache)
        return Trial(last: result.logits[0..., -1, 0...], cache: cache)
    }

    func compare(_ a: Trial, _ b: Trial) throws {
        try #require(a.last.dtype == b.last.dtype)
        try #require(arrayEqual(a.last, b.last).item(Bool.self))
        try #require(
            argMax(a.last, axis: -1).item(Int.self) == argMax(b.last, axis: -1).item(Int.self))
        try #require(a.cache.count == b.cache.count)
        for (x, y) in zip(a.cache, b.cache) {
            try #require(x.offset == y.offset)
            try #require(x.state.count == y.state.count)
            for (u, v) in zip(x.state, y.state) {
                try #require(u.dtype == v.dtype)
                try #require(arrayEqual(u, v).item(Bool.self))
            }
        }
    }
}

extension Gemma4ChunkedPrefillTests {
    @Test(
        "MTP prefill preserves the complete cache and greedy continuation",
        arguments: [true, false])
    func mtpPrefill(tied: Bool) throws {
        let cases: [(Int, Bool, Int?)] = [
            (1, false, nil), (96, false, 4), (97, false, 4), (512, false, 8), (1027, true, 4),
        ]
        for (count, chunked, bits) in cases {
            try autoreleasepool {
                let fixture = try Gemma4PrefillFixture(
                    count: count, chunked: chunked, bits: bits, tied: tied)
                let reference = try fixture.run(optimized: false)
                let optimized = try fixture.run(optimized: true)
                try fixture.compare(reference, optimized)
                try #require(optimized.cache.allSatisfy { $0.offset == count })
                var token = argMax(reference.last, axis: -1).reshaped(1, 1)
                var state = LMOutput.State()
                state[mtpEmitFlagKey] = true
                for _ in 0 ..< 3 {
                    let input = LMInput.Text(tokens: token)
                    let a = fixture.model(input, cache: reference.cache, state: state)
                    let b = fixture.model(input, cache: optimized.cache, state: state)
                    let h = try #require(a.state?[mtpLastHiddenStatesKey])
                    let k = try #require(b.state?[mtpLastHiddenStatesKey])
                    try #require(arrayEqual(h, k).item(Bool.self))
                    try fixture.compare(
                        .init(last: a.logits, cache: reference.cache),
                        .init(last: b.logits, cache: optimized.cache))
                    token = argMax(a.logits, axis: -1)
                }
            }
        }
    }
}

@Suite(.enabled(if: ProjectionProfile.requested != nil))
struct Gemma4PrefillProjectionProfileTests {
    @Test
    func prefill() throws {
        let profile = try #require(ProjectionProfile.requested)
        for pass in profile.passes {
            for bits in [4, 8] {
                for count in [512, 2048] {
                    try autoreleasepool {
                        let chunked = count > 512
                        let fixture = try Gemma4PrefillFixture(
                            count: count, chunked: chunked, bits: bits, width: 512,
                            vocabulary: 262144)
                        let label =
                            "model=gemma4_prefill dtype=q\(bits) prompt=\(count) step=512 width=512 vocab=262144 "
                            + "chunking=\(chunked ? "balanced" : "unchunked")"
                        try pass.compare(
                            label, reference: "all_logits", candidate: "last_logit",
                            run: fixture.run, verify: fixture.compare)
                    }
                }
            }
        }
    }
}
