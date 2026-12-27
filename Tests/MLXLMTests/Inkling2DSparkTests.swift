// Copyright © 2026 Apple Inc.

// Speculative decoding of a tiny random Inkling 2 Mini with its bundled DSpark draft.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@_spi(Pico) @testable import MLXLMCommon

/// Inkling 2 Mini at the size of `Inkling2Tests`' models, 14 layer visits, with a draft whose
/// local layers see 4 context positions and whose block proposes 3 tokens.
private func dsparkConfigJSON(targetLayers: [Int] = [1, 4, 9, 14], headDim: Int = 16) -> String {
    """
    {
        "model_type": "inkling2_loop", "image_token_id": 127,
        "text_config": {
            "hidden_size": 64, "num_hidden_layers": 8, "vocab_size": 128,
            "unpadded_vocab_size": 120, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": \(headDim), "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2, "swa_head_dim": \(headDim), "sliding_window_size": 8,
            "local_layer_ids": [0, 1, 2, 3, 4, 6], "d_rel": 4, "rel_extent": 8,
            "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 3.0, "rel_l2_clip_threshold": 2.0,
            "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 3,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 64,
            "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 2.0,
            "final_logit_softcapping": 30.0,
            "loop_config": {"core_start": 3, "core_end": 6, "num_passes": 3,
                "gate_rank": 8, "is_varloop": false}
        },
        "mtp_config": {
            "hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96,
            "max_position_embeddings": 4096, "q_bias": false, "o_bias": false,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "local_layer_ids": [0, 2],
            "sliding_window_size": 4, "block_size": 4, "markov_rank": 8,
            "markov_head_type": "rnn_hidden", "target_layer_ids": \(targetLayers)
        }
    }
    """
}

private let vocabulary = 120

private func dsparkConfiguration(targetLayers: [Int] = [1, 4, 9, 14]) throws
    -> Inkling2DSparkConfiguration
{
    try JSONDecoder().decode(
        Inkling2DSparkConfiguration.self,
        from: Data(dsparkConfigJSON(targetLayers: targetLayers).utf8))
}

/// Random weights at the reference's scale: norms and clip scales near one, other weights
/// normal over the square root of their fan-in.
private func randomize(_ model: Module, seed: UInt64) {
    MLXRandom.seed(seed)
    let weights = model.parameters().flattened().map { name, value -> (String, MLXArray) in
        if name.hasSuffix("norm.weight") || name.hasSuffix("l2_clip.scale") {
            return (name, 1 + 0.1 * MLXRandom.normal(value.shape))
        }
        let fanIn = value.ndim > 1 ? value.dim(-1) : 16
        return (name, MLXRandom.normal(value.shape) * pow(Float(fanIn), -0.5))
    }
    model.update(parameters: ModuleParameters.unflattened(weights))
    eval(model)
}

private func makeTarget() throws -> Inkling2Model {
    let model = Inkling2Model(try dsparkConfiguration().target)
    randomize(model, seed: 0)
    return model
}

private func makeDraft(seed: UInt64 = 5) throws -> Inkling2DSparkDraftModel {
    let draft = Inkling2DSparkDraftModel(try dsparkConfiguration())
    randomize(draft, seed: seed)
    return draft
}

private func prompt(_ length: Int) -> LMInput {
    LMInput(tokens: MLXArray((0 ..< length).map { Int32(($0 * 7 + 3) % vocabulary) }))
}

/// Parameters whose cache can step back over a whole block.
private func speculative(maxTokens: Int, rewind: Int = 4) throws -> GenerateParameters {
    var parameters = GenerateParameters(maxTokens: maxTokens, temperature: 0)
    parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: rewind))
    return parameters
}

/// What plain decoding samples at `temperature`, seeded, and the same parameters with a
/// rewind window for a speculative run.
private func sampled(
    _ model: any LanguageModel, _ input: LMInput, maxTokens: Int, temperature: Float,
    topP: Float = 1
) throws -> (tokens: [Int], speculative: GenerateParameters) {
    var parameters = GenerateParameters(maxTokens: maxTokens, temperature: temperature, topP: topP)
    parameters.seed = 7
    var iterator = try TokenIterator(input: input, model: model, parameters: parameters)
    var tokens = [Int]()
    while let token = iterator.next() { tokens.append(token) }
    parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 4))
    return (tokens, parameters)
}

private func greedy(_ model: any LanguageModel, _ input: LMInput, maxTokens: Int) throws -> [Int] {
    var iterator = try TokenIterator(
        input: input, model: model,
        parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0))
    var tokens = [Int]()
    while let token = iterator.next() { tokens.append(token) }
    return tokens
}

private func onCPU<R>(_ body: () throws -> R) rethrows -> R {
    try Device.withDefaultDevice(.cpu, body)
}

/// Proposes the target's own continuation, right for a scripted number of proposals per round
/// and wrong after, so rounds keep every count from none to all. It draws nothing from the
/// request's random stream, so it also runs with a temperature.
private final class ScriptedDrafter: Module, MTPDrafterModel {
    let expected: [Int]
    let promptLength: Int
    let rightProposals: [Int]
    private var round = 0

    init(expected: [Int], promptLength: Int, rightProposals: [Int]) {
        self.expected = expected
        self.promptLength = promptLength
        self.rightProposals = rightProposals
    }

    var requiresSharedTargetKV: Bool { false }
    var requiresGreedySampling: Bool { false }

    func validateCompatibility(with target: any LanguageModel) throws {}

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        // The round's first token sits at `queryOffset`.
        let index = queryOffset - promptLength
        let right = rightProposals[round % rightProposals.count]
        round += 1
        let proposals = (1 ..< blockSize).map { step -> Int32 in
            let token = index + step < expected.count ? expected[index + step] : 0
            return Int32(step <= right ? token : (token + 1) % vocabulary)
        }
        return MLXArray(proposals).reshaped(1, -1)
    }
}

@Suite(.serialized)
struct Inkling2DSparkTests {
    @Test(
        "Ordered CPU logits keep ordinary attention strides before and after wrap",
        arguments: [8, 19])
    func orderedRingLogits(promptLength: Int) throws {
        try onCPU {
            let model = try makeTarget()
            let input = prompt(promptLength)
            let ordinary = try model.newCache(parameters: nil)
            let rewindable = try model.newCache(parameters: speculative(maxTokens: 4))
            let prefill = PrefillParameters(stepSize: 8, chunking: .remainder)
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpTargetLayerIdsKey] = [1, 4, 9, 14]
            let control = try model.prepare(input, cache: ordinary, state: nil, prefill: prefill)
            let candidate = try Inkling2Verification.$ordered.withValue(true) {
                try model.prepare(input, cache: rewindable, state: state, prefill: prefill)
            }
            guard case .logits(let expected) = control, case .logits(let actual) = candidate else {
                Issue.record("Inkling 2 prefill must project its final token")
                return
            }
            #expect(arrayEqual(expected.logits, actual.logits).item(Bool.self))
            #expect(actual.state?[mtpLastHiddenStatesKey]?.dim(1) == promptLength)
            let tokens = MLXArray([Int32(9), 116, 29])
            let rows = (0 ..< 3).map { i in
                model(
                    LMInput.Text(tokens: tokens[.newAxis, i ..< i + 1]), cache: ordinary,
                    state: nil
                ).logits
            }
            let block = Inkling2Verification.$ordered.withValue(true) {
                model(
                    LMInput.Text(tokens: tokens[.newAxis, 0...]), cache: rewindable,
                    state: actual.state
                ).logits
            }
            #expect(arrayEqual(concatenated(rows, axis: 1), block).item(Bool.self))
        }
    }

    @Test(
        "Deterministic DSpark matches chunked prefill and wrapped decode without changing the model",
        arguments: [false, true], [Float(0), 0.8])
    func requestOrderedVerification(metal: Bool, temperature: Float) throws {
        try Device.withDefaultDevice(metal ? .gpu : .cpu) {
            let configuration = try JSONDecoder().decode(
                Inkling2DSparkConfiguration.self,
                from: Data(dsparkConfigJSON(headDim: metal ? 128 : 16).utf8))
            let model = Inkling2Model(configuration.target)
            let draft = Inkling2DSparkDraftModel(configuration)
            randomize(model, seed: 0)
            randomize(draft, seed: 5)
            if metal {
                let modules: [Module] = [model, draft]
                for module in modules {
                    module.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
                    module.train(false)
                }
            }
            model.orderedVerification = false
            // The last three prompt positions have the same width as a verify block.
            let input = prompt(19)
            var parameters = GenerateParameters(
                maxTokens: 12, temperature: temperature, topP: 0.9, logProbabilities: 1,
                prefill: .init(stepSize: 8, chunking: .remainder), seed: 7)
            var control = try TokenIterator(input: input, model: model, parameters: parameters)
            var expected = [GenerateTokenLogProbability]()
            while control.next() != nil {
                expected.append(try #require(control.lastLogProbabilities).materialize().chosen)
            }
            #expect(expected.count == 12)
            parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 4))
            for width in 2 ... 4 {
                var iterator = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: model, drafter: draft,
                    parameters: parameters, blockSize: width)
                var actual = [GenerateTokenLogProbability]()
                while iterator.next() != nil {
                    actual.append(try #require(iterator.lastLogProbabilities).materialize().chosen)
                }
                #expect(actual.map(\.token) == expected.map(\.token))
                if metal {
                    for (a, b) in zip(actual, expected) {
                        #expect(abs(a.logProbability - b.logProbability) < 1e-5)
                    }
                } else {
                    #expect(actual == expected)
                    let stats = try #require(iterator.speculativeDecodingTelemetry)
                    #expect(stats.targetModelCallCount == stats.targetVerifiedTokenCount)
                }
                #expect(iterator.proposedCount > 0)
                #expect(iterator.passthroughReason == nil)
                #expect(!model.orderedVerification && !Inkling2Verification.ordered)
            }
        }
    }

    @Test("A deterministic block stops before a capacity-limited cache would wrap")
    func orderedVerificationCapacityLimit() throws {
        try onCPU {
            let model = try makeTarget()
            let input = prompt(11)
            var parameters = GenerateParameters(maxTokens: 8, temperature: 0)
            parameters.kvCache = KVCacheConfiguration(capacity: try .init(maxTokens: 12))
            let expected = Array(
                try TokenIterator(input: input, model: model, parameters: parameters))
            parameters.kvCache?.rewind = try .init(maxTokens: 4)
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: model, drafter: try makeDraft(),
                parameters: parameters, blockSize: 4)
            let output = Array(AnyIterator { iterator.next() })
            #expect(output == expected)
            #expect(iterator.proposedCount == 0)
            #expect(iterator.passthroughReason?.contains("cache capacity") == true)
        }
    }

    @Test func sharedVocabularyKeepsOrderedLogits() throws {
        let layer = Linear(2304, 512, bias: false)
        layer.apply { $0.asType(.bfloat16) }
        let q = QuantizedLinear(layer, groupSize: 64, bits: 8)
        let config = try dsparkConfiguration().target.text
        for width in 2 ... 4 {
            let x = sin(MLXArray(0 ..< width * 2304).asType(.float32)).asType(.bfloat16).reshaped(
                1, width, 2304)
            let control = decodeOrderProjection(q, x, decodeOrder: true)
            let shared = try #require(sharedVerificationProjection(q, x, bits: 8))
            #expect(arrayEqual(control, shared).item(Bool.self))
            let logits = inkling2Logits(x, lmHead: q, configuration: config, decodeOrder: true)
            let candidate = Inkling2Verification.$shareHead.withValue(true) {
                inkling2Logits(x, lmHead: q, configuration: config, decodeOrder: true)
            }
            #expect(arrayEqual(logits, candidate).item(Bool.self))
            #expect(sharedVerificationProjection(q, x, bits: 6) == nil)
            #expect(sharedVerificationProjection(q, x.asType(.float32), bits: 8) == nil)
        }
    }

    @Test("The model selects ordered verification, which keeps every bit of one-token decoding")
    func orderedVerificationIsAModelSetting() throws {
        try Device.withDefaultDevice(.gpu) {
            let config = try JSONDecoder().decode(
                Inkling2DSparkConfiguration.self, from: Data(dsparkConfigJSON(headDim: 128).utf8))
            let model = Inkling2Model(config.target)
            randomize(model, seed: 0)
            model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            model.train(false)
            #expect(!model.orderedVerification && !model.supportsChunkedPromptPrefill)
            model.orderedVerification = true
            #expect(model.supportsChunkedPromptPrefill)

            // Past the 8-position window, so a sliding layer's ring has wrapped.
            let cache = try model.newCache(parameters: speculative(maxTokens: 8))
            eval(model(prompt(21).text[text: .newAxis], cache: cache, state: nil).logits, cache)
            let tokens = MLXArray([Int32(11), 5, 90, 42])
            let single = cache.map { $0.copy() }
            let rows = (0 ..< 4).map { i -> MLXArray in
                let row = model(
                    LMInput.Text(tokens: tokens[.newAxis, i ..< i + 1]), cache: single, state: nil
                ).logits
                eval(row, single)
                return row
            }
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            let storage = KVCacheStorage(cache, plan: .disabled)
            let round = try #require(storage.beginRound(maximumPositions: 4))
            let verified = model(
                LMInput.Text(tokens: tokens[.newAxis, 0...]), cache: round.caches, state: state)
            #expect(
                arrayEqual(verified.logits, concatenated(rows, axis: 1)).item(Bool.self))
        }
    }

    @Test(
        "Lookup verifies copied tokens and keeps the DSpark context on rejection",
        arguments: [Int32(0), 1])
    func promptLookup(source: Int32) throws {
        try onCPU {
            let model = try makeTarget()
            // A zero vocabulary projection makes every greedy target token zero.
            model.lmHead.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", MLXArray.zeros(like: model.lmHead.weight))
                ]))
            let tokens =
                [Int32](repeating: 0, count: 6) + [source, 1, 2, 3]
                + [Int32](repeating: 0, count: 5)
            let input = LMInput(tokens: MLXArray(tokens))
            let expected = try greedy(model, input, maxTokens: 8)
            #expect(expected == Array(repeating: 0, count: 8))
            for enabled in [false, true] {
                var params = try speculative(maxTokens: 8)
                params.usePromptLookup = enabled
                var iterator = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: model, drafter: try makeDraft(),
                    parameters: params, blockSize: 4)
                var result = [Int]()
                while let token = iterator.next() { result.append(token) }
                #expect(result == expected)
                #expect(iterator.passthroughReason == nil)
                #expect((iterator.promptLookupRounds > 0) == enabled)
                let stats = try #require(iterator.speculativeDecodingTelemetry)
                #expect(stats.draftModelCallCount + iterator.promptLookupRounds == stats.roundCount)
                if enabled && source == 1 {
                    #expect(iterator.promptLookupAccepted == 0)
                    #expect(stats.draftModelCallCount > 0)
                }
            }
        }
    }

    @Test("Copies from the prompt keep the greedy tokens without a draft model")
    func promptCopies() throws {
        try onCPU {
            let model = try makeTarget()
            let prompt = (0 ..< 29).map { $0 % 9 + 3 }
            let input = LMInput(tokens: MLXArray(prompt.map { Int32($0) }))
            let expected = try greedy(model, input, maxTokens: 64)
            // Random weights never repeat the prompt, so the lookup also gets the reply with a
            // few tokens changed. The model still reads only the prompt.
            let edited = expected.enumerated().map { $0 % 11 == 10 ? $1 + 1 : $1 }
            var iterator = PromptCopyTokenIterator(
                try TokenIterator(
                    input: input, model: model, parameters: try speculative(maxTokens: 64)),
                prompt: edited + prompt, blockSize: 4)
            var result = [Int]()
            while let token = iterator.next() { result.append(token) }
            #expect(result == expected)
            let stats = try #require(iterator.speculativeDecodingTelemetry)
            #expect(stats.acceptedDraftTokenCount > 10)
            #expect(stats.rejectedDraftTokenCount > 0)
        }
    }

    @Test("Lookup matches the complete suffix and handles signed token IDs")
    func promptLookupSuffix() {
        var history = VerifiedPromptLookup()
        let prefix: [Int32] = [1, 2, 3, -1, .max, 5]
        history.append(prefix + [6, 7, 8] + prefix)
        #expect(history.copied(limit: 1) == nil)
        #expect(history.copied(limit: 3) == [6, 7, 8])
        history.append([6, 9], accepted: 1)
        #expect(history.copyAccepted == 1)
        #expect(history.copied(limit: 3) == nil)
    }

    @Test(
        "Rounds that keep none to all of their proposals give the greedy tokens",
        arguments: [5, 21])
    func roundsRewindExactly(promptLength: Int) throws {
        try onCPU {
            let target = try makeTarget()
            let input = prompt(promptLength)
            let expected = try greedy(target, input, maxTokens: 24)
            let drafter = ScriptedDrafter(
                expected: expected, promptLength: promptLength, rightProposals: [0, 3, 1, 2])
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: drafter,
                parameters: try speculative(maxTokens: 24), blockSize: 4)
            var output = [Int]()
            while let token = iterator.next() { output.append(token) }

            #expect(output == expected)
            #expect(iterator.passthroughReason == nil)
            #expect(iterator.acceptedCount > 0)
            #expect(iterator.acceptedCount < iterator.proposedCount)
        }
    }

    @Test(
        "With a temperature, rounds that keep none to all of their proposals sample plain decoding's tokens",
        arguments: [5, 21])
    func sampledRoundsRewindExactly(promptLength: Int) throws {
        try onCPU {
            let target = try makeTarget()
            let input = prompt(promptLength)
            let (expected, parameters) = try sampled(
                target, input, maxTokens: 24, temperature: 0.8)
            let drafter = ScriptedDrafter(
                expected: expected, promptLength: promptLength, rightProposals: [0, 3, 1, 2])
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: drafter, parameters: parameters,
                blockSize: 4)
            var output = [Int]()
            while let token = iterator.next() { output.append(token) }

            #expect(output == expected)
            #expect(iterator.passthroughReason == nil)
            #expect(iterator.acceptedCount > 0)
            #expect(iterator.acceptedCount < iterator.proposedCount)
        }
    }

    @Test(
        "With a temperature, the bundled draft samples plain decoding's tokens",
        arguments: [(Float(1.0), Float(1.0), 2), (0.7, 0.9, 4)])
    func draftKeepsSampledTokens(temperature: Float, topP: Float, blockSize: Int) throws {
        try onCPU {
            let target = try makeTarget()
            let input = prompt(13)
            let (expected, parameters) = try sampled(
                target, input, maxTokens: 20, temperature: temperature, topP: topP)
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: try makeDraft(),
                parameters: parameters, blockSize: blockSize)
            var output = [Int]()
            while let token = iterator.next() { output.append(token) }

            #expect(output == expected)
            #expect(iterator.passthroughReason == nil)
            #expect(iterator.proposedCount > 0)
        }
    }

    @Test("Without a rewind window the target cannot stage a round")
    func needsRewindWindow() throws {
        let target = try makeTarget()
        let drafter = ScriptedDrafter(expected: [], promptLength: 5, rightProposals: [0])
        #expect(throws: (any Error).self) {
            _ = try MTPSpeculativeTokenIterator(
                input: prompt(5), mainModel: target, drafter: drafter,
                parameters: GenerateParameters(maxTokens: 8, temperature: 0), blockSize: 4)
        }
    }

    @Test(
        "Drafting with the bundled draft gives the greedy tokens", arguments: [2, 4])
    func draftKeepsGreedyTokens(blockSize: Int) throws {
        try onCPU {
            let target = try makeTarget()
            let input = prompt(13)
            let expected = try greedy(target, input, maxTokens: 20)
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: try makeDraft(),
                parameters: try speculative(maxTokens: 20), blockSize: blockSize)
            var output = [Int]()
            while let token = iterator.next() { output.append(token) }

            #expect(output == expected)
            #expect(iterator.passthroughReason == nil)
            #expect(iterator.proposedCount > 0)
        }
    }

    @Test func confidenceKeepsOnlyContiguousRows() throws {
        try onCPU {
            var state = try makeDraft().makeState(parameters: nil)
            let ids = MLXArray([Int32(4), 8, 15]).reshaped(1, 3)
            state.minimumDSparkConfidence = 0.5
            for (index, scores) in [[Float.nan, 1, 1], [0.5, 0.4, 1], [1, 1, 0], [1, 1, 1]]
                .enumerated()
            {
                let kept = state.confidentPrefix(ids, scores: MLXArray(scores))
                #expect(kept.shape == [1, index])
                #expect(kept.asArray(Int32.self) == Array([Int32(4), 8, 15].prefix(index)))
            }
        }
    }

    @Test func declinedProposalsAdvanceTheTargetAndDrafter() throws {
        try onCPU {
            let target = try makeTarget()
            let input = prompt(13)
            let expected = try greedy(target, input, maxTokens: 20)
            var p = try speculative(maxTokens: 20)
            p.usePromptLookup = true
            p.minimumDSparkConfidence = 1
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: try makeDraft(), parameters: p,
                blockSize: 4)
            var output = [Int]()
            while let token = iterator.next() { output.append(token) }
            #expect(output == expected)
            #expect(iterator.passthroughReason == nil)
            #expect(iterator.dsparkEditPlainSteps > 0)
            #expect(iterator.speculativeDecodingTelemetry != nil)
        }
    }

    @Test("The target emits the taps the draft names, from the embeddings to the final state")
    func targetEmitsTaps() throws {
        try onCPU {
            let target = try makeTarget()
            let text = target.model.languageModel
            let tokens = prompt(6).text.tokens[.newAxis]
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpTargetLayerIdsKey] = [0, 9, 14]
            let output = target(
                LMInput.Text(tokens: tokens), cache: try target.newCache(parameters: nil),
                state: state)
            let taps = try #require(output.state?[mtpLastHiddenStatesKey])
            #expect(taps.shape == [1, 6, 3 * 64])

            let embeddings = text.embed(tokens)
            let hidden = text.hiddenStates(
                embeddings: embeddings, cache: try target.newCache(parameters: nil),
                capturing: []
            ).hidden
            let logits = target(
                LMInput.Text(tokens: tokens), cache: try target.newCache(parameters: nil),
                state: nil
            ).logits
            #expect(maxDifference(taps[0..., 0..., ..<64], embeddings) == 0)
            #expect(maxDifference(taps[0..., 0..., 128...], hidden) == 0)
            #expect(maxDifference(output.logits, logits) == 0)
        }
    }

    @Test("Rewindable convolution states give the logits plain ones give")
    func rewindableCacheMatchesPlain() throws {
        try onCPU {
            let target = try makeTarget()
            let tokens = prompt(20).text.tokens[.newAxis]
            let parameters = try speculative(maxTokens: 1)
            let rewindable = try target.newCache(parameters: parameters)
            #expect(rewindable.count == 6 * 14)
            #expect(rewindable[2] is Inkling2ConvolutionCache)
            // The same attention caches, which a rewind window also widens, with the
            // convolution states in one plain cache per visit.
            let reference = try target.newCache(parameters: parameters)
            let plain = stride(from: 0, to: reference.count, by: 6).flatMap {
                [reference[$0], reference[$0 + 1], ArraysCache(size: 4)]
            }
            for range in [0 ..< 12, 12 ..< 13, 13 ..< 20] {
                let chunk = tokens[0..., range]
                #expect(
                    maxDifference(target(chunk, cache: plain), target(chunk, cache: rewindable))
                        == 0)
            }
        }
    }

    @Test("A rewind window leaves a global layer's capacity window and pinned prefix")
    func rewindKeepsGlobalCapacity() throws {
        try onCPU {
            let target = try makeTarget()
            let tokens = prompt(24).text.tokens[.newAxis]
            // A capacity of the sliding window, so global layers rotate too and keep their
            // first four positions.
            func cache(rewind: Int?) throws -> [KVCache] {
                var parameters = GenerateParameters(maxTokens: 1, temperature: 0)
                parameters.kvCache = KVCacheConfiguration(
                    capacity: try .init(maxTokens: 8),
                    rewind: try rewind.map { try .init(maxTokens: $0) })
                return try target.newCache(parameters: parameters)
            }
            let (plain, rewindable) = (try cache(rewind: nil), try cache(rewind: 4))
            // A prompt, a write in place, then one position at a time past every cache's end.
            for range in [0 ..< 10, 10 ..< 13] + (13 ..< 24).map({ $0 ..< $0 + 1 }) {
                let chunk = tokens[0..., range]
                let difference = maxDifference(
                    target(chunk, cache: plain), target(chunk, cache: rewindable))
                #expect(difference < 1e-4, "positions \(range)")
            }
        }
    }

    @Test("The estimate counts what a rewind window's rings and convolution states hold")
    func estimateCountsRewindCaches() throws {
        let target = try makeTarget()
        let parameters = try speculative(maxTokens: 1)
        let estimate = try target.estimator(parameters: parameters).cache
        // A prompt, then a write as wide as the rewind window, as a round's verify makes: 256
        // positions, one allocation step of the global layers' caches. Every ring has wrapped,
        // and every convolution state holds its widest call.
        let tokens = 256
        let input = prompt(tokens).text.tokens[.newAxis]
        let cache = try target.newCache(parameters: parameters)
        _ = target(input[0..., ..<(tokens - 4)], cache: cache)
        _ = target(input[0..., (tokens - 4)...], cache: cache)
        eval(cache)
        let leaves = KVCacheTree.leaves(in: cache, includingAuxiliary: true)
        #expect(estimate.layers.map(\.path) == leaves.map(\.path))
        for (layer, leaf) in zip(estimate.layers, leaves) {
            let actual = leaf.cache.innerState().reduce(0) { $0 + $1.nbytes }
            #expect(layer.bytes(tokens: tokens) == actual, "layer \(layer.path)")
        }
    }

    @Test("A rewindable convolution state steps back within its last call")
    func rewindableCacheTrimsLastCall() throws {
        let rows = MLXArray(0 ..< 30).asType(.float32).reshaped(1, 15, 2)
        let cache = Inkling2ConvolutionCache(stateLength: 3, rollbackCapacity: 4)
        // A prompt of 6 positions, longer than the rewind window, after a zero state.
        cache.record(window: rows[0..., ..<9], length: 6)
        #expect(cache.offset == 6)
        #expect(cache.maxTrimCount == 4)
        #expect(maxDifference(cache[0]!, rows[0..., 6 ..< 9]) == 0)
        // A verify of 3 positions after that state.
        cache.record(window: rows[0..., 6 ..< 12], length: 3)
        #expect(cache.offset == 9)
        #expect(cache.maxTrimCount == 3)
        #expect(cache.isTrimmable(after: 4))
        #expect(cache.trim(2) == 2)
        #expect(cache.offset == 7)
        #expect(maxDifference(cache[0]!, rows[0..., 7 ..< 10]) == 0)
        #expect(cache.trim(2) == 0)
        #expect(cache.trim(1) == 1)
        #expect(maxDifference(cache[0]!, rows[0..., 6 ..< 9]) == 0)
        #expect(cache.maxTrimCount == 0)
    }

    @Test("A ring of keys writes in place, returns long writes in order and steps back")
    func ringCache() throws {
        // A window of 4 and a reserve of 2: six slots, then the zero slot. Each row holds its
        // position plus one, plus `tag`, so a rewrite can be told apart.
        let cache = Inkling2RingCache(window: 4, reserve: 2)
        func rows(_ positions: Range<Int>, tag: Float = 0) -> MLXArray {
            MLXArray(positions.map { Float($0 + 1) + tag }).reshaped(1, 1, -1, 1)
        }
        func flat(_ x: MLXArray) -> [Float] { x.reshaped(-1).asArray(Float.self) }

        // Until the ring wraps, in-place writes return the slots up to the offset, in order.
        let fresh = Inkling2RingCache(window: 4, reserve: 2)
        #expect(flat(fresh.update(keys: rows(0 ..< 2), values: rows(0 ..< 2)).0) == [1, 2])
        #expect(!fresh.returnedRing(writing: 2))
        #expect(flat(fresh.update(keys: rows(2 ..< 4), values: rows(2 ..< 4)).0) == [1, 2, 3, 4])
        #expect(fresh.trim(1) == 1)
        let rewritten = fresh.update(keys: rows(3 ..< 5, tag: 100), values: rows(3 ..< 5)).0
        #expect(flat(rewritten) == [1, 2, 3, 104, 105])

        // A 5-position prompt is longer than an in-place write, so it comes back in order.
        var (keys, values) = cache.update(keys: rows(0 ..< 5), values: rows(0 ..< 5) * 10)
        #expect(flat(keys) == [1, 2, 3, 4, 5])
        #expect(flat(values) == [10, 20, 30, 40, 50])
        // Three positions go in place, wrapping, and the call reads the ring.
        (keys, values) = cache.update(keys: rows(5 ..< 8), values: rows(5 ..< 8) * 10)
        #expect(cache.returnedRing(writing: 3))
        #expect(flat(keys) == [7, 8, 3, 4, 5, 6, 0])
        #expect(flat(values) == [70, 80, 30, 40, 50, 60, 0])
        #expect(cache.offset == 8)
        #expect(cache.maxTrimCount == 2)
        #expect(cache.isTrimmable(after: 2))
        #expect(!cache.isTrimmable(after: 3))

        // Stepping back moves only the offset, and no further than the reserve.
        #expect(cache.trim(2) == 2)
        #expect(cache.offset == 6)
        #expect(cache.maxTrimCount == 0)
        #expect(cache.trim(1) == 0)
        let copy = cache.copy() as! Inkling2RingCache
        (keys, _) = cache.update(keys: rows(6 ..< 7, tag: 100), values: rows(6 ..< 7))
        #expect(flat(keys) == [107, 8, 3, 4, 5, 6, 0])
        #expect(cache.maxTrimCount == 1)
        #expect(flat(copy.state[0]) == [7, 8, 3, 4, 5, 6, 0])

        // A long write returns the last window - 1 positions, then its own.
        (keys, _) = cache.update(keys: rows(7 ..< 11, tag: 200), values: rows(7 ..< 11))
        #expect(flat(keys) == [5, 6, 107, 208, 209, 210, 211])
        (keys, _) = cache.update(keys: rows(11 ..< 12, tag: 300), values: rows(11 ..< 12))
        #expect(flat(keys) == [107, 208, 209, 210, 211, 312, 0])
        #expect(cache.offset == 12)

        let restored = try Inkling2RingCache.restore(
            state: cache.state, metaState: cache.metaState)
        #expect(restored.offset == 12)
        #expect(restored.maxTrimCount == 2)
        #expect(flat(restored.state[0]) == [107, 208, 209, 210, 211, 312, 0])
    }

    @Test(
        "Each speculative row sees the slots of one ordinary rotating update",
        arguments: [7, 8, 9, 19])
    func ringDecodeOrder(prompt: Int) throws {
        let window = 8
        var ring = Inkling2RingCache(window: window, reserve: 3)
        let ordinary = RotatingKVCache(maxSize: window)
        func rows(_ range: Range<Int>) -> MLXArray {
            MLXArray(range.map(Float.init)).reshaped(1, 1, -1, 1)
        }
        let input = rows(0 ..< prompt)
        _ = ring.update(keys: input, values: input)
        _ = ordinary.update(keys: input, values: input)
        // Rejected rows have different values than the replacements, even at the same offset.
        for (round, accepted) in [3, 1, 4, 2, 4, 1].enumerated() {
            let start = round * 10 + 100
            let block = rows(start ..< start + 4)
            let (keys, _) = ring.update(keys: block, values: block)
            let slots = ring.decodeSlots(count: 4)
            for i in 0 ..< accepted {
                let one = block[0..., 0..., i ..< i + 1]
                let (expected, _) = ordinary.update(keys: one, values: one)
                let actual = keys.take(slots[i], axis: 2)
                #expect(actual.asArray(Float.self) == expected.asArray(Float.self))
            }
            #expect(ring.trim(4 - accepted) == 4 - accepted)
            ring = try #require(
                Inkling2RingCache.restore(
                    state: ring.state, metaState: ring.metaState) as? Inkling2RingCache)
            ring = try #require(ring.copy() as? Inkling2RingCache)
        }
    }

    @Test("A short prefill remainder resets rotation while a verify of the same width does not")
    func shortPromptRemainder() {
        let ring = Inkling2RingCache(window: 1024, reserve: 3)
        let plain = RotatingKVCache(maxSize: 1024)
        func rows(_ range: Range<Int>) -> MLXArray {
            MLXArray(range.map(Float.init)).reshaped(1, 1, -1, 1)
        }
        for range in [0 ..< 512, 512 ..< 1024, 1024 ..< 1026] {
            let x = rows(range)
            let (a, _) = ring.update(keys: x, values: x, promptChunk: true)
            let (b, _) = plain.update(keys: x, values: x)
            #expect(a.asArray(Float.self) == b.asArray(Float.self))
        }
        let block = rows(1026 ..< 1028)
        let (keys, _) = ring.update(keys: block, values: block)
        let slots = ring.decodeSlots(count: 2)
        for i in 0 ..< 2 {
            let step = block[0..., 0..., i ..< i + 1]
            let (expected, _) = plain.update(keys: step, values: step)
            #expect(
                keys.take(slots[i], axis: 2).asArray(Float.self) == expected.asArray(Float.self))
        }
    }

    @Test("Rewindable convolution states save, restore and copy as themselves")
    func rewindableCacheRoundTrip() throws {
        try onCPU {
            let target = try makeTarget()
            let tokens = prompt(14).text.tokens[.newAxis]
            let cache = try target.newCache(parameters: try speculative(maxTokens: 1))
            _ = target(tokens[0..., ..<12], cache: cache)
            eval(cache)
            let url = FileManager.default.temporaryDirectory.appending(
                path: "inkling2-dspark-\(UUID().uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try savePromptCache(url: url, cache: cache)
            let (restored, _) = try loadPromptCache(url: url)
            let copies = cache.map { $0.copy() }
            for entries in [restored, copies] {
                #expect(entries[2] is Inkling2ConvolutionCache)
                #expect(entries[2].maxTrimCount == cache[2].maxTrimCount)
                #expect(
                    maxDifference(
                        target(tokens[0..., 12...], cache: entries),
                        target(tokens[0..., 12...], cache: cache.map { $0.copy() })) == 0)
            }
        }
    }

    @Test("The draft proposes the same block whether its context came at once or in parts")
    func draftContextInParts() throws {
        try onCPU {
            let target = try makeTarget()
            let draft = try makeDraft()
            MLXRandom.seed(9)
            // More context than the local layers' window of 4.
            let hidden = MLXRandom.normal([1, 10, 4 * 64])
            let bonus = MLXArray([Int32(17)])
            let sampler = ArgMaxSampler()

            var whole = draft.makeState(parameters: nil)
            draft.prepareDrafterState(
                target: target, promptTokens: MLXArray([Int32]()), targetHidden: hidden,
                firstBonus: bonus, positionDeltas: nil, state: &whole, sampler: sampler)
            var parts = draft.makeState(parameters: nil)
            draft.prepareDrafterState(
                target: target, promptTokens: MLXArray([Int32]()),
                targetHidden: hidden[0..., ..<6], firstBonus: bonus, positionDeltas: nil,
                state: &parts, sampler: sampler)
            draft.commitDrafterState(
                target: target, targetHidden: hidden[0..., 6...],
                draftTokens: MLXArray([Int32(1), 2, 3]), acceptedCount: 3,
                finalToken: bonus, positionDeltas: nil, state: &parts, sampler: sampler)
            #expect(whole.nextPosition == 10)
            #expect(parts.nextPosition == 10)

            func block(_ state: inout MTPDrafterState) -> [Int32] {
                draft.draftBlock(
                    target: target, lastToken: bonus, lastHidden: hidden[0..., (-1)...],
                    sharedKV: [:], positionDeltas: nil, queryOffset: 10, blockSize: 4,
                    state: &state, sampler: sampler
                ).asArray(Int32.self)
            }
            let proposals = block(&whole)
            #expect(proposals.count == 3)
            #expect(proposals == block(&parts))
        }
    }

    @Test("The draft loads from the target's directory, reading only mtp.safetensors")
    func loadsFromTargetDirectory() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            path: "inkling2-dspark-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let data = Data(dsparkConfigJSON().utf8)
        try data.write(to: directory.appending(path: "config.json"))
        let saved = try makeDraft(seed: 11)
        let weights = Dictionary(uniqueKeysWithValues: saved.parameters().flattened())
        try save(arrays: weights, url: directory.appending(path: "mtp.safetensors"))
        // The target's tensors, which the draft has no place for.
        try save(
            arrays: [
                "model.layers.0.input_layernorm.weight": MLXArray.ones([64]),
                "lm_head.weight": MLXArray.ones([128, 64]),
            ], url: directory.appending(path: "model.safetensors"))

        await Inkling2DSparkRegistration.register()
        let draft = try #require(
            try await MTPDrafterTypeRegistry.shared.createModel(
                configuration: data, modelType: "inkling2_loop") as? Inkling2DSparkDraftModel)
        try await loadWeights(modelDirectory: directory, model: draft)
        let loaded = Dictionary(uniqueKeysWithValues: draft.parameters().flattened())
        #expect(Set(loaded.keys) == Set(weights.keys))
        #expect(weights.allSatisfy { maxDifference($0.value, loaded[$0.key]!) == 0 })
        #expect(draft.targetLayerIds == [1, 4, 9, 14])
        #expect(draft.maximumBlockSize == 4)
        #expect(draft.isCompatible(with: try makeTarget()))
    }

    @Test("Taps that do not end at the target's final state are refused")
    func refusesTaps() throws {
        #expect(throws: ModelFactoryError.self) {
            try dsparkConfiguration(targetLayers: [1, 4, 9, 13]).validateModelConfiguration()
        }
        #expect(throws: ModelFactoryError.self) {
            try dsparkConfiguration(targetLayers: [4, 1, 14]).validateModelConfiguration()
        }
    }
}

private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
}
