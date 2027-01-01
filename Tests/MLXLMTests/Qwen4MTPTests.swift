// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import MLXNN
import Synchronization
import Testing

@_spi(Pico) @testable import MLXLMCommon

@Suite(.serialized) struct Qwen4MTPTests {
    private func configuration() throws -> Qwen4ExpConfiguration {
        let text = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 32"#)
        return try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(text.utf8))
    }

    private func fixture(uniformVocabulary: Int? = nil) throws -> (Qwen4ExpModel, Qwen4MTPHead) {
        var config = try configuration()
        if let uniformVocabulary { config.text.vocabularySize = uniformVocabulary }
        let target = Qwen4ExpModel(config)
        let head = Qwen4MTPHead(config, deltaNorms: false)
        if let uniformVocabulary {
            // Both networks project through this matrix, so p == q for every history.
            target.update(
                parameters: ModuleParameters.unflattened([
                    "lm_head.weight": MLXArray.zeros([uniformVocabulary, config.text.hiddenSize])
                ]))
        }
        target.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        head.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        target.train(false)
        head.train(false)
        return (target, head)
    }

    private func speculativeParameters() throws -> GenerateParameters {
        var params = GenerateParameters(maxTokens: 13, temperature: 0)
        params.prefill = .init(stepSize: 12)
        params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 8))
        return params
    }

    @Test func shortEditChargesBackingBuffers() {
        let cache = KVCacheSimple()
        let row = MLXArray.ones([1, 1, 17, 64])
        _ = cache.update(keys: row, values: row)
        let target = NSObject()
        let snapshot = VerifiedEditPrompt(
            target: target, predictor: target,
            tokens: Array(repeating: 1, count: 17), configuration: nil, cache: [cache],
            history: [], features: row)
        let views = snapshot.cache[0].state
        eval(views)
        let allocated = Memory.bufferSize(views + [snapshot.features])
        #expect(allocated > views.reduce(row.nbytes) { $0 + $1.nbytes })
        #expect(snapshot.memoryBytes == allocated + 17 * MemoryLayout<Int32>.stride)
    }

    @Test func verifiedEditResumesOnlyThePrompt() throws {
        let (model, head) = try withRandomState(MLXRandom.RandomState(seed: 41)) { try fixture() }
        var params = try speculativeParameters()
        params.usePromptLookup = true
        func start(_ ids: [Int32], _ prefix: VerifiedEditPrompt?) throws
            -> MTPSpeculativeTokenIterator
        {
            try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(ids)), mainModel: model,
                drafter: head, parameters: params, blockSize: 4, editPrefix: prefix,
                captureEditPrompt: true)
        }
        let ids = (0 ..< 17).map { Int32($0 % 7) }
        var first = try start(ids, nil)
        let prefix = try #require(first.editPrompt)
        for _ in 0 ..< 7 { _ = first.next() }
        for suffix: [Int32] in [[3], [1, 4, 3, 6]] {
            var warm = try start(ids + suffix, prefix)
            var cold = try start(ids + suffix, nil)
            #expect(warm.reusedPromptTokens == ids.count)
            #expect(warm.drafterState?.nextPosition == ids.count + suffix.count)
            #expect(warm.editPrompt != nil)
            for _ in 0 ..< 9 { #expect(warm.next() == cold.next()) }
            #expect(warm.passthroughReason == nil)
        }
        let identical = try start(ids, prefix)
        let changed = try start([4] + ids, prefix)
        #expect(identical.reusedPromptTokens == 0)
        #expect(changed.reusedPromptTokens == 0)
    }

    @Test(arguments: [6, 8]) func sharedVerificationPreservesProjection(bits: Int) throws {
        let layer = Linear(2048, 512, bias: false)
        layer.apply { $0.asType(.bfloat16) }
        let quant = QuantizedLinear(layer, groupSize: 64, bits: bits)
        for width in 2 ... 16 {
            let x = MLXRandom.uniform(low: -1, high: 1, [1, width, 2048]).asType(.bfloat16)
            let control = decodeOrderProjection(quant, x, decodeOrder: true)
            let shared = Qwen4Verification.$shareWeights.withValue(true) {
                qwen4Projection(quant, x, decodeOrder: true, bits: bits)
            }
            #expect(arrayEqual(control, shared).item(Bool.self))
        }
    }

    private func q4(_ outputs: Int, inputs: Int = 2048, groupSize: Int = 64) -> QuantizedLinear {
        let layer = Linear(inputs, outputs, bias: false)
        layer.apply { $0.asType(.bfloat16) }
        return QuantizedLinear(layer, groupSize: groupSize, bits: 4)
    }

    @Test func shortQ4VerificationMatchesSingleTokenProjections() throws {
        try withRandomState(MLXRandom.RandomState(seed: 131)) {
            let layers = [2048, 512, 32, 32].map { q4($0) }
            let fusion = Qwen4ExpFusedProjection()
            var views = [Linear]()
            try fusion.prepare(layers) { views = $0 }
            let fused = try #require(fusion.modules.first as? QuantizedLinear)
            #expect(fusion.isReady(views))
            #expect(!Qwen4Verification.shareWeights)
            for width in [2, 3] {
                let x = MLXRandom.normal([1, width, 2056]).asType(.bfloat16)[0..., 0..., ..<2048]
                let rows = (0 ..< width).map { x[0..., $0 ..< ($0 + 1), 0...].contiguous() }
                let actual = Qwen4Verification.$chatQ4.withValue(true) { fusion.verify(x, views) }
                let shared = try #require(sharedVerificationProjection(fused, x, bits: 4))
                let expected = concatenated(rows.map { fused($0) }, axis: 1)
                #expect(shared.asData().data == expected.asData().data)
                for (layer, part) in zip(layers, actual) {
                    let ordinary = concatenated(rows.map { layer($0) }, axis: 1)
                    let verified = Qwen4Verification.$chatQ4.withValue(true) {
                        qwen4Projection(layer, x, decodeOrder: true)
                    }
                    #expect(verified.asData().data == ordinary.asData().data)
                    #expect(part.contiguous().asData().data == ordinary.asData().data)
                }
                var replaced = views
                replaced[0] = q4(2048)
                #expect(!fusion.isReady(replaced))
                let updated = Qwen4Verification.$chatQ4.withValue(true) {
                    fusion.verify(x, replaced)[0]
                }
                let control = concatenated(rows.map { replaced[0]($0) }, axis: 1)
                #expect(updated.asData().data == control.asData().data)
            }
        }
    }

    @Test(arguments: [512, 4096])
    func shortQ4OutputProjectionsMatchSingleTokens(inputs: Int) throws {
        try withRandomState(MLXRandom.RandomState(seed: 134)) {
            let layer = q4(2048, inputs: inputs)
            for width in 2 ... 3 {
                let padded = MLXRandom.normal([1, width, inputs + 8]).asType(.bfloat16)
                let x = padded[0..., 0..., ..<inputs]
                let rows = (0 ..< width).map { layer(x[0..., $0 ..< ($0 + 1), 0...].contiguous()) }
                let expected = concatenated(rows, axis: 1).asData().data
                try Qwen4Verification.$chatQ4.withValue(true) {
                    #expect(sharedVerificationProjection(layer, x, bits: 4) == nil)
                    try Qwen4Verification.$expandedQ4.withValue(true) {
                        let shared = try #require(sharedVerificationProjection(layer, x, bits: 4))
                        #expect(shared.asData().data == expected)
                        let verified = qwen4Projection(layer, x, decodeOrder: true)
                        #expect(verified.asData().data == expected)
                    }
                }
            }
        }
    }

    @Test func pairedQ4SharedExpertMatchesSingleTokens() throws {
        try withRandomState(MLXRandom.RandomState(seed: 135)) {
            let gate = q4(512)
            let up = q4(512)
            for width in 2 ... 3 {
                let x = MLXRandom.normal([1, width, 2056]).asType(.bfloat16)[0..., 0..., ..<2048]
                let rows = (0 ..< width).map { x[0..., $0 ..< ($0 + 1), 0...].contiguous() }
                let expectedGate = concatenated(rows.map { gate($0) }, axis: 1)
                let expectedUp = concatenated(rows.map { up($0) }, axis: 1)
                try Qwen4Verification.$chatQ4.withValue(true) {
                    #expect(pairedQwen4Verification(gate, up, x) == nil)
                    try Qwen4Verification.$pairQ4.withValue(true) {
                        let pair = try #require(pairedQwen4Verification(gate, up, x))
                        #expect(pair.gate.asData().data == expectedGate.asData().data)
                        #expect(pair.up.asData().data == expectedUp.asData().data)
                        let expected = swiGLU(expectedGate, expectedUp)
                        #expect(swiGLU(pair.gate, pair.up).asData().data == expected.asData().data)
                    }
                }
            }
        }
    }

    @Test func pairedQ4SharedExpertRequiresBothProjectionsAndChat() {
        withRandomState(MLXRandom.RandomState(seed: 136)) {
            let layer = q4(512)
            let x = MLXArray.ones([1, 2, 2048], dtype: .bfloat16)
            Qwen4Verification.$pairQ4.withValue(true) {
                #expect(pairedQwen4Verification(layer, layer, x) == nil)
                Qwen4Verification.$chatQ4.withValue(true) {
                    let wrongGroup = q4(512, groupSize: 32)
                    let floatLayer = QuantizedLinear(
                        Linear(2048, 512, bias: false), groupSize: 64, bits: 4)
                    #expect(pairedQwen4Verification(layer, wrongGroup, x) == nil)
                    #expect(pairedQwen4Verification(floatLayer, layer, x) == nil)
                    #expect(pairedQwen4Verification(q4(256), layer, x) == nil)
                    #expect(pairedQwen4Verification(layer, q4(512, inputs: 1024), x) == nil)
                    #expect(pairedQwen4Verification(layer, layer, x.asType(.float32)) == nil)
                    for shape in [[1, 1, 2048], [1, 4, 2048], [2, 2, 2048], [1, 2, 512]] {
                        let other = MLXArray.ones(shape, dtype: .bfloat16)
                        #expect(pairedQwen4Verification(layer, layer, other) == nil)
                    }
                }
            }
        }
    }

    @Test func routedQ4VerificationMatchesSortedAndSingleTokenExperts() throws {
        try withRandomState(MLXRandom.RandomState(seed: 137)) {
            let mlp = SwitchGLU(inputDims: 2048, hiddenDims: 512, numExperts: 9)
            mlp.apply { $0.asType(.bfloat16) }
            quantize(model: mlp, groupSize: 64, bits: 4)
            let assignments: [[UInt32]] = [
                [8, 0, 2, 4, 6, 1, 5, 3],
                [3, 0, 7, 8, 6, 1, 2, 4],
                [7, 5, 0, 4, 2, 8, 1, 3],
            ]
            let dispatches = Mutex<[Int]>([])
            for width in 2 ... 3 {
                let x = MLXRandom.normal([1, width, 2056]).asType(.bfloat16)[0..., 0..., ..<2048]
                let ids = MLXArray(assignments.prefix(width).flatMap { $0 }).reshaped(1, width, 8)
                let rows = (0 ..< width).map { i in
                    mlp(x[0..., i ..< (i + 1), 0...].contiguous(), ids[0..., i ..< (i + 1), 0...])
                }
                let expected = concatenated(rows, axis: 1).asData().data
                #expect(mlp.sortsRoutes(ids.size))
                #expect(mlp(x, ids).asData().data == expected)
                #expect(routedQwen4Verification(mlp, x, indices: ids) == nil)
                try Qwen4Verification.$chatQ4.withValue(true) {
                    #expect(routedQwen4Verification(mlp, x, indices: ids) == nil)
                    try Qwen4Verification.$routedQ4.withValue(true) {
                        let output = Qwen4Verification.$observeRoutes.withValue({ count in
                            dispatches.withLock { $0.append(count) }
                        }) { routedQwen4Verification(mlp, x, indices: ids) }
                        let direct = try #require(output)
                        #expect(direct.shape == [1, width, 8, 2048])
                        #expect(direct.asData().data == expected)
                    }
                }
            }
            let counts = dispatches.withLock { $0 }
            #expect(counts == [16, 24])
        }
    }

    @Test func routedQ4VerificationRejectsOtherLayouts() {
        withRandomState(MLXRandom.RandomState(seed: 138)) {
            let mlp = SwitchGLU(inputDims: 2048, hiddenDims: 512, numExperts: 8)
            mlp.apply { $0.asType(.bfloat16) }
            quantize(model: mlp, groupSize: 64, bits: 4)
            let x = MLXArray.ones([1, 2, 2048], dtype: .bfloat16)
            let ids = MLXArray.zeros([1, 2, 8], dtype: .uint32)
            Qwen4Verification.$routedQ4.withValue(true) {
                #expect(routedQwen4Verification(mlp, x, indices: ids) == nil)
                Qwen4Verification.$chatQ4.withValue(true) {
                    let signed = ids.asType(.int32)
                    #expect(routedQwen4Verification(mlp, x, indices: signed) == nil)
                    #expect(routedQwen4Verification(mlp, x.asType(.float32), indices: ids) == nil)
                    for shape in [[1, 1, 8], [1, 4, 8], [2, 2, 8], [1, 2, 4]] {
                        let hidden = MLXArray.ones([shape[0], shape[1], 2048], dtype: .bfloat16)
                        let other = MLXArray.zeros(shape, dtype: .uint32)
                        #expect(routedQwen4Verification(mlp, hidden, indices: other) == nil)
                    }
                    let mixed = SwitchGLU(inputDims: 2048, hiddenDims: 512, numExperts: 8)
                    mixed.apply { $0.asType(.bfloat16) }
                    quantize(model: mixed, groupSize: 64, bits: 4) { path, _ in
                        path != "down_proj"
                    }
                    #expect(routedQwen4Verification(mixed, x, indices: ids) == nil)
                }
            }
        }
    }

    @Test func shortQ4VerificationIsScopedToChat() throws {
        try withRandomState(MLXRandom.RandomState(seed: 133)) {
            let fusion = Qwen4ExpFusedProjection()
            var views = [Linear]()
            try fusion.prepare([q4(64), q4(32)]) { views = $0 }
            try #require(fusion.isReady(views))
            let x = MLXRandom.normal([1, 2, 2048]).asType(.bfloat16)
            func check(fused: Bool) {
                let parts = fusion.verify(x, views)
                eval(parts)
                let shared = Memory.bufferSize(parts) == Memory.bufferSize([parts[0]])
                #expect(shared == fused)
                let direct = qwen4Projection(views[0], x, decodeOrder: true)
                let expected = decodeOrderProjection(views[0], x, decodeOrder: true)
                #expect(direct.asData().data == expected.asData().data)
                #expect(parts[0].contiguous().asData().data == expected.asData().data)
            }
            #expect(!Qwen4Verification.chatQ4)
            check(fused: false)
            Qwen4Verification.$shareWeights.withValue(true) { check(fused: false) }
            Qwen4Verification.$chatQ4.withValue(true) { check(fused: true) }
            check(fused: false)
        }
    }

    @Test func shortQ4VerificationRejectsOtherLayouts() {
        withRandomState(MLXRandom.RandomState(seed: 132)) {
            let layer = q4(64)
            let x = MLXArray.ones([1, 2, 2048], dtype: .bfloat16)
            for shape in [[1, 1, 2048], [1, 4, 2048], [2, 2, 2048]] {
                let rows = MLXArray.ones(shape, dtype: .bfloat16)
                #expect(sharedVerificationProjection(layer, rows, bits: 4) == nil)
            }
            #expect(sharedVerificationProjection(layer, x.asType(.float32), bits: 4) == nil)
            #expect(sharedVerificationProjection(q4(65), x, bits: 4) == nil)
            #expect(sharedVerificationProjection(q4(64, groupSize: 32), x, bits: 4) == nil)
            let narrow = MLXArray.ones([1, 2, 512], dtype: .bfloat16)
            Qwen4Verification.$expandedQ4.withValue(true) {
                #expect(sharedVerificationProjection(q4(64, inputs: 512), narrow, bits: 4) == nil)
                let other = MLXArray.ones([1, 2, 1024], dtype: .bfloat16)
                #expect(sharedVerificationProjection(q4(2048, inputs: 1024), other, bits: 4) == nil)
                let wide = MLXArray.ones([1, 4, 512], dtype: .bfloat16)
                #expect(sharedVerificationProjection(q4(2048, inputs: 512), wide, bits: 4) == nil)
            }
        }
    }

    @Test func commandBufferOptInRequiresSupportedGeometry() throws {
        let (target, _) = try fixture()
        var params = GenerateParameters(temperature: 0)
        #expect(!params.useModelDecodeCommandBuffers)
        params.useModelDecodeCommandBuffers = true
        let input = LMInput(tokens: MLXArray(Int32(0) ..< 13))
        let iterator = try TokenIterator(input: input, model: target, parameters: params)
        #expect(iterator.decodeBufferOperations == nil)
    }

    @Test func copiesWidenOnlyAfterAFullMatch() throws {
        let (target, _) = try fixture()
        quantize(model: target, groupSize: 64, bits: 6) { path, _ in path == "lm_head" }
        let plan = try #require(
            Qwen4Proposals(head: target.mtpVocabulary, count: 64, copyEnabled: true))
        let history = Qwen4ProposalContext(plan)
        let source = Array(Int32(0) ..< 60)
        history.append(source + Array(source.prefix(6)))
        #expect(history.copied(limit: 15) == Array(source[6 ..< 13]))
        history.append(Array(source[6 ..< 14]), accepted: 7)
        #expect(history.copied(limit: 15) == Array(source[14 ..< 29]))
        history.append(Array(source[14 ..< 18]), accepted: 3)
        #expect(history.copied(limit: 15) == Array(source[18 ..< 25]))
    }

    @Test(arguments: [69, 140]) func adaptiveEditsKeepGreedyTokensAndReprobe(end: Int32) throws {
        try withRandomState(MLXRandom.RandomState(seed: 73)) {
            let (model, _) = try fixture()
            quantize(model: model, groupSize: 64, bits: 6) { path, _ in path == "lm_head" }
            let plan = try #require(
                Qwen4Proposals(
                    head: model.mtpVocabulary, count: 64, threshold: 1, copyEnabled: true))
            let head = Qwen4MTPHead(try configuration(), deltaNorms: false, proposals: plan)
            head.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            head.train(false)
            var params = try speculativeParameters()
            params.maxTokens = 21
            params.usePromptLookup = true
            let input = LMInput(tokens: MLXArray(Int32(40) ..< end))
            var ordinary = try TokenIterator(input: input, model: model, parameters: params)
            let expected = (0 ..< 21).compactMap { _ in ordinary.next() }
            #expect(expected.count == 21)
            for (adaptive, sampled) in [(true, false), (false, false), (true, true)] {
                params.temperature = sampled ? 0.65 : 0
                params.topK = sampled ? 1 : 0
                var it = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: model, drafter: head, parameters: params,
                    blockSize: 8, editPrefix: nil, captureEditPrompt: false,
                    adaptiveQwen4Edits: adaptive)
                for token in expected { #expect(it.next() == token) }
                #expect(it.next() == nil)
                #expect(it.passthroughReason == nil)
                let stats = try #require(it.speculativeDecodingTelemetry)
                if adaptive && !sampled {
                    // Two remaining output slots allow one draft without a depth check.
                    // The full vocabulary checks confidence only after a missed prediction.
                    let full = end == 140
                    #expect(it.qwen4EditPlainSteps == (full ? 17 : 18))
                    #expect(stats.roundCount == (full ? 2 : 1))
                    #expect(stats.draftModelCallCount == 19)
                    #expect(
                        stats.targetVerifiedTokenCount == stats.targetModelCallCount
                            + (full ? 3 : 1))
                } else {
                    #expect(it.qwen4EditPlainSteps == 0)
                    #expect(stats.roundCount > 1)
                }
            }
        }
    }

    @Test(arguments: [nil, 4, 6] as [Int?]) func promptCopiesKeepGreedyTokens(headBits: Int?) throws
    {
        try withRandomState(MLXRandom.RandomState(seed: 73)) {
            let (model, _) = try fixture()
            if let headBits {
                quantize(model: model, groupSize: 64, bits: headBits) { path, _ in
                    path == "lm_head"
                }
            }
            var params = GenerateParameters(maxTokens: 64, temperature: 0)
            params.prefill = .init(stepSize: 12)
            let prompt = (0 ..< 37).map { $0 % 9 + 40 }
            let input = LMInput(tokens: MLXArray(prompt.map { Int32($0) }))
            var ordinary = try TokenIterator(input: input, model: model, parameters: params)
            var expected = [Int]()
            while let token = ordinary.next() { expected.append(token) }
            params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 16))
            // Random weights never repeat the prompt, so the lookup also gets the reply with a
            // few tokens changed. The model still reads only the prompt.
            let edited = expected.enumerated().map { $0 % 17 == 16 ? $1 + 1 : $1 }
            var it = PromptCopyTokenIterator(
                try TokenIterator(input: input, model: model, parameters: params),
                prompt: edited + prompt, blockSize: 16)
            var output = [Int]()
            while let token = it.next() { output.append(token) }
            #expect(output == expected)
            let stats = try #require(it.speculativeDecodingTelemetry)
            #expect(stats.acceptedDraftTokenCount > 20)
            #expect(stats.rejectedDraftTokenCount > 0)
        }
    }

    @Test func reducedDraftVocabularyKeepsTargetAndPrefix() throws {
        let (model, _) = try fixture()
        quantize(model: model, groupSize: 64, bits: 6) { path, _ in path == "lm_head" }
        let vocabulary = try #require(model.mtpVocabulary)
        let original = vocabulary.weight
        let config = try configuration()
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try Qwen4MTPHead(config, deltaNorms: false, copyingFrom: model)
        }
        let params = try speculativeParameters()
        let input = LMInput(tokens: MLXArray(Int32(40) ..< 69))
        var ordinary = try TokenIterator(input: input, model: model, parameters: params)
        var reference = [Int]()
        while let x = ordinary.next() { reference.append(x) }
        for rescore in [false, true] {
            let plan = try #require(
                Qwen4Proposals(
                    head: vocabulary, count: 64, rescore: rescore, threshold: 1, copyEnabled: true))
            let head = Qwen4MTPHead(config, deltaNorms: false, proposals: plan)
            head.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            head.train(false)
            var it = try MTPSpeculativeTokenIterator(
                input: input, mainModel: model, drafter: head, parameters: params, blockSize: 8)
            var result = [Int]()
            while let x = it.next() { result.append(x) }
            #expect(result == reference)
            #expect(it.passthroughReason == nil)
            let stats = try #require(it.speculativeDecodingTelemetry)
            #expect(stats.roundCount > 0)
            #expect(it.proposedCount == stats.roundCount)
            var sampled = params
            sampled.temperature = 0.65
            sampled.topK = 1
            sampled.usePromptLookup = true
            var sampling = try MTPSpeculativeTokenIterator(
                input: input, mainModel: model, drafter: head, parameters: sampled, blockSize: 8)
            for token in reference { #expect(sampling.next() == token) }
            #expect(sampling.passthroughReason == nil)
            #expect(sampling.proposedCount > 0)
            let state = Qwen4ProposalContext(plan)
            state.append([1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6])
            // The second occurrence is already committed and can be copied too.
            #expect(state.copied(limit: 7) == [7, 8, 9, 1, 2, 3, 4])
            state.append([1], accepted: 0)
            state.append([2, 3, 4, 5, 6], accepted: 4)
            #expect(state.copied(limit: 7) == nil)
            #expect(state.copyAccepted == 0)
            #expect(Qwen4ProposalContext(plan).copied(limit: 7) == nil)
            state.append(Array(Int32(65) ..< 131))
            let h = MLXArray.ones([1, 1, 64], dtype: .bfloat16)
            let (predicted, _) = plan.propose(h, context: state, checkDepth: false)
            #expect(predicted.item(Int.self) == argMax(vocabulary(h)).item(Int.self))
        }
        #expect(arrayEqual(original, vocabulary.weight).item(Bool.self))
        #expect(Qwen4Proposals(head: nil) == nil)
    }

    @Test func shortRemainderUsesPromptProcessing() throws {
        let (target, head) = try fixture()
        var params = try speculativeParameters()
        params.prefill = .init(stepSize: 12, chunking: .remainder)
        let input = LMInput(tokens: MLXArray(Int32(1) ..< 27))
        var control = try TokenIterator(input: input, model: target, parameters: params)
        var parallel = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params, blockSize: 4)
        while let expected = control.next() {
            let next = parallel.next()
            #expect(next == expected)
        }
        #expect(parallel.proposedCount > 0)
        #expect(parallel.passthroughReason == nil)
    }

    @Test func causalDraftRequiresExplicitAdapter() throws {
        let json = """
            {"architectures":["DFlash2DraftModel"],"is_causal":true,
             "hidden_size":64,"intermediate_size":128,"num_attention_heads":2,
             "num_key_value_heads":1,"head_dim":32,"num_hidden_layers":1,
             "vocab_size":128,"sliding_window":64,"layer_types":["sliding_attention"],
             "dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35],
              "mask_token_id":126,"conv_kernel_size":2,"conv_group_size":16,
              "selector_top_k":8,"selector_rank":16}}
            """
        let data = Data(json.utf8)
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(DFlash2Configuration.self, from: data)
        }
        let adapter = try Qwen4DFlash2(configuration: data)
        #expect(adapter.maximumBlockSize == 8)
        #expect(adapter.draft.config.attendsCausally(layer: 0))
        let (target, _) = try fixture()
        adapter.train(false)
        #expect(!adapter.isCompatible(with: target))
        #expect(throws: DecodingError.self) {
            try Qwen4DFlash2(
                configuration: Data(json.replacingOccurrences(of: "true", with: "false").utf8))
        }
    }

    @Test func oneVerificationCallPerRound() throws {
        let (target, head) = try fixture()
        let params = try speculativeParameters()
        let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
        var control = try TokenIterator(input: input, model: target, parameters: params)
        var expected = [Int]()
        while let token = control.next() { expected.append(token) }
        #expect(expected.count == 13)
        for width in [2, 4, 8] {
            var it = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: head, parameters: params, blockSize: width
            )
            var result = [Int]()
            while let token = it.next() { result.append(token) }
            let t = try #require(it.speculativeDecodingTelemetry)
            #expect(it.passthroughReason == nil)
            #expect(t.roundCount > 0)
            #expect(t.targetModelCallCount - t.roundCount <= 1)
            #expect(t.targetVerifiedTokenCount == t.targetModelCallCount + it.proposedCount)
            #expect(result == expected)
        }
    }

    @Test(arguments: [0, 1, 2])
    func targetSamplingCommitsOnlyTheMatchingPrefix(accepted: Int) throws {
        let (target, head) = try fixture(uniformVocabulary: 2)
        let input = LMInput(tokens: MLXArray([Int32(1), 0, 1, 1, 0]))
        var params = try speculativeParameters()
        params.temperature = 0.6
        params.qwen4ChatDraftCount = 2
        params.qwen4ChatSampling = .target

        // Greedy drafts are both zero. Pick a stream by its first two post-prefill
        // draws so the cases do not depend on hard-coded MLX random sequences.
        let logits = MLXArray.zeros([1, 2])
        let seed = (UInt64(0) ..< 128).first { seed in
            let sampler = CategoricalSampler(temperature: params.temperature, seed: seed)
            _ = sampler.sample(logits: logits)
            let ids = (0 ..< 2).map { _ in sampler.sample(logits: logits).item(Int.self) }
            return ids.prefix(while: { $0 == 0 }).count == accepted
        }
        params.qwen4ChatBenchmarkSeed = try #require(seed)
        var reference = params
        reference.seed = seed
        var ordinary = try TokenIterator(input: input, model: target, parameters: reference)
        var it = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
        #expect(it.draftSampler is ArgMaxSampler)
        for _ in 0 ..< 2 { #expect(it.next() == ordinary.next()) }
        #expect(it.proposedCount == 2)
        #expect(it.acceptedCount == accepted)
        let committed = input.text.tokens.size + 1 + accepted
        #expect(it.mainCacheStorage.processedTokenCount == committed)
        #expect(it.drafterState?.nextPosition == committed)
        it.finalizeGeneration()
        it.synchronizeGeneration()
        // Only the first verified output was consumed. Drop any accepted lookahead.
        #expect(it.mainCacheStorage.processedTokenCount == committed - max(0, accepted - 1))
    }

    @Test(arguments: [1, 2])
    func sampledChatAcceptsEveryDraftWhenDistributionsMatch(depth: Int) throws {
        let (target, head) = try fixture(uniformVocabulary: 2)
        let input = LMInput(tokens: MLXArray([Int32(0), 1, 1, 0, 1]))
        var params = try speculativeParameters()
        params.temperature = 0.6
        params.maxTokens = 61
        params.qwen4ChatDraftCount = depth
        params.qwen4ChatSampling = .speculative
        params.qwen4ChatBenchmarkSeed = 541
        let observed = Mutex<[Qwen4ChatSampling]>([])
        params.qwen4ChatSamplingObserver = { mode in observed.withLock { $0.append(mode) } }
        var it = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
        #expect(it.blockSize == depth + 1)
        var ids = [Int]()
        while let token = it.next() { ids.append(token) }
        #expect(it.passthroughReason == nil)
        #expect(observed.withLock { $0 } == [.speculative])
        #expect(it.proposedCount == 60 / (depth + 1) * depth)
        #expect(it.acceptedCount == it.proposedCount)
        #expect(ids.count == 61)
        // Inspect the proposals separately. Random bonus tokens can hide greedy drafts.
        let drafted = ids.dropFirst().enumerated().filter { $0.offset % (depth + 1) < depth }
        let ones = drafted.filter { $0.element == 1 }.count
        #expect(ones > drafted.count / 10 && ones < drafted.count * 9 / 10)
        #expect(it.mainCacheStorage.processedTokenCount == input.text.tokens.size + 60)
    }

    @Test(arguments: [Float(0.6), 1])
    func filteredChatSamplingRespectsUserAndBenchmarkSeeds(temperature: Float) throws {
        let (target, head) = try withRandomState(MLXRandom.RandomState(seed: 73)) {
            try fixture()
        }
        let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
        var params = try speculativeParameters()
        params.temperature = temperature
        params.topP = 0.9
        params.topK = 8
        params.minP = 0.05
        params.qwen4ChatDraftCount = 2
        params.qwen4ChatBenchmarkSeed = 99

        func generate(_ mode: Qwen4ChatSampling, seed: UInt64? = nil) throws -> [Int] {
            var request = params
            request.qwen4ChatSampling = mode
            request.seed = seed
            let observed = Mutex<[Qwen4ChatSampling]>([])
            request.qwen4ChatSamplingObserver = { mode in observed.withLock { $0.append(mode) } }
            var it = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: head, parameters: request, blockSize: 3)
            var ids = [Int]()
            while let id = it.next() { ids.append(id) }
            let actual: Qwen4ChatSampling = seed == nil ? mode : .target
            #expect(observed.withLock { $0 } == [actual])
            #expect(it.passthroughReason == nil)
            #expect(it.proposedCount > it.acceptedCount)
            #expect(ids.count == params.maxTokens)
            #expect(Set(ids).count > 1)
            #expect(
                it.mainCacheStorage.processedTokenCount == input.text.tokens.size + ids.count - 1)
            return ids
        }

        let sampled = try generate(.speculative)
        #expect(try generate(.speculative) == sampled)
        params.seed = 117
        let reference = Array(try TokenIterator(input: input, model: target, parameters: params))
        #expect(try generate(.target, seed: 117) == reference)
        #expect(try generate(.speculative, seed: 117) == reference)
    }

    @Test(arguments: [Qwen4ChatSampling.target, .speculative])
    func chatCalibrationKeepsTheVerifiedPrefix(mode: Qwen4ChatSampling) throws {
        let (target, head) = try fixture(uniformVocabulary: 2)
        let input = LMInput(tokens: MLXArray([Int32(0), 1, 1, 0, 1]))
        var params = try speculativeParameters()
        params.temperature = 0.6
        params.maxTokens = 40
        params.qwen4ChatDraftCount = 2
        params.qwen4ChatSampling = mode
        params.qwen4ChatBenchmarkSeed = 541
        params.qwen4ChatEarlyExit = true
        params.qwen4ChatCostOnly = true
        var reference = params
        reference.seed = params.qwen4ChatBenchmarkSeed
        var ordinary = try TokenIterator(input: input, model: target, parameters: reference)
        var it = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
        // Prompt draw and five ordinary steps advance both caches before drafting.
        for _ in 0 ..< 6 { #expect(it.next() == ordinary.next()) }
        #expect(it.proposedCount == 0)
        #expect(it.drafterState?.nextPosition == input.text.tokens.size + 5)
        for index in 6 ..< 40 {
            let next = it.next()
            let token = try #require(next)
            if mode == .target { #expect(token == ordinary.next()) }
            if index == 6 { #expect(it.proposedCount == 2) }
        }
        #expect(it.next() == nil)
        #expect(it.passthroughReason == nil)
        #expect(it.mainCacheStorage.processedTokenCount == input.text.tokens.size + 39)
    }

    @Test func chatSamplingRequiresOptInAndPositiveTemperature() throws {
        let (target, head) = try fixture(uniformVocabulary: 2)
        let input = LMInput(tokens: MLXArray([Int32(1), 0, 1, 0, 1]))
        var params = try speculativeParameters()
        params.qwen4ChatDraftCount = 1
        params.seed = 57
        for greedy in [false, true] {
            params.temperature = greedy ? 0 : 0.6
            params.qwen4ChatSampling = greedy ? .speculative : nil
            var ordinary = try TokenIterator(input: input, model: target, parameters: params)
            var it = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
            while let id = ordinary.next() { #expect(it.next() == id) }
            #expect(it.next() == nil)
            #expect((it.proposedCount > 0) == greedy)
            #expect((it.passthroughReason == nil) == greedy)
        }
    }

    @Test(arguments: [1, 2]) func chatStopsDraftingWithoutChangingGreedyTokens(depth: Int) throws {
        try withRandomState(MLXRandom.RandomState(seed: 73)) {
            let (target, head) = try fixture()
            var params = try speculativeParameters()
            params.maxTokens = 28
            params.qwen4ChatDraftCount = depth
            params.qwen4ChatEarlyExit = true
            let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
            var control = try TokenIterator(input: input, model: target, parameters: params)
            var it = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
            #expect(it.blockSize == depth + 1)
            while let expected = control.next() {
                #expect(it.next() == expected)
            }
            #expect(it.next() == nil)
            #expect(it.qwen4ChatStoppedEarly)
            #expect(it.passthroughReason == nil)
            #expect(it.drafterState == nil)
            let stats = try #require(it.speculativeDecodingTelemetry)
            #expect(stats.emittedTokenCount == 28)
            #expect(stats.draftTokenCount == 16)
            #expect(stats.draftModelCallCount == 16 / depth)
            #expect(stats.targetModelCallCount > stats.roundCount)
            #expect(stats.targetVerifiedTokenCount == stats.targetModelCallCount + 16)
            #expect(it.mainCacheStorage.processedTokenCount == input.text.tokens.size + 27)
        }
    }

    private struct ChatScript: LogitProcessor {
        var supportsDraftReplay = true
        var matches: Range<Int> = 8 ..< 10
        var sampled = 0
        func prompt(_ prompt: MLXArray) {}
        mutating func didSample(token: MLXArray) { sampled += 1 }
        func process(logits: MLXArray) -> MLXArray {
            let ids = MLXArray(0 ..< Int32(logits.dim(-1)))
            let token = matches.contains(sampled) ? 0 : sampled + 1
            return MLX.where(ids .== MLXArray(Int32(token)), logits, MLXArray(-Float.infinity))
        }
    }

    @Test(arguments: [1, 2]) func chatLayerProfilePreservesTokens(depth: Int) throws {
        let (target, head) = try fixture()
        let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
        var params = try speculativeParameters()
        params.maxTokens = 9
        var ordinary = try TokenIterator(input: input, model: target, parameters: params)
        var expected = [Int]()
        while let id = ordinary.next() { expected.append(id) }
        let samples = Mutex<[(Int, Int, String, Double)]>([])
        params.qwen4ChatDraftCount = depth
        params.qwen4ChatLayerObserver = { layer, rows, stage, seconds in
            samples.withLock { $0.append((layer, rows, stage, seconds)) }
        }
        var it = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
        #expect(samples.withLock { $0.isEmpty })
        for id in expected { #expect(it.next() == id) }
        #expect(it.next() == nil)
        let records = samples.withLock { $0 }
        let stages = ["attention", "routing", "shared", "experts", "combine"]
        try #require(!records.isEmpty && records.count % (4 * stages.count) == 0)
        #expect(records[0].1 == depth + 1)
        for (i, record) in records.enumerated() {
            #expect(record.0 == (i / stages.count) % 4)
            #expect(record.2 == stages[i % stages.count])
            #expect(record.3.isFinite && record.3 >= 0)
        }
        #expect(Qwen4Verification.observeLayer == nil)
    }

    @Test func chatCostNeedsTwoConsecutiveSlowWindows() throws {
        for rate: Double? in [nil, 0, -1, .infinity, .nan] {
            #expect(Qwen4ChatThroughput(ordinaryTokensPerSecond: rate) == nil)
            #expect(Qwen4ChatThroughput(ordinaryTokensPerSecond: rate, fastRetirement: true) == nil)
        }
        var budget = try #require(Qwen4ChatThroughput(ordinaryTokensPerSecond: 100))
        // Ignore the first round. Each subsequent round returns three tokens worth 30 ms.
        let warmup = budget.shouldRetire(accepted: 2, duration: .seconds(1))
        #expect(!warmup)
        for (window, ms) in [34, 31, 34, 34].enumerated() {
            for index in 0 ..< 4 {
                let retire = budget.shouldRetire(accepted: 2, duration: .milliseconds(ms))
                #expect(retire == (window == 3 && index == 3))
            }
        }
    }

    @Test func fastChatRetirementPricesOutputAgainstObservedRoundCost() throws {
        // At 125 ordinary tokens/s, a 20 ms round needs 2.75 verified outputs for a 10% gain.
        let initial = try #require(
            Qwen4ChatThroughput(ordinaryTokensPerSecond: 125, fastRetirement: true))
        for (ms, expected) in [(16, false), (20, true)] {
            var budget = initial
            for (i, accepted) in [2, 1, 2, 2, 1].enumerated() {
                let retire = budget.shouldRetire(accepted: accepted, duration: .milliseconds(ms))
                #expect(retire == (expected && i == 4))
            }
        }

        // A single slow round and a later double miss do not erase a profitable prefix.
        var budget = initial
        for i in 0 ..< 12 {
            let retire = budget.shouldRetire(
                accepted: i == 9 ? 0 : 2, duration: i == 2 ? .seconds(1) : .milliseconds(20))
            #expect(!retire)
        }
        // The next miss takes the average below the threshold.
        let retire = budget.shouldRetire(accepted: 0, duration: .milliseconds(20))
        #expect(retire)
    }

    @Test(arguments: [true, false], [true, false])
    func chatCostKeepsGreedyIDsAtFullAcceptance(adaptive: Bool, fast: Bool) throws {
        let (target, head) = try fixture()
        head.apply { MLXArray.zeros($0.shape, dtype: $0.dtype) }
        let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
        let components = GenerationComponents { ChatScript(matches: 1 ..< 31) }
        var params = try speculativeParameters()
        params.maxTokens = 36
        var ordinary = try TokenIterator(
            input: input, model: target, parameters: params, components: components)
        var expected = [Int]()
        while let id = ordinary.next() { expected.append(id) }

        let timings = Mutex<[Qwen4ChatRound]>([])
        params.qwen4ChatDraftCount = 2
        params.qwen4ChatEarlyExit = adaptive
        params.qwen4ChatFastRetirement = fast
        params.qwen4ChatOrdinaryTokensPerSecond = 1e9
        params.qwen4ChatRoundObserver = { round in timings.withLock { $0.append(round) } }
        var it = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params,
            blockSize: 3, components: components)
        for id in expected { #expect(it.next() == id) }
        #expect(it.next() == nil)
        #expect(it.qwen4ChatStoppedEarly == adaptive)
        let rounds = timings.withLock { $0 }
        let telemetry = try #require(it.speculativeDecodingTelemetry)
        #expect(rounds.count == telemetry.roundCount)
        #expect(
            rounds.allSatisfy {
                $0.draftSeconds >= 0 && $0.verifySeconds >= 0 && $0.commitSeconds >= 0
            })
        if adaptive {
            #expect(rounds.count == (fast ? 5 : 9))
            #expect(rounds.allSatisfy { $0.accepted == 2 && $0.drafted == 2 })
            #expect(rounds.last?.retiredForCost == true)
            #expect(it.drafterState == nil)
            #expect(it.mainCacheStorage.processedTokenCount == input.text.tokens.size + 35)
        } else {
            #expect(rounds.count > 9)
            #expect(!rounds.contains { $0.retiredForCost })
        }
    }

    @Test(arguments: [nil, .target, .speculative] as [Qwen4ChatSampling?])
    func interruptedChatTailRestoresTheSamePrefixAsBoundedDecode(mode: Qwen4ChatSampling?) throws {
        let (target, head) = try withRandomState(MLXRandom.RandomState(seed: 73)) { try fixture() }
        let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
        let count = 21  // Five two-draft rounds can emit at most 16 tokens including prefill.
        func start(limit: Int?) throws -> MTPSpeculativeTokenIterator {
            var params = try speculativeParameters()
            params.maxTokens = limit
            if let mode {
                params.temperature = 0.6
                params.qwen4ChatSampling = mode
                params.qwen4ChatDraftCount = 2
                // Exercise private lookahead. A user seed requires a synchronous tail.
                params.qwen4ChatBenchmarkSeed = 113
            }
            params.qwen4ChatEarlyExit = true
            params.qwen4ChatFastRetirement = true
            params.qwen4ChatOrdinaryTokensPerSecond = 1e9
            return try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: head, parameters: params, blockSize: 3)
        }

        var interrupted = try start(limit: nil)
        var bounded = try start(limit: count)
        for i in 1 ... count {
            let next = bounded.next()
            let expected = try #require(next)
            #expect(interrupted.next() == expected)
            if i == count - 1 { interrupted.synchronizeGeneration() }
        }
        #expect(bounded.next() == nil)
        #expect(interrupted.qwen4ChatStoppedEarly && bounded.qwen4ChatStoppedEarly)
        let retained = input.text.tokens.size + count - 1
        #expect(interrupted.mainCacheStorage.processedTokenCount == retained + 1)
        #expect(bounded.mainCacheStorage.processedTokenCount == retained)
        #expect(interrupted.tokenCount == count)
        interrupted.finalizeGeneration()
        interrupted.synchronizeGeneration()
        bounded.finalizeGeneration()
        bounded.synchronizeGeneration()
        #expect(interrupted.mainCacheStorage.processedTokenCount == retained)
        #expect(interrupted.mtpDrafterContinuation == nil)
        for (actual, control) in zip(interrupted.mainCache, bounded.mainCache) {
            if let list = actual as? CacheList {
                #expect(list[0].offset == retained && list[1].offset == retained)
            }
            #expect(actual.state.count == control.state.count)
            for (a, b) in zip(actual.state, control.state) {
                #expect(arrayEqual(a, b).item(Bool.self))
            }
        }
    }

    @Test func chatContinuesAtTheAcceptanceFloor() throws {
        let (target, head) = try fixture()
        head.apply { MLXArray.zeros($0.shape, dtype: $0.dtype) }
        var params = try speculativeParameters()
        params.maxTokens = 26
        params.qwen4ChatEarlyExit = true
        var it = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(Int32(2) ..< 29)),
            mainModel: target, drafter: head, parameters: params, blockSize: 3,
            components: GenerationComponents { ChatScript(matches: 1 ..< 19) })
        // Six rounds match both drafts. Two misses put the running total at 12/16.
        for _ in 0 ..< 21 { _ = it.next() }
        #expect(it.acceptedCount == 12 && it.proposedCount == 16)
        #expect(!it.qwen4ChatStoppedEarly)
        #expect(it.next() == 22)
        #expect(it.qwen4ChatStoppedEarly)
    }

    @Test(arguments: [true, false]) func retiringChatDrainsOrRewindsAcceptedDrafts(stop: Bool)
        throws
    {
        let (target, head) = try fixture()
        // Every draft is zero. The eighth round accepts both drafts and queues a bonus.
        head.apply { MLXArray.zeros($0.shape, dtype: $0.dtype) }
        var params = try speculativeParameters()
        params.maxTokens = 19
        params.qwen4ChatEarlyExit = true
        let input = LMInput(tokens: MLXArray(Int32(2) ..< 29))
        var it = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: head, parameters: params,
            blockSize: 3, components: GenerationComponents { ChatScript() })
        for id in 1 ... 8 { #expect(it.next() == id) }
        #expect(!it.qwen4ChatStoppedEarly)
        #expect(it.next() == 0)
        #expect(it.qwen4ChatStoppedEarly)
        #expect(it.acceptedCount == 2)
        #expect(it.mainCacheStorage.processedTokenCount == input.text.tokens.size + 10)
        if !stop {
            #expect(it.next() == 0)
            for id in 11 ... 19 { #expect(it.next() == id) }
            #expect(it.next() == nil)
            #expect(it.proposedCount == 16)
        }
        it.finalizeGeneration()
        let length = input.text.tokens.size + (stop ? 9 : 18)
        #expect(it.mainCacheStorage.processedTokenCount == length)
        for case let layer as CacheList in it.mainCache {
            #expect(layer[0].offset == length && layer[1].offset == length)
        }
    }

    @Test func chatTuningIgnoresCallerCachesAndEdits() throws {
        let (target, head) = try fixture()
        var params = try speculativeParameters()
        params.maxTokens = 20
        params.qwen4ChatDraftCount = 1
        params.qwen4ChatEarlyExit = true
        params.qwen4ChatFastRetirement = true
        params.qwen4ChatOrdinaryTokensPerSecond = 1e9
        params.qwen4ChatRoundObserver = { _ in Issue.record("Unexpected chat timing") }
        for lookup in [false, true] {
            params.usePromptLookup = lookup
            let cache = lookup ? nil : try target.newCache(parameters: params)
            var it = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(Int32(2) ..< 29)),
                mainModel: target, drafter: head, mainCache: cache, parameters: params,
                blockSize: 3)
            while it.next() != nil {}
            #expect(it.blockSize == 3)
            #expect(!it.qwen4ChatStoppedEarly)
            #expect(it.drafterState != nil)
        }
    }

    @Test(arguments: [8, 16]) func everyRejectionAndEarlyStopRestoresTheCommittedPrefix(width: Int)
        throws
    {
        let (target, _) = try fixture()
        var params = try speculativeParameters()
        params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: width))
        let cache = try target.newCache(parameters: params)
        let prefix = MLXArray(Int32(0) ..< 25).reshaped(1, -1)
        eval(target(prefix, cache: cache), cache)
        let tokens = MLXArray(Int32(25) ..< Int32(25 + width)).reshaped(1, -1)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = [2, 0]
        for kept in 0 ... width {
            let storage = KVCacheStorage(
                cache.map { $0.copy() }, plan: .disabled, processedTokenCount: 25)
            let round = try #require(storage.beginRound(maximumPositions: width))
            let out = target(LMInput.Text(tokens: tokens), cache: round.caches, state: state)
            #expect(out.state?[mtpLastHiddenStatesKey]?.shape == [1, width, 128])
            #expect(out.logits.dim(1) == width)
            #expect(round.writtenPositions == width)
            storage.commit(round, retaining: kept)
            let reference = cache.map { $0.copy() }
            if kept > 0 {
                for i in 0 ..< kept {
                    eval(target(tokens[0..., i ..< (i + 1)], cache: reference), reference)
                }
            }
            func check(_ expected: [KVCache], _ length: Int) {
                #expect(storage.processedTokenCount == length)
                for (a, b) in zip(storage.cache, expected) {
                    if let list = a as? CacheList {
                        #expect(list[0].offset == length && list[1].offset == length)
                    }
                    #expect(a.state.count == b.state.count)
                    for (x, y) in zip(a.state, b.state) {
                        #expect(x.shape == y.shape)
                        if x.dtype.isFloatingPoint {
                            #expect(allClose(x, y, rtol: 0.02, atol: 0.02).item(Bool.self))
                        } else {
                            #expect(arrayEqual(x, y).item(Bool.self))
                        }
                    }
                }
            }
            check(reference, 25 + kept)
            if kept > 1 {
                #expect(storage.rewindLastRound(kept - 1) == kept - 1)
                let anchor = cache.map { $0.copy() }
                eval(target(tokens[0..., 0 ..< 1], cache: anchor), anchor)
                check(anchor, 26)
            }
        }
    }

    @Test func scratchIsReadOnlyAcrossProposalChains() throws {
        let (target, head) = try fixture()
        let ids = MLXArray(Int32(0) ..< 25).reshaped(1, -1)
        let cache = try target.newCache(parameters: nil)
        eval(target(ids, cache: cache), cache)
        let layer = try #require(cache[3] as? CacheList)
        let frozen = try #require(Qwen4SharedPrefix(cache: cache, tokenCount: 25))
        let shared = try #require(frozen.makeCache()[3] as? CacheList)
        for original in [layer, shared] {
            let reference = original.copy() as! CacheList
            let draft = head.draftHistory(original, scratch: true)
            let split = try #require(draft[0] as? Qwen4SplitKV)
            #expect(split.tail.offset == 0)
            let before = original.state.map { $0.asData().data }
            for i in 0 ..< 4 {
                let id = MLXArray([Int32(72 + i)]).reshaped(1, 1)
                let previous = MLXArray.ones([1, 1, 256], dtype: .bfloat16)
                let embeddings = MLXArray.ones([1, 1, 64], dtype: .bfloat16)
                let a = head.advance(
                    id, embeddings: embeddings, previous: previous, cache: reference)
                let b = head.advance(id, embeddings: embeddings, previous: previous, cache: draft)
                #expect(arrayEqual(a, b).item(Bool.self))
            }
            #expect(split.tail.offset == 4)
            #expect(original[0].offset == 25 && original[1].offset == 25)
            #expect(original.state.map { $0.asData().data } == before)
        }
    }

    @Test func rejectedDraftsCannotChangeGreedyTokens() throws {
        let (target, head) = try fixture()
        let prompt = Array(8 ..< 33)
        let iterator = try Qwen4MTPGreedyIterator(
            target: target, head: head,
            prompt: prompt, draftCount: 4, prefillStepSize: 25, scratch: true)
        let cache = try target.newCache(parameters: nil)
        var tokens = MLXArray(prompt.map { Int32($0) }).reshaped(1, -1)
        for _ in 0 ..< 8 {
            let baseline = target.nextTokenLogits(.init(tokens: tokens), cache: cache, state: nil)
            let token = argMax(baseline.logits[0, -1]).item(Int32.self)
            let first = iterator.proposals(scratch: false)
            #expect(first == iterator.proposals(scratch: true))
            #expect(first == iterator.proposals(scratch: true))
            #expect(iterator.next() == Int(token))
            tokens = MLXArray([token]).reshaped(1, 1)
        }
        #expect(iterator.proposed > 0)
    }

    @Test func firstHeadKeyBlockStartsAtOne() throws {
        let (_, head) = try fixture()
        let cache = head.newHistory()
        let stream = head.advance(
            MLXArray(Int32(1) ..< 10).reshaped(1, 9),
            embeddings: .ones([1, 9, 64], dtype: .bfloat16),
            previous: .ones([1, 9, 256], dtype: .bfloat16), cache: cache)
        eval(stream, cache)
        let indexer = try #require(cache[1] as? Qwen4ExpIndexerKeyCache)
        #expect(!indexer.hasPositions && indexer.offset == 9)
        let pooled = indexer.pooledBlocks(ratio: 4) { _, _, _ in
            Issue.record("Expected two completed blocks")
            return .zeros([1, 2, 32])
        }
        let raw = indexer.state[0][0..., ..<8, 0...].reshaped(1, 2, 4, 32)
        let normalized = MLXFast.rmsNorm(
            raw.asType(.float32).mean(axis: 2).asType(.bfloat16),
            weight: .ones([32], dtype: .bfloat16), eps: 1e-6)
        let rope = RoPE(dimensions: 32, base: 10_000_000)
        for i in 0 ..< 2 {
            let expected = rope(normalized[0..., i ..< i + 1], offset: 1 + 4 * i)
            #expect(arrayEqual(pooled[0..., i ..< i + 1], expected).item(Bool.self))
        }
    }

    @Test func balancedPromptChunksMatchTarget() throws {
        let (target, head) = try fixture()
        let prompt = Array(9 ..< 36)
        let verified = try Qwen4MTPGreedyIterator(
            target: target, head: head, prompt: prompt, draftCount: 3,
            prefillStepSize: 12, scratch: true)
        var baseline = BatchTokenIterator(model: target, maxTokens: 6, prefill: .init(stepSize: 12))
        baseline.insert(prompt: prompt)
        var count = 0
        while let events = try baseline.next() {
            for event in events {
                if case .token(_, let token) = event {
                    #expect(verified.next() == token)
                    count += 1
                }
                if case .failed(_, let error) = event { throw error }
            }
        }
        #expect(count == 6)
    }

    @Test func continuingHeadAndTargetLeavesBothHistoriesUntouched() throws {
        let (target, head) = try fixture()
        let cache = try target.newCache(parameters: nil)
        let history = head.newHistory()
        let input = MLXArray(Int32(8) ..< 25).reshaped(1, -1)
        let shifted = input + Int32(1)
        let stream = target.qwen4Backbone.forwardStreams(input, cache: cache)
        let next = head.advance(
            shifted, embeddings: target.qwen4Backbone.embedTokens(shifted),
            previous: stream, cache: history)
        eval(cache, history, next)
        let before = (cache + [history]).flatMap { $0.state.map { $0.asData().data } }
        let iterator = try Qwen4MTPGreedyIterator(
            target: target, head: head, prompt: [25, 26], draftCount: 3, prefillStepSize: 512,
            scratch: true, checkpoint: (cache, history))
        let reference = cache.map { $0.copy() }
        var ids = MLXArray([Int32(25), 26]).reshaped(1, -1)
        for _ in 0 ..< 6 {
            let out = target.nextTokenLogits(.init(tokens: ids), cache: reference, state: nil)
            let token = argMax(out.logits[0, -1]).item(Int32.self)
            #expect(iterator.next() == Int(token))
            ids = MLXArray([token]).reshaped(1, 1)
        }
        #expect(history[0].offset == 17 && history[1].offset == 17)
        #expect(before == (cache + [history]).flatMap { $0.state.map { $0.asData().data } })
    }

    @Test func invalidInputsAndMissingHeadFailEarly() throws {
        let (target, head) = try fixture()
        #expect(throws: Qwen4MTPGreedyIterator.Error.self) {
            try Qwen4MTPGreedyIterator(target: target, head: head, prompt: [])
        }
        #expect(throws: Qwen4MTPGreedyIterator.Error.self) {
            try Qwen4MTPGreedyIterator(target: target, head: head, prompt: [1], draftCount: 0)
        }
        #expect(throws: ModelFactoryError.self) {
            try head.prepareCheckpoint(.init(weights: [:]))
        }
    }

    @Test(arguments: [0, 1, 2]) func greedyCopyCommitsOnlyVerifiedIDs(accepted: Int) throws {
        let (target, _) = try fixture()
        quantize(model: target, groupSize: 64, bits: 6) { path, _ in path == "lm_head" }
        let plan = try #require(
            Qwen4Proposals(head: target.mtpVocabulary, count: 64, copyEnabled: true))
        let head = Qwen4MTPHead(try configuration(), deltaNorms: false, proposals: plan)
        head.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        head.train(false)

        // The first target token (1) completes a six-token suffix. Copy two
        // proposals, replacing the first mismatch or the position after both.
        let prefix: [Int32] = [10, 11, 12, 13, 14]
        var source = prefix + [1, 2, 3, 4]
        source[6 + accepted] = 42
        let prompt = source + prefix
        let input = LMInput(tokens: MLXArray(prompt))
        let params = try speculativeParameters()
        func run(replay: Bool) throws -> MTPSpeculativeTokenIterator {
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: head, parameters: params,
                blockSize: 3,
                components: GenerationComponents {
                    ChatScript(supportsDraftReplay: replay, matches: 0 ..< 0)
                })
            for expected in 1 ... (accepted + 2) { #expect(iterator.next() == expected) }
            return iterator
        }

        // A non-replayable processor retains the per-row verification and commit path.
        let reference = try run(replay: false)
        let batched = try run(replay: true)
        #expect(batched.qwen4CopyRounds == 1)
        #expect(batched.qwen4CopyAccepted == accepted)
        #expect(batched.mainCacheStorage.processedTokenCount == prompt.count + accepted + 1)
        #expect(batched.drafterState?.nextPosition == prompt.count + accepted + 1)
        let seed = try #require(batched.drafterState?.seedHidden)
        let expectedSeed = try #require(reference.drafterState?.seedHidden)
        #expect(arrayEqual(seed, expectedSeed).item(Bool.self))
        let stats = try #require(batched.speculativeDecodingTelemetry)
        #expect(stats == reference.speculativeDecodingTelemetry)
        #expect(stats.roundCount == 1 && stats.targetModelCallCount == 1)
        #expect(stats.draftModelCallCount == 0 && stats.draftTokenCount == 2)
        #expect(stats.acceptedDraftTokenCount == accepted)
        #expect(stats.targetVerifiedTokenCount == 3 && stats.emittedTokenCount == accepted + 2)
    }
}
