// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

// See tools/lfm3-dflash2-reference.py. Unlike the released model these synthetic
// weights fit in 88 KiB, so the pinned PyTorch comparison can run in normal CI.
@Test
func testLFM3DFlash2MatchesPythonReference() throws {
    let url = try #require(
        Bundle.module.url(forResource: "lfm3-dflash2-reference", withExtension: "safetensors"))
    let arrays = try loadArrays(url: url)
    func tensor(_ name: String) throws -> MLXArray {
        try #require(arrays[name], "Missing \(name)")
    }

    // Keep the loader's production shape checks strict. Only the fixture uses
    // these smaller dimensions, with the same full attention and adjacent RoPE.
    var config = DFlash2Configuration()
    config.hiddenSize = 16
    config.hiddenLayers = 5
    config.attentionHeads = 4
    config.kvHeads = 1
    config.headDim = 4
    config.intermediateSize = 32
    config.vocabularySize = 32
    config.rmsNormEps = 1e-5
    config.ropeTheta = 1_000_000
    config.interleavedRoPE = true
    config.layerTypes = Array(repeating: "full_attention", count: config.hiddenLayers)
    config.isCausal = false
    config.slidingWindow = 6  // Only a sliding layer would hide rows in this short prefix.
    config.dflash.maskTokenId = 31
    config.dflash.convGroupSize = 4
    config.dflash.selectorRank = 8
    config.dflash.targetLayerIds = [2, 6, 10, 18, 22]

    var weights = [String: MLXArray]()
    for (name, value) in arrays where name.hasPrefix("weights.") {
        weights[String(name.dropFirst("weights.".count))] = value
    }
    let parameters = ModuleParameters.unflattened(try LFM3DFlash2Replay.remap(weights))
    let embedding = Embedding(embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
    try embedding.update(
        parameters: ModuleParameters.unflattened(["weight": try tensor("embedding")]),
        verify: [.all])
    let features = try tensor("target_hidden")
    let block = try tensor("block")
    let request = DFlash2ProposalRequest(
        block: block, targetHidden: features, contextPosition: 251,
        validRows: MLXArray(Int32(features.dim(1))), temperature: 0)

    for compiled in [false, true] {
        let draft = DFlash2DraftModel(config)
        draft.compiledTracesEnabled = compiled
        draft.recordsIntermediates = true
        try draft.update(parameters: parameters, verify: [.all])
        var state = draft.makeState()
        var projectedHidden: MLXArray?
        let proposal = draft.propose(request, embedding: embedding, state: &state) { hidden in
            projectedHidden = hidden
            return embedding.asLinear(hidden)
        }
        eval(proposal.tokens)
        #expect((draft.compiledTraceCount > 0) == compiled)
        try #require(draft.lastLayerOutputs.count == config.hiddenLayers)
        for layer in draft.layers.indices {
            let cache = state.contextCaches[layer]
            expectClose(
                try #require(cache.keys), try tensor("layer\(layer).keys"),
                atol: 1e-4, reducedAtol: 1e-2)
            expectClose(
                try #require(cache.values), try tensor("layer\(layer).values"),
                atol: 1e-4, reducedAtol: 1e-2)
            expectClose(
                draft.lastLayerOutputs[layer], try tensor("layer\(layer).output"),
                atol: 1e-4, reducedAtol: 1e-2)
        }

        let hidden = try #require(projectedHidden)
        let logits = try #require(draft.lastLogits)
        expectClose(hidden, try tensor("hidden"), atol: 1e-4, reducedAtol: 2e-2)
        expectClose(logits, try tensor("logits"), atol: 1e-4, reducedAtol: 2e-2)
        let expected = try tensor("proposal")
        #expect(proposal.tokens.asArray(Int32.self) == expected.asArray(Int32.self))

        // Compare every normalized score by token ID. Force each greedy
        // predecessor as an independent anchor and discard the sampled IDs.
        let selector = try #require(draft.candidateSelector)
        let anchors = concatenated([block[0, ..<1], expected[0, ..<(expected.dim(1) - 1)]])
        let conditional = withRandomState(MLXRandom.RandomState(seed: 0)) {
            selector.select(
                hidden: hidden.transposed(1, 0, 2), logits: logits.transposed(1, 0, 2),
                anchor: anchors, temperature: 1)
        }
        let ids = conditional.candidates[0..., 0, 0...]
        let greedyIDs = MLX.sorted(proposal.candidates[0], axis: -1).asArray(Int32.self)
        #expect(greedyIDs == MLX.sorted(ids, axis: -1).asArray(Int32.self))
        let probabilities = try #require(conditional.probabilities)
        let byToken = try tensor("probabilities")
        let scores = takeAlong(byToken, ids, axis: -1)
        #expect(scores.asArray(Float.self).allSatisfy { $0 > 0 })
        expectClose(probabilities[0..., 0, 0...], scores, atol: 1e-4, reducedAtol: 5e-3)
    }
}
