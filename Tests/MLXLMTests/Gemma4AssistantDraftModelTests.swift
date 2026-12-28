// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

// MARK: - Config decode (no MLX kernels required)

@Test
func testGemma4AssistantConfigurationDecodesSyntheticJSON() throws {
    let json = """
        {
          "model_type": "gemma4_assistant",
          "backbone_hidden_size": 5376,
          "tie_word_embeddings": true,
          "use_ordered_embeddings": false,
          "num_centroids": 2048,
          "centroid_intermediate_top_k": 32,
          "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "head_dim": 256,
            "global_head_dim": 512,
            "vocab_size": 262144,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 512,
            "sliding_window_pattern": 5,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_traditional": false,
            "use_double_wide_mlp": false,
            "enable_moe_block": false,
            "attention_k_eq_v": true,
            "intermediate_size": 8192,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {},
            "tie_word_embeddings": true
          }
        }
        """
    let data = Data(json.utf8)
    let cfg = try JSONDecoder().decode(Gemma4AssistantConfiguration.self, from: data)
    #expect(cfg.modelType == "gemma4_assistant")
    #expect(cfg.backboneHiddenSize == 5376)
    #expect(cfg.tieWordEmbeddings == true)
    #expect(cfg.useOrderedEmbeddings == false)
    #expect(cfg.numCentroids == 2048)
    #expect(cfg.centroidIntermediateTopK == 32)
    #expect(cfg.textConfiguration.hiddenSize == 1024)
    #expect(cfg.textConfiguration.hiddenLayers == 4)
    #expect(cfg.textConfiguration.vocabularySize == 262_144)
    #expect(cfg.textConfiguration.layerTypes.count == 4)
}

// MARK: - Sanitize behavior (no MLX kernels — uses MLXArray scalar metadata only)

@Test
func testSanitizeDropsLmHeadWhenTied() {
    let cfg = syntheticConfig(tieWordEmbeddings: true)
    let model = Gemma4AssistantDraftModel(cfg)
    let weights: [String: MLXArray] = [
        "model.embed_tokens.weight": MLXArray.zeros([10, 4]),
        "lm_head.weight": MLXArray.zeros([10, 4]),
        "lm_head.scales": MLXArray.zeros([1]),
        "lm_head.biases": MLXArray.zeros([1]),
        "pre_projection.weight": MLXArray.zeros([4, 8]),
    ]
    let sanitized = model.sanitize(weights: weights)
    #expect(!sanitized.keys.contains { $0.hasPrefix("lm_head.") })
    #expect(sanitized["model.embed_tokens.weight"] != nil)
    #expect(sanitized["pre_projection.weight"] != nil)
}

@Test
func testSanitizeKeepsLmHeadWhenNotTied() {
    let cfg = syntheticConfig(tieWordEmbeddings: false)
    let model = Gemma4AssistantDraftModel(cfg)
    let weights: [String: MLXArray] = [
        "model.embed_tokens.weight": MLXArray.zeros([10, 4]),
        "lm_head.weight": MLXArray.zeros([10, 4]),
        "lm_head.scales": MLXArray.zeros([1]),
        "lm_head.biases": MLXArray.zeros([1]),
    ]
    let sanitized = model.sanitize(weights: weights)
    #expect(sanitized["lm_head.weight"] != nil)
    #expect(sanitized["lm_head.scales"] != nil)
    #expect(sanitized["lm_head.biases"] != nil)
}

// MARK: - Synthetic shape test (no checkpoint needed)

@Test
func testGemma4AssistantDraftModelInstantiatesAndShape() {
    let cfg = syntheticConfig(tieWordEmbeddings: true)
    let model = Gemma4AssistantDraftModel(cfg)
    #expect(model.config.modelType == "gemma4_assistant")
    #expect(model.config.backboneHiddenSize == 4)
    #expect(model.config.tieWordEmbeddings == true)
    // The inner Embedding and Linears are constructed at init.
    // We don't run inference here (would need actual weights + metal kernels).
}

@Test
func testGemma4AssistantRejectsNonGemmaTarget() {
    let drafter = Gemma4AssistantDraftModel(syntheticConfig(tieWordEmbeddings: true))
    #expect(!drafter.isCompatible(with: NonGemmaTarget()))

    #expect(throws: MTPDrafterCompatibilityError.self) {
        try drafter.validateCompatibility(with: NonGemmaTarget())
    }
}

@Suite
struct Gemma4AssistantCompatibilityTests {
    @Test(arguments: [false, true])
    func seededSamplingReportsTargetOnlyFallback(unified: Bool) throws {
        try Device.withDefaultDevice(.cpu) {
            let target = try makeTarget(unified: unified)
            let drafter = try makeDrafter(unified: unified)
            let input = LMInput(tokens: MLXArray([Int32(1), 2, 3]))
            let parameters = GenerateParameters(
                maxTokens: 16, temperature: 0.7, topK: 5, presencePenalty: 0.2, seed: 7)
            let expected = Array(
                try TokenIterator(input: input, model: target, parameters: parameters))
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: drafter,
                parameters: parameters, blockSize: 4)
            let actual = Array(AnyIterator { iterator.next() })
            #expect(expected.count == 16)
            #expect(actual == expected)
            #expect(iterator.passthroughReason?.contains("seeded Gemma 4") == true)
            #expect(iterator.proposedCount == 0)
            for other in [
                GenerateParameters(temperature: 0, seed: 7), GenerateParameters(temperature: 0.7),
            ] {
                let ordinary = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: target, drafter: drafter,
                    parameters: other, blockSize: 4)
                #expect(ordinary.passthroughReason == nil)
            }
        }
    }

    @Test(arguments: [false, true], [0, 2])
    func acceptsDifferentBackboneLayouts(unified: Bool, sharedLayers: Int) throws {
        let drafter = try makeDrafter(unified: unified)
        for window in [4, 8] {
            let target = try makeTarget(
                unified: unified,
                overrides: [
                    "layer_types": [
                        "sliding_attention", "full_attention", "sliding_attention",
                        "full_attention",
                    ],
                    "num_kv_shared_layers": sharedLayers,
                    "sliding_window": window,
                ])
            try drafter.validateCompatibility(with: target)
        }
    }

    @Test(
        arguments: [false, true],
        [
            ("hidden_size", 16, "hiddenSize", 8),
            ("vocab_size", 48, "vocabularySize", 32),
            ("head_dim", 8, "sliding_attention headDim", 4),
            ("global_head_dim", 4, "full_attention headDim", 8),
            ("num_key_value_heads", 4, "sliding_attention numKVHeads", 2),
            ("num_global_key_value_heads", 2, "full_attention numKVHeads", 1),
        ])
    func rejectsDimensionMismatches(
        unified: Bool, testCase: (String, Int, String, Int)
    ) throws {
        let (key, actual, property, expected) = testCase
        let target = try makeTarget(unified: unified, overrides: [key: actual])
        let drafter = try makeDrafter(unified: unified)
        try expectMismatch(
            drafter, target, property: property,
            expected: "\(expected)", actual: "\(actual)")
    }

    @Test(arguments: [false, true])
    func rejectsNonDivisibleQueryHeads(unified: Bool) throws {
        let target = try makeTarget(unified: unified)
        let drafter = try makeDrafter(unified: unified, overrides: ["num_attention_heads": 3])
        try expectMismatch(
            drafter, target, property: "sliding_attention drafter query heads",
            expected: "a multiple of 2", actual: "3")
    }

    @Test(
        arguments: [false, true],
        ["num_attention_heads", "num_key_value_heads", "num_global_key_value_heads"])
    func rejectsNonPositiveHeadCounts(unified: Bool, key: String) throws {
        let layerType = key == "num_global_key_value_heads" ? "full_attention" : "sliding_attention"
        let target = try makeTarget(unified: unified)
        let drafter = try makeDrafter(unified: unified, overrides: [key: 0])
        try expectMismatch(
            drafter, target, property: "\(layerType) head counts",
            expected: "positive", actual: "0")

        let invalidTarget = try makeTarget(unified: unified, overrides: [key: 0])
        try expectMismatch(
            makeDrafter(unified: unified), invalidTarget,
            property: "\(layerType) head counts", expected: "positive", actual: "0")
    }

    @Test(arguments: [false, true], ["full_attention", "sliding_attention"])
    func rejectsMissingSourceInOwningPrefix(unified: Bool, missingType: String) throws {
        let presentType = missingType == "full_attention" ? "sliding_attention" : "full_attention"
        let target = try makeTarget(
            unified: unified,
            overrides: ["layer_types": [presentType, missingType], "num_kv_shared_layers": 1])
        try expectMismatch(
            makeDrafter(unified: unified), target,
            property: "\(missingType) KV source", expected: "KV-owning layer prefix",
            actual: "missing")
    }

    @Test(arguments: [false, true], [2, -1])
    func rejectsInvalidOwningPrefix(unified: Bool, sharedLayers: Int) throws {
        let target = try makeTarget(
            unified: unified, overrides: ["num_kv_shared_layers": sharedLayers])
        try expectMismatch(
            makeDrafter(unified: unified), target,
            property: "KV-owning layer count", expected: "1...2", actual: "\(2 - sharedLayers)")
    }

    @Test(arguments: [false, true])
    func rejectsUnknownDrafterLayerType(unified: Bool) throws {
        let target = try makeTarget(unified: unified)
        let drafter = try makeDrafter(
            unified: unified, overrides: ["layer_types": ["unknown_attention"]])
        try expectMismatch(
            drafter, target, property: "drafter layer type",
            expected: "full_attention or sliding_attention", actual: "unknown_attention")
    }

    @Test(arguments: [false, true])
    func rejectsLargerTargetWindow(unified: Bool) throws {
        let target = try makeTarget(unified: unified, overrides: ["sliding_window": 16])
        try expectMismatch(
            makeDrafter(unified: unified), target,
            property: "effective target slidingWindow", expected: "at most 8", actual: "16")
    }

    @Test(arguments: [false, true], [0, -1])
    func usesEffectiveTargetWindowFallback(unified: Bool, window: Int) throws {
        let target = try makeTarget(unified: unified, overrides: ["sliding_window": window])
        try expectMismatch(
            makeDrafter(unified: unified), target,
            property: "effective target slidingWindow", expected: "at most 8", actual: "4096")

        let drafter = try makeDrafter(unified: unified, overrides: ["sliding_window": 4096])
        try drafter.validateCompatibility(with: target)
    }

    @Test(arguments: [false, true], [0, -1])
    func rejectsNonPositiveDrafterWindow(unified: Bool, window: Int) throws {
        let target = try makeTarget(unified: unified)
        let drafter = try makeDrafter(unified: unified, overrides: ["sliding_window": window])
        try expectMismatch(
            drafter, target, property: "drafter slidingWindow",
            expected: "greater than 0", actual: "\(window)")
    }

    @Test(arguments: [false, true])
    func ignoresUnusedGlobalKVHeadSetting(unified: Bool) throws {
        let target = try makeTarget(
            unified: unified,
            overrides: ["attention_k_eq_v": false, "num_global_key_value_heads": 4])
        let drafter = try makeDrafter(unified: unified, overrides: ["attention_k_eq_v": false])
        try drafter.validateCompatibility(with: target)
    }

    @Test
    func usesLocalKVHeadsWhenGlobalSettingIsAbsent() throws {
        let target = try makeTarget(
            unified: false, overrides: ["num_global_key_value_heads": NSNull()])
        let drafter = try makeDrafter(
            unified: false, overrides: ["num_global_key_value_heads": 2])
        try drafter.validateCompatibility(with: target)
    }

    @Test(arguments: [false, true])
    func usesLocalHeadDimensionWhenGlobalSettingIsZero(unified: Bool) throws {
        let target = try makeTarget(unified: unified, overrides: ["global_head_dim": 0])
        let drafter = try makeDrafter(unified: unified, overrides: ["global_head_dim": 4])
        try drafter.validateCompatibility(with: target)
    }

    private func expectMismatch(
        _ drafter: Gemma4AssistantDraftModel, _ target: any LanguageModel,
        property: String, expected: String, actual: String
    ) throws {
        do {
            try drafter.validateCompatibility(with: target)
            Issue.record("Expected a compatibility error for \(property)")
        } catch let error as MTPDrafterCompatibilityError {
            switch error {
            case .incompatibleTarget(let name, let expectation, let received):
                #expect(name == "Gemma4AssistantDraftModel")
                #expect(expectation.contains(property))
                #expect(expectation.contains(expected))
                #expect(received.contains(property))
                #expect(received.contains(actual))
                #expect(received.contains(String(describing: type(of: target))))
            }
        }
    }

    private func textConfig(unified: Bool, overrides: [String: Any]) -> [String: Any] {
        var text: [String: Any] = [
            "model_type": unified ? "gemma4_unified_text" : "gemma4_text",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 4,
            "global_head_dim": 8,
            "vocab_size": 32,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 8,
            "attention_k_eq_v": true,
            "use_double_wide_mlp": false,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": [:] as [String: String],
        ]
        text.merge(overrides) { _, new in new }
        text["num_hidden_layers"] = (text["layer_types"] as! [String]).count
        return text
    }

    private func makeDrafter(
        unified: Bool, overrides: [String: Any] = [:]
    ) throws -> Gemma4AssistantDraftModel {
        let text = textConfig(
            unified: unified,
            overrides: ["hidden_size": 4, "num_attention_heads": 8]
                .merging(overrides) { _, new in new })
        let json: [String: Any] = [
            "model_type": unified ? "gemma4_unified_assistant" : "gemma4_assistant",
            "backbone_hidden_size": 8,
            "text_config": text,
        ]
        return try Gemma4AssistantDraftModel(
            JSONDecoder().decode(
                Gemma4AssistantConfiguration.self,
                from: JSONSerialization.data(withJSONObject: json)))
    }

    private func makeTarget(
        unified: Bool, overrides: [String: Any] = [:]
    ) throws -> any LanguageModel {
        var json: [String: Any] = [
            "model_type": unified ? "gemma4_unified" : "gemma4",
            "text_config": textConfig(unified: unified, overrides: overrides),
        ]
        if unified {
            return try Gemma4Unified(
                JSONDecoder().decode(
                    Gemma4UnifiedConfiguration.self,
                    from: JSONSerialization.data(withJSONObject: json)))
        }
        json["vision_config"] = [
            "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 4,
            "patch_size": 2, "position_embedding_size": 4, "pooling_kernel_size": 1,
        ]
        return try Gemma4(
            JSONDecoder().decode(
                Gemma4Configuration.self, from: JSONSerialization.data(withJSONObject: json)))
    }
}

// MARK: - MaskedEmbedder forward (use_ordered_embeddings)

@Suite(.enabled(if: ProjectionProfile.requested != nil))
struct Gemma4ShortlistProfileTests {
    @Test
    func testGemma4ShortlistProfile() throws {
        let profile = try #require(ProjectionProfile.requested)
        let width = 1024
        let vocabulary = 262_144
        let rows = 32
        let config = orderedSyntheticConfig(
            hidden: width, vocab: vocabulary, centroids: 2048, topK: 32)
        let (head, weight, hidden) = withRandomState(MLXRandom.RandomState(seed: 74)) {
            (
                Gemma4AssistantMaskedEmbedder(config: config),
                MLXRandom.normal([vocabulary, width]).asType(.bfloat16),
                MLXRandom.normal([rows, 1, width]).asType(.bfloat16)
            )
        }
        // Odd stride permutes the power-of-two vocabulary across centroid boundaries.
        let order = (0 ..< vocabulary).map { Int32(($0 * 8191 + 17) % vocabulary) }
        try head.update(
            parameters: ModuleParameters.unflattened(["token_ordering": MLXArray(order)]),
            verify: [])
        head.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
        let dense = Embedding(weight: weight)
        let packed = QuantizedEmbedding(weight: weight, groupSize: 64, bits: 4)
        // Each draft step projects just one row.
        let inputs = (0 ..< rows).map { hidden[$0 ..< ($0 + 1)] }
        eval(head, dense, packed, inputs)
        let embeddings: [(String, Embedding)] = [("bf16", dense), ("q4", packed)]
        for pass in profile.passes {
            for (dtype, embedding) in embeddings {
                try pass.compare(
                    "model=gemma4 dtype=\(dtype) rows=\(rows) width=\(width) vocab=\(vocabulary) shortlist=4096",
                    reference: "masked_scatter", candidate: "shortlist",
                    run: { optimized in
                        var tokens = [UInt32]()
                        for input in inputs {
                            let id: MLXArray
                            if optimized {
                                guard let token = head.greedyTokens(input, tiedEmbedding: embedding)
                                else {
                                    throw ProjectionProfile.Failure("Shortlist path unavailable")
                                }
                                id = token
                            } else {
                                let logits = head(input, tiedEmbedding: embedding)
                                id = ArgMaxSampler().sample(logits: logits)
                            }
                            tokens.append(id.item(UInt32.self))
                        }
                        return tokens
                    },
                    verify: { expected, actual in
                        try #require(expected == actual)
                    })
            }
        }
    }
}

private func expectCandidateParity(
    _ head: Gemma4AssistantMaskedEmbedder, hidden: MLXArray, embedding: Embedding
) throws {
    let logits = head(hidden, tiedEmbedding: embedding)
    let dense = ArgMaxSampler().sample(logits: logits)
    let sparse = try #require(head.greedyTokens(hidden, tiedEmbedding: embedding))
    #expect(sparse.dtype == dense.dtype)
    #expect(sparse.shape == dense.shape)
    #expect(sparse.asArray(UInt32.self) == dense.asArray(UInt32.self))
}

@Test
func testMaskedGreedyRoundsBeforeChoosingCanonicalWinner() throws {
    let head = Gemma4AssistantMaskedEmbedder(config: orderedSyntheticConfig(topK: 1))
    // The winning centroid always lists ID 7 before ID 3.
    try head.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray([7, 3, 0, 2, 1, 4, 5, 6] as [Int32]),
            "centroids.weight": MLXArray((0 ..< 16).map { $0 == 0 ? Float(1) : 0 }, [4, 4]),
        ]), verify: [])
    let hidden = MLXArray([1, 0, 0, 0] as [Float], [1, 1, 4])
    for dtype in [DType.float16, .bfloat16] {
        let h = hidden.asType(dtype)
        let cases: [(Float, Float, Int)] = [
            (2, 1, 7), (1, 1, 3), (1.0001, 1, 3), (-4096, -4096, 0),
        ]
        for (first, second, expected) in cases {
            var weights = Array(repeating: Float(0), count: 8 * 4)
            weights[7 * 4] = first
            weights[3 * 4] = second
            let embedding = Embedding(weight: MLXArray(weights, [8, 4]))
            try expectCandidateParity(head, hidden: h, embedding: embedding)
            let token = try #require(head.greedyTokens(h, tiedEmbedding: embedding))
            #expect(token.item(Int.self) == expected)
        }
    }
}

@Test
func testMaskedGreedyWithSuppressedTokensMatchesDenseSampler() throws {
    let head = Gemma4AssistantMaskedEmbedder(config: orderedSyntheticConfig(topK: 1))
    try head.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray([7, 3, 0, 2, 1, 4, 5, 6] as [Int32]),
            "centroids.weight": MLXArray((0 ..< 16).map { $0 == 0 ? Float(1) : 0 }, [4, 4]),
        ]), verify: [])
    let hidden = MLXArray([1, 0, 0, 0] as [Float], [1, 1, 4]).asType(.bfloat16)
    // The selected centroid contains IDs 7 and 3 in that order.
    let cases: [(Float, Float, Set<Int>, UInt32)] = [
        (2, 1, [7, 99], 3), (2, 1, [99], 7), (1, 1, [0], 3),
        (2, 1, [0, 1, 3, 7], 2), (-4096, -4096, [0, 1], 2),
        (-4096, 1, [0, 7], 3),
    ]
    for (a, b, excluded, expected) in cases {
        var weights = Array(repeating: Float(0), count: 8 * 4)
        weights[7 * 4] = a
        weights[3 * 4] = b
        let embedding = Embedding(weight: MLXArray(weights, [8, 4]))
        let processor = try #require(SuppressTokensProcessor(tokenIds: excluded))
        let sampler = SuppressTokensSampler(base: ArgMaxSampler(), suppressor: processor)
        let sparse = try #require(
            head.greedyTokens(hidden, tiedEmbedding: embedding, sampler: sampler))
        let dense = sampler.sample(logits: head(hidden, tiedEmbedding: embedding)[0..., -1, 0...])
        #expect(sparse.shape == [1, 1])
        #expect(sparse.item(UInt32.self) == dense.item(UInt32.self))
        #expect(sparse.item(UInt32.self) == expected)
    }

    let all = try #require(SuppressTokensProcessor(tokenIds: Set(0 ..< 8)))
    let blocked = SuppressTokensSampler(base: ArgMaxSampler(), suppressor: all)
    #expect(blocked.greedySuppression(vocabularySize: 8, limit: 8) == nil)
    #expect(blocked.greedySuppression(vocabularySize: 16, limit: 4) == nil)
}

@Test
func testMaskedGreedyAcceptsDuplicateIDsAndDeclinesInvalidRouting() throws {
    let hidden = MLXArray.ones([1, 1, 4])
    let embedding = Embedding(weight: MLXArray.ones([8, 4]))
    let drafter = Gemma4AssistantDraftModel(orderedSyntheticConfig())
    let head = try #require(drafter.maskedEmbedding)
    for id in [Int32(5), -1, 8] {
        let weights = drafter.sanitize(weights: [
            "masked_embedding.token_ordering": MLXArray(Array(repeating: id, count: 8))
        ])
        try drafter.update(parameters: ModuleParameters.unflattened(weights), verify: [])
        if id == 5 {
            try expectCandidateParity(head, hidden: hidden, embedding: embedding)
            let token = try #require(head.greedyTokens(hidden, tiedEmbedding: embedding))
            #expect(token.item(Int.self) == 5)
        } else {
            #expect(head.greedyTokens(hidden, tiedEmbedding: embedding) == nil)
            let dense = head(hidden, tiedEmbedding: embedding)
            #expect((dense .== embedding.asLinear(hidden)).all().item(Bool.self))
        }
    }
    for config in [
        orderedSyntheticConfig(centroids: 3), orderedSyntheticConfig(topK: 0),
        orderedSyntheticConfig(topK: 5),
    ] {
        let malformed = Gemma4AssistantMaskedEmbedder(config: config)
        #expect(malformed.greedyTokens(hidden, tiedEmbedding: embedding) == nil)
        let dense = malformed(hidden, tiedEmbedding: embedding)
        #expect((dense .== embedding.asLinear(hidden)).all().item(Bool.self))
    }
}

/// Independent correctness pin for the centroid-routed sparse LM head.
///
/// With an identity `token_ordering` (cluster `c` owns tokens `[c·vsc, …)`), the
/// masked head must, at every *selected* vocab position, reproduce the plain dense
/// logit `hidden · embᵀ`; exactly `topK·vsc` positions are selected and every other
/// position must carry `mask_value`. The dense reference is computed independently
/// of the embedder, so a wrong gather/scatter/matmul fails this — no checkpoint or
/// Python fixture required.
@Test
func testMaskedEmbedderSelectedLogitsMatchDense() throws {
    let (h, v, c, k) = (4, 8, 4, 2)  // vsc = v/c = 2, N = k·vsc = 4
    let vsc = v / c
    let n = k * vsc

    let emb = Gemma4AssistantMaskedEmbedder(config: orderedSyntheticConfig())
    // Identity ordering so canonical token IDs equal vocab positions.
    try emb.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray((0 ..< v).map { Int32($0) })
        ]), verify: [])

    let hidden = MLXArray([0.5, -1.0, 2.0, 0.25] as [Float], [1, 1, h])
    let lmHead = (MLXArray(0 ..< (v * h)).asType(.float32) * 0.1 - 1.0).reshaped([v, h])

    let masked = emb(hidden, tiedEmbedding: Embedding(weight: lmHead)).reshaped([v])
    let dense = matmul(hidden, lmHead.swappedAxes(-1, -2)).reshaped([v])

    let maskValue = masked.min()
    let selected = masked .!= maskValue
    // Exactly N positions survive the centroid pruning.
    #expect(selected.sum().item(Int.self) == n)
    // Every surviving position equals its dense logit.
    let agree = MLX.where(selected, abs(masked - dense) .< 1e-4, MLXArray(true))
    #expect(agree.all().item(Bool.self))
}

/// Regression pin for #383: the tied embedding of a *quantized* E-series drafter
/// is a `QuantizedEmbedding` whose `.weight` is packed `[vocab, H·bits/32]` — the
/// old forward fed that raw weight into a gather/reshape-to-H and crashed. Passing
/// the module (not `.weight`) gathers through its dequantizing forward. Reference
/// is the dense logit against the *dequantized* rows, so selected positions must
/// match exactly (identical dequantized rows, identical matmul).
@Test
func testMaskedEmbedderQuantizedTiedEmbedding() throws {
    // Hidden must be a multiple of the quant group size (64).
    let (h, v, c, k) = (64, 128, 8, 2)  // vsc = v/c = 16, N = k·vsc = 32
    let vsc = v / c
    let n = k * vsc

    let emb = Gemma4AssistantMaskedEmbedder(
        config: orderedSyntheticConfig(hidden: h, vocab: v, centroids: c, topK: k))
    try emb.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray((0 ..< v).map { Int32($0) })
        ]), verify: [])

    let hidden = (MLXArray(0 ..< h).asType(.float32) * 0.01 - 0.3).reshaped([1, 1, h])
    let lmHead = (MLXArray(0 ..< (v * h)).asType(.float32) * 0.001 - 0.05).reshaped([v, h])
    let quantEmb = QuantizedEmbedding(weight: lmHead, groupSize: 64, bits: 4)

    try expectCandidateParity(emb, hidden: hidden, embedding: quantEmb)
    let masked = emb(hidden, tiedEmbedding: quantEmb).reshaped([v])
    // Dense reference over dequantized rows (the head must reproduce these).
    let dequant = quantEmb(MLXArray(0 ..< v))  // [v, h]
    let dense = matmul(hidden, dequant.swappedAxes(-1, -2)).reshaped([v])

    let maskValue = masked.min()
    let selected = masked .!= maskValue
    #expect(selected.sum().item(Int.self) == n)
    let agree = MLX.where(selected, abs(masked - dense) .< 1e-3, MLXArray(true))
    #expect(agree.all().item(Bool.self))
}

/// The matrix-gather path and the forward fallback must agree on identical weights.
@Test
func testMaskedEmbedderFallbackMatchesGatherPath() throws {
    let (h, v, c, k) = (64, 128, 8, 2)  // vsc = 16, N = 32

    let emb = Gemma4AssistantMaskedEmbedder(
        config: orderedSyntheticConfig(hidden: h, vocab: v, centroids: c, topK: k))
    try emb.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray((0 ..< v).map { Int32($0) })
        ]), verify: [])

    let hidden = (MLXArray(0 ..< (2 * 3 * h)).asType(.float32) * 0.01 - 0.2).reshaped([2, 3, h])
    let lmHead = (MLXArray(0 ..< (v * h)).asType(.float32) * 0.003 - 0.4).reshaped([v, h])

    let gathered = emb(hidden, tiedEmbedding: Embedding(weight: lmHead))
    let fallback = emb(hidden, tiedEmbedding: ForwardOnlyEmbedding(weight: lmHead))
    // Different dot-product kernels agree to rounding; tolerance scales with logit size.
    let diff = abs(gathered - fallback)
    #expect((diff .< 1e-4 + 1e-4 * abs(gathered)).all().item(Bool.self))
}

/// A `QuantizedEmbedding` subclass stores rows its forward transforms, here in a
/// rotated basis, so scoring must go through the forward, not the packed rows.
@Test
func testMaskedEmbedderScoresThroughAHadamardEmbedding() throws {
    let (h, v, c, k) = (64, 128, 8, 2)  // vsc = 16, N = 32

    let emb = Gemma4AssistantMaskedEmbedder(
        config: orderedSyntheticConfig(hidden: h, vocab: v, centroids: c, topK: k))
    try emb.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray((0 ..< v).map { Int32($0) })
        ]), verify: [])

    let hidden = (MLXArray(0 ..< h).asType(.float32) * 0.01 - 0.3).reshaped([1, 1, h])
    let lmHead = sin(MLXArray(0 ..< (v * h)).asType(.float32) * 0.37).reshaped([v, h])
    let rotated = HadamardQuantizedEmbedding(
        replacing: Embedding(weight: lmHead), groupSize: 32, bits: 4,
        rotation: SignedBlockHadamard(blockSize: 32))
    rotated.update(
        parameters: ModuleParameters.unflattened([
            "signs": MLXArray((0 ..< h).map { $0 % 3 == 0 ? Float(-1) : 1 })
        ]))

    try expectCandidateParity(emb, hidden: hidden, embedding: rotated)
    let masked = emb(hidden, tiedEmbedding: rotated).reshaped([v])
    let dense = matmul(hidden, rotated(MLXArray(0 ..< v)).swappedAxes(-1, -2)).reshaped([v])

    let selected = masked .!= masked.min()
    #expect(selected.sum().item(Int.self) == k * v / c)
    let agree = MLX.where(selected, abs(masked - dense) .< 1e-3, MLXArray(true))
    #expect(agree.all().item(Bool.self))
}

/// Multi-row dense parity pin: with identity `token_ordering`, every selected
/// position of every row must reproduce the dense logit `hidden · embᵀ`.
@Test
func testMaskedEmbedderMultiRowMatchesDense() throws {
    let (h, v, c, k) = (8, 16, 4, 2)  // vsc = 4, N = 8
    let vsc = v / c
    let n = k * vsc

    let emb = Gemma4AssistantMaskedEmbedder(
        config: orderedSyntheticConfig(hidden: h, vocab: v, centroids: c, topK: k))
    try emb.update(
        parameters: ModuleParameters.unflattened([
            "token_ordering": MLXArray((0 ..< v).map { Int32($0) })
        ]), verify: [])

    let hidden = (MLXArray(0 ..< (2 * 3 * h)).asType(.float32) * 0.05 - 0.6).reshaped([2, 3, h])
    let lmHead = (MLXArray(0 ..< (v * h)).asType(.float32) * 0.1 - 1.0).reshaped([v, h])

    try expectCandidateParity(emb, hidden: hidden, embedding: Embedding(weight: lmHead))
    let masked = emb(hidden, tiedEmbedding: Embedding(weight: lmHead))
    // Elementwise reference: GPU float32 matmul can run at reduced precision.
    let dense = (hidden.expandedDimensions(axis: -2) * lmHead).sum(axis: -1)

    let maskValue = masked.min()
    let selected = masked .!= maskValue
    #expect(selected.sum().item(Int.self) == n * 2 * 3)
    let agree = MLX.where(selected, abs(masked - dense) .< 1e-4, MLXArray(true))
    #expect(agree.all().item(Bool.self))
}

/// Forces the forward scoring fallback despite a plain weight layout.
private final class ForwardOnlyEmbedding: Embedding {}

// MARK: - Helpers

/// Tiny `use_ordered_embeddings=true` config. Defaults (hidden 4, vocab 8, 4
/// centroids, top-K 2) suit the dense pin; the quantized pin bumps hidden to a
/// multiple of the quantization group size.
private func orderedSyntheticConfig(
    hidden: Int = 4, vocab: Int = 8, centroids: Int = 4, topK: Int = 2
) -> Gemma4AssistantConfiguration {
    let textJSON =
        """
        {
          "model_type": "gemma4_text", "hidden_size": \(hidden), "num_hidden_layers": 1,
          "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 2,
          "global_head_dim": 2, "vocab_size": \(vocab), "num_kv_shared_layers": 0,
          "hidden_size_per_layer_input": 0, "sliding_window": 4, "sliding_window_pattern": 1,
          "max_position_embeddings": 16, "rms_norm_eps": 1e-6, "rope_traditional": false,
          "use_double_wide_mlp": false, "enable_moe_block": false, "attention_k_eq_v": true,
          "intermediate_size": 8, "layer_types": ["full_attention"], "rope_parameters": {},
          "tie_word_embeddings": true
        }
        """
    let json =
        """
        {
          "model_type": "gemma4_assistant", "backbone_hidden_size": \(hidden),
          "tie_word_embeddings": true, "use_ordered_embeddings": true,
          "num_centroids": \(centroids), "centroid_intermediate_top_k": \(topK),
          "text_config": \(textJSON)
        }
        """
    return try! JSONDecoder().decode(Gemma4AssistantConfiguration.self, from: Data(json.utf8))
}

private func syntheticConfig(tieWordEmbeddings: Bool) -> Gemma4AssistantConfiguration {
    // Build a tiny synthetic config sufficient for sanitize / instantiation tests.
    // Uses JSON round-trip to avoid manually constructing Gemma4TextConfiguration
    // (which has many defaulted fields and a custom decoder).
    let textJSON =
        """
        {
          "model_type": "gemma4_text",
          "hidden_size": 4,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 2,
          "global_head_dim": 2,
          "vocab_size": 10,
          "num_kv_shared_layers": 0,
          "hidden_size_per_layer_input": 0,
          "sliding_window": 4,
          "sliding_window_pattern": 1,
          "max_position_embeddings": 16,
          "rms_norm_eps": 1e-6,
          "rope_traditional": false,
          "use_double_wide_mlp": false,
          "enable_moe_block": false,
          "attention_k_eq_v": true,
          "intermediate_size": 8,
          "layer_types": ["full_attention"],
          "rope_parameters": {},
          "tie_word_embeddings": \(tieWordEmbeddings)
        }
        """
    let json =
        """
        {
          "model_type": "gemma4_assistant",
          "backbone_hidden_size": 4,
          "tie_word_embeddings": \(tieWordEmbeddings),
          "use_ordered_embeddings": false,
          "num_centroids": 2,
          "centroid_intermediate_top_k": 1,
          "text_config": \(textJSON)
        }
        """
    return try! JSONDecoder().decode(
        Gemma4AssistantConfiguration.self, from: Data(json.utf8))
}

// MARK: - gemma4_unified_assistant (the 12B drafter)

/// Decode pin for the unified-assistant config shape: mirrors
/// `mlx-community/gemma-4-12B-it-assistant-4bit`'s `config.json`
/// (`model_type: gemma4_unified_assistant`, `text_config.model_type:
/// gemma4_unified_text`, `attention_k_eq_v`, `num_global_key_value_heads`).
@Test
func testGemma4UnifiedAssistantConfigurationDecodes() throws {
    let json = """
        {
          "model_type": "gemma4_unified_assistant",
          "backbone_hidden_size": 3840,
          "tie_word_embeddings": true,
          "use_ordered_embeddings": false,
          "num_centroids": 2048,
          "centroid_intermediate_top_k": 32,
          "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "vocab_size": 262144,
            "num_kv_shared_layers": 4,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "attention_k_eq_v": true,
            "intermediate_size": 8192,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {},
            "tie_word_embeddings": true
          }
        }
        """
    let cfg = try JSONDecoder().decode(
        Gemma4AssistantConfiguration.self, from: Data(json.utf8))
    #expect(cfg.modelType == "gemma4_unified_assistant")
    #expect(cfg.backboneHiddenSize == 3840)
    #expect(cfg.useOrderedEmbeddings == false)
    #expect(cfg.textConfiguration.modelType == "gemma4_unified_text")
    #expect(cfg.textConfiguration.attentionKEqV == true)
    #expect(cfg.textConfiguration.globalKVHeads == 1)
    #expect(cfg.textConfiguration.hiddenSize == 1024)

    // Instantiation must succeed with the unified text config.
    let model = Gemma4AssistantDraftModel(cfg)
    #expect(model.config.modelType == "gemma4_unified_assistant")
}

/// End-to-end synthetic pin for the `gemma4_unified` target path: a tiny
/// `Gemma4Unified` (a) emits drafter state through the MTP-aware
/// `callAsFunction(_:cache:state:)` entry point, and (b) is accepted by
/// `draftBlock` as the target (the pre-fix guard only recognized `Gemma4`
/// and trapped on `Gemma4Unified`, which the iterator surfaced as sticky
/// passthrough — MTP silently disabled for the 12B).
@Test(arguments: [false, true])
func testDraftBlockAcceptsGemma4UnifiedTarget(ordered: Bool) throws {
    let unifiedJSON = """
        {
          "model_type": "gemma4_unified",
          "vocab_size": 32,
          "image_token_id": 31,
          "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "intermediate_size": 16,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 8,
            "vocab_size": 32,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 8,
            "attention_k_eq_v": true,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {},
            "tie_word_embeddings": true
          },
          "vision_config": null,
          "audio_config": null
        }
        """
    let targetConfig = try JSONDecoder.json5().decode(
        Gemma4UnifiedConfiguration.self, from: Data(unifiedJSON.utf8))
    let target = Gemma4Unified(targetConfig)

    // Prime drafter state through the MTP entry point (what the iterator does).
    let cache = try target.newCache(parameters: nil)
    var emitState = LMOutput.State()
    emitState[mtpEmitFlagKey] = true
    let tokens = MLXArray((0 ..< 8).map { Int32($0 % 32) }).reshaped([1, 8])
    let out = target(LMInput.Text(tokens: tokens), cache: cache, state: emitState)
    eval(out.logits)

    #expect(out.state != nil, "Gemma4Unified must emit drafter state when the flag is set")
    guard let state = out.state,
        let lastHidden = state[mtpLastHiddenStatesKey],
        let sharedKV = state[mtpSharedKVStatesKey]
    else {
        Issue.record("missing drafter state keys on Gemma4Unified LMOutput")
        return
    }
    #expect(Set(sharedKV.keys) == ["full_attention", "sliding_attention"])

    // Tiny drafter with geometry matching the target's KV (cross-attention
    // consumes the target's sharedKV pool) and backbone hidden size.
    let drafterJSON = """
        {
          "model_type": "gemma4_unified_assistant",
          "backbone_hidden_size": 8,
          "tie_word_embeddings": true,
          "use_ordered_embeddings": \(ordered),
          "num_centroids": 2,
          "centroid_intermediate_top_k": 1,
          "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "intermediate_size": 16,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 8,
            "vocab_size": 32,
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 8,
            "attention_k_eq_v": true,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {},
            "tie_word_embeddings": true
          }
        }
        """
    let drafterConfig = try JSONDecoder().decode(
        Gemma4AssistantConfiguration.self, from: Data(drafterJSON.utf8))
    let drafter = Gemma4AssistantDraftModel(drafterConfig)
    if let head = drafter.maskedEmbedding {
        try head.update(
            parameters: ModuleParameters.unflattened([
                "token_ordering": MLXArray((0 ..< 32).reversed().map { Int32($0) })
            ]), verify: [])
    }
    #expect(drafter.isCompatible(with: target))
    try drafter.validateCompatibility(with: target)

    let lastHiddenSlice = lastHidden[0..., (-1)..., 0...]
    let proposed = drafter.draftBlock(
        target: target,
        lastToken: MLXArray([Int32(3)]),
        lastHidden: lastHiddenSlice,
        sharedKV: sharedKV,
        positionDeltas: nil,
        queryOffset: cache.first?.offset ?? 8,
        blockSize: 3,
        sampler: ArgMaxSampler()
    )
    eval(proposed)
    #expect(proposed.shape == [1, 2])

    // A custom sampler must still consume full-vocabulary logits at every step.
    final class DenseGreedy: LogitSampler {
        var shapes = [[Int]]()
        func sample(logits: MLXArray) -> MLXArray {
            shapes.append(logits.shape)
            return argMax(logits, axis: -1)
        }
    }
    let sampler = DenseGreedy()
    let reference = drafter.draftBlock(
        target: target, lastToken: MLXArray([Int32(3)]), lastHidden: lastHiddenSlice,
        sharedKV: sharedKV, positionDeltas: nil, queryOffset: cache.first?.offset ?? 8,
        blockSize: 3, sampler: sampler)
    #expect(sampler.shapes == [[1, 32], [1, 32]])
    #expect(proposed.asArray(UInt32.self) == reference.asArray(UInt32.self))

    let winner = Int(proposed.asArray(UInt32.self)[0])
    let processor = try #require(
        SuppressTokensProcessor(tokenIds: target.suppressedTokenIds.union([winner])))
    let denseSampler = DenseGreedy()
    func draft(_ base: any LogitSampler) -> [UInt32] {
        drafter.draftBlock(
            target: target, lastToken: MLXArray([Int32(3)]), lastHidden: lastHiddenSlice,
            sharedKV: sharedKV, positionDeltas: nil, queryOffset: cache.first?.offset ?? 8,
            blockSize: 3, sampler: SuppressTokensSampler(base: base, suppressor: processor)
        ).asArray(UInt32.self)
    }
    let masked = draft(ArgMaxSampler())
    #expect(masked == draft(denseSampler))
    #expect(!masked.contains(UInt32(winner)))
    #expect(denseSampler.shapes == [[1, 32], [1, 32]])
}

private final class NonGemmaTarget: Module, LanguageModel, KVCacheDimensionProvider {
    var kvHeads: [Int] { [] }
    var kvCacheStart: KVCacheStart { .deferred }

    func prepare(
        _ input: LMInput,
        cache _: [KVCache],
        state _: LMOutput.State?,
        prefill _: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache _: [KVCache]?) -> MLXArray {
        MLXArray.zeros([1, inputs.dim(-1), 1])
    }
}
