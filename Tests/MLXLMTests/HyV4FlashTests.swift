// Copyright © 2026 Apple Inc.

import Cmlx
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// A small Hy4 Flash checkpoint with generated weights under the released tensor names.
private struct TinyHyV4Flash {
    var layers = 12
    var window = 8
    var indexTopk = 16
    var latent = 48
    var moeWidth = 32
    var engramSizes = [2: [[101, 103], [107, 109]], 12: [[113, 127], [131, 137]]]

    private let hidden = 64
    var experts = 8
    var routes = 3

    private func isSparse(_ layer: Int) -> Bool { [0, 1, 5, 9].contains(layer) }

    var configuration: Data {
        get throws {
            let kinds = (0 ..< layers).map {
                isSparse($0) ? "deepseek_sparse_attention" : "sliding_attention"
            }
            let text: [String: Any] = [
                "vocab_size": 320, "hidden_size": hidden, "intermediate_size": 96,
                "moe_intermediate_size": moeWidth, "routed_expert_hidden_size": latent,
                "n_routed_experts": experts, "num_experts_per_tok": routes,
                "routed_scaling_factor": 2.5, "swiglu_limit": 0.5,
                "num_hidden_layers": layers, "first_k_dense_replace": 1, "layer_types": kinds,
                "num_attention_heads": 4, "qk_nope_head_dim": 24, "qk_rope_head_dim": 8,
                "v_head_dim": 32, "swa_num_attention_heads": 8, "sliding_window": window,
                "q_lora_rank": 48, "kv_lora_rank": 40, "hc_mult": 4,
                "compressed_indexer_num_attention_heads": 16, "compressed_indexer_head_dim": 32,
                "compressed_indexer_compress_ratio": 4, "index_topk": indexTopk,
                "rope_parameters": [
                    "deepseek_sparse_attention": ["rope_type": "default", "rope_theta": 1e7],
                    "sliding_attention": ["rope_type": "default", "rope_theta": 1e4],
                ],
                "engram_layer_ids": engramSizes.keys.sorted(), "engram_n_head_per_ngram": 2,
                "engram_n_embed_per_ngram": 16, "engram_pad_id": 2,
                "engram_fp8_embedding": false,
                "engram_layer_head_vocab_sizes": Dictionary(
                    uniqueKeysWithValues: engramSizes.map { (String($0), $1) }),
            ]
            return try JSONSerialization.data(withJSONObject: [
                "model_type": "hy_v4_flash", "image_token_id": 310, "video_token_id": 311,
                "text_config": text,
                "dfly_num_hidden_layers": 2, "dfly_block_size": 8, "dfly_mask_token_id": 309,
                "dfly_target_kv_layers": [5, 9], "dfly_target_index_layer": [5, 9],
                "dfly_intermediate_size": 192, "dfly_mtp_fusion": "fuse012",
                "dfly_attn_causal": true, "dfly_attn_post_proj_norm": true,
                "dfly_sample_from_anchor": true, "dfly_enable_logit_correction": true,
                "dfly_logit_correction_intermediate_size": 64, "dfly_logit_correction_rank": 32,
                "dfly_logit_correction_num_slots": 7,
            ])
        }
    }

    private var shapes: [String: [Int]] {
        let d = hidden
        var shapes = [
            "model.embed_tokens.weight": [320, d], "lm_head.weight": [320, d],
            "model.norm.weight": [d],
        ]
        func add(_ prefix: String, _ entries: [String: [Int]]) {
            for (name, shape) in entries { shapes[prefix + name] = shape }
        }
        func connection(_ prefix: String, sides: Int) {
            add(
                prefix,
                ["fn": [4 * sides, 4 * d], "base": [4 * sides], "scale": [sides]])
        }
        func mlp(_ prefix: String, _ width: Int) {
            add(
                prefix,
                [
                    "gate_proj.weight": [width, d], "up_proj.weight": [width, d],
                    "down_proj.weight": [d, width],
                ])
        }
        func attention(_ prefix: String, heads: Int) {
            add(
                prefix,
                [
                    "q_a_proj.weight": [48, d], "q_a_layernorm.weight": [48],
                    "q_b_proj.weight": [heads * 32, 48], "kv_a_proj_with_mqa.weight": [48, d],
                    "kv_a_layernorm.weight": [40], "kv_b_proj.weight": [heads * 56, 40],
                    "linear_gate.weight": [heads * 32, d], "o_proj.weight": [d, heads * 32],
                    "post_proj_norm.weight": [d], "learnable_sink_param": [heads],
                ])
        }
        connection("model.hc_head.hc_head_", sides: 1)
        for layer in 0 ..< layers {
            let path = "model.layers.\(layer)."
            let heads = isSparse(layer) ? 4 : 8
            add(path, ["input_layernorm.weight": [d], "post_attention_layernorm.weight": [d]])
            connection(path + "hc_attn_layer.hc_pre.hc_", sides: 2)
            connection(path + "hc_mlp_layer.hc_pre.hc_", sides: 2)
            attention(path + "self_attn.", heads: heads)
            if isSparse(layer) {
                add(
                    path + "self_attn.compressed_indexer.",
                    [
                        "query_projection.weight": [512, 48],
                        "head_weight_projection.weight": [16, d],
                        "token_key_projection.weight": [32, d], "token_key_norm.weight": [32],
                        "key_value_projection.weight": [32, 32],
                        "key_gate_projection.weight": [32, 32], "key_norm.weight": [32],
                        "intra_group_ape": [4, 32],
                    ])
            }
            if layer == 0 {
                mlp(path + "mlp.", 96)
                add(path, ["mlp.post_fc2_norm.weight": [d]])
            } else {
                mlp(path + "mlp.shared_experts.", moeWidth)
                add(
                    path + "mlp.",
                    [
                        "gate.weight": [experts, d], "gate.e_score_correction_bias": [experts],
                        "experts.gate_up_proj": [experts, 2 * moeWidth, latent],
                        "experts.down_proj": [experts, latent, moeWidth],
                        "routed_expert_down_proj.weight": [latent, d],
                        "routed_expert_up_proj.weight": [d, latent],
                        "combine_output_norm.weight": [d],
                    ])
            }
            if let sizes = engramSizes[layer + 1] {
                let path = path + "engram_layer."
                let rows = sizes.flatMap { $0 }.reduce(0, +)
                add(
                    path,
                    [
                        "multi_head_embedding.embedding.weight": [rows, 8],
                        "value_proj.weight": [d, 32], "value_proj.bias": [d],
                        "unified_pre_gamma": [d],
                    ])
                for i in 0 ..< 4 {
                    add(
                        path,
                        [
                            "lookup_per_head_norms.\(i).weight": [8],
                            "key_projs.\(i).weight": [d, 32], "key_projs.\(i).bias": [d],
                            "norm_key.\(i).weight": [d], "norm_query.\(i).weight": [d],
                            "unified_per_hc_scales.\(i)": [d],
                        ])
                }
            }
        }
        for layer in 0 ..< 2 {
            let path = "model.dfly_layers.\(layer)."
            add(path, ["input_layernorm.weight": [d], "post_attention_layernorm.weight": [d]])
            attention(path + "self_attn.", heads: 4)
            mlp(path + "mlp.", 192)
        }
        add(
            "model.dfly_layers.",
            [
                "final_norm.weight": [d], "mtp_fusion.eh_proj.weight": [d, 2 * d],
                "mtp_fusion.enorm.weight": [d], "mtp_fusion.hnorm.weight": [d],
                "mtp_fusion.gate": [d], "mtp_fusion.gate1": [d], "mtp_fusion.gate2": [d],
                "logit_correction.hidden_norm.weight": [d],
                "logit_correction.embed_norm.weight": [d],
                "logit_correction.gate_proj.weight": [64, 2 * d],
                "logit_correction.up_proj.weight": [64, 2 * d],
                "logit_correction.down_proj.weight": [32, 64],
                "logit_correction.out_proj.weight": [320, 32],
                "logit_correction.slot_scale": [7],
                // The released drafter has these, and they are not used.
                "lm_head.weight": [320, d], "confidence_head.proj.weight": [1, d + 32],
            ])
        return shapes
    }

    /// Uniform noise from an integer hash. The reference script makes the same values.
    private func tensor(_ name: String, _ shape: [Int]) -> MLXArray {
        let seed = name.utf8.reduce(UInt32(2_166_136_261)) { ($0 ^ UInt32($1)) &* 16_777_619 }
        var x = MLXArray(0 ..< Int32(shape.reduce(1, *))).asType(.uint32) + MLXArray(seed)
        for (shift, multiplier) in [(16, 0x7FEB_352D), (15, 0x846C_A68B)] as [(UInt32, UInt32)] {
            x = (x ^ (x >> MLXArray(shift))) * MLXArray(multiplier)
        }
        x = ((x ^ (x >> MLXArray(UInt32(16)))) >> MLXArray(UInt32(8))).asType(.float32)
        x = x / 8_388_608 - 1
        let nearOne = name.contains("norm") || name.contains("gamma") || name.hasSuffix("_scale")
        let scale = shape.count > 1 ? 1.7 / Float(shape.last!).squareRoot() : 0.3
        return (x * scale + (nearOne ? 1 : 0)).reshaped(shape)
    }

    var weights: [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (name, shape) in shapes { weights[name] = tensor(name, shape) }
        for layer in engramSizes.keys {
            let path = "model.layers.\(layer - 1).engram_layer."
            let table = path + "multi_head_embedding.embedding.weight"
            weights[table] = weights[table]!.asType(.bfloat16)
            weights[path + "lookup_table"] = MLXArray(
                (0 ..< 299).map { Int32($0 * 7919 % 92620) } + [92619])
        }
        return weights
    }

    /// Write a checkpoint and load it as any other model.
    func model(_ change: (inout [String: MLXArray]) throws -> Void = { _ in }) throws
        -> HyV4FlashModel
    {
        try load(change).model
    }

    func load(_ change: (inout [String: MLXArray]) throws -> Void = { _ in }) throws
        -> (model: HyV4FlashModel, drafter: HyV4FlashDFlyDraftModel?)
    {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HyV4Flash-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // The model keeps its tables open.
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = HyV4FlashModel(try write(to: directory, change))
        try loadWeights(modelDirectory: directory, model: model)
        // The drafter reads layers that the smallest models do not have.
        let drafter = layers > 9 ? try HyV4FlashDFlyDraftModel.loadBundled(from: directory) : nil
        return (model, drafter)
    }

    func write(to directory: URL, _ change: (inout [String: MLXArray]) throws -> Void) throws
        -> HyV4FlashConfiguration
    {
        var weights = weights
        weights["vit.perceive.proj.weight"] = MLXArray.zeros([2])
        try change(&weights)
        let file = "model-00001-of-00001.safetensors"
        try save(arrays: weights, url: directory.appendingPathComponent(file))
        try JSONSerialization.data(withJSONObject: ["weight_map": weights.mapValues { _ in file }])
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        let configuration = try configuration
        try configuration.write(to: directory.appendingPathComponent("config.json"))
        return try JSONDecoder().decode(HyV4FlashConfiguration.self, from: configuration)
    }
}

/// Pack a weight as Tencent does: eight signed 4-bit codes in each word, lowest bits first, and
/// one scale per group. Returns the values that the codes stand for.
private func pack(_ weight: MLXArray, groupSize: Int = 32) -> (
    words: MLXArray, scale: MLXArray, values: MLXArray
) {
    let axes = Array(weight.shape.dropLast())
    let groups = weight.reshaped(axes + [-1, groupSize])
    let scale = (abs(groups).max(axis: -1) / 7).asType(.bfloat16)
    let codes = clip(round(groups / scale.expandedDimensions(axis: -1)), min: -8, max: 7)
    let nibbles = (codes + 8).asType(.uint32).reshaped(axes + [-1, 8])
    let words = (nibbles << MLXArray((0 ..< 8).map { UInt32($0 * 4) })).sum(axis: -1)
    let values = codes * scale.expandedDimensions(axis: -1).asType(.float32)
    return (
        words.asType(.uint32).view(dtype: .int32), scale, values.reshaped(weight.shape)
    )
}

/// Takes the most likely token and keeps the logits.
private final class RecordingSampler: LogitSampler {
    var logits = [MLXArray]()

    func sample(logits: MLXArray) -> MLXArray {
        self.logits.append(logits)
        return argMax(logits, axis: -1)
    }
}

private func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a - b).max().item(Float.self)
}

@Suite(.serialized)
struct HyV4FlashTests {
    /// The sequence passes the sliding window and the indexer's top-k. It has a padding token,
    /// two media tokens, and an id past the n-gram token map.
    private static let tokens: [Int32] = {
        var tokens = (0 ..< 60).map { (i: Int) -> Int32 in
            let value = i * i * 37 + i * 11 + 13
            return Int32(value % 297 + 3)
        }
        (tokens[6], tokens[21], tokens[22], tokens[40]) = (2, 310, 311, 305)
        return tokens
    }()

    private func logits(
        _ model: HyV4FlashModel, _ tokens: [Int32], chunks: [Int], cache: [KVCache]? = nil
    ) throws -> MLXArray {
        let cache = try cache ?? model.newCache(parameters: nil)
        var start = 0
        let parts = chunks.map { count in
            let part = model(MLXArray(tokens[start ..< start + count])[.newAxis], cache: cache)
            eval(part)
            start += count
            return part
        }
        return concatenated(parts, axis: 1)[0]
    }

    // oMLX dca25f1 hy_v4_flash, MLX 0.33.0 FP32 with MLX_ENABLE_TF32=0, on the same weights.
    private static let referenceColumns = [0, 77, 154, 231, 319]
    private static let referenceRows: [Int: [Float]] = [
        0: [0.70531, -0.14626, -1.14685, 0.12748, -0.80831],
        1: [-1.45030, -0.89491, -1.11894, -1.01744, -0.43445],
        6: [0.40256, 0.92242, -1.04338, -0.29362, 1.27161],
        15: [1.17238, -0.22047, -0.84548, 1.01328, 1.75489],
        17: [0.01798, -0.66793, -0.29665, 0.90876, 2.29219],
        22: [0.72236, 0.06385, -0.17686, -0.21744, 0.59708],
        40: [-0.83121, -0.79283, 1.21496, 0.41675, 0.83103],
        59: [0.00477, -0.69468, 0.63744, -1.65917, 0.15282],
    ]
    private static let referenceTokens = [
        38, 200, 249, 43, 197, 198, 206, 249, 20, 117, 95, 40, 101, 311, 116, 69, 228,
        249, 156, 238, 108, 29, 246, 24, 228, 184, 148, 29, 128, 276, 141, 275, 122, 2,
        228, 95, 292, 82, 304, 128, 128, 75, 128, 249, 292, 218, 108, 292, 108, 306, 139,
        281, 249, 161, 133, 108, 314, 272, 48, 177,
    ]

    @Test func matchesReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try TinyHyV4Flash().model()
            for chunks in [[60], [23] + Array(repeating: 1, count: 37), [5, 30, 1, 24]] {
                let logits = try logits(model, Self.tokens, chunks: chunks)
                #expect(argMax(logits, axis: -1).asArray(Int.self) == Self.referenceTokens)
                for (row, expected) in Self.referenceRows {
                    let actual = logits[row].asArray(Float.self)
                    for (column, value) in zip(Self.referenceColumns, expected) {
                        #expect(Swift.abs(actual[column] - value) < 1e-4, "\(row), \(column)")
                    }
                }
            }
        }
    }

    @Test func projectedRowsPreserveEngramAndGroupPositions() throws {
        try Device.withDefaultDevice(.cpu) {
            let decoder = try TinyHyV4Flash().model()
            let ids = MLXArray(Self.tokens).reshaped(1, -1)
            let text = broadcast(MLXArray(0 ..< ids.size)[0..., .newAxis], to: [ids.size, 3])
            let original = decoder(ids, cache: nil)
            let ordinary = decoder.mediaLogits(
                ids, media: nil, positions: text[.newAxis], cache: [], lastOnly: false)
            #expect(largestDifference(original, ordinary) < 1e-4)

            let features = MLXArray(0 ..< 192).asType(.float32).reshaped(3, 64) / 192
            let visual = TensorParallelImageInput(
                features: features, indices: [21, 22, 40], positions: nil)
            let positions = text + MLXArray([0, 1, 2])[.newAxis] * (text .== 40).asType(.int32)
            let full = decoder.mediaLogits(
                ids, media: visual, positions: positions[.newAxis], cache: [], lastOnly: false)
            #expect(largestDifference(original, full) > 1e-3)

            let cache = try decoder.newCache(parameters: nil)
            for range in [0 ..< 22, 22 ..< 41, 41 ..< 43, 43 ..< 60] {
                let history = positions[..<range.upperBound].expandedDimensions(axis: 0)
                try #require(history.shape == [1, range.upperBound, 3])
                let part = decoder.mediaLogits(
                    ids[0..., range], media: visual.slice(range),
                    positions: history, cache: cache, lastOnly: false)
                #expect(largestDifference(part, full[0..., range]) < 1e-4)
            }
        }
    }

    private func tinyVisionModel() throws -> HyV4FlashVisionModel {
        var tiny = TinyHyV4Flash()
        tiny.layers = 3
        tiny.engramSizes = [:]
        var config = try #require(
            JSONSerialization.jsonObject(with: tiny.configuration) as? [String: Any])
        var text = try #require(config["text_config"] as? [String: Any])
        text["vocab_size"] = 120125
        config["text_config"] = text
        config["image_token_id"] = 120120
        config["video_token_id"] = 120124
        let decoder = HyV4FlashModel(
            try JSONDecoder().decode(
                HyV4FlashConfiguration.self,
                from: JSONSerialization.data(withJSONObject: config)))
        return HyV4FlashVisionModel(
            decoder: decoder,
            vision: HyV4FlashVision(
                width: 64, hiddenSize: 8, intermediateSize: 16, layers: 1, heads: 1, edge: 4))
    }

    private func mediaInput(video: Bool) throws -> LMInput {
        let grid = THW(video ? 3 : 1, 4, 4)
        let ids = try HyV4FlashProcessor.expand(
            video ? [1, 120122, 120124, 120123, 2] : [1, 120118, 120120, 120119, 2],
            images: video ? [] : [grid], videos: video ? [grid] : [])
        let pixels = MLXArray.ones([grid.product, 768])
        return LMInput(
            text: .init(tokens: MLXArray(ids)),
            image: video ? nil : .init(pixels: pixels, frames: [grid]),
            video: video ? .init(pixels: pixels, frames: [grid]) : nil)
    }

    @Test(arguments: [false, true])
    func projectedMediaShardMatchesLocalPrefill(video: Bool) throws {
        try Device.withDefaultDevice(.cpu) {
            let host = try tinyVisionModel()
            let member = HyV4FlashVisionModel(decoder: host.decoder, vision: nil)
            let prompt = try mediaInput(video: video)
            let rows = try host.encodeImages(prompt)
            #expect(throws: VLMError.self) { try member.encodeImages(prompt) }
            #expect(rows.features.dim(1) == member.imageFeatureWidth)
            #expect(rows.positions?.shape == [prompt.text.tokens.size, 3])
            let local = try host.newCache(parameters: nil)
            let remote = try member.newCache(parameters: nil)
            _ = try host.prepare(prompt, cache: local, state: nil, prefill: .init(stepSize: 3))
            let ids = prompt.text.tokens.reshaped(1, -1)
            for start in stride(from: 0, to: ids.size, by: 3) {
                let range = start ..< min(start + 3, ids.size)
                let output = member.imageLogits(
                    tokens: ids[0..., range], input: rows.slice(range), cache: remote)
                eval(output)
            }
            let next = MLXArray([3]).reshaped(1, 1)
            let actual = member(next, cache: remote)
            let expected = host(next, cache: local)
            #expect(largestDifference(actual, expected) < 1e-4)
            #expect(
                remote.last?.state.first?.asArray(Int.self)
                    == local.last?.state.first?.asArray(Int.self))
        }
    }

    @Test func mediaCacheContinuesAfterChunkedPrefill() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyVisionModel()
            let input = try mediaInput(video: false)
            let pixels = try #require(input.image?.pixels)
            let cache = try model.newCache(parameters: nil)
            let full = try model.newCache(parameters: nil)
            _ = try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: 3))
            _ = try model.prepare(input, cache: full, state: nil, prefill: .init(stepSize: 100))
            let token = MLXArray([3]).reshaped(1, 1)
            let following = model(token, cache: cache)
            let expected = model(token, cache: full)
            #expect(largestDifference(following, expected) < 1e-4)
            let positions = try #require(cache.last?.state.first)
            #expect(positions[0, 0, -1].asArray(Int.self) == [7, 7, 7])
            let restored = cache.map { $0.copy() }
            try model.validateGenerationCache(restored, configuration: nil)
            #expect(
                largestDifference(model(token, cache: restored), model(token, cache: cache)) < 1e-4)
            #expect(throws: VLMError.self) {
                try model.validateGenerationCache(Array(cache.dropLast()), configuration: nil)
            }
            let invalid = LMInput(
                text: input.text, image: .init(pixels: pixels[..<15], frames: [THW(1, 4, 4)]))
            #expect(throws: VLMError.self) {
                try model.prepare(invalid, cache: cache, state: nil, prefill: .init())
            }
        }
    }

    @Test func mediaPositionsFollowRowsAcrossPaddingAndFiltering() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyVisionModel()
            let inputs = try [
                mediaInput(video: false), mediaInput(video: true),
                LMInput(tokens: MLXArray([3, 4, 5])),
            ]
            let solo = try inputs.enumerated().map { index, input in
                let cache = try model.newCache(parameters: nil)
                if index == 0 {
                    // The image follows a two-token turn. All chunks must use the same prefix.
                    _ = model(MLXArray([7, 8]).reshaped(1, 2), cache: cache)
                }
                _ = try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: 4))
                return cache
            }
            let batch = try solo[0].indices.map { i in try mergeCaches(solo.map { $0[i] }) }
            let starts = [9, 13, 3]
            var rows = [0, 1, 2]
            for step in 0 ..< 4 {
                if step == 2 {
                    // Remove the longest row. The shared left padding disappears.
                    rows = [2, 0]
                    for layer in batch { layer.filter(batchIndices: MLXArray(rows)) }
                }
                let ids = MLXArray(rows.map { $0 + 10 + step }).reshaped(-1, 1)
                let output = model(ids, cache: batch)
                let positions = try #require(batch.last?.state.first)
                for (index, row) in rows.enumerated() {
                    let reference = model(ids[index ..< index + 1], cache: solo[row])
                    #expect(largestDifference(output[index], reference[0]) < 1e-4)
                    let expected = [Int](repeating: starts[row] + step, count: 3)
                    #expect(positions[index, 0, -1].asArray(Int.self) == expected)
                }
            }
            for (index, row) in rows.enumerated() {
                let extracted = batch.map { $0.extract(index) }
                try model.validateGenerationCache(extracted, configuration: nil)
                let query = MLXArray([14]).reshaped(1, 1)
                let restored = model(query, cache: extracted)
                #expect(largestDifference(restored, model(query, cache: solo[row])) < 1e-4)
            }
        }
    }

    @Test func continuousMediaBatchKeepsMalformedRowsIsolated() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyVisionModel()
            var iterator = BatchTokenIterator(
                model: model, maxTokens: 9, prefill: .init(stepSize: 8))
            let image = try mediaInput(video: false)
            let video = try mediaInput(video: true)
            let ids = iterator.insert(
                inputs: [image, video, LMInput(text: image.text)], maxTokens: [9, 3, 1])
            var counts = [Int: Int]()
            var rejected = [Int]()
            var together = false
            var clipChunks = 0
            while let events = try iterator.next() {
                var decoded = [Int]()
                for event in events {
                    switch event {
                    case .token(let id, _):
                        decoded.append(id)
                        counts[id, default: 0] += 1
                    case .failed(let id, let error):
                        guard id == ids[2], error is VLMError else { throw error }
                        rejected.append(id)
                    case .prefill(let id, _, _) where id == ids[1]:
                        clipChunks += 1
                    default: break
                    }
                }
                if decoded == [ids[0], ids[1]] { together = true }
            }
            #expect(together)
            #expect(clipChunks > 1)
            #expect(counts == [ids[0]: 9, ids[1]: 3])
            #expect(rejected == [ids[2]])
        }
    }

    @Test func batchedRowsMatchSingleRows() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try TinyHyV4Flash().model()
            // Three rows with different padding, one of them shorter than the indexer's top-k
            // and one that starts a token group where the others do not.
            let prompts = [26, 9, 19]
            var rows = prompts.map { Array(Self.tokens[(30 - $0)...]) }
            // Different Engram masks in the same one- and three-token calls.
            rows[0][prompts[0] + 1] = 310
            rows[1][prompts[1] + 3] = 311
            rows[2][prompts[2] + 4] = 2
            let expected = try zip(rows, prompts).map { tokens, prompt in
                try logits(model, tokens, chunks: [prompt, tokens.count - prompt])[prompt...]
            }
            let caches = try zip(rows, prompts).map { tokens, prompt in
                let cache = try model.newCache(parameters: nil)
                _ = try logits(model, tokens, chunks: [prompt], cache: cache)
                return cache
            }
            let batch: [any KVCache] = try caches[0].indices.map { layer in
                try mergeCaches(caches.map { $0[layer] })
            }
            var position = 0
            for count in [1, 1, 3, 1, 6, 1, 1] {
                let inputs = zip(rows, prompts).flatMap { tokens, prompt in
                    tokens[prompt + position ..< prompt + position + count]
                }
                let output = model(MLXArray(inputs, [rows.count, count]), cache: batch)
                for (row, expected) in expected.enumerated() {
                    let expected = expected[position ..< position + count]
                    #expect(
                        largestDifference(output[row], expected) < 1e-4,
                        "row \(row), position \(position)")
                }
                position += count
            }
        }
    }

    @Test func continuousBatchingMatchesSingleRequests() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try TinyHyV4Flash().model()
            let prompts = [(0, 7), (3, 24), (20, 17)].map { start, count in
                Self.tokens[start ..< start + count].map(Int.init)
            }
            func run(_ inputs: [[Int]]) throws -> [[Int]] {
                var iterator = BatchTokenIterator(
                    model: model, maxTokens: 12, prefill: .init(stepSize: 5))
                var ids = iterator.insert(prompts: [inputs[0]])
                var generated: [Int: [Int]] = [:]
                var step = 0
                while let events = try iterator.next() {
                    for event in events {
                        switch event {
                        case .token(let id, let token): generated[id, default: []].append(token)
                        case .failed(_, let error): throw error
                        default: break
                        }
                    }
                    step += 1
                    if step == 2 && inputs.count > 1 {
                        ids += iterator.insert(prompts: Array(inputs.dropFirst()))
                    }
                }
                return ids.map { generated[$0] ?? [] }
            }
            let batch = try run(prompts)
            #expect(batch.map(\.count) == [12, 12, 12])
            #expect(try batch == prompts.map { try run([$0])[0] })
        }
    }

    /// Dropping tokens reopens the token group that they closed.
    @Test(arguments: [1, 2, 3, 4, 7]) func trimmedCacheContinues(count: Int) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try TinyHyV4Flash(layers: 2, window: 64, engramSizes: [:]).model()
            let cache = try model.newCache(parameters: nil)
            let whole = try logits(model, Self.tokens, chunks: [60])
            _ = try logits(
                model, Array(Self.tokens[..<(34 - count)]), chunks: [34 - count], cache: cache)
            _ = try logits(
                model, [250, 90, 17, 201, 33, 150, 8].suffix(count), chunks: [count], cache: cache)
            for cache in cache { #expect(cache.trim(count) == count) }
            let rest = try logits(
                model, Array(Self.tokens[(34 - count)...]), chunks: [2, 24 + count], cache: cache)
            #expect(largestDifference(rest, whole[(34 - count)...]) < 1e-4)
        }
    }

    @Test func packedExpertsMatchTheirValues() throws {
        try Device.withDefaultDevice(.cpu) {
            let tiny = TinyHyV4Flash(layers: 2, latent: 64, engramSizes: [:])
            let names = ["gate_up_proj", "down_proj"].map { "model.layers.1.mlp.experts." + $0 }
            var values = [String: MLXArray]()
            let packed = try tiny.model { weights in
                for name in names {
                    let packed = pack(weights.removeValue(forKey: name)!)
                    values[name] = packed.values
                    weights[name + "_packed"] = packed.words
                    weights[name + "_scale"] = packed.scale
                }
            }
            let plain = try tiny.model { weights in
                for name in names { weights[name] = values[name] }
            }
            let kinds = packed.leafModules().flattened().map { $0.1 }
            #expect(kinds.filter { $0 is QuantizedSwitchLinear }.count == 2)
            let chunks = [40, 1, 19]
            #expect(
                try largestDifference(
                    logits(packed, Self.tokens, chunks: chunks),
                    logits(plain, Self.tokens, chunks: chunks)) < 1e-4)
        }
    }

    @Test func shardedExpertLogits() async throws {
        let ring = ProcessInfo.processInfo.environment["MLX_TEST_HY4_RING"] == "1"
        let group = try MLXDistributed.initialize(backend: ring ? .ring : .any, strict: ring)
        let size = try group.size
        try #require(size == (ring ? 2 : 1))
        let tiny = TinyHyV4Flash(
            layers: 2, latent: 128, moeWidth: 256, engramSizes: [2: [[101, 103], [107, 109]]])
        for packed in [false, true] {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("HyV4Flash-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let args = try tiny.write(to: directory) { weights in
                guard packed else { return }
                for projection in ["gate_up_proj", "down_proj"] {
                    let name = "model.layers.1.mlp.experts." + projection
                    let p = pack(weights.removeValue(forKey: name)!, groupSize: 128)
                    weights[name + "_packed"] = p.words
                    weights[name + "_scale"] = p.scale
                }
            }
            let whole = HyV4FlashModel(args)
            try await loadWeights(modelDirectory: directory, model: whole)
            let experts = try #require(
                whole.modules().compactMap { $0 as? FusedGateUpSwitchGLU }.first)
            try experts.validateExpertSharding(size: 2)
            #expect(
                throws: ShardingError.indivisible(dimension: "expert width", of: 256, across: 3)
            ) {
                try experts.validateExpertSharding(size: 3)
            }
            if packed {
                #expect(
                    throws: ShardingError.quantizationGroup(
                        inputDimensions: 256, groupSize: 128, across: 4)
                ) {
                    try experts.validateExpertSharding(size: 4)
                }
            }

            let sharded = HyV4FlashModel(args)
            try await loadShardedWeights(modelDirectory: directory, model: sharded, group: group)
            let weights = Dictionary(uniqueKeysWithValues: sharded.parameters().flattened())
            let prefix = "model.layers.1.mlp.experts."
            #expect(weights[prefix + "gate_up_proj.weight"]?.dim(1) == 512 / size)
            #expect(weights[prefix + "down_proj.weight"]?.dim(2) == (packed ? 32 : 256) / size)
            #expect(throws: TensorParallelError.alreadySharded) { try sharded.shard(group: group) }
            let expected = try shardingLogits(whole)
            let actual = try shardingLogits(sharded)
            for (a, b) in zip(actual, expected) {
                #expect(largestDifference(a, b) < 1e-4)
            }
            #expect(sharded.generationFailure == nil)
            #if os(macOS)
            if packed && ring {
                let rank = try group.rank
                for mixed in [false, true] {
                    var resolved = ResolvedModelConfiguration(directory: directory)
                    resolved.tensorParallelGroup = group
                    if !mixed || rank == 0 {
                        resolved.hyV4FlashExpertPlan = try .prepare(
                            in: directory, cacheBytes: rank == 0 ? 0 : 256 << 10,
                            rank: rank, worldSize: size)
                    }
                    let context = try await LLMModelFactory.shared._load(
                        configuration: resolved, tokenizerLoader: TestTokenizerLoader())
                    let decoder = try #require(context.model as? HyV4FlashModel)
                    #expect(decoder.isSharded)
                    #expect((decoder.expertPages != nil) == (!mixed || rank == 0))
                    let streamed = try shardingLogits(decoder)
                    for (a, b) in zip(streamed, actual) {
                        #expect(largestDifference(a, b) < 1e-4)
                    }
                    #expect(decoder.generationFailure == nil)
                }
            }
            #endif
        }
    }

    #if os(macOS)
    @Test func streamedRankSlices() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let prefix = 19
        let source = (0 ..< (prefix + 1536 * 768)).map {
            UInt8(truncatingIfNeeded: $0 &* 37 ^ ($0 >> 9))
        }
        try Data(source).write(to: url)
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        // Gate and up use two segments. Down has a partial final read block.
        for (rows, bytes) in [(2, 1536), (1536, 768), (1536, 24)] {
            for rank in 0 ..< 2 {
                var result = [UInt8](repeating: 0, count: rows * bytes / 2)
                let success = result.withUnsafeMutableBytes {
                    HyV4FlashExpertPages.readHalf(
                        file: file.fileDescriptor, offset: prefix, rank: rank,
                        downRows: rows == 2 ? nil : rows, into: $0)
                }
                #expect(success)
                var expected = [UInt8]()
                for index in 0 ..< rows {
                    let start = prefix + index * bytes + rank * (bytes / 2)
                    expected.append(contentsOf: source[start ..< start + bytes / 2])
                }
                #expect(result == expected)
            }
        }
        var missing = [UInt8](repeating: 0, count: 32)
        let success = missing.withUnsafeMutableBytes {
            HyV4FlashExpertPages.readHalf(
                file: file.fileDescriptor, offset: source.count - 1, rank: 0, downRows: 2, into: $0)
        }
        #expect(!success)
    }

    @Test func streamedTextKeepsSoloTokensAcrossChunksAndRows() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HyV4Flash-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tiny = TinyHyV4Flash(
            layers: 2, latent: 128, moeWidth: 256, engramSizes: [2: [[101, 103], [107, 109]]])
        _ = try tiny.write(to: directory) { weights in
            for projection in ["gate_up_proj", "down_proj"] {
                let name = "model.layers.1.mlp.experts." + projection
                let p = pack(weights.removeValue(forKey: name)!, groupSize: 128)
                weights[name + "_packed"] = p.words
                weights[name + "_scale"] = p.scale
            }
        }
        var config = ModelConfiguration(directory: directory)
        config.hyV4FlashExpertPlan = try .prepare(in: directory, cacheBytes: 1 << 20)
        let context = try await LLMModelFactory.shared._load(
            configuration: config.resolved(
                modelDirectory: directory, tokenizerDirectory: directory),
            tokenizerLoader: TestTokenizerLoader())
        let model = try #require(context.model as? HyV4FlashModel)
        let ids = (0 ..< 1835).map { Int(Self.tokens[$0 % Self.tokens.count]) }
        let text = LMInput.Text(tokens: MLXArray(ids.map(Int32.init)))
        let reference = PrefillParameters(stepSize: 256)
        let tiles = model.prefillChunks(for: text, prefill: reference)
        #expect(tiles.count == 8)
        for step in [512, 1024] {
            let parameters = PrefillParameters(stepSize: step)
            #expect(model.prefillChunks(for: text, prefill: parameters) == tiles)
            let chunks = try #require(model.groupedPrefill(text, prefill: parameters)).chunks
            #expect(chunks.count == 2048 / step)
            #expect(chunks.allSatisfy { $0.count <= step })
            #expect(chunks.flatMap { Array($0) } == Array(0 ..< 1834))
            #expect(
                chunks.allSatisfy { group in tiles.contains { $0.upperBound == group.upperBound } })
        }

        // Identical ranges in remainder mode must still execute one full forward per range.
        let legacy = PrefillParameters(stepSize: 512, chunking: .remainder)
        let prompt = LMInput(tokens: MLXArray(ids.prefix(1025).map(Int32.init)))
        #expect(model.groupedPrefill(prompt.text, prefill: legacy) == nil)
        let ranges = model.prefillChunks(for: prompt.text, prefill: legacy)
        #expect(ranges == [0 ..< 512, 512 ..< 1024])
        let resumed = try model.newCache(parameters: nil)
        for range in ranges { model.prefillChunk(prompt.text, range: range, cache: resumed) }
        let direct = try model.newCache(parameters: nil)
        guard
            case .tokens(let tail) = try model.prepare(
                prompt, cache: direct, state: nil, prefill: legacy)
        else { throw HyV4FlashError("Missing remainder") }
        #expect(tail.tokens.size == 1)
        let last = tail.tokens.reshaped(1, -1)
        #expect(
            model(last, cache: direct).asData().data == model(last, cache: resumed).asData().data)

        func firstLogits(_ size: Int, _ step: Int) throws -> Data {
            let prompt = LMInput(tokens: MLXArray(ids.prefix(size).map(Int32.init)))
            let cache = try model.newCache(parameters: nil)
            let prepared = try model.prepare(
                prompt, cache: cache, state: nil, prefill: .init(stepSize: step))
            guard case .tokens(let tail) = prepared else {
                throw HyV4FlashError("Missing final prompt forward")
            }
            return model(tail.tokens.reshaped(1, -1), cache: cache)[0, -1].asData().data
        }
        for size in [256, 257, 258, 513, 963] {
            let solo = try firstLogits(size, 256)
            for step in [512, 1024] {
                #expect(try firstLogits(size, step) == solo, "prompt \(size), step \(step)")
            }
        }

        func run(_ prompts: [[Int]], limits: [Int], step: Int) throws -> [[Int]] {
            var iterator = BatchTokenIterator(
                model: model, prefill: .init(stepSize: step),
                cacheEvaluationPolicy: .attentionDependencies)
            let requests = iterator.insert(prompts: prompts, maxTokens: limits)
            var outputs = [Int: [Int]]()
            var snapshots = Set<Int>()
            var peak = 0
            while let next = try iterator.next(capturingFinalCachesFor: Set(requests)) {
                var active = 0
                for event in next.events {
                    switch event {
                    case .token(let id, let token):
                        outputs[id, default: []].append(token)
                        active += 1
                    case .failed(_, let error): throw error
                    default: break
                    }
                }
                peak = max(peak, active)
                for row in next.caches {
                    snapshots.insert(row.id)
                    #expect(row.snapshot.cache.allSatisfy { !($0 is IndependentAttentionCache) })
                }
            }
            #expect(snapshots == Set(requests))
            #expect(peak == prompts.count)
            return requests.map { outputs[$0] ?? [] }
        }
        let prompts = [963, 7, 16, 9, 22, 18, 41, 31].map { Array(ids.prefix($0)) }
        let limits = [13, 11, 17, 16, 12, 9, 15, 10]
        let expected = try prompts.indices.map { i in
            try run([prompts[i]], limits: [limits[i]], step: 256)[0]
        }
        #expect(expected.map(\.count) == limits)
        for step in [256, 512, 1024] {
            #expect(try run(prompts, limits: limits, step: step) == expected)
        }
    }

    @Test func streamedDecodeSharesWeightsWithoutChangingLogits() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HyV4Flash-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tiny = TinyHyV4Flash(
            layers: 3, latent: 128, moeWidth: 128, engramSizes: [2: [[101, 103], [107, 109]]],
            experts: 48, routes: 16)
        _ = try tiny.write(to: directory) { weights in
            for layer in 1 ... 2 {
                for projection in ["gate_up_proj", "down_proj"] {
                    let name = "model.layers.\(layer).mlp.experts." + projection
                    let p = pack(weights.removeValue(forKey: name)!, groupSize: 128)
                    weights[name + "_packed"] = p.words
                    weights[name + "_scale"] = p.scale
                }
            }
        }
        var config = ModelConfiguration(directory: directory)
        config.hyV4FlashExpertPlan = try .prepare(in: directory, cacheBytes: 4 << 20)
        let context = try await LLMModelFactory.shared._load(
            configuration: config.resolved(
                modelDirectory: directory, tokenizerDirectory: directory),
            tokenizerLoader: TestTokenizerLoader())
        let model = try #require(context.model as? HyV4FlashModel)
        let lengths = [3, 7, 8, 9, 14, 15, 16, 19]
        func cache(_ lengths: [Int]) throws -> [KVCache] {
            let rows = try lengths.map { count in
                let cache = try model.newCache(parameters: nil)
                let prompt = (0 ..< count).map { Int32(($0 + count) % 25 + 3) }
                eval(model(MLXArray(prompt).reshaped(1, -1), cache: cache))
                return cache
            }
            return try rows[0].indices.map { layer in
                try IndependentAttentionCache.merge(rows.map { $0[layer] })
            }
        }
        let singles = try lengths.map { try cache([$0]) }
        let batches = try [2, 4, 8].map { try cache(Array(lengths.prefix($0))) }
        for step in 0 ..< 4 {
            let tokens = MLXArray(lengths.map { Int32($0 + step) }).reshaped(-1, 1)
            let solo = concatenated(
                singles.indices.map {
                    model(tokens[$0 ..< $0 + 1], cache: singles[$0])
                })
            eval(solo)
            for (width, cache) in zip([2, 4, 8], batches) {
                let result = model(tokens[..<width], cache: cache)
                #expect(result.asData().data == solo[..<width].asData().data)
            }
        }
    }

    @Test func streamedExpertsMatchResidentThroughEviction() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HyV4Flash-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tiny = TinyHyV4Flash(
            layers: 2, latent: 128, moeWidth: 256, engramSizes: [2: [[101, 103], [107, 109]]])
        let args = try tiny.write(to: directory) { weights in
            for projection in ["gate_up_proj", "down_proj"] {
                let name = "model.layers.1.mlp.experts." + projection
                let p = pack(weights.removeValue(forKey: name)!, groupSize: 128)
                weights[name + "_packed"] = p.words
                weights[name + "_scale"] = p.scale
            }
        }
        let whole = HyV4FlashModel(args)
        try await loadWeights(modelDirectory: directory, model: whole)
        let expected = try shardingLogits(whole)
        let batch = MLXArray(Array(Self.tokens.prefix(16))).reshaped(2, 8)
        let expectedBatch = whole(batch, cache: nil)
        let full = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 0)
        for rank in 0 ..< 2 {
            let half = try HyV4FlashExpertPlan.prepare(
                in: directory, cacheBytes: 0, rank: rank, worldSize: 2)
            #expect(half.offloadedBytes * 2 == full.offloadedBytes)
            #expect(half.bufferBytes == half.offloadedBytes + (1 << 20) + (512 << 10))
            #expect(throws: ModelFactoryError.self) {
                _ = try half.open(.init(directory: directory), data: tiny.configuration)
            }
        }
        #expect(throws: ModelFactoryError.self) {
            _ = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 0, rank: 2, worldSize: 2)
        }
        func projected(_ model: HyV4FlashModel) -> MLXArray {
            let ids = batch[0 ..< 1]
            let positions = broadcast(MLXArray(0 ..< 8).reshaped(1, 8, 1), to: [1, 8, 3])
            let rows = TensorParallelImageInput(
                features: MLXArray.ones([2, 64], dtype: .bfloat16), indices: [1, 5], positions: nil)
            return model.mediaLogits(
                ids, media: rows, positions: positions, cache: [], lastOnly: false)
        }
        let expectedMedia = projected(whole)
        // Keep six raw slots until the grant covers two disjoint triples with biases.
        let groups = tiny.latent * tiny.moeWidth * 3 / 128
        let minimum = 3 * groups * 66
        let budgets = [
            (0, 0), (minimum, minimum), (2 * minimum, 2 * minimum),
            (7 * groups * 66, 6 * groups * 68),
        ]
        for (budget, retained) in budgets {
            let plan = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: budget)
            let resident = whole.parameters().flattened().filter { $0.0.contains(".mlp.experts.") }
            #expect(plan.offloadedBytes == resident.reduce(0) { $0 + $1.1.nbytes })
            #expect(plan.bufferBytes == plan.offloadedBytes + (1 << 20) + budget)
            var configuration = ModelConfiguration(directory: directory)
            configuration.hyV4FlashExpertPlan = plan
            var resolved = configuration.resolved(
                modelDirectory: directory, tokenizerDirectory: directory)
            let context = try await LLMModelFactory.shared._load(
                configuration: resolved, tokenizerLoader: TestTokenizerLoader())
            let model = try #require(context.model as? HyV4FlashModel)
            #expect(context.configuration.hyV4FlashExpertPlan == plan)
            let pages = try plan.open(
                resolved, data: Data(contentsOf: directory.appendingPathComponent("config.json")))
            let x = MLXArray.ones([1, 128], dtype: .bfloat16)
            func project(_ start: Int, _ forward: ExpertForward? = nil) -> MLXArray {
                pages.project(
                    x, indices: MLXArray(start ..< start + 3).reshaped(1, 3), layer: 1,
                    decoding: true,
                    forward: forward
                ) { $0 * $1 }
            }
            func ready(_ result: MLXArray) -> Bool {
                var available = false
                #expect(_mlx_array_is_available(&available, result.ctx) == 0)
                return available
            }
            let first = project(0).asData().data
            let second = project(3).asData().data
            #expect(pages.retainedBytes == retained)
            #expect(pages.retainedBytes <= budget)
            let forward = ExpertForward()
            let before = project(0, forward)
            #expect(!ready(before))
            let after = project(3, forward)
            #expect(ready(before))
            #expect(!ready(after))
            forward.finish()
            #expect(ready(after))
            #expect(before.asData().data == first)
            #expect(after.asData().data == second)
            // The same shape can mean two decode rows or a two-token prompt.
            let inputs = MLXArray.ones([2, 128], dtype: .bfloat16)
            // Compare mixed hits and replacements to the uncached MLX bias calculation.
            for routes in [
                [1, 0, 2, 2, 0, 1], [1, 7, 2, 2, 7, 1], [0, 3, 1, 4, 5, 0],
                [7, 2, 1, 1, 2, 7],
            ] {
                let indices = MLXArray(routes).reshaped(2, 3)
                func result(_ decoding: Bool) -> Data {
                    pages.project(inputs, indices: indices, layer: 1, decoding: decoding) {
                        $0 * $1
                    }.asData().data
                }
                #expect(result(true) == result(false))
            }

            #expect(!model.parameters().flattened().contains { $0.0.contains(".mlp.experts.") })
            let actual = try shardingLogits(model)
            for (a, b) in zip(actual, expected) {
                #expect(largestDifference(a, b) < 1e-4)
            }
            #expect(largestDifference(model(batch, cache: nil), expectedBatch) < 1e-4)
            #expect(largestDifference(projected(model), expectedMedia) < 1e-4)
            #expect(model.generationFailure == nil)
            let group = try MLXDistributed.initialize()
            #expect(throws: HyV4FlashError.self) { try model.shard(group: group) }
            resolved.tensorParallelGroup = group
            #expect(throws: ModelFactoryError.self) {
                _ = try plan.open(
                    resolved,
                    data: Data(contentsOf: directory.appendingPathComponent("config.json")))
            }
        }
    }

    @Test func streamedExpertsRejectWrongLayoutAndShortReads() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HyV4Flash-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tiny = TinyHyV4Flash(layers: 2, latent: 128, moeWidth: 128, engramSizes: [:])
        func write(groupSize: Int) throws {
            _ = try tiny.write(to: directory) { weights in
                for projection in ["gate_up_proj", "down_proj"] {
                    let name = "model.layers.1.mlp.experts." + projection
                    let p = pack(weights.removeValue(forKey: name)!, groupSize: groupSize)
                    weights[name + "_packed"] = p.words
                    weights[name + "_scale"] = p.scale
                }
            }
        }
        try write(groupSize: 32)
        #expect(throws: ModelFactoryError.self) {
            _ = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 0)
        }
        try write(groupSize: 128)
        #expect(throws: ModelFactoryError.self) {
            _ = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 0, rank: 0, worldSize: 2)
        }
        let plan = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 0)
        var resolved = ResolvedModelConfiguration(directory: directory)
        resolved.hyV4FlashExpertPlan = plan
        let context = try await LLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: TestTokenizerLoader())
        let model = try #require(context.model as? HyV4FlashModel)
        let cachedPlan = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 160 << 10)
        let pages = try cachedPlan.open(
            resolved, data: Data(contentsOf: directory.appendingPathComponent("config.json")))
        func batch() -> Data {
            let input = MLXArray.ones([2, 128], dtype: .bfloat16)
            let routes = MLXArray([0, 1, 2, 2, 3, 4]).reshaped(2, 3)
            return pages.project(input, indices: routes, layer: 1, decoding: true) {
                $0 * $1
            }.asData().data
        }
        let cached = batch()
        let file = directory.appendingPathComponent("model-00001-of-00001.safetensors")
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        try handle.truncate(atOffset: 0)
        #expect(batch() == cached)
        #expect(!pages.readFailed)
        #expect(throws: ModelFactoryError.self) {
            _ = try plan.open(
                resolved, data: Data(contentsOf: directory.appendingPathComponent("config.json")))
        }
        #expect(throws: HyV4FlashError.self) {
            _ = try TokenIterator(
                input: LMInput(tokens: MLXArray([7, 8])), model: model, parameters: .init())
        }
        #expect(model.generationFailure != nil)
    }
    #endif

    @Test func blockScaledFP8() throws {
        try Device.withDefaultDevice(.cpu) {
            let codes = toFP8(MLXRandom.uniform(low: -4, high: 4, [256, 384]))
            let scale = MLXArray([0.5, 1, 2, 0.25, 4, 8] as [Float], [2, 3]).asType(.bfloat16)
            let weight = try HyV4FlashModel.dequantizedFP8(codes, scale: scale, name: "test")
            let values = fromFP8(codes, dtype: .float32)
            #expect(weight.dtype == .bfloat16)
            for (row, column, factor) in [
                (0, 0, 0.5), (127, 383, 2), (128, 127, 0.25), (255, 128, 4),
            ]
                as [(Int, Int, Float)]
            {
                let expected = (values[row, column] * factor).item(Float.self)
                #expect(weight[row, column].item(Float.self) == expected)
            }
            #expect(throws: HyV4FlashError.self) {
                try HyV4FlashModel.dequantizedFP8(codes, scale: scale[0..., ..<2], name: "test")
            }
        }
    }

    @Test func maskedEngramSkipsOnlyMaskedReads() throws {
        try Device.withDefaultDevice(.cpu) {
            let file = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: file) }
            // Only the middle token needs a row past the truncated end of the file.
            try MLXArray([1, 2, 3, 4]).asType(.bfloat16).asData().data.write(to: file)
            let ngrams = HyV4FlashNgrams(
                tokenMap: [0, 1], multipliers: [1, 3, 5], sizes: [[3], [3]], padId: 0)
            let table = try HyV4FlashNgramTable(
                ngrams: ngrams, file: file,
                span: SafetensorSpan(name: "rows", byteCount: 12, byteOffset: 0), width: 1)
            let requests = [(table: table, rows: [0, 3, 2, 4, 1, 3])]
            let output = HyV4FlashNgramTable.lookup(requests, keep: [true, false, true])
            #expect(output[0].asArray(Float.self) == [1, 4, 0, 0, 2, 4])
            #expect(!table.readFailed)
            _ = HyV4FlashNgramTable.lookup(requests)
            #expect(table.readFailed)
        }
    }

    @Test func maskedEngramChunkPreservesHistory() throws {
        try Device.withDefaultDevice(.cpu) {
            let tiny = TinyHyV4Flash(layers: 2, engramSizes: [2: [[101, 103], [107, 109]]])
            let model = try tiny.model()
            let tokens: [Int32] = [7, 8, 310, 311, 2, 9, 10]
            let whole = try logits(model, tokens, chunks: [tokens.count])
            let cache = try model.newCache(parameters: nil)
            let split = try logits(model, tokens, chunks: [2, 3, 2], cache: cache)
            let first = try #require(cache.first as? CacheList)
            #expect(first[2].state[0].asArray(Int32.self) == tokens)
            #expect(largestDifference(whole, split) < 1e-4)
        }
    }

    @Test func truncatedEngramFailsGeneration() throws {
        try Device.withDefaultDevice(.cpu) {
            let tiny = TinyHyV4Flash()
            let model = try tiny.model()
            // Open the tables separately so truncation cannot touch mapped model weights.
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let tables = tiny.weights.filter { $0.key.contains(".engram_layer.") }
            let file = directory.appendingPathComponent("tables.safetensors")
            try save(arrays: tables, url: file)
            try JSONSerialization.data(withJSONObject: [
                "weight_map": tables.mapValues { _ in file.lastPathComponent }
            ])
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
            try model.loadCheckpointSidecars(directory: directory)
            let handle = try FileHandle(forWritingTo: file)
            defer { try? handle.close() }
            try handle.truncate(atOffset: 0)
            _ = try logits(model, [310, 311, 2], chunks: [3])
            #expect(model.generationFailure == nil)
            #expect(throws: HyV4FlashError.self) {
                _ = try TokenIterator(
                    input: LMInput(tokens: MLXArray([7, 8])), model: model, parameters: .init())
            }
            #expect(model.generationFailure != nil)
        }
    }

    @Test func exactVerificationNeedsOrderedRows() throws {
        let tiny = TinyHyV4Flash()
        let (model, _) = try tiny.load()
        var cache = try model.newCache(parameters: nil)
        let index = try #require(cache.firstIndex { $0 is RotatingKVCache })
        var state = LMOutput.State()
        state[mtpLastHiddenStatesKey] = MLXArray.zeros([1, 1, 64])
        let tokens = MLXArray([1, 2]).reshaped(1, 2)
        RepeatableDecode.$isOn.withValue(true) {
            #expect(model.checksDrafts(tokens, cache: cache, state: state))
            cache[index] = RotatingKVCache(maxSize: tiny.window, keep: 1)
            #expect(!model.checksDrafts(tokens, cache: cache, state: state))
        }
    }

    @Test func registryAndLimits() async throws {
        let configuration = try TinyHyV4Flash().configuration
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: configuration, modelType: "hy_v4_flash")
        #expect(model is HyV4FlashModel)
        #expect(throws: (any Error).self) {
            try model.newCache(parameters: .init(maxKVSize: 1024))
        }
        // The attention reads the cached arrays, so a compressed cache would stop the process.
        for parameters in [
            GenerateParameters(kvBits: 4), GenerateParameters(kvBits: 8, quantizedKVStart: 512),
            GenerateParameters(kvScheme: "turbo4"),
        ] {
            let strategy = try #require(parameters.kvCachePlan().configuration?.strategy)
            #expect(
                throws: KVCacheConfigurationError.noCompatibleLayers(strategy: strategy.identifier)
            ) {
                try model.newCache(parameters: parameters)
            }
            let cache = try model.newCache(parameters: nil)
            let draftCache = try model.newCache(parameters: nil)
            #expect(
                throws: KVCacheConfigurationError.noCompatibleLayers(strategy: strategy.identifier)
            ) {
                _ = try SpeculativeTokenIterator(
                    input: LMInput(tokens: MLXArray([3])), mainModel: model, draftModel: model,
                    mainCache: cache, draftCache: draftCache, parameters: parameters,
                    numDraftTokens: 2)
            }
            #expect(throws: KVCacheConfigurationError.self) {
                _ = try TokenIterator(
                    input: LMInput(tokens: MLXArray([3])), model: model, cache: cache,
                    parameters: parameters)
            }
        }
        #expect(try model.newCache(parameters: .init(temperature: 0)).count == 12)
        let text = String(decoding: configuration, as: UTF8.self)
        for (key, value) in [
            ("tie_word_embeddings", "true"), ("attention_bias", "true"), ("engram_seed", "1"),
            ("n_group", "2"),
        ] {
            let changed = text.replacingOccurrences(
                of: "\"text_config\":{", with: "\"text_config\":{\"\(key)\":\(value),")
            #expect(changed != text)
            #expect(throws: HyV4FlashError.self) {
                try JSONDecoder().decode(HyV4FlashConfiguration.self, from: Data(changed.utf8))
            }
        }
        // The reference rounds the tables to FP8 when the key is missing.
        for value in ["\"engram_fp8_embedding\":true", "\"unknown\":false"] {
            let changed = text.replacingOccurrences(
                of: "\"engram_fp8_embedding\":false", with: value)
            #expect(changed != text)
            #expect(throws: HyV4FlashError.self) {
                try JSONDecoder().decode(HyV4FlashConfiguration.self, from: Data(changed.utf8))
            }
        }
    }

    @Test func rejectsAnUnknownTokenMap() throws {
        #expect(throws: HyV4FlashError.self) {
            _ = try TinyHyV4Flash().model { weights in
                weights["model.layers.1.engram_layer.lookup_table"] =
                    MLXArray((0 ..< 300).map { Int32($0) })
            }
        }
    }

    // MARK: - Drafter

    /// Draft after `chunks`. With `keep`, the last chunk is a round that kept only its first
    /// `keep` tokens.
    private func drafts(
        _ model: HyV4FlashModel, _ drafter: HyV4FlashDFlyDraftModel, chunks: [Int],
        keep: Int? = nil
    ) throws -> (tokens: [Int32], logits: MLXArray) {
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let cache = try model.newCache(parameters: nil)
        var (position, output) = (0, LMOutput.State?.none)
        for count in chunks {
            let part = Self.tokens[position ..< position + count]
            output =
                model(.init(tokens: MLXArray(part)[.newAxis]), cache: cache, state: state).state
            position += count
        }
        let dropped = keep.map { chunks.last! - $0 } ?? 0
        position -= dropped
        #expect(reconcileSharedKVState(&output, discarding: dropped, lengths: { _ in position }))
        let hidden = try #require(output?[mtpLastHiddenStatesKey])
        let row = hidden.dim(1) - dropped - 1
        let sampler = RecordingSampler()
        let tokens = drafter.draftBlock(
            target: model, lastToken: MLXArray([Self.tokens[position]]),
            lastHidden: hidden[0..., row ..< row + 1],
            sharedKV: try #require(output?[mtpSharedKVStatesKey]), positionDeltas: nil,
            queryOffset: position, blockSize: 8, sampler: sampler)
        return (tokens.asArray(Int32.self), concatenated(sampler.logits))
    }

    private struct DraftReference {
        /// Ways to read the same text. With `keep`, only that many tokens of the last chunk stay.
        let runs: [(chunks: [Int], keep: Int?)]
        let tokens: [Int32]
        let rows: [Int: [Float]]
    }

    // oMLX PR 7000 e1c0084, MLX 0.33.0 FP32 with MLX_ENABLE_TF32=0, on the same weights.
    private static let draftReferences: [DraftReference] = [
        // The queries see every key.
        DraftReference(
            runs: [([12], nil)], tokens: [206, 32, 20, 242, 32, 190, 242],
            rows: [
                0: [-0.83403, -0.45096, 0.65333, -1.29526, 1.05956],
                1: [-0.48311, -0.90868, 0.94770, 0.18615, 0.33324],
                6: [-2.21918, -0.83129, 0.06477, -1.02672, 0.89192],
            ]),
        // The indexer picks keys.
        DraftReference(
            runs: [([40], nil), ([33, 7], nil), ([38, 1, 1], nil), ([37, 8], 3)],
            tokens: [268, 223, 32, 29, 223, 29, 29],
            rows: [
                0: [-0.63708, 1.10862, 0.29423, -1.26389, 0.17161],
                1: [0.73035, -1.01633, -1.52433, -1.73202, 0.78739],
                6: [1.82075, 0.65537, -0.25574, -2.06207, 0.63097],
            ]),
    ]

    @Test func draftsMatchReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let (model, drafter) = try TinyHyV4Flash().load()
            for reference in Self.draftReferences {
                for (chunks, keep) in reference.runs {
                    let (tokens, logits) = try drafts(
                        model, #require(drafter), chunks: chunks, keep: keep)
                    #expect(tokens == reference.tokens, "\(chunks)")
                    for (row, expected) in reference.rows {
                        let actual = logits[row].asArray(Float.self)
                        for (column, value) in zip(Self.referenceColumns, expected) {
                            #expect(
                                Swift.abs(actual[column] - value) < 1e-4,
                                "\(chunks), \(row), \(column)")
                        }
                    }
                }
            }
        }
    }

    /// The target can only choose between two tokens, so that the drafter is often right.
    @Test func draftingKeepsTheText() throws {
        try Device.withDefaultDevice(.cpu) {
            let (model, drafter) = try TinyHyV4Flash().load { weights in
                let row = weights["lm_head.weight"]![7 ..< 8]
                let factors = MLXArray.zeros([320, 1])
                factors[11] = MLXArray(Float(1))
                factors[200] = MLXArray(Float(-1))
                weights["lm_head.weight"] = factors * row
                let correction = "model.dfly_layers.logit_correction.out_proj.weight"
                weights[correction] = MLXArray.zeros([320, 32])
            }
            let parameters = GenerateParameters(maxTokens: 50, temperature: 0)
            // The second request continues a cache that was filled without the drafter.
            for start in [0, 9] {
                func cache() throws -> [KVCache] {
                    let cache = try model.newCache(parameters: nil)
                    if start > 0 {
                        _ = try logits(model, Self.tokens, chunks: [start], cache: cache)
                    }
                    return cache
                }
                let input = LMInput(tokens: MLXArray(Self.tokens[start ..< 12]))
                let plain = Array(
                    try TokenIterator(
                        input: input, model: model, cache: cache(), parameters: parameters))
                var iterator = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: model, drafter: #require(drafter),
                    mainCache: cache(), parameters: parameters, blockSize: 8)
                var drafted = [Int]()
                while let token = iterator.next() { drafted.append(token) }
                #expect(drafted == plain)
                #expect(Set(plain) == [11, 200])
                #expect(iterator.passthroughReason == nil)
                #expect(iterator.acceptedDraftTokens > 0)
                #expect(iterator.acceptedDraftTokens < iterator.proposedDraftTokens)
            }
        }
    }

    @Test func seededDFlyMatchesOrdinarySampling() throws {
        try Device.withDefaultDevice(.cpu) {
            let (target, draft) = try TinyHyV4Flash().load()
            let input = LMInput(tokens: MLXArray(Self.tokens.prefix(12)))
            let parameters = GenerateParameters(
                maxTokens: 24, temperature: 0.8, topP: 0.95, topK: 8,
                repetitionPenalty: 1.1, seed: 71)
            let expected = Array(
                try TokenIterator(input: input, model: target, parameters: parameters))
            #expect(expected.count == 24)
            var iterator = try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: #require(draft),
                parameters: parameters, blockSize: 8)
            let actual = Array(AnyIterator { iterator.next() })
            #expect(actual == expected)
            #expect(iterator.passthroughReason == nil)
            #expect(iterator.proposedDraftTokens > 0)
        }
    }

    /// The tiny weights in the released types. BF16 rounds enough to show a different kernel.
    private func releasedTypes(_ weights: inout [String: MLXArray]) {
        let float32 = [
            ".hc_", "e_score_correction_bias", "key_value_projection", "key_gate_projection",
            "indexer.key_norm", "intra_group_ape", "sink_param",
        ]
        for (name, value) in weights
        where value.dtype == .float32 && !float32.contains(where: name.contains) {
            weights[name] = value.asType(.bfloat16)
        }
    }

    /// Port of oMLX's `test_exact_verify_rows_match_decode`, over several rounds with rejected
    /// drafts. The window is full after 8 tokens, and the indexer picks after 16.
    @Test(arguments: [3, 6, 13, 16, 28]) func checkedDraftsMatchOneTokenDecode(prompt: Int) throws {
        try Device.withDefaultDevice(.gpu) {
            let model = try TinyHyV4Flash().model(releasedTypes)
            var emitting = LMOutput.State()
            emitting[mtpEmitFlagKey] = true
            func pass(
                _ tokens: [Int32], _ cache: [KVCache], _ state: LMOutput.State?
            ) -> LMOutput {
                RepeatableDecode.$isOn.withValue(true) {
                    model(
                        .init(tokens: MLXArray(tokens).reshaped(1, -1)), cache: cache,
                        state: state)
                }
            }
            let start = (0 ..< prompt).map { Self.tokens[$0 % Self.tokens.count] }
            let tokens = (0 ..< 30).map { Int32($0 * 7 % 300 + 3) }

            let ordinary = try model.newCache(parameters: nil)
            _ = pass(start, ordinary, nil)
            let expected = tokens.map { pass([$0], ordinary, nil).logits[0, 0] }

            let cache = try model.newCache(parameters: nil)
            var state = try #require(pass(start, cache, emitting).state)
            let storage = KVCacheStorage(cache, plan: .disabled)
            var position = 0
            for (count, retained) in [(8, 8), (8, 1), (5, 5), (2, 1), (6, 2), (5, 3), (8, 7)] {
                let round = try #require(storage.beginRound(maximumPositions: count))
                // Rows after the retained ones hold wrong guesses.
                let block = (0 ..< count).map { $0 < retained ? tokens[position + $0] : 301 }
                let output = pass(block, round.caches, state)
                for row in 0 ..< retained {
                    #expect(
                        arrayEqual(output.logits[0, row], expected[position + row])
                            .item(Bool.self), "position \(position + row)")
                }
                state = try #require(output.state)
                storage.commit(round, retaining: retained)
                position += retained
            }
        }
    }

    /// The projections of the released model, which the tiny one is too small for.
    @Test func sharedWeightsMatchOneRowCalls() throws {
        try Device.withDefaultDevice(.gpu) {
            for (inputs, outputs, dtype) in [
                (1024, 8192, DType.bfloat16), (1024, 16384, .bfloat16), (3072, 576, .bfloat16),
                (3072, 1536, .bfloat16), (16384, 3072, .bfloat16), (8192, 3072, .bfloat16),
                (3072, 512, .float32), (3072, 4096, .float32),
            ] {
                let layer = Linear(
                    weight: MLXRandom.normal([outputs, inputs], key: MLXRandom.key(5))
                        .asType(dtype))
                let x = MLXRandom.normal([1, 8, inputs], key: MLXRandom.key(3)).asType(dtype)
                let alone = concatenated((0 ..< 8).map { layer(x[0..., $0 ..< $0 + 1]) }, axis: 1)
                let block = HyV4FlashExact.$isOn.withValue(true) {
                    HyV4FlashExact.project(layer, x)
                }
                #expect(arrayEqual(block, alone).item(Bool.self), "\(inputs) x \(outputs)")
                #expect(HyV4FlashExact.sharesRows(layer.weight, dtype), "\(inputs) x \(outputs)")
            }
        }
    }

    @Test func eightRowDecodeMatchesSoloBytes() throws {
        try Device.withDefaultDevice(.gpu) {
            for dtype in [DType.bfloat16, .float32] {
                let weight = MLXRandom.normal([576, 3072], key: MLXRandom.key(9)).asType(dtype)
                #expect(HyV4FlashExact.sharesRows(weight, dtype))
                for seed in [3, 5] {
                    let x = MLXRandom.normal([8, 3072], key: MLXRandom.key(UInt64(seed))).asType(
                        dtype)
                    let alone = concatenated((0 ..< 8).map { matmul(x[$0 ..< $0 + 1], weight.T) })
                    let expected = alone.asData(access: .copy).data
                    if HyV4FlashExact.eightRowDevice == Device.defaultDevice() {
                        let projected = try #require(HyV4FlashExact.projectEight(x, weight))
                        #expect(projected.asData(access: .copy).data == expected)
                    } else {
                        #expect(HyV4FlashExact.projectEight(x, weight) == nil)
                    }
                    let block = HyV4FlashExact.$eightRowDecode.withValue(true) {
                        HyV4FlashExact.$isOn.withValue(true) {
                            HyV4FlashExact.multiply(x.reshaped(8, 1, 3072), weight)
                        }
                    }
                    #expect(block.shape == [8, 1, 576])
                    #expect(block.asData(access: .copy).data == expected)
                }
            }
        }
    }

    @Test func eightRowDecodeFallsBackForOtherLayouts() {
        Device.withDefaultDevice(.gpu) {
            for (count, outputs, dtype) in [
                (7, 128, DType.float32), (8, 132, .float32), (8, 128, .float16),
            ] {
                let weight = MLXRandom.normal([outputs, 128], key: MLXRandom.key(9)).asType(dtype)
                let x = MLXRandom.normal([count, 128], key: MLXRandom.key(3)).asType(dtype)
                #expect(HyV4FlashExact.projectEight(x, weight) == nil)
                let baseline = HyV4FlashExact.$isOn.withValue(true) {
                    HyV4FlashExact.multiply(x, weight)
                }
                let result = HyV4FlashExact.$eightRowDecode.withValue(true) {
                    HyV4FlashExact.$isOn.withValue(true) { HyV4FlashExact.multiply(x, weight) }
                }
                #expect(result.asData(access: .copy).data == baseline.asData(access: .copy).data)
            }
        }
        Device.withDefaultDevice(.cpu) {
            #expect(
                HyV4FlashExact.projectEight(MLXArray.zeros([8, 128]), MLXArray.zeros([128, 128]))
                    == nil)
        }
    }

    /// One attention layer of the released size, where MLX picks other kernels than for the tiny
    /// model. The rounds run before, across and after the point where the window is full (512) and
    /// where the indexer starts to pick (2,048), each with a rejected draft.
    @Test(arguments: [
        (HyV4FlashConfiguration.AttentionKind.sliding, 300), (.sliding, 504), (.sliding, 509),
        (.sliding, 700), (.sparse, 300), (.sparse, 1021), (.sparse, 2045), (.sparse, 2100),
    ]) func releasedAttentionMatchesOneTokenDecode(
        kind: HyV4FlashConfiguration.AttentionKind, prompt: Int
    ) throws {
        try Device.withDefaultDevice(.gpu) {
            let layer = try Self.releasedAttention(kind)
            let rounds = [(5, 5), (5, 2), (5, 5), (2, 1), (8, 8)]
            let total = rounds.reduce(0) { $0 + $1.1 }
            let x = MLXRandom.normal([1, prompt + total, 3072], key: MLXRandom.key(1))
                .asType(.bfloat16)
            let wrong = MLXRandom.normal([1, 8, 3072], key: MLXRandom.key(2)).asType(.bfloat16)
            func filled() -> [KVCache] {
                let caches: [KVCache] =
                    kind == .sliding
                    ? [RotatingKVCache(maxSize: 512)] : [KVCacheSimple(), KVCacheSimple()]
                eval(run(x[0..., ..<prompt], caches))
                return caches
            }
            func run(_ x: MLXArray, _ caches: [KVCache]) -> MLXArray {
                layer(x, mask: nil, cache: caches[0], indexCache: caches.dropFirst().first)
            }
            let ordinary = filled()
            let expected = (prompt ..< prompt + total).map { token in
                let y = run(x[0..., token ..< token + 1], ordinary)
                eval(y)
                return y
            }
            let storage = KVCacheStorage(filled(), plan: .disabled)
            var position = prompt
            for (count, retained) in rounds {
                let round = try #require(storage.beginRound(maximumPositions: count))
                let block = concatenated(
                    [
                        x[0..., position ..< position + retained],
                        wrong[0..., ..<(count - retained)],
                    ], axis: 1)
                let output = HyV4FlashExact.$isOn.withValue(true) { run(block, round.caches) }
                for row in 0 ..< retained {
                    let one = expected[position - prompt + row]
                    let differ = (output[0..., row ..< row + 1] .!= one).asType(.int32).sum()
                        .item(Int.self)
                    #expect(differ == 0, "\(kind) position \(position + row), row \(row)")
                }
                storage.commit(round, retaining: retained)
                position += retained
            }
        }
    }

    private static func releasedAttention(_ kind: HyV4FlashConfiguration.AttentionKind) throws
        -> HyV4FlashAttention
    {
        var json = try #require(
            JSONSerialization.jsonObject(with: TinyHyV4Flash().configuration) as? [String: Any])
        var text = try #require(json["text_config"] as? [String: Any])
        for (key, value) in [
            "hidden_size": 3072, "num_attention_heads": 32, "swa_num_attention_heads": 64,
            "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "sliding_window": 512, "q_lora_rank": 1024, "kv_lora_rank": 512,
            "compressed_indexer_head_dim": 128, "index_topk": 2048,
        ] { text[key] = value }
        json["text_config"] = text
        let configuration = try JSONDecoder().decode(
            HyV4FlashConfiguration.self, from: JSONSerialization.data(withJSONObject: json))
        let layer = withRandomState(MLXRandom.RandomState(seed: 11)) {
            HyV4FlashAttention(configuration, kind: kind, indexed: kind == .sparse)
        }
        let float32 = ["key_value_projection", "key_gate_projection", "key_norm", "intra_group"]
        layer.update(
            parameters: .unflattened(
                layer.parameters().flattened().map { name, value in
                    (
                        name,
                        float32.contains(where: name.contains) || name.contains("sink")
                            ? value : value.asType(.bfloat16)
                    )
                }))
        eval(layer)
        return layer
    }

    @Test func packedCorrectionMatchesItsValues() throws {
        try Device.withDefaultDevice(.cpu) {
            let names = ["gate_proj", "up_proj", "down_proj", "out_proj"].map {
                "model.dfly_layers.logit_correction.\($0).weight"
            }
            var values = [String: MLXArray]()
            let (model, packed) = try TinyHyV4Flash().load { weights in
                for name in names {
                    let packed = pack(weights.removeValue(forKey: name)!)
                    values[name] = packed.values
                    weights[name + "_packed"] = packed.words
                    weights[name + "_scale"] = packed.scale
                    weights[name + "_shape"] = MLXArray(packed.values.shape.map(Int64.init))
                }
            }
            let (_, plain) = try TinyHyV4Flash().load { weights in
                weights.merge(values) { $1 }
            }
            let kinds = try #require(packed).leafModules().flattened().map { $0.1 }
            #expect(kinds.filter { $0 is QuantizedLinear }.count == 4)
            #expect(
                try largestDifference(
                    drafts(model, #require(packed), chunks: [40]).logits,
                    drafts(model, #require(plain), chunks: [40]).logits) < 1e-4)
        }
    }

    @Test func rejectsOtherDraftersAndTargets() throws {
        let configuration = try TinyHyV4Flash().configuration
        let drafter = HyV4FlashDFlyDraftModel(
            try JSONDecoder().decode(HyV4FlashDFlyConfiguration.self, from: configuration))
        let target = HyV4FlashModel(
            try JSONDecoder().decode(HyV4FlashConfiguration.self, from: configuration))
        try drafter.validateCompatibility(with: target)
        try target.shard(group: MLXDistributed.initialize())
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try drafter.validateCompatibility(with: target)
        }
        let small = try JSONDecoder().decode(
            HyV4FlashConfiguration.self, from: TinyHyV4Flash(layers: 10).configuration)
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try drafter.validateCompatibility(with: HyV4FlashModel(small))
        }
        let text = String(decoding: configuration, as: UTF8.self)
        for (setting, value) in [
            ("\"dfly_mtp_fusion\":\"fuse012\"", "\"dfly_mtp_fusion\":\"slot0\""),
            ("\"dfly_enable_logit_correction\":true", "\"dfly_enable_logit_correction\":false"),
            ("\"dfly_target_index_layer\":[5,9]", "\"dfly_target_index_layer\":[1,9]"),
            ("\"dfly_num_hidden_layers\":2", "\"dfly_num_hidden_layers\":3"),
            ("\"dfly_block_size\":8", "\"dfly_block_size\":9"),
        ] {
            let changed = text.replacingOccurrences(of: setting, with: value)
            #expect(changed != text)
            #expect(throws: HyV4FlashError.self) {
                try JSONDecoder().decode(HyV4FlashDFlyConfiguration.self, from: Data(changed.utf8))
            }
        }
    }
}
