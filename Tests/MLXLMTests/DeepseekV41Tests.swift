// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

final class DeepseekV41Tests: XCTestCase {
    // Keep the source and consumer pattern, both compression ratios,
    // candidate selection, and a short sliding window.
    private let config = """
        {
            "model_type":"deepseek_v41_text", "vocab_size":128, "hidden_size":64,
            "num_hidden_layers":6, "num_attention_heads":4, "head_dim":32,
            "q_lora_rank":32, "qk_rope_head_dim":8, "o_groups":2, "o_lora_rank":32,
            "moe_intermediate_size":64, "n_routed_experts":8, "num_experts_per_tok":2,
            "sliding_window":4, "compress_ratios":[0,2,2,2,1,1],
            "kv_source_layer_ids":[1,4], "index_source_layer_ids":[1,2,4,5],
            "index_n_heads":4, "index_head_dim":32, "index_topk":3,
            "candidate_source_layer_id":4, "candidate_topk_blocks":2, "candidate_block_size":2
        }
        """

    private func model() throws -> DeepseekV41Model {
        MLXRandom.seed(415)
        let args = try JSONDecoder().decode(DeepseekV41Configuration.self, from: Data(config.utf8))
        let model = DeepseekV41Model(args)
        var weights: [String: MLXArray] = [:]
        for (name, tensor) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 })
        where name.hasSuffix(".gate.weight") || name.hasSuffix("_hc.fn") || name.hasSuffix(".sinks")
        {
            weights[name] = MLXRandom.uniform(low: -0.04, high: 0.04, tensor.shape)
        }
        try model.update(parameters: .unflattened(weights), verify: [.noUnusedKeys])
        model.train(false)
        return model
    }

    func testRegistryAndConfiguration() async throws {
        let nested = #"{"model_type":"deepseek_v41","text_config":\#(config)}"#
        for (type, json) in [("deepseek_v41", nested), ("deepseek_v41_text", config)] {
            let model = try await LLMTypeRegistry.shared.createModel(
                configuration: Data(json.utf8), modelType: type)
            XCTAssertTrue(model is DeepseekV41Model)
            XCTAssertTrue(model is BatchDecodableModel)
            XCTAssertTrue(model is ResumablePrefillModel)
            XCTAssertTrue(model is TensorParallelModel)
            XCTAssertThrowsError(try model.newCache(parameters: .init(maxKVSize: 1024)))
        }
        for invalid in [
            config.replacingOccurrences(of: "[1,4]", with: "[1]"),
            config.replacingOccurrences(of: #""o_groups":2"#, with: #""o_groups":3"#),
            config.replacingOccurrences(of: #""head_dim":32"#, with: #""head_dim":5"#),
        ] {
            XCTAssertThrowsError(
                try JSONDecoder().decode(
                    DeepseekV41Configuration.self, from: Data(invalid.utf8)))
        }
    }

    func testCompressedSourcesAndChunkedForward() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try model()
            let tokens = MLXArray(Int32(1) ... Int32(32)).reshaped(2, 16)
            let whole = model(tokens, cache: nil)
            let cache = try model.newCache(parameters: nil)
            let prefix = model(tokens[0..., ..<7], cache: cache)
            let owner = try XCTUnwrap(cache[1] as? DeepseekV41BatchCache)
            XCTAssertEqual(owner.runs[0].window?.shape, [2, 4, 32])
            XCTAssertEqual(owner.runs[0].pendingKV?.shape, [2, 1, 32])
            XCTAssertEqual(owner.runs[0].compressKV?.shape, [2, 3, 32])
            let consumer = try XCTUnwrap(cache[3] as? DeepseekV41BatchCache)
            XCTAssertNil(consumer.runs[0].compressKV)
            let snapshot = cache.map { $0.copy() }
            let middle = model(tokens[0..., 7 ..< 15], cache: cache)
            let last = model(tokens[0..., 15...], cache: cache)
            let chunks = concatenated([prefix, middle, last], axis: 1)
            XCTAssertLessThan(abs(chunks - whole).max().item(Float.self), 1e-4)
            XCTAssertTrue(cache.allSatisfy { $0.offset == 16 && !$0.isTrimmable })
            XCTAssertTrue(snapshot.allSatisfy { $0.offset == 7 })
            XCTAssertNil(owner.runs[0].pendingKV)
            XCTAssertEqual(owner.runs[0].indexK?.shape, [2, 8, 32])
            let replay = model(tokens[0..., 7...], cache: snapshot)
            XCTAssertLessThan(abs(replay - whole[0..., 7...]).max().item(Float.self), 1e-4)
        }
    }

    func testMetalSparseRowsAndAttentionSinks() throws {
        try XCTSkipUnless(DeepseekV41Metal.available)
        let keys = (MLXArray(0 ..< 2 * 7 * 512) % 193).reshaped(2, 7, 512).asType(.bfloat16)
        let ids = MLXArray([Int32(-1), 3, 1, 0, 5, 6, 6, 2, 0, 5, -1, 2], [2, 2, 3])
        let offset = MLXArray([Int32(0), 7], [2, 1, 1])
        let indices = ids[0..., 1...]
        let expected = keys.reshaped(-1, 512)[maximum(indices, 0) + offset]
            .reshaped(2, 3, 512).asType(.float32)
        let gathered = DeepseekV41Metal.gather(keys, positions: indices)
        XCTAssertEqual(gathered.shape, expected.shape)
        XCTAssertEqual(gathered.dtype, .bfloat16)
        XCTAssertEqual(abs(gathered - expected).max().item(Float.self), 0)

        let scores = MLXRandom.uniform(low: -1, high: 1, [4, 3, 3])
        let valid = (ids .>= 0).reshaped(4, 1, 3)
        let sinks = MLXArray([Float(-1), 0.25, 2])
        let masked = which(valid, scores, -Float.greatestFiniteMagnitude)
        let sink = broadcast(sinks.reshaped(1, 3, 1), to: [4, 3, 1])
        let logits = DeepseekV41Metal.mask(scores, valid: valid, sinks: sinks)
        XCTAssertEqual(
            logits.asArray(Float.self),
            concatenated([sink, masked], axis: -1).asArray(Float.self))
    }

    func testBatchedPrefillWithCompressedKeysAndSinks() throws {
        // Metal can round matrix and vector products differently.
        try checkBatchedPrefill(tolerance: 1e-3)
    }

    func testBatchedPrefillOnCPU() throws {
        try Device.withDefaultDevice(.cpu) {
            try checkBatchedPrefill(tolerance: 1e-5)
        }
    }

    func testTiledPrefillMatchesSerialAttentionAndDecode() throws {
        try checkBatchedPrefill(tolerance: 0, prefill: .tiled)
        try Device.withDefaultDevice(.cpu) {
            try checkBatchedPrefill(tolerance: 0, prefill: .tiled)
        }
    }

    private func checkBatchedPrefill(
        tolerance: Float, prefill: DeepseekV41Model.StreamingPrefill = .fast
    ) throws {
        let args = try JSONDecoder().decode(DeepseekV41Configuration.self, from: Data(config.utf8))
        MLXRandom.seed(71)
        let hidden = MLXRandom.uniform(low: -1, high: 1, [2, 129, 64])
        let next = hidden[0..., ..<1]
        for layer in [0, 1, 4] {
            let reference = DeepseekV41Attention(args, layer: layer)
            let batched = DeepseekV41Attention(args, layer: layer, prefill: prefill)
            try reference.update(
                parameters: .unflattened(["sinks": MLXArray([Float(-1), 0, 0.5, 1])]),
                verify: [.noUnusedKeys])
            try batched.update(parameters: reference.parameters(), verify: [.all])
            var first = DeepseekV41Shared()
            var second = DeepseekV41Shared()
            let a = DeepseekV41Cache()
            let b = DeepseekV41Cache()
            a.count = 2
            b.count = 2
            for input in [hidden, next] {
                let expected = reference(input, cache: a, shared: &first)
                let actual = batched(input, cache: b, shared: &second)
                XCTAssertEqual(actual.shape, expected.shape)
                let error = abs(expected - actual).max().item(Float.self)
                if prefill == .tiled {
                    XCTAssertEqual(error, 0)
                } else {
                    XCTAssertLessThan(error, input.dim(1) == 1 ? 1e-5 : tolerance)
                }
                XCTAssertEqual(a.offset, b.offset)
                XCTAssertEqual(a.window?.asArray(Float.self), b.window?.asArray(Float.self))
                XCTAssertEqual(a.compressKV?.asArray(Float.self), b.compressKV?.asArray(Float.self))
            }
        }
    }

    func testContinuousAdmissionAndRemoval() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try model()
            let prompts = [[1, 5, 7], [11, 12, 13, 16, 19, 20], [22, 34, 9, 12]]
            func run(_ inputs: [[Int]]) throws -> [[Int]] {
                var iterator = BatchTokenIterator(
                    model: model, maxTokens: 5, prefill: .init(stepSize: 3))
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
                    if step == 1 && inputs.count > 1 {
                        ids += iterator.insert(prompts: Array(inputs.dropFirst()))
                    }
                }
                return ids.map { generated[$0] ?? [] }
            }
            let batch = try run(prompts)
            XCTAssertEqual(batch.map(\.count), [5, 5, 5])
            XCTAssertEqual(batch, try prompts.map { try run([$0])[0] })
        }
    }

    func testCommunityEmbeddingNames() throws {
        let model = try model()
        let table = MLXArray.ones([128, 64])
        let plain = try model.sanitize(weights: ["embed.weight": table])
        XCTAssertEqual(plain["model.embed_tokens.weight"]?.shape, table.shape)

        let (weight, scales, biases) = quantized(table, groupSize: 64, bits: 2)
        let checkpoint = try model.prepareCheckpoint(
            .init(weights: [
                "language_model.embed_tokens.weight": weight,
                "language_model.embed_tokens.scales": scales,
                "language_model.embed_tokens.biases": try XCTUnwrap(biases),
            ]))
        let path = "model.embed_tokens"
        XCTAssertEqual(checkpoint.weights[path + ".weight"]?.shape, [128, 4])
        XCTAssertEqual(checkpoint.weights[path + ".scales"]?.shape, [128, 1])
        XCTAssertEqual(checkpoint.weights[path + ".biases"]?.shape, [128, 1])
        XCTAssertEqual(checkpoint.perLayerQuantization?.quantization(layer: path)?.bits, 2)
    }

    func testOMLXProjectionLayoutsAndValidation() throws {
        let json = """
            {"text_config": \(config), "omlx_deepseek_v41": {
                "version": 1,
                "quantized_modules": {
                    "language_model.layers.0.ffn.experts.w1": {"mode":"affine","group_size":64,"bits":2},
                    "language_model.layers.0.ffn.experts.w2": {"mode":"affine","group_size":64,"bits":3},
                    "language_model.layers.1.ffn.experts.w3": {"mode":"mxfp4","bits":4},
                    "language_model.layers.1.attn.wq_a": {"mode":"mxfp8","bits":8},
                    "language_model.mtp.0.main_proj": {"mode":"mxfp8","bits":8}
                }
            }}
            """
        func decode(_ value: String) throws -> DeepseekV41Configuration {
            try JSONDecoder().decode(DeepseekV41Configuration.self, from: Data(value.utf8))
        }
        let args = try decode(json)
        let model = DeepseekV41Model(args)
        var source = [String: MLXArray]()
        for (key, q) in try XCTUnwrap(args.omlx).quantizedModules {
            let shape = key.contains(".ffn.") ? [8, 64, 64] : [32, 64]
            let packed = quantized(
                MLXRandom.uniform(0 ..< 1, shape), groupSize: q.groupSize, bits: q.bits,
                mode: q.mode)
            source[key + ".weight"] = packed.0
            source[key + ".scales"] = packed.1
            source[key + ".biases"] = packed.2
        }
        let result = try model.prepareCheckpoint(.init(weights: source))
        let q = try XCTUnwrap(result.perLayerQuantization)
        let experts = "model.layers.0.mlp.experts.switch_mlp."
        XCTAssertEqual(q.quantization(layer: experts + "gate_proj")?.bits, 2)
        XCTAssertEqual(q.quantization(layer: experts + "down_proj")?.bits, 3)
        XCTAssertEqual(result.weights[experts + "down_proj.weight"]?.shape, [8, 64, 6])
        XCTAssertEqual(
            q.quantization(layer: "model.layers.1.mlp.experts.switch_mlp.up_proj")?.mode, .mxfp4)
        let attention = "model.layers.1.self_attn.q_a_proj"
        XCTAssertEqual(q.quantization(layer: attention)?.mode, .mxfp8)
        XCTAssertEqual(q.quantization(layer: attention)?.groupSize, 32)
        XCTAssertFalse(result.weights.keys.contains { $0.contains("mtp.") })
        XCTAssertEqual(q.perLayerQuantization.count, 4)

        for invalid in [
            json.replacingOccurrences(of: "mxfp4", with: "mxfp8"),
            json.replacingOccurrences(of: #""group_size":64"#, with: #""group_size":0"#),
            json.replacingOccurrences(of: #""version": 1"#, with: #""version": 2"#),
        ] {
            XCTAssertThrowsError(try decode(invalid))
        }
        let key = "language_model.layers.1.attn.wq_a.scales"
        for wrong in [MLXArray.zeros([32, 1], dtype: .uint8), .zeros([32, 2]), nil] {
            source[key] = wrong
            XCTAssertThrowsError(try model.prepareCheckpoint(.init(weights: source)))
        }
    }

    func testCheckpointMapsMixedPrecisionAndRejectsIncompleteExperts() throws {
        let model = try model()
        var source: [String: MLXArray] = [
            "layers.0.hc_attn_fn": .zeros([24, 256]),
            "layers.0.ffn.gate.bias_vl": .zeros([8]),
            "layers.1.engram.embed.weight": .zeros([1]),
            "language_model.layers.1.attn.compressor.norm.weight": .ones([32]),
            "layers.1.attn.indexer.wk.weight": .ones([32, 32]),
            "layers.1.engram.q_weight": .ones([4, 64]),
            "mtp.0.head.weight": .ones([2, 2]),
        ]
        func insert(_ key: String, _ tensor: MLXArray, bits: Int) {
            let (packed, scales, biases) = quantized(tensor, groupSize: 32, bits: bits)
            source[key + ".weight"] = packed
            source[key + ".scales"] = scales
            source[key + ".biases"] = biases
        }
        insert("layers.1.attn.wo_a", MLXArray.ones([64, 64]), bits: 8)
        for i in 0 ..< 8 {
            insert("layers.1.ffn.experts.\(i).w1", MLXArray.ones([64, 64]) * Float(i), bits: 4)
        }
        let prepared = try model.prepareCheckpoint(
            .init(
                weights: source,
                perLayerQuantization:
                    .init(quantization: .init(groupSize: 32, bits: 4), perLayerQuantization: [:])))
        let a = "model.layers.1.self_attn.o_a_proj"
        let b = "model.layers.1.mlp.experts.switch_mlp.gate_proj"
        XCTAssertEqual(prepared.weights[a + ".weight"]?.shape, [2, 32, 16])
        XCTAssertEqual(prepared.weights[b + ".weight"]?.shape, [8, 64, 8])
        XCTAssertEqual(prepared.perLayerQuantization?.quantization(layer: a)?.bits, 8)
        XCTAssertEqual(prepared.perLayerQuantization?.quantization(layer: b)?.bits, 4)
        XCTAssertNotNil(prepared.weights["model.layers.0.attn_hc.fn"])
        XCTAssertNotNil(prepared.weights["model.layers.1.self_attn.compressor.kv_norm.weight"])
        XCTAssertNotNil(prepared.weights["model.layers.1.self_attn.indexer.k_proj.weight"])
        XCTAssertNotNil(prepared.weights["model.layers.1.engram.q_weight"])
        XCTAssertEqual(prepared.weights.count, 10)
        source.removeValue(forKey: "layers.1.ffn.experts.2.w1.weight")
        XCTAssertThrowsError(try model.prepareCheckpoint(.init(weights: source)))
    }
}
