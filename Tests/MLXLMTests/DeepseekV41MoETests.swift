// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

final class DeepseekV41MoETests: XCTestCase {
    private func configuration() throws -> DeepseekV41Configuration {
        try JSONDecoder().decode(
            DeepseekV41Configuration.self,
            from: Data(
                """
                {
                    "vocab_size": 128, "hidden_size": 64, "num_hidden_layers": 1,
                    "num_attention_heads": 4, "head_dim": 32, "q_lora_rank": 32,
                    "qk_rope_head_dim": 8, "o_groups": 2, "o_lora_rank": 32,
                    "moe_intermediate_size": 64, "n_routed_experts": 4,
                    "num_experts_per_tok": 2, "gate_temp": 2, "swiglu_limit": 1
                }
                """.utf8))
    }

    func testCorrectionChangesSelectionButNotWeights() throws {
        let gate = DeepseekV41Router(try configuration())
        let values = MLXArray([Float(-4), 0, 2, 4]).reshaped(4, 1)
        try gate.update(
            parameters: ModuleParameters.unflattened([
                "weight": values * MLXArray.ones([4, 64]),
                "e_score_correction_bias": MLXArray([Float(2), 0, 0, 0]),
            ]), verify: [.all])

        let (indices, weights) = gate(MLXArray.ones([1, 64], dtype: .bfloat16) / 64)
        let actual = zip(indices.asArray(Int32.self), weights.asArray(Float.self))
            .sorted { $0.0 < $1.0 }
        XCTAssertEqual(actual.map(\.0), [0, 3])
        let low = sqrt(log1p(exp(Float(-2))))
        let high = sqrt(log1p(exp(Float(2))))
        XCTAssertEqual(weights.dtype, .float32)
        XCTAssertEqual(actual[0].1, 1.5 * low / (low + high), accuracy: 1e-6)
        XCTAssertEqual(actual[1].1, 1.5 * high / (low + high), accuracy: 1e-6)
    }

    func testGateHasOnlyUpperClampAndUpHasBothClamps() throws {
        // Keep the sorted matrix multiplies in float32 for the analytic comparison.
        try Device.withDefaultDevice(.cpu) {
            let moe = DeepseekV41MoE(try configuration())
            var updates: [String: MLXArray] = [:]
            for (key, value) in moe.parameters().flattened() where key.hasSuffix("_proj.weight") {
                let routed = key.hasPrefix("experts.")
                let coefficient: Float
                if key.hasSuffix("down_proj.weight") {
                    coefficient = 1
                } else if key.hasSuffix("gate_proj.weight") {
                    coefficient = routed ? 4 : -4
                } else {
                    coefficient = routed ? -8 : 8
                }
                updates[key] = MLXArray.ones(value.shape) * (coefficient / 64)
            }
            try moe.update(
                parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            // Routed experts get silu(1) * -1, the shared expert gets silu(-4) * 1.
            let expected: Float = -1.5 / (1 + exp(Float(-1))) - 4 / (1 + exp(Float(4)))
            for length in [1, 33] {
                let output = moe(MLXArray.ones([1, length, 64]))
                XCTAssertLessThan(abs(output - expected).max().item(Float.self), 1e-5)
            }
        }
    }

    func testOMLXRoundsWeightedRoutesBeforeDownProjection() throws {
        let base = try JSONEncoder().encode(configuration())
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: base) as? [String: Any])
        json["omlx_deepseek_v41"] = [
            "version": 1,
            "quantized_modules": [
                "language_model.layers.0.ffn.experts.w2": [
                    "mode": "mxfp4", "bits": 4,
                ]
            ],
        ]
        let config = try JSONDecoder().decode(
            DeepseekV41Configuration.self, from: JSONSerialization.data(withJSONObject: json))
        let moe = DeepseekV41MoE(config)
        var updates = [String: MLXArray]()
        for (key, value) in moe.parameters().flattened() where key.hasSuffix("_proj.weight") {
            updates[key] =
                MLXArray.ones(value.shape) * (key.hasPrefix("experts.") ? Float(1) / 64 : 0)
        }
        updates["gate.weight"] =
            MLXArray([Float(-2), -1, 0, 2]).reshaped(4, 1)
            * MLXArray.ones([4, 64]) / 64
        try moe.update(parameters: .unflattened(updates), verify: [.noUnusedKeys])
        // Alternate inputs choose different top experts with unequal routing scores.
        // A long prompt must sort the scores with the rows and restore the original order.
        let values = MLXArray([Float(1), -1])
        let rows = values.reshaped(2, 1) * MLXArray.ones([2, 64])
        let (_, scores) = moe.gate(rows)
        let product = silu(rows) * rows
        let expected = deepseekV41RoundFP8(
            product[0..., .newAxis, 0...] * scores[.ellipsis, .newAxis]
        ).sum(axis: 1)
        for copies in [1, 17] {
            let x = tiled(rows, repetitions: [copies, 1])
            let actual = moe(x)
            let error = abs(actual - tiled(expected, repetitions: [copies, 1])).max()
            XCTAssertLessThan(error.item(Float.self), 1e-5)
        }
    }

    private func checkStreamedVerification(_ model: DeepseekV41Model) throws {
        let cache = try model.newCache(parameters: nil)
        let serial = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(5), 7, 11]).reshaped(1, -1)
        eval(model(prompt, cache: cache))
        eval(model(prompt, cache: serial))
        let storage = KVCacheStorage(cache, plan: .disabled)
        let round = try XCTUnwrap(storage.beginRound(maximumPositions: 6))
        let tokens = MLXArray([Int32(3), 10, 7, 5, 39, 42]).reshaped(1, -1)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpTargetLayerIdsKey] = [0]
        let block = RepeatableDecode.$isOn.withValue(true) {
            model(LMInput.Text(tokens: tokens), cache: round.caches, state: state)
        }
        let taps = try XCTUnwrap(block.state?[mtpLastHiddenStatesKey])
        XCTAssertEqual(block.logits.shape, [1, 6, model.vocabularySize])
        XCTAssertEqual(taps.shape, [1, 6, 64])
        XCTAssertEqual(cache.first?.offset, 3)
        storage.commit(round, retaining: 3)
        XCTAssertEqual(cache.first?.offset, 6)
        for i in 0 ..< 6 {
            let row = tokens[0..., i ..< (i + 1)]
            let expected = model(row, cache: serial)
            XCTAssertTrue(arrayEqual(block.logits[0..., i ..< (i + 1)], expected).item(Bool.self))
            XCTAssertTrue(
                arrayEqual(taps[0..., i ..< (i + 1)], model.draftEmbedding(row)).item(Bool.self))
            if i == 2 {
                for (actual, reference) in zip(cache[0].state, serial[0].state) {
                    XCTAssertTrue(arrayEqual(actual, reference).item(Bool.self))
                }
            }
        }
    }

    func testStreamedOMLXExpertsMatchResident() throws {
        try checkStreamedOMLXExperts(bits: [2, 2, 2])
    }

    func testThreeBitStreamedOMLXExpertsMatchResident() throws {
        try checkStreamedOMLXExperts(bits: [3, 3, 3])
    }

    func testMixedStreamedOMLXExpertsMatchResident() throws {
        try checkStreamedOMLXExperts(bits: [2, 3, 2])
    }

    private func checkStreamedOMLXExperts(bits: [Int]) throws {
        let rowBytes = bits.reduce(0) { $0 + 64 * 64 * $1 / 8 + 64 * 4 }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let base = try JSONEncoder().encode(configuration())
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: base) as? [String: Any])
        // Cross both prefill windows, ending with a partial bank and repeated IDs.
        let expertCount = 67
        json["n_routed_experts"] = expertCount
        var layout = [String: Any]()
        var files = [String: String]()
        var packed = [String: MLXArray]()
        for (offset, name) in ["w1", "w2", "w3"].enumerated() {
            let key = "language_model.layers.0.ffn.experts." + name
            layout[key] = ["bits": bits[offset], "mode": "affine", "group_size": 64]
            let values = ((MLXArray(0 ..< (expertCount * 64 * 64)) * (7 + offset)) % 23).asType(
                .float32)
            let matrix = ((values - 11) / 64).reshaped(expertCount, 64, 64).asType(.bfloat16)
            let (w, s, b) = MLX.quantized(matrix, groupSize: 64, bits: bits[offset])
            let shard = name + ".safetensors"
            let tensors = [
                key + ".weight": w, key + ".scales": s, key + ".biases": try XCTUnwrap(b),
            ]
            try MLX.save(arrays: tensors, url: directory.appendingPathComponent(shard))
            for (path, value) in tensors {
                files[path] = shard
                packed[path] = value
            }
        }
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        try JSONEncoder().encode(["weight_map": files]).write(to: index)
        json["omlx_deepseek_v41"] = ["version": 1, "quantized_modules": layout]
        let config = try JSONDecoder().decode(
            DeepseekV41Configuration.self, from: JSONSerialization.data(withJSONObject: json))
        let model = try DeepseekV41Model(config, streamingExpertsAt: directory, expertCacheBytes: 0)
        XCTAssertTrue(
            model.excludedCheckpointNamespaces.contains("language_model.layers.0.ffn.experts"))
        XCTAssertFalse(model.parameters().flattened().contains { $0.0.contains(".mlp.experts.") })
        XCTAssertThrowsError(
            try model.loadCheckpointSidecars(directory: directory.deletingLastPathComponent()))
        let filtered = try model.prepareCheckpoint(.init(weights: packed))
        XCTAssertTrue(filtered.weights.isEmpty)

        // Exercise strict loading, including the optional resident module and the
        // quantization descriptors excluded alongside the file-backed tensors.
        let dense = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: dense, url: directory.appendingPathComponent("dense.safetensors"))
        for key in dense.keys { files[key] = "dense.safetensors" }
        try JSONEncoder().encode(["weight_map": files]).write(to: index)
        let resident = DeepseekV41Model(config)
        try loadWeights(modelDirectory: directory, model: model)
        try loadWeights(modelDirectory: directory, model: resident)
        let tokens = MLXArray([Int32(5), 10, 35, 2]).reshaped(1, -1)
        XCTAssertNil(resident.streamedExpertLookups)
        XCTAssertEqual(model.streamedExpertLookups?.misses, 0)
        let logits = model(tokens, cache: nil)
        let reference = resident(tokens, cache: nil)
        XCTAssertGreaterThan(try XCTUnwrap(model.streamedExpertLookups?.misses), 0)
        XCTAssertLessThan(abs(logits - reference).max().item(Float.self), 0.001)
        try checkStreamedVerification(model)

        let rows = MLXArray(0 ..< 64).asType(.bfloat16) / 128
        let x =
            (tiled(rows.reshaped(1, 64), repetitions: [35, 1])
            + MLXArray(0 ..< 35).reshaped(35, 1).asType(.bfloat16) / 64).asType(.bfloat16)
        let ids = MLXArray((0 ..< 70).map { Int32(($0 * 5 + 3) % expertCount) }, [35, 2])
        let scores = tiled(MLXArray([Float(0.37), 0.63]).reshaped(1, 2), repetitions: [35, 1])
        func project(_ input: MLXArray, _ name: String) throws -> MLXArray {
            let key = "language_model.layers.0.ffn.experts." + name
            return MLX.gatherQuantizedMM(
                input, try XCTUnwrap(packed[key + ".weight"]),
                scales: try XCTUnwrap(packed[key + ".scales"]),
                biases: try XCTUnwrap(packed[key + ".biases"]), rhsIndices: ids, transpose: true,
                groupSize: 64, bits: try XCTUnwrap(config.omlx?.quantizedModules[key]?.bits))
        }
        let input = MLX.expandedDimensions(x, axes: [-2, -3])
        let hidden = try clampedSwiGLU(project(input, "w1"), project(input, "w3"), limit: 1)
        let weighted = deepseekV41RoundFP8(
            (hidden * scores[.ellipsis, .newAxis, .newAxis]).asType(x.dtype))
        let expected = try project(weighted, "w2").squeezed(axis: -2).asType(.float32).sum(axis: -2)
        XCTAssertGreaterThan(abs(expected).max().item(Float.self), 0)
        for budget in [0, rowBytes, rowBytes * expertCount] {
            let experts = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: budget)[0]
            // A later miss may evict the first batch before its lazy graph runs.
            let pending = experts(x[..<1], ids[..<1], scores[..<1])
            let other = experts(x[1 ..< 2], ids[1 ..< 2], scores[1 ..< 2])
            XCTAssertEqual(experts.statistics.misses, 4)
            XCTAssertLessThan(abs(expected[..<1] - pending).max().item(Float.self), 0.001)
            XCTAssertLessThan(abs(expected[1 ..< 2] - other).max().item(Float.self), 0.001)
            let repeated = experts(x[1 ..< 2], ids[1 ..< 2], scores[1 ..< 2])
            XCTAssertLessThan(abs(other - repeated).max().item(Float.self), 0.001)
            XCTAssertEqual(experts.statistics.hits, min(2, budget / rowBytes))
            for count in [1, 35, 1] {
                let actual = experts(x[..<count], ids[..<count], scores[..<count])
                XCTAssertEqual(actual.shape, [count, 64])
                XCTAssertLessThan(abs(expected[..<count] - actual).max().item(Float.self), 0.001)
            }
        }
        var optimized = DeepseekV41Model.ExpertOptions.slots
        optimized.leanDecode = true
        optimized.overlapShared = true
        optimized.shareEngramInputs = true
        optimized.seedPrompt = true
        let seeded = try DeepseekV41StreamedExperts.load(
            config, directory: directory, cacheBytes: 4 * rowBytes, options: optimized)[0]
        let unsigned = ids.asType(.uint32)
        let scan = seeded(x, unsigned, scores)
        XCTAssertLessThan(abs(scan - expected).max().item(Float.self), 0.001)
        XCTAssertEqual(seeded.statistics.cached, 4)
        XCTAssertEqual(seeded.counters[2], 4)
        let firstInput = x[..<1]
        let firstIDs = unsigned[..<1]
        let held = (0 ..< 12).map { _ in seeded(firstInput, firstIDs, scores[..<1]) }
        XCTAssertEqual(seeded.counters[0], 12)
        XCTAssertLessThan(seeded.counters[1], 12)
        let replace = seeded(x[4 ..< 6], unsigned[4 ..< 6], scores[4 ..< 6], batchRows: 2)
        XCTAssertLessThan(abs(replace - expected[4 ..< 6]).max().item(Float.self), 0.001)
        for output in held {
            XCTAssertLessThan(abs(output - expected[..<1]).max().item(Float.self), 0.001)
        }
        seeded.adjustCache(to: .critical)
        XCTAssertEqual(seeded.statistics.cached, 0)
        seeded.adjustCache(to: .normal)
        eval(seeded(x, unsigned, scores))
        XCTAssertEqual(seeded.counters[2], 8)

        var options = DeepseekV41Model.ExpertOptions()
        options.persistent = true
        #if os(macOS)
        let readers = [(false, false), (true, false), (false, true)]
        #else
        let readers = [(false, false), (false, true)]
        #endif
        for (mapped, uncached) in readers {
            options.uncached = uncached
            // A cold bank smaller than one route union should still fill every slot.
            // The last two cases cover 16 packed overflow rows and 17 transient rows.
            for (rows, slots) in [(1, 1), (2, 2), (2, 3), (10, 4), (10, 3)] {
                let partial = try DeepseekV41StreamedExperts.load(
                    config, directory: directory, cacheBytes: slots * rowBytes, prefill: .fast,
                    mapped: mapped, options: options)[0]
                func step(_ start: Int) -> MLXArray {
                    let range = start ..< start + rows
                    return partial(x[range], ids[range], scores[range], batchRows: rows)
                }
                let first = step(0)
                XCTAssertEqual(partial.statistics.cached, slots)
                XCTAssertEqual(partial.statistics.hits, 0)
                XCTAssertEqual(partial.statistics.misses, 2 * rows)
                let again = step(0)
                XCTAssertEqual(partial.statistics.hits, slots)
                XCTAssertEqual(partial.statistics.misses, 4 * rows - slots)
                let replaced = step(rows)
                XCTAssertEqual(partial.statistics.hits, slots)
                if rows == 2 {
                    // The hits come after the misses in router order.
                    let overlap = step(1)
                    XCTAssertEqual(partial.statistics.hits, slots + 2)
                    XCTAssertLessThan(
                        abs(overlap - expected[1 ..< 3]).max().item(Float.self), 0.001)
                }
                partial.adjustCache(to: .critical)
                XCTAssertEqual(partial.statistics.cached, 0)
                XCTAssertLessThan(abs(first - expected[..<rows]).max().item(Float.self), 0.001)
                XCTAssertLessThan(abs(again - first).max().item(Float.self), 0.001)
                XCTAssertLessThan(
                    abs(replaced - expected[rows ..< 2 * rows]).max().item(Float.self), 0.001)
            }
            let bank = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: 4 * rowBytes, prefill: .fast,
                mapped: mapped, options: options)[0]
            func two(_ start: Int) -> MLXArray {
                let range = start ..< start + 2
                return bank(x[range], ids[range], scores[range], batchRows: 2)
            }
            let pending = two(0)
            XCTAssertEqual(bank.statistics.cached, 4)
            let repeated = two(0)
            XCTAssertEqual(bank.statistics.hits, 4)
            let replaced = two(2)
            XCTAssertLessThan(abs(pending - expected[..<2]).max().item(Float.self), 0.001)
            XCTAssertLessThan(abs(repeated - pending).max().item(Float.self), 0.001)
            XCTAssertLessThan(abs(replaced - expected[2 ..< 4]).max().item(Float.self), 0.001)
            // A prompt reads mixed resident and transient rows without polluting the bank.
            let scan = bank(x, ids, scores)
            XCTAssertLessThan(abs(scan - expected).max().item(Float.self), 0.001)
            let before = bank.statistics.hits
            let lazy = two(2)
            XCTAssertEqual(bank.statistics.hits - before, 4)
            bank.adjustCache(to: .warning)
            XCTAssertEqual(bank.statistics.cached, 2)
            let overflow = two(0)
            XCTAssertEqual(bank.statistics.cached, 2)
            XCTAssertLessThan(abs(overflow - pending).max().item(Float.self), 0.001)
            let once = bank(x[..<1], ids[..<1], scores[..<1])
            XCTAssertEqual(bank.statistics.cached, 2)
            bank.adjustCache(to: .critical)
            XCTAssertEqual(bank.statistics.cached, 0)
            XCTAssertLessThan(abs(once - expected[..<1]).max().item(Float.self), 0.001)
            bank.adjustCache(to: .normal)
            _ = two(0)
            XCTAssertEqual(bank.statistics.cached, 4)
            XCTAssertLessThan(abs(lazy - replaced).max().item(Float.self), 0.001)
        }

        var sampled = DeepseekV41Model.ExpertOptions()
        sampled.adaptive = true
        for persistent in [false, true] {
            sampled.persistent = persistent
            let reader = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: 4 * rowBytes,
                prefill: .fast, options: sampled)[0]
            eval(reader(x, ids, scores))
            XCTAssertEqual(reader.statistics.cached, 0)
            reader.adjustCache(to: .critical)
            eval(reader(x[..<2], ids[..<2], scores[..<2], batchRows: 2))
            XCTAssertEqual(reader.slotLimit, 4)
            XCTAssertEqual(reader.statistics.cached, 0)
            reader.adjustCache(to: .normal)
            eval(reader(x[..<2], ids[..<2], scores[..<2], batchRows: 2))
            XCTAssertEqual(reader.statistics.cached, 4)
        }

        // Make 0 and 1 the oldest, most frequent pair. A cold pair must
        // evict 2 and 3 before them in either storage layout.
        for persistent in [false, true] {
            var policy = DeepseekV41Model.ExpertOptions()
            policy.persistent = persistent
            policy.frequency = true
            let reader = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: 4 * rowBytes, options: policy)[0]
            func request(_ start: Int) {
                let routes = MLXArray([Int32(start), Int32(start + 1)], [1, 2])
                eval(reader(x[..<1], routes, scores[..<1]))
            }
            // 34 routes cross the serial grouping threshold. The single
            // request below cannot qualify for protection on its own.
            let repeatedIDs = MLXArray((0 ..< 34).map { Int32($0 % 2) }, [17, 2])
            for _ in 0 ..< 3 {
                eval(reader(x[..<17], repeatedIDs, scores[..<17], batchRows: 17))
            }
            request(0)
            request(2)
            request(4)
            let before = reader.statistics.hits
            request(0)
            XCTAssertEqual(reader.statistics.hits - before, 2)
            XCTAssertEqual(reader.statistics.cached, 4)
            if persistent {
                // A union too large for the bank can borrow transient rows while
                // keeping previously protected experts for the next step.
                let cold = MLXArray(6 ..< 12).asType(.int32).reshaped(3, 2)
                eval(reader(x[..<3], cold, scores[..<3], batchRows: 3))
                let after = reader.statistics.hits
                request(0)
                XCTAssertEqual(reader.statistics.hits - after, 2)
            }
        }

        // Batched decode steps and short blocks that check drafts also fill the slots.
        // Seventeen rows of two routes cross the serial grouping threshold.
        for (rows, batch) in [(17, 17), (6, 1)] {
            let reader = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: 64 * rowBytes, options: .slots)[0]
            func step() -> MLXArray {
                reader(x[..<rows], ids[..<rows], scores[..<rows], batchRows: batch)
            }
            let first = step()
            XCTAssertEqual(reader.statistics.cached, 2 * rows)
            let second = step()
            XCTAssertEqual(reader.statistics.hits, 2 * rows)
            XCTAssertLessThan(abs(first - expected[..<rows]).max().item(Float.self), 0.001)
            XCTAssertLessThan(abs(second - expected[..<rows]).max().item(Float.self), 0.001)
        }

        // A warning halves eight slots. Without heat the four newest experts
        // survive. With heat the oldest pair is hot and displaces 4 and 5.
        for (persistent, frequency) in [
            (false, false), (false, true), (true, false), (true, true),
        ] {
            var policy = DeepseekV41Model.ExpertOptions()
            policy.persistent = persistent
            policy.frequency = frequency
            let reader = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: 8 * rowBytes, options: policy)[0]
            func hits(_ start: Int) -> Int {
                let before = reader.statistics.hits
                let routes = MLXArray([Int32(start), Int32(start + 1)], [1, 2])
                eval(reader(x[..<1], routes, scores[..<1]))
                return reader.statistics.hits - before
            }
            for start in [0, 0, 0, 2, 4, 6] { _ = hits(start) }
            XCTAssertEqual(reader.statistics.cached, 8)
            reader.adjustCache(to: .warning)
            XCTAssertEqual(reader.statistics.cached, 4)
            XCTAssertEqual(hits(6), 2)
            XCTAssertEqual(hits(frequency ? 0 : 4), 2)
            // Room returned after the warning keeps the survivors.
            reader.adjustCache(to: .normal)
            XCTAssertEqual(hits(6), 2)
            XCTAssertEqual(hits(frequency ? 0 : 4), 2)
            XCTAssertEqual(hits(2), 0)
            XCTAssertEqual(reader.statistics.cached, 6)
            reader.adjustCache(to: .critical)
            XCTAssertEqual(reader.statistics.cached, 0)
        }

        // Two decode rows share four slots. A warning keeps only the hotter row.
        let adaptive = try DeepseekV41StreamedExperts.load(
            config, directory: directory, cacheBytes: 4 * rowBytes, prefill: .fast)[0]
        let inFlight = adaptive(x[..<2], ids[..<2], scores[..<2])
        XCTAssertEqual(adaptive.statistics.cached, 4)
        adaptive.adjustCache(to: .warning)
        XCTAssertEqual(adaptive.statistics.cached, 2)
        eval(adaptive(x[1 ..< 2], ids[1 ..< 2], scores[1 ..< 2]))
        XCTAssertEqual(adaptive.statistics.hits, 2)
        adaptive.adjustCache(to: .critical)
        XCTAssertEqual(adaptive.statistics.cached, 0)
        XCTAssertLessThan(abs(inFlight - expected[..<2]).max().item(Float.self), 0.001)
        eval(adaptive(x[..<1], ids[..<1], scores[..<1]))
        XCTAssertEqual(adaptive.statistics.cached, 0)
        adaptive.adjustCache(to: .normal)
        XCTAssertEqual(adaptive.statistics.cached, 0)
        eval(adaptive(x[..<2], ids[..<2], scores[..<2]))
        XCTAssertEqual(adaptive.statistics.cached, 4)

        // A long scan can borrow hot experts without displacing them.
        eval(
            adaptive(
                tiled(x, repetitions: [4, 1]), tiled(ids, repetitions: [4, 1]),
                tiled(scores, repetitions: [4, 1])))
        let misses = adaptive.statistics.misses
        eval(adaptive(x[..<2], ids[..<2], scores[..<2]))
        XCTAssertEqual(adaptive.statistics.misses, misses)

        // Exercise the public streaming initializer with the same tiny checkpoint.
        // A full prompt crosses the batch threshold and decode reuses its KV cache.
        let tiledModel = try DeepseekV41Model(
            config, streamingExpertsAt: directory, expertCacheBytes: rowBytes, prefill: .tiled)
        try loadWeights(modelDirectory: directory, model: tiledModel)
        func greedy(_ model: DeepseekV41Model) throws -> [Int] {
            model.train(false)
            let prompt = MLXArray((0 ..< 137).map { Int32(($0 * 17 + 5) % 128) })
            let parameters = GenerateParameters(
                maxTokens: 8, temperature: 0, prefill: .init(stepSize: 256))
            var iterator = try TokenIterator(
                input: LMInput(tokens: prompt), model: model,
                cache: model.newCache(parameters: nil), parameters: parameters)
            defer { iterator.synchronizeGeneration() }
            var ids = [Int]()
            while let id = iterator.next() { ids.append(id) }
            return ids
        }
        let serialIDs = try greedy(model)
        XCTAssertEqual(serialIDs.count, 8)
        XCTAssertEqual(try greedy(tiledModel), serialIDs)
        let fastBank = try DeepseekV41Model(
            config, streamingExpertsAt: directory, expertCacheBytes: 4 * rowBytes, prefill: .tiled,
            mapExpertPages: false, options: optimized)
        try loadWeights(modelDirectory: directory, model: fastBank)
        XCTAssertEqual(try greedy(fastBank), serialIDs)
        XCTAssertEqual(try greedy(fastBank), serialIDs)

        #if os(macOS)
        // Page windows must outlive the reader and remain valid after cache eviction.
        func mappedOutput(_ routes: MLXArray) throws -> MLXArray {
            let pages = try DeepseekV41StreamedExperts.load(
                config, directory: directory, cacheBytes: 4 * rowBytes, prefill: .fast, mapped: true
            )[0]
            let pending = pages(x[..<2], routes, scores[..<2])
            pages.adjustCache(to: .critical)
            XCTAssertEqual(pages.statistics.cached, 0)
            return pending
        }
        let pendingPages = try mappedOutput(ids[..<2])
        XCTAssertLessThan(abs(pendingPages - expected[..<2]).max().item(Float.self), 0.001)
        let duplicate = MLXArray.zeros([2, 2], dtype: .int32)
        let single = try mappedOutput(duplicate)
        let original = try DeepseekV41StreamedExperts.load(
            config, directory: directory, cacheBytes: 0)[0]
        let copied = original(x[..<2], duplicate, scores[..<2])
        XCTAssertLessThan(abs(single - copied).max().item(Float.self), 0.001)
        let mappedModel = try DeepseekV41Model(
            config, streamingExpertsAt: directory, expertCacheBytes: 0,
            prefill: .tiled, mapExpertPages: true)
        try loadWeights(modelDirectory: directory, model: mappedModel)
        XCTAssertEqual(try greedy(mappedModel), serialIDs)
        for mapped in [false, true] {
            let bank = try DeepseekV41Model(
                config, streamingExpertsAt: directory, expertCacheBytes: 4 * rowBytes,
                prefill: .tiled,
                mapExpertPages: mapped, options: options)
            try loadWeights(modelDirectory: directory, model: bank)
            XCTAssertEqual(try greedy(bank), serialIDs)
        }
        #endif

        // Repeated routes make the sorted quantized matrix kernel eligible.
        let grouped = try DeepseekV41StreamedExperts.load(
            config, directory: directory, cacheBytes: rowBytes, prefill: .fast)[0]
        let repeats = 5
        let actual = grouped(
            tiled(x, repetitions: [repeats, 1]), tiled(ids, repetitions: [repeats, 1]),
            tiled(scores, repetitions: [repeats, 1]))
        let referenceRows = tiled(expected, repetitions: [repeats, 1])
        XCTAssertLessThan(abs(referenceRows - actual).max().item(Float.self), 0.001)
        XCTAssertEqual(grouped.statistics.misses, expertCount)

        // A valid affine descriptor cannot reinterpret a differently packed shard.
        layout["language_model.layers.0.ffn.experts.w1"] = [
            "bits": bits[0] == 2 ? 3 : 2, "mode": "affine", "group_size": 64,
        ]
        json["omlx_deepseek_v41"] = ["version": 1, "quantized_modules": layout]
        let mismatched = try JSONDecoder().decode(
            DeepseekV41Configuration.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertThrowsError(
            try DeepseekV41Model(mismatched, streamingExpertsAt: directory, expertCacheBytes: 0))
        try JSONEncoder().encode(["weight_map": ["invalid": "missing"]]).write(to: index)
        XCTAssertThrowsError(
            try DeepseekV41Model(config, streamingExpertsAt: directory, expertCacheBytes: 0))
    }

    func testBlockScaleIsAnExactPowerOfTwo() {
        for limit: Float in [6, 448] {
            // Each scale covers its limit exactly and the next float needs twice as much.
            let scales = (-100 ... 100).map { Float(sign: .plus, exponent: $0, significand: 1) }
            let peaks = scales.map { $0 * limit }
            XCTAssertEqual(
                deepseekV41BlockScale(MLXArray(peaks), limit: limit).asArray(Float.self), scales)
            XCTAssertEqual(
                deepseekV41BlockScale(MLXArray(peaks.map(\.nextUp)), limit: limit)
                    .asArray(Float.self), scales.map { $0 * 2 })
        }
        // Ties go to the even multiple at every block scale: 17 and 19 steps of 1/16.
        for exponent in -12 ... 12 {
            let unit = Float(sign: .plus, exponent: exponent, significand: 1)
            var row = Array(repeating: Float(0), count: 32)
            row[0] = 1.0625 * unit
            row[1] = -1.1875 * unit
            row[2] = 1.5 * unit
            let rounded = deepseekV41RoundFP8(MLXArray(row, [1, 32])).asArray(Float.self)
            XCTAssertEqual(Array(rounded[..<3]), [unit, -1.25 * unit, 1.5 * unit])
        }
    }

    func testMetalBlockRoundingAndExpertScores() throws {
        try XCTSkipUnless(DeepseekV41Metal.available)
        XCTAssertFalse(DeepseekV41Metal.canRound(MLXArray.zeros([8, 31], dtype: .bfloat16)))
        XCTAssertFalse(DeepseekV41Metal.canRound(MLXArray.zeros([8, 32])))
        try Device.withDefaultDevice(.cpu) {
            XCTAssertFalse(DeepseekV41Metal.canRound(MLXArray.zeros([8, 32], dtype: .bfloat16)))
        }
        // Halfway cases, subnormals and peaks straddling the E4M3 scale boundary.
        let peaks: [Float] = [0, 0.00001, 0.0001, 224, 446, 448, 450, 896, 900]
        let rows = peaks.flatMap { peak -> [Float] in
            var row: [Float] = [peak, -peak, 1.0625, -1.1875, 1.3125, -1.4375]
            row += (0 ..< 26).map { Float($0 - 13) / 1024 }
            return row
        }
        let x = MLXArray(rows, [peaks.count, 32]).asType(.bfloat16)
        XCTAssertEqual(
            DeepseekV41Metal.round(x).asArray(Float.self),
            deepseekV41RoundFP8(x).asArray(Float.self))

        MLXRandom.seed(1214)
        let gate = MLXRandom.uniform(low: -16, high: 16, [257, 1, 1, 64]).asType(.bfloat16)
        let up = MLXRandom.uniform(low: -16, high: 16, gate.shape).asType(.bfloat16)
        let scores = MLXRandom.uniform(low: 0, high: 1, [257, 1])
        for limit: Float in [0, 10] {
            let product = clampedSwiGLU(gate, up, limit: limit) * scores.reshaped(-1, 1, 1, 1)
            let expected = deepseekV41RoundFP8(product.asType(.bfloat16))
            let actual = DeepseekV41Metal.weighted(gate, up: up, scores: scores, limit: limit)
            XCTAssertEqual(abs(expected - actual).max().item(Float.self), 0)
        }
    }

    func testMetalReductionRestoresRouteOrder() throws {
        try XCTSkipUnless(DeepseekV41Metal.available)
        let count = 137 * 6
        let order = MLXArray((0 ..< count).map { Int32(($0 * 31) % count) })
        let rows = MLXRandom.uniform(low: -1, high: 1, [count, 1, 64]).asType(.bfloat16)
        let expected = rows.asType(.float32)[order].reshaped(137, 6, 64).sum(axis: -2)
        let actual = DeepseekV41Metal.sum(rows, inverse: order, k: 6)
        XCTAssertEqual(actual.dtype, .float32)
        XCTAssertEqual(abs(expected - actual).max().item(Float.self), 0)
    }

    func testSinkhornMatchesDifferentiablePath() throws {
        let connection = DeepseekV41HyperConnection(try configuration())
        let base = ((MLXArray(0 ..< 24) * 7) % 13).asType(.float32) / 4
        try connection.update(
            parameters: ModuleParameters.unflattened(["base": base]), verify: [.noUnusedKeys])
        let streams = MLXArray.ones([1, 257, 4, 64], dtype: .bfloat16)
        let expected = connection(streams).2
        connection.train(false)
        let actual = connection(streams).2
        XCTAssertLessThan(abs(expected - actual).max().item(Float.self), 1e-5)
        for axis in [-1, -2] {
            XCTAssertLessThan(abs(actual.sum(axis: axis) - 1).max().item(Float.self), 1e-4)
        }
    }

    func testMetalResidualMixingPreservesSerialRounding() throws {
        try XCTSkipUnless(DeepseekV41Metal.available)
        typealias HC = DeepseekV41HyperConnection
        MLXRandom.seed(1214)
        // Varying coefficients expose both fused multiply-add and moving the
        // injection inside the reduction, even after converting back to BF16.
        let streams = MLXRandom.uniform(low: -2, high: 2, [2, 257, 4, 512]).asType(.bfloat16)
        let pre = MLXRandom.uniform(low: 0, high: 1, [2, 257, 4])
        let comb = MLXRandom.uniform(low: 0, high: 1, [2, 257, 4, 4])
        let x = HC.collapse(streams, pre)
        XCTAssertEqual(
            abs(x - HC.collapse(streams, pre, prefill: .tiled)).max().item(Float.self), 0)
        let expected = HC.expand(x, streams, pre, comb)
        let actual = HC.expand(x, streams, pre, comb, prefill: .tiled)
        XCTAssertEqual(abs(expected - actual).max().item(Float.self), 0)
    }

    func testBatchedMetalResidualMixing() throws {
        try XCTSkipUnless(DeepseekV41Metal.available)
        typealias HC = DeepseekV41HyperConnection
        let streams = ((MLXArray(0 ..< 2 * 129 * 4 * 64) % 23) - 11)
            .reshaped(2, 129, 4, 64).asType(.bfloat16)
        let pre = tiled(
            MLXArray([Float(0.5), 1, 0, 0.25]).reshaped(1, 1, 4), repetitions: [2, 129, 1])
        let comb = ((MLXArray(0 ..< 2 * 129 * 16) % 7).asType(.float32) / 8)
            .reshaped(2, 129, 4, 4)
        let x = HC.collapse(streams, pre)
        let fused = HC.collapse(streams, pre, prefill: .fast)
        XCTAssertEqual(fused.dtype, .bfloat16)
        XCTAssertEqual(abs(fused - x).max().item(Float.self), 0)
        let expected = HC.expand(x, streams, pre, comb)
        let result = HC.expand(x, streams, pre, comb, prefill: .fast)
        XCTAssertEqual(result.dtype, .bfloat16)
        XCTAssertEqual(abs(result - expected).max().item(Float.self), 0)
    }

    func testHyperConnectionMixesFromSourceIntoDestination() {
        let streams = MLXArray([Float(1), 2, 3, 4]).reshaped(1, 1, 4, 1).asType(.bfloat16)
        let pre = MLXArray([Float(0), 1, 0, 0]).reshaped(1, 1, 4)
        let post = MLXArray([Float(0), 1, 2, 3]).reshaped(1, 1, 4)
        let comb = MLXArray([Float(0), 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0])
            .reshaped(1, 1, 4, 4)
        let x = DeepseekV41HyperConnection.collapse(streams, pre)
        let result = DeepseekV41HyperConnection.expand(x, streams, post, comb)
        let batched = DeepseekV41HyperConnection.expand(x, streams, post, comb, prefill: .fast)
        XCTAssertEqual(batched.asArray(Float.self), result.asArray(Float.self))
        XCTAssertEqual(result.dtype, .bfloat16)
        XCTAssertEqual(result.asArray(Float.self), [4, 3, 6, 9])
    }

    func testShardingRequiresWholeQuantizationGroups() throws {
        let moe = DeepseekV41MoE(try configuration())
        XCTAssertThrowsError(try moe.validateSharding(size: 3))
        try moe.validateSharding(size: 2)
        quantize(model: moe, groupSize: 64, bits: 4)
        XCTAssertThrowsError(try moe.validateSharding(size: 2)) {
            XCTAssertEqual(
                $0 as? ShardingError,
                .quantizationGroup(inputDimensions: 64, groupSize: 64, across: 2))
        }
        try moe.validateSharding(size: 1)
    }
}
