import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

final class DeepseekV41EngramTests: XCTestCase {
    private func configuration(released: Bool = false) throws -> DeepseekV41Configuration {
        let tables =
            released
            ? #""engram_layer_ids": [1,14], "engram_num_embeddings": [384006168,384016682]"#
            : #""engram_layer_ids": [1], "engram_num_embeddings": [112], "engram_vocab_size": 11, "engram_n_heads": 2, "engram_head_dim": 32"#
        let json = """
            {
              "vocab_size": 99092, "hidden_size": 2, "num_hidden_layers": \(released ? 15 : 2), "hc_mult": 2,
              "num_attention_heads": 1, "head_dim": 8, "q_lora_rank": 8, "qk_rope_head_dim": 4,
              "o_groups": 1, "o_lora_rank": 8, "moe_intermediate_size": 8, "n_routed_experts": 2,
              "num_experts_per_tok": 1, \(tables)
            }
            """
        return try JSONDecoder().decode(DeepseekV41Configuration.self, from: Data(json.utf8))
    }

    func testReleasedHashValuesAndBatchHistory() throws {
        let config = try configuration(released: true)
        let map = Array(0 ..< config.vocabSize)
        let tokens = MLXArray([1, 4] as [Int32], [2, 1])
        let history = MLXArray([2, 2, 2, 1, 2, 3] as [Int32], [2, 3])
        let first = try DeepseekV41Ngrams(config, layer: 1, tokenMap: map)
        let second = try DeepseekV41Ngrams(config, layer: 14, tokenMap: map)
        let a = first.indices(tokens: tokens, history: history)
        let b = second.indices(tokens: tokens, history: history)
        let input = DeepseekV41EngramInput(tokens: tokens, history: history)
        XCTAssertEqual(first.indices(tokens: tokens, history: history, input: input), a)
        XCTAssertEqual(second.indices(tokens: tokens, history: history, input: input), b)

        // NumPy reference for the first and last head of each order in both rows.
        let columns = [0, 7, 8, 15, 16, 23, 24, 31, 32, 39, 40, 47]
        XCTAssertEqual(
            columns.map { a[$0] },
            [
                12_185_977, 125_152_884, 134_579_136, 248_919_496, 263_874_986, 379_615_911,
                4_081_432, 121_139_797, 128_693_894, 248_972_548, 265_266_597, 375_533_094,
            ])
        XCTAssertEqual(
            columns.map { b[$0] },
            [
                10_505_031, 123_562_968, 135_926_974, 254_428_696, 261_208_473, 378_116_450,
                10_178_152, 120_253_998, 136_137_167, 243_019_269, 271_320_757, 374_645_366,
            ])
        let full = MLXArray([1, 2, 3, 4] as [Int32], [1, 4])
        let expected = first.indices(tokens: full, history: nil)
        XCTAssertEqual(expected.prefix(24), a.prefix(24))
        XCTAssertEqual(expected.suffix(24), a.suffix(24))
    }

    private func withCheckpoint(_ body: (DeepseekV41Configuration, URL) throws -> Void) throws {
        let config = try configuration()
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let names = ["weight", "scales", "biases"]
        let keys = names.map { "layers.1.engram.embed." + $0 }
        let files = names.map { $0 + ".safetensors" }
        let index = ["weight_map": Dictionary(uniqueKeysWithValues: zip(keys, files))]
        try JSONEncoder().encode(index).write(
            to: directory.appendingPathComponent("model.safetensors.index.json"))
        var map = Array(0 ..< config.vocabSize)
        map.swapAt(1, 5)
        try JSONEncoder().encode(map).write(
            to: directory.appendingPathComponent("engram_token_map.json"))

        // At the first position, compressed tokens 1 and 4 select rows 5 and 6.
        var packed = (0 ..< 112 * 4).map { UInt32(($0 / 4) % 16) }
        packed[5 * 4] = 1
        packed[6 * 4] = 3
        let arrays = [
            MLXArray(packed, [112, 4]), MLXArray.ones([112, 1]) * 0.5,
            MLXArray.ones([112, 1]) * 0.5,
        ]
        for i in names.indices {
            try MLX.save(
                arrays: [keys[i]: arrays[i]], url: directory.appendingPathComponent(files[i]))
        }
        try body(config, directory)
    }

    func testHistoryFollowsRaggedRowsAfterMergeAndReorder() throws {
        // Keep row-by-row and batched matmuls at the same precision.
        try Device.withDefaultDevice(.cpu) {
            MLXRandom.seed(41)
            try withCheckpoint { config, directory in
                let model = DeepseekV41Model(config)
                try model.loadCheckpointSidecars(directory: directory)
                let short = try model.newCache(parameters: nil)
                let long = try model.newCache(parameters: nil)
                _ = model(MLXArray([5] as [Int32], [1, 1]), cache: short)
                _ = model(MLXArray([6, 7, 8, 9] as [Int32], [1, 4]), cache: long)
                let batch = try zip(short, long).map { a, b in
                    try DeepseekV41BatchCache.merge([a, b])
                }
                for layer in batch { layer.filter(batchIndices: MLXArray([1, 0] as [Int32])) }
                let actual = model(MLXArray([10, 11] as [Int32], [2, 1]), cache: batch)
                let first = try XCTUnwrap(batch[0] as? DeepseekV41BatchCache)
                XCTAssertEqual(first.runs[0].history?.asArray(Int32.self), [8, 9, 10])
                XCTAssertEqual(first.runs[1].history?.asArray(Int32.self), [2, 5, 11])
                let expected = concatenated([
                    model(MLXArray([10] as [Int32], [1, 1]), cache: long),
                    model(MLXArray([11] as [Int32], [1, 1]), cache: short),
                ])
                XCTAssertLessThan(abs(actual - expected).max().item(Float.self), 1e-4)
            }
        }
    }

    func testImageBoundaryStopsHashesInCurrentAndPreviousChunks() throws {
        let config = try configuration()
        let grams = try DeepseekV41Ngrams(config, layer: 1, tokenMap: Array(0 ..< config.vocabSize))
        let text = MLXArray([Int32(3), 4]).reshaped(1, 2)
        let fresh = grams.indices(tokens: text, history: nil)
        let history = MLXArray([Int32(5), 6, -1]).reshaped(1, 3)
        XCTAssertEqual(grams.indices(tokens: text, history: history), fresh)
        let whole = grams.indices(tokens: concatenated([history, text], axis: 1), history: nil)
        XCTAssertEqual(Array(whole.suffix(fresh.count)), fresh)
    }

    func testByteLevelTokenMapPreservesExactByteFallbacks() throws {
        // Include a UTF-8 fragment, a leading BOM, and two mark-only tokens that
        // Swift considers canonically equivalent but the raw tokenizer keeps apart.
        let json = #"""
            {
              "model": {"vocab": {
                "ĠThe": 0, "THE": 1, "thÃ©": 2, "Ġ": 3, "ĊĠ": 4,
                "Ã": 5, "a": 6, "ï»¿using": 7, "using": 8, "ÙİÙĳ": 9, "ÙĳÙİ": 10
              }},
              "decoder": {"type": "ByteLevel"},
              "added_tokens": [{"id": 0, "content": "ĠThe"}, {"id": 11, "content": "<｜pad｜>"}]
            }
            """#
        let data = Data(json.utf8)
        let ids = try DeepseekV41EngramTokenMap.compressedIDs(from: data, count: 12)
        XCTAssertEqual(ids, [0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8])
        XCTAssertThrowsError(try DeepseekV41EngramTokenMap.compressedIDs(from: data, count: 13))
        XCTAssertThrowsError(try DeepseekV41EngramTokenMap.compressedIDs(from: data, count: 11))
    }

    func testExplicitTokenMapTakesPriorityAndInvalidTokenizerFailsClosed() throws {
        try withCheckpoint { _, directory in
            try Data("{}".utf8).write(to: directory.appendingPathComponent("tokenizer.json"))
            let map = try DeepseekV41EngramTokenMap.load(directory: directory, allowTokenizer: true)
            XCTAssertEqual(map[5], 1)
            try FileManager.default.removeItem(
                at: directory.appendingPathComponent("engram_token_map.json"))
            XCTAssertThrowsError(
                try DeepseekV41EngramTokenMap.load(directory: directory, allowTokenizer: false))
            XCTAssertThrowsError(
                try DeepseekV41EngramTokenMap.load(directory: directory, allowTokenizer: true))
        }
    }

    private func writeMXFP8Table(_ directory: URL, scaleType: String = "F8_E8M0") throws {
        let prefix = "language_model.layers.1.engram.embed."
        let shard = "engram.safetensors"
        let index = ["weight_map": [prefix + "weight": shard, prefix + "scales": shard]]
        try JSONEncoder().encode(index).write(
            to: directory.appendingPathComponent("model.safetensors.index.json"))
        var header = try JSONSerialization.data(withJSONObject: [
            prefix + "weight": [
                "dtype": "F8_E4M3", "shape": [112, 32], "data_offsets": [0, 3584],
            ],
            prefix + "scales": [
                "dtype": scaleType, "shape": [112, 1], "data_offsets": [3584, 3696],
            ],
        ])
        while !header.count.isMultiple(of: 8) { header.append(32) }
        var data = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        data.append(header)
        // E4M3 1.0 on rows 5 and 6, scaled by 2^0 and 2^1 respectively.
        var rows = Data(repeating: 0, count: 112 * 32)
        rows[5 * 32] = 0x38
        rows[6 * 32] = 0x38
        var scales = Data(repeating: 127, count: 112)
        scales[6] = 128
        data.append(rows)
        data.append(scales)
        try data.write(to: directory.appendingPathComponent(shard), options: .atomic)
    }

    func testMappedAffineRowsAndStreamGates() throws {
        try checkMappedRowsAndStreamGates(mxfp8: false)
    }

    func testMappedMXFP8RowsAndStreamGates() throws {
        try checkMappedRowsAndStreamGates(mxfp8: true)
    }

    private func checkMappedRowsAndStreamGates(mxfp8: Bool) throws {
        try withCheckpoint { config, directory in
            let layer = DeepseekV41Engram(config, layer: 1)
            let map = try DeepseekV41EngramTokenMap.load(
                directory: directory, allowTokenizer: false)
            if mxfp8 {
                try writeMXFP8Table(directory, scaleType: "F8_E4M3")
                XCTAssertThrowsError(try layer.load(directory: directory, tokenMap: map))
                try writeMXFP8Table(directory)
            }
            try layer.load(directory: directory, tokenMap: map)
            var projection = [Float](repeating: 0, count: 6 * 192)
            for i in 0 ..< 6 { projection[i * 192] = 1 }
            layer.wkv.update(parameters: .unflattened(["weight": MLXArray(projection, [6, 192])]))
            let x = MLXArray([1, 1, -1, -1, 1, 1, -1, -1] as [Float], [2, 1, 2, 2])
            let tokens = MLXArray([5, 4] as [Int32], [2, 1])
            let output = layer(x, tokens: tokens, history: nil).asArray(Float.self)
            let masked = layer(
                x, tokens: tokens, history: nil, imageMask: MLXArray([true, false]).reshaped(2, 1))
            XCTAssertEqual(masked[0].asArray(Float.self), x[0].asArray(Float.self))
            XCTAssertEqual(masked[1].asArray(Float.self), Array(output.suffix(4)))
            let gate: Float = 1 / (1 + exp(-sqrt(sqrt(Float(2)))))
            for i in 0 ..< 2 {
                let value = Float(i + 1)
                XCTAssertEqual(output[4 * i], 1 + gate * value, accuracy: 1e-5)
                XCTAssertEqual(output[4 * i + 2], -1 + (1 - gate) * value, accuracy: 1e-5)
            }

            // Repeat independent rows past the parallel gather threshold, with a partial block.
            let copies = 343
            let repeated = layer(
                tiled(x, repetitions: [copies, 1, 1, 1]),
                tokens: tiled(tokens, repetitions: [copies, 1]), history: nil)
            let expected = tiled(MLXArray(output, x.shape), repetitions: [copies, 1, 1, 1])
            XCTAssertLessThan(abs(repeated - expected).max().item(Float.self), 1e-5)

            // Fail at model load if a shard is truncated, before indexing a mapped row.
            let shard = mxfp8 ? "engram.safetensors" : "biases.safetensors"
            try Data([0]).write(to: directory.appendingPathComponent(shard), options: .atomic)
            XCTAssertThrowsError(try layer.load(directory: directory, tokenMap: map))
        }
    }
}
