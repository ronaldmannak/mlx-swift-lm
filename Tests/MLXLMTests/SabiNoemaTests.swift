import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct SabiNoemaTests {
    static let config = """
        {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
        "hidden_size":64,"num_hidden_layers":64,"vocab_size":128,"intermediate_size":128,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
        "linear_value_head_dim":16,"linear_conv_kernel_dim":4,"full_attention_interval":4,
        "tie_word_embeddings":false},
        "loopres_config":{"num_loops":2,"max_loops":3,"state_policy":"A_FULL",
        "mixer_type":"loopres","loop_start":16,"loop_end":48,"lora_rank":0,
        "loopres_include_prelude":true,"loopres_exit_attn":true,"loopres_window":2,
        "loopres_query_rank":128,"loopres_num_heads":8,"loopres_granularity":"superblock"}}
        """

    static func model() throws -> SabiNoemaModel {
        let model = try #require(try makeQwenOrNoema(Data(config.utf8)) as? SabiNoemaModel)
        model.train(false)
        return model
    }

    @Test func dispatchAndSlots() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.config.utf8), modelType: "qwen3_5")
        try #require(model is SabiNoemaModel)
        #expect(model.toolCallFormat == .qwen35)
        #expect(model.reasoningConfig == QwenReasoningProtocol.qwen35)
        let cache = try model.newCache(parameters: nil)
        try #require(cache.count == 96)
        #expect(cache.filter { $0 is MambaCache }.count == 72)
        for i in 16 ..< 48 {
            #expect(
                ObjectIdentifier(cache[i] as AnyObject)
                    != ObjectIdentifier(cache[i + 32] as AnyObject))
        }
        #expect(throws: ModelFactoryError.self) {
            try model.prepareCheckpoint(ModelCheckpoint(weights: [:]))
        }
    }

    @Test func dispatchGuards() async throws {
        let plain = Self.config.replacingOccurrences(of: "loopres_config", with: "other")
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(plain.utf8), modelType: "qwen3_5")
        #expect(model is Qwen35Model)
        let invalid = Self.config.replacingOccurrences(of: "A_FULL", with: "shared")
        #expect(throws: ModelFactoryError.self) { try makeQwenOrNoema(Data(invalid.utf8)) }
    }

    @Test func exitRouter() throws {
        let router = NoemaRouter(width: 64, epsilon: 1e-6)
        let values = (0 ... 16).map { MLXArray.ones([2, 3, 64]) * Float($0) }
        let result = router.route(values, values.map(router.normalized), site: 8)
        #expect(result.shape == [2, 3, 64])
        #expect(abs(result - 8).max().item(Float.self) < 1e-5)
    }

    @Test func priorPassBiasIsIndexedByLag() throws {
        let router = NoemaRouter(width: 64, epsilon: 1e-6)
        let values = (0 ... 16).map { MLXArray.ones([1, 1, 64]) * Float($0) }
        router.bias[0..., 0..., 9] = MLXArray(Float(80))
        for site in 0 ... 8 {
            let bank = Array(values.prefix(9 + site))
            let route = router.route(bank, bank.map(router.normalized), site: site)
            #expect(abs(route - 1).max().item(Float.self) < 1e-5)
        }
    }

    @Test func sidecarRequiresExplicitSupport() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        let adapter = directory.appendingPathComponent("loopres_adapter")
        try FileManager.default.createDirectory(at: adapter, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: ModelFactoryError.self) { try rejectSeparateLoopResAdapter(in: directory) }
    }
}

extension SabiNoemaTests {
    @Test(arguments: [false, true]) func raggedBatchAndExtraction(packed: Bool) throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 11)) {
            try Self.model()
        }
        // Match the conversion's affine 4-bit backbone. The mixer remains FP32.
        if packed { quantize(model: model, groupSize: 32, bits: 4) }
        eval(model)
        let prompts: [[Int32]] = [[3, 17, 42, 8, 29, 51], [7, 18, 32]]
        let rows = try prompts.map { _ in try model.newCache(parameters: nil) }
        for (tokens, cache) in zip(prompts, rows) {
            eval(model(MLXArray(tokens).reshaped(1, -1), cache: cache))
        }
        let merged = try rows[0].indices.map { i in try mergeCaches(rows.map { $0[i] }) }
        let input = MLXArray([Int32(7), 9]).reshaped(2, 1)
        let batched = model(input, cache: merged)
        let solo = concatenated(
            rows.indices.map { i in
                model(input[i ..< i + 1], cache: rows[i])
            })
        func compare(_ actual: MLXArray, _ expected: MLXArray) {
            let scale = abs(expected).max().item(Float.self)
            // Switching from one row to two changes matmul kernels. The
            // unquantized fixture drifts up to 0.78% over the 96 visits.
            let tolerance: Float = packed ? 0.005 : 0.01
            #expect(abs(actual - expected).max().item(Float.self) < scale * tolerance)
            #expect(
                argMax(actual, axis: -1).asArray(Int32.self)
                    == argMax(expected, axis: -1).asArray(Int32.self))
        }
        compare(batched, solo)
        let resumed = merged.map { $0.extract(1) }
        let next = MLXArray([Int32(11)]).reshaped(1, 1)
        compare(model(next, cache: resumed), model(next, cache: rows[1]))
    }
}
