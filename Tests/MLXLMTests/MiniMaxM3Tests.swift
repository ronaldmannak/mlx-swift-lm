// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

@Suite("MiniMax M3 and M3.1 Flash")
struct MiniMaxTests {
    @Test func partitionsAreDisjointAndExhaustive() throws {
        let host = try MiniMaxM3Checkpoint.partition(rank: 0, count: 2)
        let peer = try MiniMaxM3Checkpoint.partition(rank: 1, count: 2)
        #expect(host == 0 ..< 64)
        #expect(peer == 64 ..< 128)
        #expect(throws: (any Error).self) { try MiniMaxM3Checkpoint.partition(rank: 2, count: 2) }
        #expect(throws: (any Error).self) { try MiniMaxM3Checkpoint.partition(rank: 0, count: 3) }
    }

    @Test(arguments: [64, 128])
    func cacheConsumesOnlyAdmittedRows(rows: Int) {
        let half = 57 * rows / 2
        for slots in [0, 1, half - 1, half, half + 1, half + rows / 2, rows * 57, Int.max] {
            let capacities = MiniMaxM3Checkpoint.capacities(slots: slots, rows: rows)
            #expect(capacities.count == 57)
            #expect(capacities.reduce(0, +) == min(slots, rows * 57))
            #expect(capacities.allSatisfy { (0 ... rows).contains($0) })
            #expect(capacities == capacities.sorted(by: >))
            if slots < half { #expect(capacities[0] - capacities[56] <= 1) }
            if slots >= half + rows / 2 { #expect(capacities[0] == rows) }
        }
    }

    @Test func placeholdersStayInMessageOrder() throws {
        let ids = try MiniMaxProcessor.expand(
            [1, 200026, 2, 200025, 3, 200025], images: [[10], [11, 12]], videos: [[20, 21]])
        #expect(ids == [1, 20, 21, 2, 10, 3, 11, 12])
        #expect(throws: (any Error).self) {
            try MiniMaxProcessor.expand([200025], images: [], videos: [])
        }
        #expect(throws: (any Error).self) {
            try MiniMaxProcessor.expand([], images: [], videos: [[1]])
        }
    }

    @Test func mergedPatchGeometry() throws {
        #expect(
            try MiniMaxProcessor.size(width: 4096, height: 4096, video: false)
                == CGSize(width: 672, height: 672))
        #expect(
            try MiniMaxProcessor.size(width: 1, height: 1, video: false)
                == CGSize(width: 56, height: 56))
        let size = try MiniMaxProcessor.size(width: 1920, height: 1080, video: true)
        #expect(Int(size.width).isMultiple(of: 28))
        #expect(Int(size.height).isMultiple(of: 28))
        #expect(size.width * size.height <= 602112)
        #expect(throws: (any Error).self) {
            try MiniMaxProcessor.size(width: 0, height: 1, video: true)
        }
    }
}

@Suite("MiniMax sparse attention")
struct MiniMaxAttentionTests {
    @Test func unequalRowsUsePromptRelativeBlocks() {
        Device.withDefaultDevice(.cpu) {
            // The index prefers later blocks, while uniform attention returns
            // the mean of the selected values. Row two has only five real keys.
            let n = 2051
            let q = MLXArray.zeros([2, 64, 2, 128])
            let k = MLXArray.zeros([2, 4, n, 128])
            let positions = MLXArray(0 ..< n).asType(.float32).reshaped(1, 1, n, 1)
            let v = broadcast(positions, to: k.shape)
            let iq = MLXArray.ones([2, 4, 2, 128])
            let ik = broadcast(positions, to: [2, 1, n, 128])
            let output = MiniMaxM3.sparseAttention(
                q, k, v, indexQ: iq, indexK: ik, padding: MLXArray([0, 2046]))
            #expect(output.shape == q.shape)
            let expected: [Float] = [1088.5, 1089, 2047.5, 2048]
            for head in [0, 16, 32, 63] {
                let actual = output[0..., head, 0..., 0].asArray(Float.self)
                #expect(zip(actual, expected).allSatisfy { abs($0 - $1) < 0.02 })
            }
        }
    }
}

@Suite("MiniMax expert routing")
struct MiniMaxRoutingTests {
    // Exercise the released decoder geometry without allocating its weights.
    static func configuration(packed: Bool = false) -> Data {
        let experts = [0, 0, 0] + Array(repeating: 1, count: 57)
        let sparse = packed ? experts : Array(repeating: 1, count: 60)
        let quantization =
            packed
            ? #"{"bits":4,"group_size":64}"#
            : #"{"bits":4,"group_size":16,"mode":"nvfp4"}"#
        return Data(
            """
            {
                "model_type":"minimax_m3_vl", "quantization":\(quantization),
                "image_token_index":200025, "video_token_index":200026, "eos_token_id":200020,
                "projector_hidden_act":"gelu", "vision_feature_layer":-1, "vision_feature_select_strategy":"full",
                "text_config":{
                    "hidden_size":6144,"num_hidden_layers":60,"vocab_size":200064,"num_attention_heads":64,
                    "num_key_value_heads":4,"head_dim":128,"rotary_dim":64,"rope_theta":10000000,"rms_norm_eps":1e-6,
                    "intermediate_size":3072,"dense_intermediate_size":12288,"shared_intermediate_size":3072,
                    "num_local_experts":128,"num_experts_per_tok":4,"n_shared_experts":1,"moe_layer_freq":\(experts),
                    "use_gemma_norm":true,"use_qk_norm":true,"attention_output_gate":false,"use_routing_bias":true,
                    "hidden_act":"swigluoai","swiglu_alpha":1.702,"swiglu_limit":7,"routed_scaling_factor":2,
                    "scoring_func":"sigmoid","qk_norm_type":"per_head","sparse_attention_config":{
                        "use_sparse_attention":true,"sparse_index_dim":128,"sparse_num_index_heads":4,
                        "sparse_topk_blocks":16,"sparse_block_size":128,"sparse_score_type":"max",
                        "sparse_init_block":0,"sparse_local_block":1,"sparse_attention_freq":\(sparse),
                        "sparse_disable_index_value":\(sparse)
                    }
                }
            }
            """.utf8)
    }

    private struct UnexpectedTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any Tokenizer {
            Issue.record("The factory must validate the checkpoint before loading the tokenizer")
            throw ModelFactoryError.invalidConfiguration("Unexpected tokenizer load")
        }
    }

    @Test(arguments: [false, true])
    func factoryValidatesMiniMaxWeights(packed: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.configuration(packed: packed).write(to: root.appending(path: "config.json"))
        do {
            _ = try await VLMModelFactory.shared.loadContainer(
                from: root, using: UnexpectedTokenizerLoader())
            Issue.record("Accepted a MiniMax checkpoint without weights")
        } catch ModelFactoryError.invalidConfiguration(let message) {
            #expect(message.contains("language_model.model.embed_tokens"))
        }
    }

    @Test func prefillRestoresRouteOrder() throws {
        let config = try MiniMaxM3Configuration.decode(Self.configuration())
        #expect(!MiniMaxWeights.sortRoutes(127 * 4, config: config))
        #expect(MiniMaxWeights.sortRoutes(128 * 4, config: config))
        Device.withDefaultDevice(.cpu) {
            var arrays = [String: MLXArray]()
            var formats = [String: MiniMaxM3Checkpoint.Quant]()
            let dense =
                MLXArray(0 ..< (4 * 64 * 64)).asType(.float32).reshaped(4, 64, 64)
                / Float(1_000_000)
            let (weight, scales, biases) = quantized(dense, groupSize: 64, bits: 4)
            for name in ["test.gate_proj", "test.up_proj", "test.down_proj"] {
                arrays[name + ".weight"] = weight
                arrays[name + ".scales"] = scales
                arrays[name + ".biases"] = biases
                formats[name] = .init(bits: 4, group: 64, mode: .affine)
            }
            let bank = MiniMaxWeights(arrays: arrays, formats: formats)
            // Only four distinct rows are staged. The joint pass crosses
            // the full-bank threshold and the individual passes stay below it.
            let x = MLXArray.arange(8192).asType(.float32).reshaped(2, 64, 64) / Float(8192)
            let pattern = [3, 0, 1, 2, 0, 1, 2, 3, 2, 3, 1, 0, 1, 3, 0, 2]
            let ids = MLXArray(Array(repeating: pattern, count: 32).flatMap { $0 }).asType(.uint32)
                .reshaped(2, 64, 4)
            let prefill = bank.experts(x, ids, prefix: "test", config: config)
            let separate = concatenated(
                (0 ..< 2).map { i in
                    bank.experts(
                        x[i ..< (i + 1)], ids[i ..< (i + 1)], prefix: "test", config: config)
                }, axis: 0)
            #expect(prefill.shape == [2, 64, 4, 64])
            #expect(abs(prefill - separate).max().item(Float.self) < 1e-5)
        }
    }
}

@Suite("MiniMax cache and media")
struct MiniMaxCacheTests {
    @Test func indexKeysFollowRowsThroughMergeFilterAndTrim() {
        Device.withDefaultDevice(.cpu) {
            func row(_ length: Int, _ base: Float) -> KVCacheSimple {
                let cache = KVCacheSimple()
                let keys = MLXArray.ones([1, 4, length, 128], dtype: .bfloat16)
                let index = (MLXArray.arange(128).asType(.float32) + base)
                    .asType(.bfloat16).reshaped(1, 1, 1, 128)
                let packed = MiniMaxM3.packKeys(
                    keys, index: broadcast(index, to: [1, 1, length, 128]))
                _ = cache.update(keys: packed, values: keys + 1)
                return cache
            }
            let batch = KVCacheSimple.merge([row(3, 0), row(1, 128)])
            let packed = batch.state[0]
            #expect(packed.shape == [2, 4, 3, 160])
            #expect(batch.state[1].shape == [2, 4, 3, 128])
            #expect((packed.nbytes + batch.state[1].nbytes) == 2 * 3 * 2304)
            let index = MiniMaxM3.indexKeys(packed)
            #expect(index[0, 0, 2].asArray(Int32.self) == Array(Int32(0) ..< 128))
            #expect(index[1, 0, 2].asArray(Int32.self) == Array(Int32(128) ..< 256))
            #expect(index[1, 0, ..<2].sum().item(Float.self) == 0)
            batch.filter(batchIndices: MLXArray([1]))
            let keys = MLXArray.zeros([1, 4, 1, 128], dtype: .bfloat16)
            let newIndex = MLXArray.ones([1, 1, 1, 128], dtype: .bfloat16)
            _ = batch.update(keys: MiniMaxM3.packKeys(keys, index: newIndex), values: keys)
            let prefix = batch.extract(0)
            #expect(prefix.trim(1) == 1)
            #expect(
                MiniMaxM3.indexKeys(prefix.state[0]).asArray(Int32.self)
                    == Array(Int32(128) ..< 256))
            #expect(prefix.state[1].min().item(Float.self) == 2)
        }
    }

    @Test func unpaddedBlocksMatchPaddedPath() {
        Device.withDefaultDevice(.cpu) {
            let n = 2177
            let q = MLXArray.zeros([1, 64, 2, 128])
            let k = MLXArray.zeros([1, 4, n, 128])
            let positions = MLXArray.arange(n).asType(.float32).reshaped(1, 1, n, 1)
            let v = broadcast(positions, to: k.shape)
            let iq = MLXArray([Float(1), -1, 1, -1]).reshaped(1, 4, 1, 1)
            let ik = broadcast(positions, to: [1, 1, n, 128])
            func attention(_ count: Int, _ padding: MLXArray?) -> MLXArray {
                MiniMaxM3.sparseAttention(
                    q[0..., 0..., (-count)...], k, v,
                    indexQ: broadcast(iq, to: [1, 4, count, 128]), indexK: ik, padding: padding)
            }
            let reference = attention(2, MLXArray([0]))
            let prefill = attention(2, nil)
            let decode = attention(1, nil)
            #expect(abs(prefill - reference).max().item(Float.self) < 0.01)
            #expect(abs(decode - reference[0..., 0..., 1...]).max().item(Float.self) < 0.01)
            // A negative index query prefers the first 15 blocks but must
            // retain the partial current block even when it scores last.
            let expected = (Float(1919 * 1920 / 2) + 2176) / 1921
            #expect(abs(decode[0, 16, 0, 0].item(Float.self) - expected) < 0.02)
        }
    }

    @Test(arguments: [false, true])
    func projectedMediaReachesEveryChunk(batchedTokens: Bool) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = MediaProbe()
            var iterator = BatchTokenIterator(model: model, prefill: .init(stepSize: 2))
            let prompt = [200025, 6, 7, 200026, 200026]
            let tokens = MLXArray(prompt.map(Int32.init))
            let input = LMInput(
                text: .init(tokens: batchedTokens ? tokens[.newAxis, 0...] : tokens),
                image: .init(pixels: MLXArray([Float(10)])),
                video: .init(pixels: MLXArray([Float(20), 30])))
            _ = iterator.insert(input: input, maxTokens: 1)
            for _ in 0 ..< 3 {
                let step = try iterator.next()
                let events = try #require(step)
                for case .failed(_, let error) in events { throw error }
            }
            iterator.synchronizeGeneration()
            #expect(model.encodes == 1)
            #expect(model.chunks == [[200025, 6], [7, 200026], [200026]])
            #expect(model.locations == [[0], [1], [0]])
            #expect(model.values == [10, 20, 30])
        }
    }

    private struct ChatTokenizer: Tokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            messages.map { ($0["role"] as? String) == "system" ? 1 : 2 }
        }
    }

    @Test(arguments: [false, true])
    func respectsMessageGenerator(override: Bool) async throws {
        try await Device.withDefaultDevice(.cpu) {
            var config = ResolvedModelConfiguration(directory: URL(fileURLWithPath: "/"))
            if override { config.messageGenerator = NoSystemMessageGenerator() }
            let tokenizer = ChatTokenizer()
            let context = VLMModelFactory.makeContext(
                configuration: config, model: MediaProbe(),
                baseProcessor: MiniMaxProcessor(tokenizer: tokenizer, vision: false),
                tokenizer: tokenizer)
            let input = try await context.processor.prepare(
                input: UserInput(chat: [.system("Instructions"), .user("Hello")]))
            #expect(input.text.tokens.asArray(Int32.self) == (override ? [2] : [1, 2]))
        }
    }

    @Test(arguments: [false, true])
    func preservesResolvedEOS(override: Bool) throws {
        let data = MiniMaxRoutingTests.configuration()
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let generation = try JSONDecoder().decode(
            GenerationConfigFile.self, from: Data(#"{"eos_token_id":[200021,200022]}"#.utf8))
        var original = ResolvedModelConfiguration(directory: URL(fileURLWithPath: "/"))
        original.eosTokenIds = [200020]
        let config = VLMModelFactory.applyingGenerationConfig(
            override ? generation : nil, to: original, baseConfig: base)
        let tokenizer = ChatTokenizer()
        let context = VLMModelFactory.makeContext(
            configuration: config, model: MediaProbe(),
            baseProcessor: MiniMaxProcessor(tokenizer: tokenizer, vision: false),
            tokenizer: tokenizer)
        let expected: Set<Int> = override ? [200021, 200022] : [200020]
        #expect(context.configuration.eosTokenIds == expected)
    }

    private final class MediaProbe: Module, BatchDecodableModel, MiniMaxMediaModel {
        var encodes = 0
        var chunks = [[Int]]()
        var locations = [[Int]]()
        var values = [Float]()
        let imagePlaceholderID = 200025
        let videoPlaceholderID: Int? = 200026
        let imagePositionWidth = 0
        let imageFeatureWidth = 1
        func shard(group: MLXDistributed.Group) throws {}
        func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [KVCacheSimple()] }
        func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
            encodes += 1
            let pixels = concatenated([input.image!.pixels, input.video!.pixels])
            return .init(features: pixels.reshaped(-1, 1), indices: [0, 3, 4], positions: nil)
        }
        func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
            -> MLXArray
        {
            chunks.append(tokens.asArray(Int32.self).map(Int.init))
            locations.append(input.indices)
            values += input.features.asArray(Float.self)
            let x = tokens.asType(.float32).reshaped(1, 1, -1, 1)
            _ = cache[0].update(keys: x, values: x)
            return MLXArray.zeros([1, 1, 2])
        }
        func prefillChunks(for prompt: LMInput.Text, prefill: PrefillParameters) -> [Range<Int>] {
            prefill.chunkRanges(total: prompt.tokens.size)
        }
        func prefillChunk(_ prompt: LMInput.Text, range: Range<Int>, cache: [KVCache]) {
            Issue.record("Media went through the text-only path")
        }
        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
            prefill: PrefillParameters
        ) throws -> PrepareResult {
            throw ModelFactoryError.invalidConfiguration("Expected projected prefill")
        }
        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            MLXArray.zeros([1, 1, 2])
        }
    }
}
