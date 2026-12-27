import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

final class RippleDFlashTests: XCTestCase {
    // ricursiveAI/Ripple-65B-Preview-DFlash2@35609b3be3dd08a822b3ba1257c1ea5dd6f87632
    private let draft = """
        {
          "architectures":["DFlash2DraftModel"], "model_type":"qwen3", "dtype":"bfloat16",
          "attention_bias":false, "hidden_act":"silu", "tie_word_embeddings":false,
          "dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,
            "mask_token_id":100278,"selector_rank":256,"selector_top_k":32,
            "target_layer_ids":[1,20,39,58,77]},
          "draft_vocab_size":100352, "vocab_size":100352, "head_dim":128,
          "hidden_size":5120, "intermediate_size":40960, "is_causal":false,
          "layer_types":["sliding_attention","sliding_attention","sliding_attention",
            "sliding_attention","full_attention"],
          "max_position_embeddings":131072,"no_rope_layers":[4],"num_attention_heads":80,
          "num_hidden_layers":5,"num_key_value_heads":8,"num_target_layers":80,
          "rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},
          "rope_theta":10000.0,"sliding_window":4096
        }
        """

    private func decode(_ json: String) throws -> DFlash2Configuration {
        try JSONDecoder().decode(DFlash2Configuration.self, from: Data(json.utf8))
    }

    func testOnlyReleasedMixedDFlash2LayoutLoads() throws {
        let config = try decode(draft)
        XCTAssertTrue(config.isRipple)
        XCTAssertEqual(config.contextWindow(forLayer: 0), 4095)
        XCTAssertEqual(config.contextWindow(forLayer: 4), Int.max)
        XCTAssertFalse(config.attendsCausally(layer: 4))
        for (from, to) in [
            ("[4]", "[]"), ("[4]", "[3]"), ("bfloat16", "float16"), ("qwen3", "unknown"),
            ("\"selector_top_k\":32", "\"selector_top_k\":16"),
            ("\"conv_kernel_size\":4", "\"conv_kernel_size\":2"),
            ("1,20,39,58,77", "1,20,39,58,78"), ("100278", "100277"),
            ("\"is_causal\":false", "\"is_causal\":true"),
            ("\"rope_type\":\"default\"", "\"rope_type\":\"linear\""),
        ] {
            XCTAssertThrowsError(try decode(draft.replacingOccurrences(of: from, with: to)), from)
        }
    }

    private func rippleConfiguration() throws -> RicursiveConfiguration {
        let json = """
            {"model_type":"ricursive","hidden_size":5120,"intermediate_size":40960,
             "num_hidden_layers":80,"num_attention_heads":80,"use_valres":true,
             "ffn_clamp_threshold":20.0,"embed_scale":71.55417527999327}
            """
        return try JSONDecoder().decode(RicursiveConfiguration.self, from: Data(json.utf8))
    }

    func testInvalidCountsThrowBeforeInferringLayerTypesOrHeadWidth() {
        let heads = #"{"num_attention_heads":0}"#
        let layers = #"{"model_type":"ricursive","num_hidden_layers":-1}"#
        XCTAssertThrowsError(try decode(heads))
        XCTAssertThrowsError(try decode(layers))
        XCTAssertThrowsError(
            try JSONDecoder().decode(RicursiveConfiguration.self, from: Data(layers.utf8)))
    }

    func testScratchCacheRequiresIndependentUnallocatedLayers() throws {
        let target = try rippleConfiguration()
        var layers = (0 ..< target.hiddenLayers).map { _ in KVCacheSimple() }
        XCTAssertTrue(target.supportsRippleDFlashCache(layers))
        XCTAssertFalse(target.supportsRippleDFlashCache(Array(layers.dropLast())))
        layers[1] = layers[0]
        XCTAssertFalse(target.supportsRippleDFlashCache(layers))
        layers[1] = KVCacheSimple()
        for step in [0, -1, Int.max] {
            layers[1].step = step
            XCTAssertFalse(target.supportsRippleDFlashCache(layers))
        }
        layers[1].step = target.slidingWindow
        XCTAssertTrue(target.supportsRippleDFlashCache(layers))
        let row = MLXArray.zeros([1, 1, 1, 8])
        layers[1].state = [row, row]
        XCTAssertFalse(target.supportsRippleDFlashCache(layers))
        XCTAssertEqual(layers[1].trim(1), 1)
        XCTAssertEqual(layers[1].offset, 0)
        XCTAssertFalse(target.supportsRippleDFlashCache(layers))
    }

    func testColdGreedyBoundReservesTwoBlocks() throws {
        var target = try rippleConfiguration()
        let config = try decode(draft)
        func check(
            limit: Int? = 32, prompt: Int = 960, temperature: Float = 0, prefix: Int = 0,
            width: Int = 16
        ) throws {
            try target.validateRippleDFlash(
                config, input: LMInput(tokens: MLXArray.zeros([prompt], dtype: .int32)),
                prefilledPrefixTokens: prefix,
                parameters: GenerateParameters(maxTokens: limit, temperature: temperature),
                blockSize: width)
        }
        try check()
        XCTAssertThrowsError(try check(limit: nil))
        XCTAssertThrowsError(try check(limit: 0))
        XCTAssertThrowsError(try check(limit: Int.max))
        XCTAssertThrowsError(try check(prompt: 961))
        XCTAssertThrowsError(try check(temperature: 0.3))
        XCTAssertThrowsError(try check(prefix: 1))
        XCTAssertThrowsError(try check(width: 8))
        target.layerTypes[4] = "sliding_attention"
        XCTAssertThrowsError(try check())
    }

    func testFinalLayerOmitsRoPEForBlockAndContext() throws {
        try Device.withDefaultDevice(.cpu) {
            var config = try decode(draft)
            config.hiddenSize = 32
            config.headDim = 16
            config.attentionHeads = 2
            config.kvHeads = 1
            let rope = RoPE(dimensions: 16, traditional: false, base: 10000, scale: 1)
            let x = MLXArray.ones([1, 2, 32])
            let a = MLXArray([Int32(0)])
            let b = MLXArray([Int32(13)])
            for index in [0, 4] {
                let attention = DFlash2Attention(config, index: index)
                let first = attention.projectBlock(x, rope: rope, position: a)
                let second = attention.projectBlock(x, rope: rope, position: b)
                let context = attention.projectContext(x, rope: rope, position: b)
                XCTAssertEqual(
                    (first.queries - second.queries).abs().max().item(Float.self) == 0, index == 4)
                XCTAssertEqual(
                    (first.keys - context.keys).abs().max().item(Float.self) == 0, index == 4)
                XCTAssertEqual((second.keys - context.keys).abs().max().item(Float.self), 0)
            }
        }
    }

    func testFourTapConvolutionWithTwoTokenTail() {
        Device.withDefaultDevice(.cpu) {
            let conv = DFlash2DynamicConv(hiddenSize: 32, kernelSize: 4, groupSize: 16)
            let short = MLXArray.ones([1, 2, 32])
            let padded = concatenated([short, MLXArray.zeros(like: short)], axis: 1)
            let actual = conv.prepare(short)
            let expected = conv.prepare(padded)
            XCTAssertLessThan(
                (actual.convolved - expected.convolved[0..., ..<2]).abs().max().item(Float.self),
                1e-5)
            let finished = conv.finish(short, kernel: actual.kernel)
            let reference = conv.finish(padded, kernel: expected.kernel)
            XCTAssertLessThan((finished - reference[0..., ..<2]).abs().max().item(Float.self), 1e-5)
        }
    }
}
