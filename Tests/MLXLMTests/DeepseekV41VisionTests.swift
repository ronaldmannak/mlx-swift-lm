import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXVLM

final class DeepseekV41VisionTests: XCTestCase {
    private func configuration(_ json: String) throws -> DeepseekV41VisionConfiguration {
        try JSONDecoder().decode(DeepseekV41VisionConfiguration.self, from: Data(json.utf8))
    }

    private let flat = """
        {
            "image_token_id": 20, "hidden_size": 4, "num_attention_heads": 1,
            "vision_num_layers": 1, "vision_hidden_size": 16, "vision_num_heads": 2,
            "vision_intermediate_size": 12, "vision_patch_size": 1, "vision_downsample_ratio": 2
        }
        """

    func testFlatAndNestedVisionConfigurations() throws {
        let nested = """
            {
                "image_token_id": 20, "vision_config": {
                    "num_hidden_layers": 1, "hidden_size": 16, "num_attention_heads": 2,
                    "intermediate_size": 12, "patch_size": 1, "downsample_ratio": 2,
                    "max_image_tokens": 1024, "min_pixels": 295936, "max_wh_ratio": null,
                    "rope_theta": 10000
                }
            }
            """
        XCTAssertEqual(try configuration(flat), try configuration(nested))
        for invalid in [
            flat.replacingOccurrences(of: "16", with: "12"),
            flat.replacingOccurrences(
                of: #""vision_num_heads": 2"#, with: #""vision_num_heads": 0"#),
            flat.replacingOccurrences(
                of: #""vision_downsample_ratio": 2"#, with: #""vision_downsample_ratio": 0"#),
        ] {
            XCTAssertThrowsError(try configuration(invalid))
        }
    }

    func testEncoderAndPartiallyPaddedProjectionMatchMLXVLM() throws {
        try Device.withDefaultDevice(.cpu) {
            let config = try configuration(flat)
            let encoder = DeepseekV41VisionEncoder(config)
            let aligner = DeepseekV41Aligner(config, textHiddenSize: 4)
            for model: Module in [encoder, aligner] {
                var weights = [String: MLXArray]()
                for (name, tensor) in model.parameters().flattened() {
                    let values = (0 ..< tensor.size).map { i in
                        Float((i * 29 + (i / 7) * 11) % 67 - 33) / 128
                    }
                    let w = MLXArray(values).reshaped(tensor.shape)
                    weights[name] = name.contains("norm") ? w + 1 : w
                }
                try model.update(parameters: .unflattened(weights), verify: [.all])
            }

            // MLX-VLM deepseek_v41.vision.ViT and Aligner on a 3 by 5 patch grid.
            let patches = MLXArray((0 ..< 45).map { Float(($0 * 13) % 31 - 15) / 16 })
                .reshaped(15, 3, 1, 1)
            let features = encoder(patches, height: 3, width: 5)
            let first: [Float] = [
                0.31443805, 1.28260207, 2.41307783, -0.81639111,
                0.11952552, -0.98736894, 0.24839754, -1.38173640,
                0.95781392, -0.58908027, 0.05277613, 1.22351301,
                1.33203304, -0.14837709, 0.22174577, 0.82296568,
            ]
            XCTAssertEqual(features.shape, [15, 16])
            XCTAssertLessThan(abs(features[0] - MLXArray(first)).max().item(Float.self), 1e-5)
            let projected = aligner(features, height: 3, width: 5)
            let expected: [Float] = [
                -0.09828494, -0.04818530, 0.06944546, -0.10025912,
                -0.03261384, 0.02903475, 0.14912662, -0.17138942,
                -0.06990197, -0.01146077, 0.10581522, -0.13221037,
                -0.09571540, -0.06599879, 0.10015459, -0.08047079,
                -0.11957611, -0.02659360, 0.21259716, -0.11256644,
                -0.15717125, -0.04807669, 0.11256669, -0.09799576,
            ]
            XCTAssertEqual(projected.shape, [6, 4])
            let diff = projected - MLXArray(expected).reshaped(6, 4)
            XCTAssertLessThan(abs(diff).max().item(Float.self), 1e-5)
        }
    }

    func testTwoBitLinearsKeepPatchEmbeddingAndOutputsInBF16() throws {
        let config = try configuration(
            """
            {
                "image_token_id": 20, "vision_num_layers": 1, "vision_hidden_size": 64,
                "vision_num_heads": 1, "vision_intermediate_size": 64, "vision_patch_size": 1,
                "vision_downsample_ratio": 3
            }
            """)
        let encoder = DeepseekV41VisionEncoder(config)
        let aligner = DeepseekV41Aligner(config, textHiddenSize: 64)
        for model: Module in [encoder, aligner] {
            model.apply { $0.asType(.bfloat16) }
            quantize(model: model, groupSize: 64, bits: 2, mode: .affine) { name, _ in
                name != "patch_embed.proj"
            }
        }
        let vision = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        let projection = Dictionary(uniqueKeysWithValues: aligner.parameters().flattened())
        XCTAssertEqual(vision["patch_embed.proj.weight"]?.dtype, .bfloat16)
        XCTAssertEqual(vision["blocks.0.attn.wqkv.weight"]?.shape, [192, 4])
        XCTAssertEqual(vision["blocks.0.mlp.w1.scales"]?.shape, [128, 1])
        XCTAssertEqual(projection["w1.weight"]?.shape, [64, 36])
        XCTAssertEqual(projection["w2.biases"]?.shape, [64, 1])
        let features = encoder(.ones([18, 3]), height: 3, width: 6)
        let output = aligner(features, height: 3, width: 6)
        XCTAssertEqual(output.shape, [2, 64])
        XCTAssertEqual(output.dtype, .bfloat16)
        XCTAssertTrue(output.asArray(Float.self).allSatisfy(\.isFinite))
    }
}
