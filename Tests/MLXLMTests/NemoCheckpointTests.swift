// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

struct NemoCheckpointTests {
    @Test func packedGDP() throws {
        let model = try NemoChonkTests.makeModel()
        let key = "language_model.model.layers.0.self_attn.w_decay_beta.weight"
        let marker = "language_model.model.embed_tokens.weight"
        let checkpoint = try model.prepareCheckpoint(
            .init(weights: [
                marker: MLXArray(0), key: MLXArray(0 ..< 8).reshaped(8, 1),
                "language_model.model.layers.0.attention_wide_residual.retention_logit":
                    MLXArray.zeros([3]),
            ]))
        let beta = try #require(checkpoint.weights["model.layers.0.linear_attn.beta_proj.weight"])
        #expect(beta.asArray(Int.self) == [2, 5, 3, 6, 4, 7])
        let retain = try #require(checkpoint.weights["model.layers.0.attn_conn.retain_weight"])
        #expect(retain.asArray(Float.self) == [0.95, 0.95, 0.95])
        #expect(throws: ModelFactoryError.self) {
            try model.prepareCheckpoint(
                .init(weights: [marker: MLXArray(0), key: MLXArray.zeros([7, 1])]))
        }
    }
}
