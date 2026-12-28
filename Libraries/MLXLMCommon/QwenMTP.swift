// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

package func draftMTPTokenBlock(
    targetEmbedTokens: Embedding,
    lmHead: Linear?,
    inputEmbedding: Embedding,
    lastToken: MLXArray,
    lastHidden: MLXArray,
    queryOffset: Int,
    blockSize: Int,
    sampler: any LogitSampler,
    cache: [KVCache],
    forward: (
        _ inputsEmbeds: MLXArray, _ hiddenStates: MLXArray, _ cache: [KVCache],
        _ positionOffset: Int
    ) -> MLXArray
) -> MLXArray {
    precondition(blockSize >= 2, "blockSize must be >= 2")

    var tok = lastToken.ndim == 1 ? lastToken.reshaped([lastToken.dim(0), 1]) : lastToken
    var hidden = lastHidden
    precondition(!cache.isEmpty, "Qwen MTP drafter cache must not be empty")
    var tokens: [MLXArray] = []
    tokens.reserveCapacity(blockSize - 1)

    for stepIndex in 0 ..< (blockSize - 1) {
        let mtpHidden = forward(
            inputEmbedding(tok),
            hidden,
            cache,
            queryOffset + stepIndex
        )
        hidden = mtpHidden

        let logits: MLXArray
        if let lmHead {
            logits = lmHead(mtpHidden)
        } else {
            logits = targetEmbedTokens.asLinear(mtpHidden)
        }

        let next = sampler.sample(logits: logits[0..., -1, 0...])
        tok = next.ndim == 1 ? next.reshaped([next.dim(0), 1]) : next
        tokens.append(tok)
    }

    return concatenated(tokens, axis: 1)
}

package func normalizedMTPTokenBatch(_ tokens: MLXArray) -> MLXArray {
    switch tokens.ndim {
    case 1:
        return tokens[.newAxis, 0...]
    default:
        return tokens
    }
}

package func normalizedMTPColumn(_ tokens: MLXArray) -> MLXArray {
    let tokens = normalizedMTPTokenBatch(tokens)
    return tokens.dim(-1) == 1 ? tokens : tokens[0..., (-1)...]
}

/// Only the final predictor layer can skip MLP rows. Its attention already wrote the full cache.
package func qwen35MTPSeedResidual(
    _ input: MLXArray, attention: MLXArray, gate: Linear, up: Linear, down: Linear
) -> MLXArray {
    let count = input.dim(1)
    guard count >= 128, input.dim(0) == 1, input.dtype == .bfloat16 || input.dtype == .float16,
        input.dtype == attention.dtype, input.dim(-1).isMultiple(of: 64),
        ProcessInfo.processInfo.environment["MLX_ENABLE_INT8_QMM"] == nil
    else { return input + attention }

    var narrowest = input.dim(-1)
    for projection in [gate, up, down] {
        guard type(of: projection) == QuantizedLinear.self,
            let affine = projection as? QuantizedLinear, affine.mode == .affine,
            [4, 6, 8].contains(affine.bits), affine.weight.dim(0).isMultiple(of: 64)
        else { return input + attention }
        narrowest = min(narrowest, affine.weight.dim(0))
    }

    // Above 128 full 64×64 output tiles, neither Metal NAX (256 threadgroups for
    // two splits) nor the 32×32 path (512 threadgroups) splits K on any projection.
    guard narrowest >= 64 else { return input + attention }
    let keep = (128 / (narrowest / 64) + 1) * 64
    let start = (count - keep) / 64 * 64
    guard start > 0 else { return input + attention }
    return input[0..., start..., 0...] + attention[0..., start..., 0...]
}

package func sampleMTPSeed(
    hidden: MLXArray,
    targetEmbedTokens: Embedding,
    lmHead: Linear?,
    sampler: any LogitSampler
) -> MLXArray {
    let logits = lmHead.map { $0(hidden) } ?? targetEmbedTokens.asLinear(hidden)
    let sampled = sampler.sample(logits: logits[0..., -1, 0...])
    return normalizedMTPColumn(sampled)
}
