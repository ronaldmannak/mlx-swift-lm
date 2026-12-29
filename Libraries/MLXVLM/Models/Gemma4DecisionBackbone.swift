import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Dense Gemma 4 decision checkpoints without shared KV layers or per-layer embeddings.
/// Each call is a complete block. Full-attention layers see the whole block and any
/// cached prefix. Sliding layers keep their ordinary causal window.
package final class Gemma4DecisionBackbone: Module {
    let model: Gemma4TextBackbone
    package var embedding: Embedding { model.embedTokens }

    package init(_ config: Gemma4TextConfiguration) {
        model = Gemma4TextBackbone(config)
        super.init()
        model.embedTokens.freeze()
    }

    package func makeCache() -> [KVCache] {
        model.layers.map { layer -> KVCache in
            if layer.layerType == "full_attention" { return KVCacheSimple() }
            return RotatingKVCache(maxSize: model.config.slidingWindow, keep: 0)
        }
    }

    package func hidden(_ tokens: MLXArray, cache: [KVCache]) throws -> MLXArray {
        let rows = model.embedTokens(tokens)
        var h = (rows * MLXArray(model.embedScale, dtype: .float32)).asType(rows.dtype)
        let slidingMask = createAttentionMask(
            h: h, cache: cache[model.firstSlidingCacheIdx], windowSize: model.config.slidingWindow)
        for (layer, layerCache) in zip(model.layers, cache) {
            try Task.checkCancellation()
            let mask: MLXFast.ScaledDotProductAttentionMaskMode =
                layer.layerType == "full_attention" ? .none : slidingMask
            h = layer(h, mask: mask, cache: layerCache).0
        }
        return model.norm(h)
    }
}
