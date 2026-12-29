import MLX
import MLXLMCommon
import MLXNN

/// Text-only Qwen decisions. Full attention sees the entire current block.
/// The recurrent layers stay causal and may resume from a shared prefix.
package final class Qwen35DecisionBackbone: Module {
    let model: Qwen35Language.Model
    @ModuleInfo(key: "lm_head") package var readout: Embedding?
    package var embedding: Embedding { model.embedTokens }

    package init(_ config: Qwen35Configuration.TextConfiguration, rows: Int) {
        model = Qwen35Language.Model(config)
        if rows > 0 {
            _readout.wrappedValue = Embedding(embeddingCount: rows, dimensions: config.hiddenSize)
        }
        super.init()
        model.embedTokens.freeze()
        readout?.freeze()
    }

    package func makeCache() -> [KVCache] {
        model.layers.map { layer -> KVCache in
            if layer.isLinear { return MambaCache() }
            return KVCacheSimple()
        }
    }

    package func hidden(_ tokens: MLXArray, cache: [KVCache]? = nil) throws -> MLXArray {
        var h = embedding(tokens)
        for (index, layer) in model.layers.enumerated() {
            try Task.checkCancellation()
            h = layer(h, attentionMask: nil, ssmMask: nil, cache: cache?[index], positionIds: nil)
        }
        return model.norm(h)
    }
}
