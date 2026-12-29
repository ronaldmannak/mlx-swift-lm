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

    package func hidden(_ tokens: MLXArray, cache: [KVCache]? = nil, mask: MLXArray? = nil) throws
        -> MLXArray
    {
        var h = embedding(tokens)
        for (index, layer) in model.layers.enumerated() {
            try Task.checkCancellation()
            h = layer(h, attentionMask: mask, ssmMask: nil, cache: cache?[index], positionIds: nil)
        }
        return model.norm(h)
    }

    /// GLiDE 27B takes two half steps through each trained middle block.
    /// Each evaluation starts with fresh recurrent state.
    package func recurrentReadout(_ tokens: MLXArray, blocks: [ClosedRange<Int>]) throws -> MLXArray
    {
        func run(_ input: MLXArray, _ range: ClosedRange<Int>) throws -> MLXArray {
            var h = input
            for index in range {
                try Task.checkCancellation()
                h = model.layers[index](
                    h, attentionMask: nil, ssmMask: nil, cache: nil, positionIds: nil)
                if tokens.dim(1) > 2048 { eval(h) }
            }
            return h
        }
        var h = embedding(tokens)
        var i = 0
        while i < model.layers.count {
            if let block = blocks.first(where: { $0.lowerBound == i }) {
                for _ in 0 ..< 2 {
                    let next = try run(h, block)
                    let x = h.asType(.float32)
                    h = (x + 0.5 * (next.asType(.float32) - x)).asType(h.dtype)
                }
                i = block.upperBound + 1
            } else {
                h = try run(h, i ... i)
                i += 1
            }
        }
        return model.norm(h[0, -1].asType(.float32))
    }
}
