// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN

// Scores a tree of drafted tokens with LFM3 in one pass. Every row sees the committed
// context, its ancestors and itself, so its logits are those of decoding its path alone.

/// Where each row of a tree sits. Row 0 is the anchor, and parents precede their children.
package struct LFM3TreeLayout {
    /// `[L]` int32 distance from the anchor.
    package var depths: MLXArray
    /// `[L, L]` bool: whether row `i` descends from row `j`, or is row `j`.
    package var ancestors: MLXArray
    /// `[L, K]` int32 rows each convolution window reads from the `K - 1` state rows
    /// followed by the `L` block rows, oldest first.
    package var windows: MLXArray

    package init(depths: MLXArray, ancestors: MLXArray, windows: MLXArray) {
        self.depths = depths
        self.ancestors = ancestors
        self.windows = windows
    }
}

/// The accepted rows of a tree. Both values may be lazy.
package struct LFM3TreePath {
    /// `[L]` int32: the accepted rows by depth, then any valid row index.
    package var rows: MLXArray
    /// `[1]` int32 count of accepted rows, the anchor included.
    package var kept: MLXArray

    package init(rows: MLXArray, kept: MLXArray) {
        self.rows = rows
        self.kept = kept
    }
}

/// One pass over a tree, before anything is committed.
package struct LFM3TreePass {
    /// `[1, L, hidden]` final normed hidden states.
    package var hidden: MLXArray
    /// `[1, L, layers * hidden]` captured layer outputs, in the requested order.
    package var features: MLXArray
    fileprivate var layout: LFM3TreeLayout
    fileprivate var layers: [LayerRows]

    fileprivate enum LayerRows {
        case attention(keys: MLXArray, values: MLXArray)
        /// `[K - 1 + L, hidden]` state rows and the pass's gated inputs.
        case convolution(inputs: MLXArray)
    }
}

/// LFM3's caches in a form that a lazily accepted tree can commit to.
///
/// The host knows where a pass starts by the time it commits that pass, but not how many
/// rows were accepted. Each commit therefore writes a full block of rows. The rows past
/// the accepted ones stay hidden until the next commit overwrites them.
package struct LFM3TreeState {
    private struct Attention {
        var keys: MLXArray
        var values: MLXArray
        /// Position of the first stored row. Only a sliding layer drops old rows.
        var base: Int
        let window: Int?

        /// The first position a query at `position` or later can see.
        func firstVisible(from position: Int) -> Int {
            window.map { Swift.max(0, position - $0 + 1) } ?? 0
        }

        /// Make room for rows up to `end`. Every later query is at `position` or after it.
        mutating func reserve(end: Int, position: Int) {
            guard end > base + keys.dim(2) else { return }
            let first = Swift.max(base, firstVisible(from: position))
            let kept = (first - base) ..< keys.dim(2)
            let room = Swift.max(end - base - keys.dim(2), 1024)
            func grown(_ array: MLXArray) -> MLXArray {
                let tail = MLXArray.zeros(
                    [array.dim(0), array.dim(1), room, array.dim(3)], dtype: array.dtype)
                return concatenated([array[.ellipsis, kept, 0...], tail], axis: 2)
            }
            keys = grown(keys)
            values = grown(values)
            base = first
        }

        mutating func write(keys newKeys: MLXArray, values newValues: MLXArray, at position: Int) {
            let rows = (position - base) ..< (position - base + newKeys.dim(2))
            keys[.ellipsis, rows, 0...] = newKeys
            values[.ellipsis, rows, 0...] = newValues
        }
    }

    private enum Layer {
        case attention(Attention)
        /// `[K - 1, hidden]` last gated inputs.
        case convolution(MLXArray)
    }

    private var layers: [Layer]

    /// Take over the contents of prefilled caches from `newCache(parameters:)`.
    package init(_ caches: [KVCache], model: LFM3ModelInner) throws {
        precondition(caches.count == model.layers.count, "LFM3 requires one cache per layer")
        let position = caches.map(\.offset).max() ?? 0
        let slidingWindow = model.args.slidingWindow
        layers = try zip(caches, model.layers).map { cache, layer in
            if layer.layerType == .slidingAttention, let cache = cache as? RotatingKVCache,
                cache.offset == position,
                let (keys, values) = cache.logicalView(tail: slidingWindow),
                keys.dim(2) >= Swift.min(position, slidingWindow)
            {
                return .attention(
                    .init(
                        keys: keys, values: values, base: position - keys.dim(2),
                        window: slidingWindow))
            }
            if layer.layerType == .fullAttention, let cache = cache as? KVCacheSimple,
                type(of: cache) == KVCacheSimple.self, cache.offset == position,
                let keys = cache.keys, let values = cache.values
            {
                return .attention(
                    .init(
                        keys: keys[.ellipsis, ..<position, 0...],
                        values: values[.ellipsis, ..<position, 0...], base: 0, window: nil))
            }
            if layer.layerType == .conv, let state = (cache as? ArraysCache)?[0] {
                return .convolution(state[0])
            }
            throw KVCacheError(message: "LFM3 tree decoding cannot use \(type(of: cache))")
        }
    }

    /// Commit the accepted rows of `pass`, whose anchor sat at `position`.
    package mutating func commit(_ pass: LFM3TreePass, path: LFM3TreePath, at position: Int) {
        // The state after the last accepted row is its window without the oldest input.
        let last = take(path.rows, path.kept - 1, axis: 0)
        let stateRows = take(pass.layout.windows, last, axis: 0)[0, 1...]
        for (index, rows) in pass.layers.enumerated() {
            switch (layers[index], rows) {
            case (.attention(var cache), .attention(let keys, let values)):
                cache.write(
                    keys: take(keys, path.rows, axis: 2),
                    values: take(values, path.rows, axis: 2), at: position)
                layers[index] = .attention(cache)
            case (.convolution, .convolution(let inputs)):
                layers[index] = .convolution(take(inputs, stateRows, axis: 0))
            default:
                preconditionFailure("The LFM3 tree pass does not match its state")
            }
        }
    }

    /// Score a tree without committing it.
    ///
    /// - Parameters:
    ///   - tokens: `[L]` token ids, the anchor first.
    ///   - position: `[1]` int32 position of the anchor; may be lazy.
    ///   - bounds: the positions the anchor can have. Rows from the upper bound on are free.
    ///   - capture: layers whose outputs to return.
    package mutating func score(
        _ tokens: MLXArray, layout: LFM3TreeLayout, position: MLXArray,
        bounds: ClosedRange<Int>, model: LFM3ModelInner, capture: [Int]
    ) -> LFM3TreePass {
        let count = tokens.dim(0)
        let positions = position + layout.depths
        // The block's own rows go right after every row that can be committed context.
        let scratch = bounds.upperBound
        func mask(window: Int?, first: Int) -> MLXArray {
            let stored = MLXArray(Int32(first) ..< Int32(scratch))
            var context = broadcast(stored .< position, to: [count, scratch - first])
            var block = layout.ancestors
            if let window {
                let queries = positions.expandedDimensions(axis: 1)
                context = context & ((queries - stored) .< Int32(window))
                block = block & ((queries - positions) .< Int32(window))
            }
            return concatenated([context, block], axis: 1)
        }
        // Layers of one type start at the same position, so they share a mask.
        var fullMask: MLXArray?
        var slidingMask: MLXArray?

        var x = model.embed(tokens.expandedDimensions(axis: 0))
        var rows = [LFM3TreePass.LayerRows]()
        var captured = [Int: MLXArray]()
        for (index, layer) in model.layers.enumerated() {
            let input = layer.operatorNorm(x)
            let mixed: MLXArray
            switch layers[index] {
            case .attention(var cache):
                let attention = layer.attention!
                let first = cache.firstVisible(from: bounds.lowerBound)
                cache.reserve(end: scratch + count, position: bounds.lowerBound)
                let (queries, keys, values) = attention.treeRows(
                    input, at: positions, upperBound: bounds.upperBound + count)
                cache.write(keys: keys, values: values, at: scratch)
                let rowMask: MLXArray
                if let window = cache.window {
                    rowMask = slidingMask ?? mask(window: window, first: first)
                    slidingMask = rowMask
                } else {
                    rowMask = fullMask ?? mask(window: nil, first: first)
                    fullMask = rowMask
                }
                let visible = (first - cache.base) ..< (scratch + count - cache.base)
                let output = MLXFast.scaledDotProductAttention(
                    queries: queries, keys: cache.keys[.ellipsis, visible, 0...],
                    values: cache.values[.ellipsis, visible, 0...],
                    scale: attention.scale, mask: .array(rowMask))
                mixed = attention.gated(output, input: input)
                layers[index] = .attention(cache)
                rows.append(.attention(keys: keys, values: values))
            case .convolution(let state):
                let (output, inputs) = layer.conv!.treeRows(
                    input, state: state, windows: layout.windows)
                mixed = output
                rows.append(.convolution(inputs: inputs))
            }
            x = layer.addSublayers(x, mixed: mixed)
            if capture.contains(index) { captured[index] = x }
        }
        return LFM3TreePass(
            hidden: model.embeddingNorm(x),
            features: concatenated(capture.map { captured[$0]! }, axis: -1),
            layout: layout, layers: rows)
    }
}

extension LFM3Attention {
    /// Queries, keys and values for `[1, L, hidden]` rows at `[L]` positions, heads first.
    fileprivate func treeRows(
        _ x: MLXArray, at positions: MLXArray, upperBound: Int
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        // RoPE takes one offset per batch entry, so each row becomes a batch of one token.
        let rotate = rope.rotation(length: 1, offset: .batch(positions), upperBound: upperBound)
        func rotated(_ rows: MLXArray, norm: RMSNorm, heads: Int) -> MLXArray {
            let split = norm(rows.reshaped(-1, heads, 1, headDim))
            return rotate(split).transposed(2, 1, 0, 3)
        }
        return (
            rotated(qProj(x), norm: qNorm, heads: attentionHeads),
            rotated(kProj(x), norm: kNorm, heads: kvHeads),
            vProj(x).reshaped(1, -1, kvHeads, headDim).transposed(0, 2, 1, 3)
        )
    }
}

extension LFM3ShortConv {
    /// Convolve `[1, L, hidden]` rows over their own ancestors. Also returns the state rows
    /// followed by the rows' gated inputs, which ``LFM3TreeState`` commits from.
    fileprivate func treeRows(
        _ x: MLXArray, state: MLXArray, windows: MLXArray
    ) -> (output: MLXArray, inputs: MLXArray) {
        let parts = inProj(x).split(parts: 3, axis: -1)
        let inputs = concatenated([state, (parts[0] * parts[2])[0]], axis: 0)
        // One window per row, so the convolution runs as it does for a single token.
        let convolved = conv(take(inputs, windows, axis: 0)).transposed(1, 0, 2)
        return (outProj(parts[1] * convolved), inputs)
    }
}
