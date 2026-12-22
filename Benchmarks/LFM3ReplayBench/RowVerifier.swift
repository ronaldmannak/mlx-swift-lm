// Benchmark verifier for the pinned LFM3 text checkpoint.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Give each row its own batch dimension, sharing the packed weights by broadcasting.
/// All four operands need a batch dimension to keep MLX on its one-row reduction.
private func rowProjection(
    _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray?, bits: Int, shared: Bool
) -> MLXArray {
    precondition(x.ndim == 3 && x.dim(0) == 1)
    if shared,
        let y = SharedRowProjection.project(
            x, weight: weight, scales: scales, biases: biases, bits: bits)
    {
        return y
    }
    // Interleave requests for the same output channels to improve cache reuse.
    let n = weight.dim(0)
    let tile = n.isMultiple(of: 512) ? 512 : n
    let groups = n / tile
    let rows = x.dim(1)
    let y = quantizedMM(
        x.reshaped(1, rows, 1, -1), weight.reshaped(groups, 1, tile, -1),
        scales: scales.reshaped(groups, 1, tile, -1),
        biases: biases?.reshaped(groups, 1, tile, -1),
        transpose: true, groupSize: 64, bits: bits, mode: .affine)
    return y.reshaped(groups, rows, tile).transposed(1, 0, 2).reshaped(1, rows, n)
}

private final class ProjectionSwitch {
    var enabled = false
    var shared = false
}

private final class RowLinear: QuantizedLinear {
    var selection: ProjectionSwitch?

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let selection, selection.enabled, x.dim(1) > 1 else { return super.callAsFunction(x) }
        let y = rowProjection(
            x, weight: weight, scales: scales, biases: biases, bits: bits, shared: selection.shared)
        return bias.map { y + $0 } ?? y
    }
}

/// A single-use adapter around an attention cache. Preserve the order of ring writes.
/// A 16-head, four-KV-head layer can use MLX vector attention for up to eight queries.
private final class GroupedAttention: BaseKVCache, KVCacheAttentionProtocol {
    let base: KVCache
    let span: Int

    init(_ base: KVCache, span: Int) {
        self.base = base
        self.span = span
        super.init()
        offset = base.offset
    }

    override func innerState() -> [MLXArray] { base.innerState() }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let count = queries.dim(2)
        let window = base is RotatingKVCache ? 256 : nil
        let limit = window ?? 1024
        let group = base.offset + count >= limit ? 1 : span
        let outputs = stride(from: 0, to: count, by: group).map { i in
            let range = i ..< min(i + group, count)
            let submask = makeAttentionMask(n: range.count, cache: base, windowSize: window)
            return attentionWithCacheUpdate(
                queries: queries[0..., 0..., range, 0...],
                keys: keys[0..., 0..., range, 0...],
                values: values[0..., 0..., range, 0...], cache: base, scale: scale, mask: submask)
        }
        offset = base.offset
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }
}

enum VerificationMode: String, Codable {
    case native, projections, attention, grouped, singleQuery
}

/// The benchmark owns one target on one thread. The switch is active only while
/// building the verifier graph, never for the control, prefill, or draft head.
final class RowVerifier {
    private let selection = ProjectionSwitch()
    private let target: LFM3Model
    private let embedding: QuantizedEmbedding

    init(_ target: LFM3Model, shared: Bool) throws {
        selection.shared = shared
        self.target = target
        guard let head = target.model.embedTokens as? QuantizedEmbedding,
            head.mode == .affine, head.groupSize == 64, head.bits == 8
        else { throw ModelFactoryError.invalidConfiguration("Expected OptiQ tied head") }
        embedding = head
        let updates: [(String, Module)] = try target.leafModules().flattened().compactMap {
            name, layer in
            guard let q = layer as? QuantizedLinear else { return nil }
            guard q.groupSize == 64, q.mode == .affine, q.bits == 4 || q.bits == 8 else {
                throw ModelFactoryError.invalidConfiguration("Unexpected projection \(name)")
            }
            let replacement = RowLinear(
                weight: q.weight, bias: q.bias, scales: q.scales, biases: q.biases,
                groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            replacement.selection = selection
            return (name, replacement)
        }
        guard updates.count == 153 else {
            throw ModelFactoryError.invalidConfiguration("Expected all 153 OptiQ projections")
        }
        try target.update(modules: ModuleChildren.unflattened(updates), verify: [.noUnusedKeys])
        target.train(false)
    }

    func forward(
        _ tokens: MLXArray, cache: [KVCache], layers: [Int], mode: VerificationMode
    ) -> (logits: MLXArray, features: MLXArray, hidden: MLXArray) {
        let span: Int
        switch mode {
        case .native, .projections: span = 0
        case .attention, .grouped: span = 8
        case .singleQuery: span = 1
        }
        let adapters = cache.map { entry -> KVCache in
            if span == 0 || entry is ArraysCache { return entry }
            if span == 8 && tokens.dim(1) <= 8
                && entry.offset + tokens.dim(1) < (entry is RotatingKVCache ? 256 : 1024)
            {
                return entry
            }
            return GroupedAttention(entry, span: span)
        }
        selection.enabled = mode != .native && mode != .attention
        defer { selection.enabled = false }
        let result = target.replayHidden(tokens, cache: adapters, layers: layers)
        let logits =
            selection.enabled
            ? rowProjection(
                result.hidden, weight: embedding.weight, scales: embedding.scales,
                biases: embedding.biases, bits: embedding.bits, shared: selection.shared)
            : target.projectLogits(result.hidden)
        return (logits, result.features, result.hidden)
    }
}
