// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXNN

/// Optional proposal-only vocabulary. The target keeps its original Q6 head.
/// Inspired by Layr-Labs/mlxfast-qwen4-35b-a3b-engine (820cca2c and da1a25b1).
package final class Qwen4Proposals {
    private let leading: QuantizedLinear
    private let full: QuantizedLinear
    private let rescore: Bool
    package let threshold: Float?
    package let copyEnabled: Bool
    let count: Int

    package init?(
        head: QuantizedLinear?, count: Int = 49152, rescore: Bool = false,
        threshold: Float? = nil, copyEnabled: Bool = false
    ) {
        guard let head, head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.scales.dtype == .bfloat16, count >= 16, count < head.weight.dim(0),
            threshold.map({ (0 ... 1).contains($0) }) ?? true
        else { return nil }
        self.count = count
        self.threshold = threshold
        self.copyEnabled = copyEnabled
        self.rescore = rescore
        self.full = head
        var weights = [MLXArray]()
        var scales = [MLXArray]()
        var offsets = [MLXArray]()
        for start in stride(from: 0, to: count, by: 4096) {
            let range = start ..< min(start + 4096, count)
            let dense = dequantized(
                head.weight[range], scales: head.scales[range],
                biases: biases[range], groupSize: 64, bits: 6, dtype: .bfloat16)
            let (w, s, b) = quantized(dense, groupSize: 64, bits: 4, mode: .affine)
            guard let b else { return nil }
            eval(w, s, b)
            weights.append(w)
            scales.append(s)
            offsets.append(b)
        }
        leading = QuantizedLinear(
            weight: concatenated(weights), scales: concatenated(scales),
            biases: concatenated(offsets), groupSize: 64, bits: 4)
        eval(leading)
    }

    package func matches(_ head: QuantizedLinear?) -> Bool { full === head }

    fileprivate func rows(_ ids: MLXArray) -> QuantizedLinear {
        QuantizedLinear(
            weight: full.weight.take(ids, axis: 0), scales: full.scales.take(ids, axis: 0),
            biases: full.biases!.take(ids, axis: 0), groupSize: 64, bits: 6)
    }

    package func propose(_ x: MLXArray, context: Qwen4ProposalContext, checkDepth: Bool) -> (
        MLXArray, Bool
    ) {
        if context.overflow { return (argMax(full(x), axis: -1).asType(.int32), true) }
        let prefix = leading(x)
        let scores = context.extra.map { concatenated([prefix, $0(x)], axis: -1) } ?? prefix
        func ids(_ indices: MLXArray) -> MLXArray {
            guard let lookup = context.lookup else { return indices.asType(.int32) }
            return lookup.take(indices)
        }
        let token: MLXArray
        if rescore {
            let top = ids(argPartition(-scores.flattened(), kth: 15, axis: 0)[..<16])
            let selected = rows(top)(x)
            token = top.take(argMax(selected, axis: -1))
        } else {
            token = ids(argMax(scores, axis: -1))
        }
        if checkDepth, let threshold {
            let confidence = softmax(scores, axis: -1).max()
            eval(token, confidence)
            return (token, confidence.item(Float.self) >= threshold)
        }
        return (token, true)
    }
}

/// A request owns its token history, index and supplementary vocabulary rows.
package final class Qwen4ProposalContext {
    private let plan: Qwen4Proposals
    private var additional = Set<Int32>()
    fileprivate var overflow = false
    fileprivate var extra: QuantizedLinear?
    fileprivate var lookup: MLXArray?
    private var history = [Int32]()
    private var ends = [UInt64: [Int]]()
    private var copiedCount = 0
    private var widen = false
    private var cooldown = 0
    package private(set) var copyRounds = 0
    package private(set) var copyAccepted = 0

    package init(_ plan: Qwen4Proposals) { self.plan = plan }

    private var key: UInt64 {
        history.suffix(3).reduce(UInt64(0)) { ($0 << 20) | UInt64($1) }
    }

    package func append(_ tokens: [Int32], accepted: Int = 0) {
        if copiedCount > 0 {
            widen = accepted == copiedCount && accepted >= 7
            copyAccepted += accepted
            if accepted == 0 { cooldown = 8 }
            copiedCount = 0
        }
        var changed = false
        for token in tokens {
            if plan.copyEnabled {
                history.append(token)
                if history.count >= 3 { ends[key, default: []].append(history.count) }
            }
            if !overflow, token >= Int32(plan.count), additional.insert(token).inserted {
                changed = true
                if additional.count > 64 { overflow = true }
            }
        }
        if changed && !overflow {
            let ids = MLXArray(additional.sorted())
            extra = plan.rows(ids)
            lookup = concatenated([MLXArray(Int32(0) ..< Int32(plan.count)), ids])
            eval(extra!, lookup!)
        }
    }

    /// Require a six-token verbatim suffix and two available source tokens.
    package func copied(limit: Int) -> [Int32]? {
        guard plan.copyEnabled, limit >= 2, history.count >= 8 else { return nil }
        if cooldown > 0 {
            cooldown -= 1
            return nil
        }
        let n = history.count
        var best = 5
        var source = 0
        for end in (ends[key] ?? []).suffix(33).reversed() where end <= n - 2 {
            var length = 3
            while length < min(64, end), history[n - length - 1] == history[end - length - 1] {
                length += 1
            }
            if length > best {
                best = length
                source = end
            }
        }
        guard source > 0 else {
            widen = false
            return nil
        }
        // Only widen after the previous seven-token copy was accepted in full.
        copiedCount = min(limit, widen ? 15 : 7, n - source)
        copyRounds += 1
        return Array(history[source ..< source + copiedCount])
    }
}
