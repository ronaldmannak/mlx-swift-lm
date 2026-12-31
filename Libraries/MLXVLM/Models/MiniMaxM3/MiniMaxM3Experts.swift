// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLMCommon

/// Mappings live as long as their streamed layers. MLXArray copies each
/// selected range, so eviction cannot overwrite an in-flight computation.
private struct MiniMaxSource {
    let tensor: MiniMaxM3Checkpoint.Tensor
    let data: Data

    func read(_ rows: Range<Int>? = nil) -> MLXArray {
        let range = rows ?? 0 ..< tensor.shape[0]
        let start = tensor.offset + range.lowerBound * tensor.rowBytes
        let shape = [range.count] + tensor.shape.dropFirst()
        return data.withUnsafeBytes { raw in
            let view = Data(
                bytesNoCopy: UnsafeMutableRawPointer(mutating: raw.baseAddress! + start),
                count: range.count * tensor.rowBytes, deallocator: .none)
            return MLXArray(view, shape, dtype: tensor.dtype)
        }
    }
}

struct MiniMaxWeights {
    let arrays: [String: MLXArray]
    let formats: [String: MiniMaxM3Checkpoint.Quant]

    func linear(_ name: String, _ x: MLXArray) -> MLXArray {
        let weight = arrays[name + ".weight"]!
        let y: MLXArray
        if let q = formats[name] {
            y = quantizedMM(
                x, weight, scales: arrays[name + ".scales"]!, biases: arrays[name + ".biases"],
                groupSize: q.group, bits: q.bits, mode: q.mode)
        } else {
            y = matmul(x, weight.T)
        }
        if let bias = arrays[name + ".bias"] { return y + bias }
        return y
    }

    func embedding(_ ids: MLXArray) -> MLXArray {
        let prefix = "language_model.model.embed_tokens"
        let weight = arrays[prefix + ".weight"]![ids]
        guard let q = formats[prefix] else { return weight }
        return dequantized(
            weight, scales: arrays[prefix + ".scales"]![ids],
            biases: arrays[prefix + ".biases"]?[ids],
            groupSize: q.group, bits: q.bits, mode: q.mode, dtype: .bfloat16)
    }

    func mlp(_ name: String, _ x: MLXArray, config: MiniMaxM3Configuration.Text) -> MLXArray {
        let gate = linear(name + ".gate_proj", x)
        let up = linear(name + ".up_proj", x)
        return linear(name + ".down_proj", Self.activate(gate, up, config))
    }

    static func activate(_ gate: MLXArray, _ up: MLXArray, _ c: MiniMaxM3Configuration.Text)
        -> MLXArray
    {
        let g = minimum(gate, c.swigluLimit)
        let u = clip(up, min: -c.swigluLimit, max: c.swigluLimit)
        // Preserve the checkpoint's BF16 rounding boundaries without rounding
        // the scalar alpha before the multiply.
        let scaled = (g.asType(.float32) * c.swigluAlpha).asType(g.dtype)
        return (u + 1) * (g * sigmoid(scaled.asType(.float32)).asType(g.dtype))
    }

    // MLX GatherQMM switches to its sorted matrix kernel at B >= 16
    // and B / E >= 4. Use the original E even after sharding or staging
    // a subset, so the same prompt selects the same arithmetic everywhere.
    static func sortRoutes(_ count: Int, config: MiniMaxM3Configuration) -> Bool {
        count >= 16 && count / config.textConfig.numLocalExperts >= 4
    }

    func experts(_ x: MLXArray, _ ids: MLXArray, prefix: String, config: MiniMaxM3Configuration)
        -> MLXArray
    {
        let expanded = x[.ellipsis, .newAxis, .newAxis, 0...]
        let input: MLXArray
        let indices: MLXArray
        let inverse: MLXArray?
        if ids.dim(-1) > 1 && Self.sortRoutes(ids.size, config: config) {
            (input, indices, inverse) = gatherSort(x: expanded, indices: ids)
        } else {
            (input, indices, inverse) = (expanded, ids, nil)
        }
        func project(_ suffix: String, _ input: MLXArray) -> MLXArray {
            let name = prefix + suffix
            let q = formats[name]!
            return gatherQuantizedMM(
                input, arrays[name + ".weight"]!, scales: arrays[name + ".scales"]!,
                biases: arrays[name + ".biases"], rhsIndices: indices,
                groupSize: q.group, bits: q.bits, mode: q.mode,
                globalScale: arrays[name + ".global_scale"], sortedIndices: inverse != nil)
        }
        let gate: MLXArray
        let up: MLXArray
        if config.packed {
            let both = project(".gate_up_proj", input)
            gate = both[.ellipsis, ..<3072]
            up = both[.ellipsis, 3072...]
        } else {
            gate = project(".gate_proj", input)
            up = project(".up_proj", input)
        }
        let result = project(".down_proj", Self.activate(gate, up, config.textConfig)).squeezed(
            axis: -2)
        if let inverse { return scatterUnsort(x: result, invOrder: inverse, shape: ids.shape) }
        return result
    }
}

final class MiniMaxExperts {
    private let prefix: String
    private let sources: [String: MiniMaxSource]
    private let capacity: Int
    private var recent: [Int] = []
    private var cache: [Int: [String: MLXArray]] = [:]

    private init(prefix: String, sources: [String: MiniMaxSource], capacity: Int) {
        self.prefix = prefix
        self.sources = sources
        self.capacity = capacity
    }

    static func load(_ plan: MiniMaxM3Checkpoint, cacheBytes: Int?) throws -> (
        MiniMaxWeights, [Int: MiniMaxExperts]
    ) {
        var files = [URL: Data]()
        var arrays = [String: MLXArray]()
        var readers = [Int: MiniMaxExperts]()
        let capacities = MiniMaxM3Checkpoint.capacities(
            slots: cacheBytes.map { $0 / plan.expertBytes } ?? Int.max, rows: plan.rows.count)
        var banks = [Int: [String: MiniMaxSource]]()
        for (key, tensor) in plan.tensors {
            try Task.checkCancellation()
            if files[tensor.file] == nil {
                files[tensor.file] = try Data(contentsOf: tensor.file, options: .alwaysMapped)
            }
            guard let data = files[tensor.file], tensor.offset <= data.count - tensor.bytes else {
                throw MiniMaxM3Checkpoint.incomplete
            }
            let source = MiniMaxSource(tensor: tensor, data: data)
            guard key.contains(".switch_mlp.") else {
                let value = source.read()
                // Fold Gemma's unit offset once, at the same precision as
                // inference. Admission charges the resulting FP32 vectors.
                arrays[key] =
                    MiniMaxM3Checkpoint.isDecoderNorm(key) ? value.asType(.float32) + 1 : value
                continue
            }
            let index = Int(key.split(separator: ".")[3])!
            if plan.config.packed {
                arrays[key.replacingOccurrences(of: ".switch_mlp.", with: ".shared_bank.")] =
                    source.read(128 ..< 129)
            }
            if capacities[index - 3] == plan.rows.count {
                arrays[key] = source.read(plan.rows)
            } else {
                banks[index, default: [:]][key] = source
            }
        }
        for (i, bank) in banks {
            readers[i] = .init(
                prefix: "language_model.model.layers.\(i).block_sparse_moe.switch_mlp",
                sources: bank, capacity: capacities[i - 3])
        }
        var formats = plan.formats
        if plan.config.packed {
            for (name, format) in plan.formats where name.contains(".switch_mlp.") {
                formats[name.replacingOccurrences(of: ".switch_mlp.", with: ".shared_bank.")] =
                    format
            }
        }
        return (.init(arrays: arrays, formats: formats), readers)
    }

    /// One handoff per incomplete layer, irrespective of batch size. Keep
    /// prefill rows for decode, and don't let a miss evict a hit in this step.
    func apply(_ x: MLXArray, ids: MLXArray, shared: MLXArray, plan: MiniMaxM3Checkpoint)
        -> MLXArray
    {
        // MLX attaches one completion event per stream per submission.
        // Reading IDs must not wait for the independent shared expert.
        asyncEval(ids)
        asyncEval(shared)
        let routes = ids.asArray(UInt32.self)
        // Filter before compacting. Substituting row zero for a remote
        // route here would read and retain an unrequested expert on this Mac.
        let owned = routes.map(Int.init).filter(plan.rows.contains)
        guard !owned.isEmpty else {
            // The caller still enters the same collective as the other rank.
            return MLXArray.zeros(ids.shape + [x.dim(-1)], dtype: x.dtype)
        }
        let selected = Set(owned).sorted()
        if selected.count == plan.rows.count && capacity == 0 {
            // With no grant a full prefill can read each projection in one
            // contiguous copy and skip per-row allocations and concatenation.
            let bank = MiniMaxWeights(
                arrays: sources.mapValues { $0.read(plan.rows) }, formats: plan.formats)
            let local =
                plan.rows.count == 128 ? ids : remainder(ids, plan.rows.count).asType(.uint32)
            return bank.experts(x, local, prefix: prefix, config: plan.config)
        }
        var compact = [Int](repeating: 0, count: 128)
        var parts = [String: [MLXArray]]()
        for (slot, id) in selected.enumerated() {
            compact[id] = slot
            let row = cache[id] ?? sources.mapValues { $0.read(id ..< (id + 1)) }
            for (key, value) in row { parts[key, default: []].append(value) }
            if capacity > 0 { cache[id] = row }
        }
        if capacity > 0 {
            // Physical rows are read in file order. Evict in prompt order so
            // the tail of a long prefill warms decode even for low expert IDs.
            var touched = Set<Int>()
            let newest = owned.reversed().filter { touched.insert($0).inserted }
            recent.removeAll { touched.contains($0) }
            recent.append(contentsOf: newest.reversed())
            while recent.count > capacity { cache.removeValue(forKey: recent.removeFirst()) }
        }
        let local = MLXArray(routes.map { UInt32(compact[Int($0)]) }, ids.shape)
        let bank = MiniMaxWeights(
            arrays: parts.mapValues { $0.count == 1 ? $0[0] : concatenated($0, axis: 0) },
            formats: plan.formats)
        return bank.experts(x, local, prefix: prefix, config: plan.config)
    }
}
