// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

/// Stacked affine Nemotron-H projections in immutable local safetensors.
package struct NemotronHExpertPages {
    private typealias Tensor = Qwen4ExpertPages.Tensor
    package let layers: [Int: Layer]
    package let namespaces: [String]
    package let byteCount: Int

    private static func invalid(_ detail: String) -> ModelFactoryError {
        .invalidConfiguration("Nemotron-H expert pages: \(detail)")
    }

    package init(
        directory: URL, quantization: BaseConfiguration.PerLayerQuantization,
        layouts: [(index: Int, input: Int, width: Int, experts: Int, topK: Int)],
        cacheBytes: Int, strategy requested: CascadeCache? = nil
    ) throws {
        guard !layouts.isEmpty, cacheBytes >= 0 else {
            throw Self.invalid("expected routed layers and a nonnegative cache budget")
        }
        var tensors = [String: Tensor]()
        for url in try safetensorWeightURLs(in: directory) {
            guard
                let shard = try Qwen4ExpertPages.Shard.open(
                    url,
                    matching: { name in
                        name.hasPrefix("backbone.layers.")
                            && (name.contains(".mixer.switch_mlp.")
                                || name.contains(".mixer.experts."))
                    })
            else { continue }
            for (name, spec) in shard.header {
                guard tensors[name] == nil else { throw Self.invalid("duplicate \(name)") }
                tensors[name] = Tensor(shard: shard, spec: spec)
            }
        }
        var bytes = 0
        var layers = [Int: Layer]()
        var prefixes = [String]()
        let strategy = requested ?? CascadeCache.preferred(layouts: layouts, cacheBytes: cacheBytes)
        let first = layouts[0]
        let uniform = layouts.allSatisfy {
            $0.input == first.input && $0.width == first.width && $0.experts == first.experts
                && $0.topK == first.topK
        }
        for (ordinal, layout) in layouts.enumerated() {
            let (index, input, width, experts, topK) = layout
            guard input > 0, width > 0, input.isMultiple(of: 64), width.isMultiple(of: 64),
                topK > 0, experts >= topK
            else { throw Self.invalid("invalid dimensions at layer \(index)") }
            let prefix = "backbone.layers.\(index).mixer.switch_mlp"
            prefixes.append(prefix)
            var planes = [Tensor]()
            for (projection, columns, rows) in [("fc1", input, width), ("fc2", width, input)] {
                let path = prefix + "." + projection
                guard let q = quantization.quantization(layer: path), q.mode == .affine,
                    q.bits == 4, q.groupSize == 64
                else { throw Self.invalid("expected 4-bit affine groups of 64 at \(path)") }
                for part in ["weight", "scales", "biases"] {
                    let name = path + "." + part
                    let packed = part == "weight"
                    let shape = [experts, rows, columns / (packed ? 8 : 64)]
                    guard let tensor = tensors.removeValue(forKey: name),
                        tensor.spec.shape == shape, tensor.spec.dtype == (packed ? "U32" : "BF16")
                    else { throw Self.invalid("missing or malformed \(name)") }
                    var count = packed ? 4 : 2
                    for dimension in shape {
                        let (next, overflow) = count.multipliedReportingOverflow(by: dimension)
                        guard !overflow else { throw Self.invalid("oversized \(name)") }
                        count = next
                    }
                    let (total, overflow) = bytes.addingReportingOverflow(count)
                    guard !overflow, count == tensor.spec.count else {
                        throw Self.invalid("invalid byte count at \(name)")
                    }
                    bytes = total
                    planes.append(tensor)
                }
            }
            let stride = planes.reduce(0) { $0 + $1.stride }
            let capacity = min(experts, cacheBytes / layouts.count / stride)
            guard capacity >= topK else {
                throw Self.invalid("cache cannot hold one token's routes at layer \(index)")
            }
            let rows =
                uniform
                ? strategy.capacity(
                    at: ordinal, layers: layouts.count, experts: experts,
                    topK: topK, uniform: capacity) : capacity
            layers[index] = Layer(tensors: planes, capacity: rows, strategy: strategy)
        }
        guard tensors.isEmpty else { throw Self.invalid("unexpected routed weights") }
        self.layers = layers
        namespaces = prefixes
        byteCount = bytes
    }

    package final class Layer {
        private let tensors: [Qwen4ExpertPages.Tensor]
        private let capacity: Int
        private let lock = NSCondition()
        private var leased = false
        private let strategy: CascadeCache
        private let directory: CascadeSlots?
        private var requests = 0
        private var misses = 0
        private var prefill = 0
        private var hits = 0
        private var drains = 0
        private var full: Bool { capacity == tensors[0].spec.shape[0] }
        package var needsForward: Bool { !full && strategy.forward }
        package var overlap: Bool { !full && strategy.overlapShared }
        package var cascadeStats: [Int] {
            lock.withLock {
                [requests, misses, bank?.byteCount ?? 0, full ? 1 : 0, prefill, hits, drains]
            }
        }
        private var bank: ExpertBank?

        fileprivate init(tensors: [Qwen4ExpertPages.Tensor], capacity: Int, strategy: CascadeCache)
        {
            self.strategy = strategy
            let experts = tensors[0].spec.shape[0]
            directory =
                strategy == .base || capacity == experts
                ? nil : CascadeSlots(experts: experts, capacity: capacity, heat: strategy.frequency)
            self.tensors = tensors
            self.capacity = capacity
        }

        // A size probe only validates metadata. Loading calls this after the dense weights.
        package func prepareIfFull() {
            if capacity == tensors[0].spec.shape[0] { _ = fullBank() }
        }

        private func fullBank(routes: Int = 0) -> ExpertBank {
            lock.withLock {
                if routes > 0 {
                    requests += routes
                    hits += 1
                }
                if let bank { return bank }
                let tensors = tensors
                let complete = ExpertBank(capacity: capacity, planes: tensors.map(\.plane))
                complete.fill((0 ..< capacity).map { ($0, $0) }, group: 3) { id, first, rows in
                    for (offset, row) in rows.enumerated() {
                        tensors[first + offset].read(id, to: row.baseAddress!)
                    }
                }
                self.bank = complete
                return complete
            }
        }

        package func callAsFunction(
            _ x: MLXArray, indices: MLXArray, forward: ExpertForward? = nil,
            activation: (MLXArray) -> MLXArray
        ) -> MLXArray {
            let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
            let prompt = x.dim(1) != 1
            // Match NemotronHSwitchMLP for full banks. Group by capacity for eviction.
            let sorted = indices.size > (full ? 64 : capacity)
            if full {
                let (input, routes, inverse) =
                    sorted
                    ? gatherSort(x: expanded, indices: indices) : (expanded, indices, MLXArray())
                // Rows never move, so both projections can use the GPU's expert IDs directly.
                let weights = fullBank(routes: prompt ? 0 : indices.size).weights
                func project(_ input: MLXArray, _ offset: Int) -> MLXArray {
                    MLX.gatherQuantizedMM(
                        input, weights[offset], scales: weights[offset + 1],
                        biases: weights[offset + 2], rhsIndices: routes, transpose: true,
                        groupSize: 64, bits: 4, sortedIndices: sorted)
                }
                var output = project(activation(project(input, 0)), 3)
                if sorted {
                    output = scatterUnsort(x: output, invOrder: inverse, shape: indices.shape)
                }
                return output.squeezed(axis: -2)
            }

            let input: MLXArray
            let inverse: MLXArray
            let ids: [Int]
            if sorted && prompt && strategy.keepRecent {
                let original = indices.asArray(UInt32.self).map(Int.init)
                let order = CascadeSlots.order(original, experts: tensors[0].spec.shape[0])
                let k = indices.dim(-1)
                input =
                    expanded.flattened(start: 0, end: -3)[MLXArray(order.map { UInt32($0 / k) })]
                inverse = argSort(MLXArray(order.map(UInt32.init)))
                ids = order.map { original[$0] }
            } else {
                let routes: MLXArray
                (input, routes, inverse) =
                    sorted
                    ? gatherSort(x: expanded, indices: indices) : (expanded, indices, MLXArray())
                #if MLX_LM_NATIVE_ID_READBACK
                ids = HostIDReadback.routeIndices(routes)
                #else
                ids =
                    strategy.typed
                    ? routes.asArray(UInt32.self).map(Int.init)
                    : routes.asArray(Int32.self).map(Int.init)
                #endif
            }
            // This layer's IDs depend on the previous routed output. Only its
            // owning forward may release that bank before acquiring the next one.
            forward?.releaseAfterDependentRead()
            let useMapping = strategy.useMapping
            let groups =
                sorted
                ? expertRowGroups(ids, rows: ids.count, capacity: capacity) : [0 ..< ids.count]
            let tensors = tensors
            return lock.withLock {
                while leased { lock.wait() }
                let bank = self.bank ?? ExpertBank(capacity: capacity, planes: tensors.map(\.plane))
                self.bank = bank
                var outputs = [MLXArray]()
                for group in groups {
                    if let previous = bank.previous {
                        eval(previous)
                        drains += 1
                        bank.previous = nil
                    }
                    let copy: @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void = {
                        id, first, rows in
                        for (offset, row) in rows.enumerated() {
                            let tensor = tensors[first + offset]
                            if useMapping {
                                tensor.shard.copy(
                                    at: tensor.spec.offset + id * tensor.stride,
                                    count: tensor.stride, to: row.baseAddress!)
                            } else {
                                tensor.read(id, to: row.baseAddress!)
                            }
                        }
                    }
                    let loaded: Int
                    let mapped: MLXArray
                    if let directory {
                        let plan = directory.select(ids[group], prompt: prompt)
                        loaded = plan.copies.count
                        if loaded > 0 { bank.fill(plan.copies, group: 3, read: copy) }
                        mapped =
                            strategy.typed
                            ? MLXArray(plan.rows).asType(indices.dtype)
                            : MLXArray(plan.rows.map(Int32.init)).asType(indices.dtype)
                    } else {
                        let plan = bank.select(Array(ids[group]), group: 3, read: copy)
                        loaded = plan.loaded
                        mapped = MLXArray(plan.rows.map(Int32.init)).asType(indices.dtype)
                    }
                    if prompt {
                        prefill += loaded
                    } else {
                        requests += group.count
                        misses += loaded
                        if loaded == 0 { hits += 1 }
                    }
                    let slots = mapped.reshaped(sorted ? [group.count] : indices.shape)
                    func project(_ input: MLXArray, _ offset: Int) -> MLXArray {
                        // Sorting by expert ID does not sort the cache row numbers.
                        MLX.gatherQuantizedMM(
                            input, bank.weights[offset], scales: bank.weights[offset + 1],
                            biases: bank.weights[offset + 2], rhsIndices: slots, transpose: true,
                            groupSize: 64, bits: 4, sortedIndices: false)
                    }
                    let up = project(sorted ? input[group] : input, 0)
                    let output = project(activation(up), 3)
                    // A cached prompt tile would retain its activations across every layer.
                    if sorted {
                        eval(output)
                    } else if strategy.forward, let forward {
                        leased = true
                        forward.hold(output) { [self] in
                            lock.withLock {
                                leased = false
                                // A prompt can take the bank without another lease to release.
                                lock.broadcast()
                            }
                        }
                    } else {
                        bank.previous = output
                    }
                    outputs.append(output)
                }
                if !sorted { return outputs[0].squeezed(axis: -2) }
                let joined = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
                return scatterUnsort(x: joined, invOrder: inverse, shape: indices.shape)
                    .squeezed(axis: -2)
            }
        }
    }
}
