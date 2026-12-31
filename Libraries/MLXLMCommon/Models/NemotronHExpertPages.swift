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
        cacheBytes: Int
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
        for (index, input, width, experts, topK) in layouts {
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
            layers[index] = Layer(tensors: planes, capacity: capacity)
        }
        guard tensors.isEmpty else { throw Self.invalid("unexpected routed weights") }
        self.layers = layers
        namespaces = prefixes
        byteCount = bytes
    }

    package final class Layer {
        private let tensors: [Qwen4ExpertPages.Tensor]
        private let capacity: Int
        private let lock = NSLock()
        private var bank: ExpertBank?

        fileprivate init(tensors: [Qwen4ExpertPages.Tensor], capacity: Int) {
            self.tensors = tensors
            self.capacity = capacity
        }

        // A size probe only validates metadata. Loading calls this after the dense weights.
        package func prepareIfFull() {
            if capacity == tensors[0].spec.shape[0] { _ = fullBank() }
        }

        private func fullBank() -> ExpertBank {
            lock.withLock {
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
            _ x: MLXArray, indices: MLXArray, activation: (MLXArray) -> MLXArray
        ) -> MLXArray {
            let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
            let full = capacity == tensors[0].spec.shape[0]
            // Match NemotronHSwitchMLP for full banks. Group by capacity for eviction.
            let sorted = indices.size > (full ? 64 : capacity)
            let (input, routes, inverse) =
                sorted ? gatherSort(x: expanded, indices: indices) : (expanded, indices, MLXArray())
            if full {
                // Rows never move, so both projections can use the GPU's expert IDs directly.
                let weights = fullBank().weights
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

            #if MLX_LM_NATIVE_ID_READBACK
            let ids = HostIDReadback.routeIndices(routes)
            #else
            let ids = routes.asArray(Int32.self).map(Int.init)
            #endif
            let groups =
                sorted
                ? expertRowGroups(ids, rows: ids.count, capacity: capacity) : [0 ..< ids.count]
            let tensors = tensors
            return lock.withLock {
                let bank = self.bank ?? ExpertBank(capacity: capacity, planes: tensors.map(\.plane))
                self.bank = bank
                var outputs = [MLXArray]()
                for group in groups {
                    // Finish every pending read before overwriting its row, even across calls.
                    if let previous = bank.previous { eval(previous) }
                    bank.previous = nil
                    let selection = bank.select(Array(ids[group]), group: 3) { id, first, rows in
                        for (offset, row) in rows.enumerated() {
                            tensors[first + offset].read(id, to: row.baseAddress!)
                        }
                    }
                    let slots = MLXArray(selection.rows.map(Int32.init)).asType(indices.dtype)
                        .reshaped(sorted ? [group.count] : indices.shape)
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
                    if sorted { eval(output) } else { bank.previous = output }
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
