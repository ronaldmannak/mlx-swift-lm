// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Each entry owns its packed bytes. Lazy GPU graphs keep evicted entries alive.
final class DeepseekV41StreamedExperts {
    private struct Shard {
        let data: Data
        let start: Int
        let header: [String: Any]

        init(_ url: URL) throws {
            let info = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard info.isRegularFile == true, info.isSymbolicLink != true else {
                throw DeepseekV41Error("Invalid expert shard")
            }
            let data = try Data(contentsOf: url, options: .alwaysMapped)
            guard data.count >= 8 else { throw DeepseekV41Error("Truncated expert shard") }
            let size = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
            guard size <= 100_000_000, size <= data.count - 8,
                let header = try JSONSerialization.jsonObject(with: data[8 ..< 8 + Int(size)])
                    as? [String: Any]
            else { throw DeepseekV41Error("Invalid expert header") }
            self.data = data
            self.header = header
            start = 8 + Int(size)
        }
    }

    private struct Tensor {
        let data: Data
        let start: Int
        let shape: [Int]
        let dtype: DType
        let stride: Int

        init(_ shard: Shard, key: String, shape: [Int], dtype: DType) throws {
            let types: [String: DType] = ["U32": .uint32, "BF16": .bfloat16]
            guard let entry = shard.header[key] as? [String: Any],
                let type = entry["dtype"] as? String, types[type] == dtype,
                entry["shape"] as? [Int] == shape,
                let bounds = entry["data_offsets"] as? [Int], bounds.count == 2,
                bounds[0] >= 0, bounds[1] <= shard.data.count - shard.start,
                bounds[1] >= bounds[0],
                bounds[1] - bounds[0] == shape.reduce(dtype.size, *)
            else { throw DeepseekV41Error("Invalid packed expert tensor \(key)") }
            self.data = shard.data
            self.start = shard.start + bounds[0]
            self.shape = Array(shape.dropFirst())
            self.dtype = dtype
            stride = (bounds[1] - bounds[0]) / shape[0]
        }

        func read(_ id: Int) -> MLXArray {
            let offset = start + id * stride
            return MLXArray(data[offset ..< offset + stride], shape, dtype: dtype)
        }
    }

    private struct Projection {
        let weight: Tensor
        let scales: Tensor
        let biases: Tensor

        var bytes: Int { weight.stride + scales.stride + biases.stride }

        func read(_ id: Int) -> Packed {
            Packed(weight: weight.read(id), scales: scales.read(id), biases: biases.read(id))
        }
    }

    private struct Packed {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
    }

    private struct Expert {
        let gate: Packed
        let up: Packed
        let down: Packed
    }

    private let gate: Projection
    private let up: Projection
    private let down: Projection
    private let capacity: Int
    private let limit: Float
    private let lock = NSLock()
    private var cache = [Int: Expert]()
    private var order = [Int]()

    private init(gate: Projection, up: Projection, down: Projection, limit: Float, budget: Int) {
        self.gate = gate
        self.up = up
        self.down = down
        self.limit = limit
        self.capacity = budget / (gate.bytes + up.bytes + down.bytes)
    }

    static func load(
        _ args: DeepseekV41Configuration, directory: URL, cacheBytes: Int
    ) throws -> [DeepseekV41StreamedExperts] {
        guard let layout = args.omlx, cacheBytes >= 0,
            [args.hiddenSize, args.moeIntermediateSize, args.nRoutedExperts, args.numHiddenLayers]
                .allSatisfy({ (1 ... 65536).contains($0) })
        else {
            throw DeepseekV41Error(
                "Streaming requires an oMLX checkpoint and a nonnegative cache budget")
        }

        struct Index: Decodable { let weight_map: [String: String] }
        let url = directory.appendingPathComponent("model.safetensors.index.json")
        let files = try JSONDecoder().decode(Index.self, from: Data(contentsOf: url)).weight_map
        var shards = [String: Shard]()
        func tensor(_ key: String, _ shape: [Int], _ dtype: DType) throws -> Tensor {
            guard let file = files[key], file == (file as NSString).lastPathComponent,
                file.hasSuffix(".safetensors")
            else { throw DeepseekV41Error("Missing or invalid shard for \(key)") }
            let shard = try shards[file] ?? Shard(directory.appendingPathComponent(file))
            shards[file] = shard
            return try Tensor(shard, key: key, shape: shape, dtype: dtype)
        }
        return try (0 ..< args.numHiddenLayers).map { layer in
            func projection(_ name: String, _ input: Int, _ output: Int) throws -> Projection {
                let path = "language_model.layers.\(layer).ffn.experts." + name
                guard let q = layout.quantizedModules[path], q.mode == .affine,
                    q.bits == 2, q.groupSize == 64, input.isMultiple(of: 64)
                else { throw DeepseekV41Error("Expected oQ2e group-64 affine experts at \(path)") }
                let shape = [args.nRoutedExperts, output]
                return try Projection(
                    weight: tensor(path + ".weight", shape + [input / 16], .uint32),
                    scales: tensor(path + ".scales", shape + [input / 64], .bfloat16),
                    biases: tensor(path + ".biases", shape + [input / 64], .bfloat16))
            }
            let h = args.hiddenSize
            let width = args.moeIntermediateSize
            return try DeepseekV41StreamedExperts(
                gate: projection("w1", h, width), up: projection("w3", h, width),
                down: projection("w2", width, h), limit: args.swigluLimit,
                budget: cacheBytes / args.numHiddenLayers)
        }
    }

    private func expert(_ id: Int) -> Expert {
        lock.withLock {
            if let hit = cache[id] {
                order.removeAll { $0 == id }
                order.append(id)
                return hit
            }
            let value = Expert(gate: gate.read(id), up: up.read(id), down: down.read(id))
            if capacity > 0 {
                if order.count == capacity { cache.removeValue(forKey: order.removeFirst()) }
                order.append(id)
                cache[id] = value
            }
            return value
        }
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray) -> MLXArray {
        let routes = indices.asArray(Int32.self)
        let k = indices.dim(1)
        // Decode directly. For prefill, group all uses of each expert so it is read
        // once even when the cache is too small to hold a layer.
        let window = 32
        if routes.count <= window {
            return projectRoutes(x, routes, weights).sum(axis: -2)
        }
        let order = routes.indices.sorted { routes[$0] < routes[$1] }
        var inverse = Array(repeating: Int32(0), count: order.count)
        var results = [MLXArray]()
        var start = 0
        let flatWeights = weights.flattened()
        while start < order.count {
            var end = start
            var distinct = 0
            while end < order.count {
                if end == start || routes[order[end]] != routes[order[end - 1]] {
                    if distinct == window { break }
                    distinct += 1
                }
                inverse[order[end]] = Int32(end)
                end += 1
            }
            let group = order[start ..< end]
            let inputs = x[MLXArray(group.map { Int32($0 / k) })]
            let scores = flatWeights[MLXArray(group.map { Int32($0) })].reshaped(-1, 1)
            let output = projectRoutes(inputs, group.map { routes[$0] }, scores)
            eval(output)
            results.append(output)
            start = end
        }
        return concatenated(results)[MLXArray(inverse)]
            .reshaped(x.dim(0), k, x.dim(-1)).sum(axis: -2)
    }

    private func projectRoutes(_ x: MLXArray, _ routes: [Int32], _ weights: MLXArray) -> MLXArray {
        var slots = [Int: Int32]()
        var experts = [Expert]()
        let local = routes.map { id -> Int32 in
            if let slot = slots[Int(id)] { return slot }
            let slot = Int32(experts.count)
            slots[Int(id)] = slot
            experts.append(expert(Int(id)))
            return slot
        }
        let ids = MLXArray(local, weights.shape)
        func project(_ input: MLXArray, _ key: KeyPath<Expert, Packed>) -> MLXArray {
            let group = experts.map { $0[keyPath: key] }
            return MLX.gatherQuantizedMM(
                input, stacked(group.map(\.weight)), scales: stacked(group.map(\.scales)),
                biases: stacked(group.map(\.biases)), rhsIndices: ids,
                transpose: true, groupSize: 64, bits: 2)
        }
        let input = MLX.expandedDimensions(x, axes: [-2, -3])
        let hidden = clampedSwiGLU(project(input, \.gate), project(input, \.up), limit: limit)
        let weighted = hidden * weights[.ellipsis, .newAxis, .newAxis]
        let down = project(deepseekV41RoundFP8(weighted.asType(x.dtype)), \.down)
        return down.squeezed(axis: -2).asType(.float32)
    }
}
