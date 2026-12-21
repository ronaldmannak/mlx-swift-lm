// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// Keep the single-vector reduction across decode rows without duplicating weights.
private final class RowProjection: QuantizedLinear {
    var tile: Int?

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.ndim == 3, x.dim(0) > 1, x.dim(1) == 1 else { return super.callAsFunction(x) }
        if let tile, let y = nemoSharedDecodeProjection(self, x, tile: tile) { return y }
        return quantizedMM(
            x, weight.expandedDimensions(axis: 0), scales: scales.expandedDimensions(axis: 0),
            biases: biases?.expandedDimensions(axis: 0), groupSize: groupSize, bits: bits,
            mode: mode)
    }
}

// Use weight times column vectors. The reverse order lets MLX fold the batch into a GEMM.
private final class DenseProjection: Linear {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.ndim == 3, x.dim(0) > 1, x.dim(1) == 1 else { return super.callAsFunction(x) }
        return matmul(weight, x.swappedAxes(1, 2)).swappedAxes(1, 2)
    }
}

enum NanoParity {
    struct Trial: Encodable {
        let mode: String
        let width: Int
        let peak: Int
        let elapsed: Double
        let first: [Double]
        let tokens: [[Int]]
    }

    static func run(_ args: [String]) throws {
        let usage = ModelFactoryError.invalidConfiguration(
            "NanoExpertBench parity MODEL PROMPTS.json TOKENS CACHE_MiB MODE WIDTH [WIDTH...]")
        guard args.count >= 6, let limit = Int(args[2]), limit >= 2,
            let mib = Int(args[3]), (1 ... 65536).contains(mib)
        else { throw usage }
        let mode = args[4]
        let options = Set(mode.components(separatedBy: "+"))
        let kernels = options.intersection(["rows", "share", "wide"])
        let modifiers = options.subtracting(kernels)
        guard
            mode == "stock" || (kernels.count <= 1 && modifiers.isSubset(of: ["padding", "dense"]))
        else { throw usage }
        let prompts = try JSONDecoder().decode(
            [[Int]].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
        guard !prompts.isEmpty,
            prompts.allSatisfy({
                !$0.isEmpty && $0.allSatisfy { (0 ... Int(Int32.max)).contains($0) }
            })
        else { throw usage }
        let widths = try args.dropFirst(5).map { arg in
            guard let width = Int(arg), (1 ... min(16, prompts.count)).contains(width) else {
                throw usage
            }
            return width
        }

        Memory.cacheLimit = 512 << 20
        let model = try NemoChonkModel.streaming(
            directory: URL(fileURLWithPath: args[0]), cacheBytes: mib << 20, prefetch: true)
        try model.configureNanoDecode(padding: options.contains("padding"))
        let tile: Int? = options.contains("wide") ? 8 : (options.contains("share") ? 4 : nil)
        let quantized = !kernels.isEmpty
        if quantized || options.contains("dense") {
            var updates = [(String, Module)]()
            for (name, module) in model.leafModules().flattened() {
                if options.contains("dense"), type(of: module) == Linear.self,
                    let layer = module as? Linear, layer.bias == nil
                {
                    updates.append((name, DenseProjection(weight: layer.weight, bias: nil)))
                    continue
                }
                guard quantized,
                    let q = module as? QuantizedLinear, q.mode == .affine, q.bias == nil,
                    q.globalScale == nil
                else { continue }
                let layer = RowProjection(
                    weight: q.weight, scales: q.scales, biases: q.biases,
                    groupSize: q.groupSize, bits: q.bits, mode: q.mode)
                layer.tile = tile
                updates.append((name, layer))
            }
            guard !updates.isEmpty else { throw usage }
            model.update(modules: ModuleChildren.unflattened(updates))
        }
        model.train(false)
        eval(model)

        for width in widths {
            var iterator = BatchTokenIterator(
                model: model, maxTokens: limit, prefill: .init(stepSize: 4096),
                cacheEvaluationPolicy: .attentionDependencies)
            var tokens = Array(repeating: [Int](), count: prompts.count)
            var first = Array(repeating: 0.0, count: prompts.count)
            var rows = [Int: Int]()
            var peak = 0
            let start = ProcessInfo.processInfo.systemUptime
            while true {
                while rows.count < prompts.count, iterator.ids.count < width {
                    let index = rows.count
                    let id = iterator.insert(prompt: prompts[index])
                    rows[id] = index
                }
                guard let events = try iterator.next() else { break }
                peak = max(peak, iterator.ids.count - iterator.pendingIDs.count)
                for event in events {
                    switch event {
                    case .token(let id, let token):
                        guard let row = rows[id] else { throw usage }
                        if tokens[row].isEmpty {
                            first[row] = ProcessInfo.processInfo.systemUptime - start
                        }
                        tokens[row].append(token)
                    case .failed(_, let error):
                        throw error
                    default:
                        break
                    }
                }
            }
            iterator.synchronizeGeneration()
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            guard tokens.allSatisfy({ $0.count == limit }) else {
                throw ModelFactoryError.invalidConfiguration("Incomplete Nano decode")
            }
            let result = Trial(
                mode: mode, width: width, peak: peak, elapsed: elapsed, first: first, tokens: tokens
            )
            let data = try JSONEncoder().encode(result)
            FileHandle.standardOutput.write(data + Data([10]))
        }
    }
}
