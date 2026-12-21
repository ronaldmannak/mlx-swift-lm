// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

enum NanoParity {
    struct Trial: Encodable {
        let mode: String
        let width: Int
        let prefillBytes: Int
        let decodeBytes: Int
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
            mode == "stock" || mode == "default"
                || (kernels.count <= 1 && modifiers.isSubset(of: ["padding", "dense", "reuse"]))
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
        let directory = URL(fileURLWithPath: args[0])
        let model: NemoChonkModel
        if mode == "default" {
            model = try NemoChonkModel.streaming(
                directory: directory, cacheBytes: mib << 20, prefetch: true)
        } else {
            let quantized: NanoDecode.Quantized
            switch kernels.first {
            case "share": quantized = .share
            case "wide": quantized = .wide
            case "rows": quantized = .rows
            default: quantized = .stock
            }
            let decode = NanoDecode(
                quantized: quantized, dense: options.contains("dense"),
                padding: options.contains("padding"), reusePrefill: options.contains("reuse"))
            model = try NemoChonkModel.streaming(
                directory: directory, cacheBytes: mib << 20, prefetch: true, packLayers: [],
                nanoDecode: decode)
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
            let staged = model.stagedExpertBytes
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
            let after = model.stagedExpertBytes
            let result = Trial(
                mode: mode, width: width, prefillBytes: after.prefill - staged.prefill,
                decodeBytes: after.decode - staged.decode, peak: peak, elapsed: elapsed,
                first: first, tokens: tokens
            )
            let data = try JSONEncoder().encode(result)
            FileHandle.standardOutput.write(data + Data([10]))
        }
    }
}
