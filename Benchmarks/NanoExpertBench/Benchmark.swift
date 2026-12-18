import Foundation
import MLX
import MLXLLM
import MLXLMCommon

@main struct Bench {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 7, let limit = Int(args[3]), limit >= 2,
            let repeats = Int(args[4]), repeats > 0, let mib = Int(args[6]),
            (0 ... 65536).contains(mib), ["resident", "demand", "early"].contains(args[5])
        else {
            throw ModelFactoryError.invalidConfiguration(
                "NanoExpertBench MODEL PROMPTS.json TOKENS REPEATS resident|demand|early CACHE_MiB")
        }
        let dir = URL(fileURLWithPath: args[1])
        let data = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let model: any LanguageModel
        Memory.cacheLimit = 512 << 20
        let start = Date()
        if args[5] != "resident" {
            model = try NemoChonkModel.streaming(
                directory: dir, cacheBytes: mib << 20, prefetch: args[5] == "early")
        } else {
            model = try await LLMTypeRegistry.shared.createModel(
                configuration: data, modelType: base.modelType)
            try await loadWeights(
                modelDirectory: dir, model: model, perLayerQuantization: base.perLayerQuantization)
        }
        print("loaded", Date().timeIntervalSince(start), Memory.activeMemory)
        let prompts = try JSONDecoder().decode(
            [[Int]].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
        guard let first = prompts.first, !first.isEmpty, prompts.count <= 2,
            prompts.allSatisfy({
                $0.count == first.count && $0.allSatisfy { (0 ..< 262144).contains($0) }
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected one or two equal-length token rows")
        }
        for _ in 0 ..< repeats {
            let cache = try model.newCache(parameters: nil)
            let rows = prompts.count
            var x = MLXArray(prompts.flatMap { $0 }).reshaped(rows, -1)
            var output = [[Int]]()
            let nemo = model as? NemoChonkModel
            let initialBytes = nemo?.stagedExpertBytes
            let initialStats = nemo?.expertStatistics
            let begin = Date()
            var first = begin
            for i in 0 ..< limit {
                let y = model.nextTokenLogits(.init(tokens: x), cache: cache, state: nil).logits
                x = argMax(y[0..., -1, 0...], axis: -1).reshaped(rows, 1)
                eval(x)
                output.append(x.asArray(Int.self))
                if i == 0 { first = Date() }
            }
            let seconds = Date().timeIntervalSince(first)
            if let nemo, let initialBytes, let initialStats {
                let stats = nemo.expertStatistics
                let bytes = nemo.stagedExpertBytes
                print(
                    "stats",
                    (
                        requests: stats.requests - initialStats.requests,
                        misses: stats.misses - initialStats.misses, allocated: stats.allocated
                    ))
                print(
                    "staged_bytes",
                    (
                        prefill: bytes.prefill - initialBytes.prefill,
                        decode: bytes.decode - initialBytes.decode
                    ))
            }
            print(
                "ttft", first.timeIntervalSince(begin), "decode",
                Double(rows * (limit - 1)) / seconds, "peak", Memory.peakMemory, "tokens", output)
        }
    }
}
