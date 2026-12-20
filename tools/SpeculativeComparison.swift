// Release checkpoint comparison for the Pico fork and the upstream Qwen control.
// The oQ4e Qwen checkpoint uses zero-centered norms. Supply token IDs, never raw text.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

@main struct Compare {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count >= 5, let n = Int(args[3]), n >= 2,
            args.dropFirst(4).allSatisfy({ Int($0).map { (0 ... 4).contains($0) } ?? false })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected MODEL TOKENS.json COUNT DEPTH...")
        }
        let dir = URL(fileURLWithPath: args[1])
        let data = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let decoder = JSONDecoder()
        let base = try decoder.decode(BaseConfiguration.self, from: data)
        Memory.cacheLimit = 512 << 20
        let target = try await LLMTypeRegistry.shared.createModel(
            configuration: data, modelType: base.modelType)
        #if STOCK_QWEN
        try await loadWeights(
            modelDirectory: dir, model: target, perLayerQuantization: base.perLayerQuantization)
        #else
        var policy = Qwen4NGramPolicy.resident
        if ProcessInfo.processInfo.environment["BACKED_NGRAM"] == "1" {
            guard let plan = try Qwen4NGramPlan.prepare(in: dir) else {
                throw ModelFactoryError.invalidConfiguration("Expected file-backed tables")
            }
            policy = .fileBacked(plan)
        }
        try await loadWeights(
            modelDirectory: dir, model: target, perLayerQuantization: base.perLayerQuantization,
            qwen4NGramPolicy: policy)
        #endif
        // Loading weights directly skips the inference boundary in ModelContext.
        target.train(false)
        let prompt = try decoder.decode(
            [Int].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
        guard !prompt.isEmpty else { throw ModelFactoryError.invalidConfiguration("Empty prompt") }
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let config = json?["text_config"] as? [String: Any] ?? json
        guard let size = config?["vocab_size"] as? Int, size <= Int(Int32.max),
            prompt.allSatisfy({ $0 >= 0 && $0 < size })
        else {
            throw ModelFactoryError.invalidConfiguration("Token outside target vocabulary")
        }
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        #if STOCK_QWEN
        let draft = try Qwen4ExpMTPDraftModel(modelType: base.modelType, configuration: data)
        try await loadWeights(
            modelDirectory: dir, model: draft, perLayerQuantization: base.perLayerQuantization)
        draft.train(false)
        #else
        var draft: (any MTPDrafterModel)?
        var head: Qwen4MTPHead?
        var predictor: NemoChonkPredictor?
        if let nano = target as? NemoChonkModel {
            predictor = try NemoChonkPredictor(target: nano, directory: dir)
        } else {
            let model: any BaseLanguageModel
            if target is Qwen4ExpModel {
                let h = Qwen4MTPHead(
                    try decoder.decode(Qwen4ExpConfiguration.self, from: data), deltaNorms: true)
                head = h
                model = h
            } else {
                let d = try Inkling2DSparkDraftModel(modelType: base.modelType, configuration: data)
                draft = d
                model = d
            }
            try await loadWeights(
                modelDirectory: dir, model: model, perLayerQuantization: base.perLayerQuantization)
            model.train(false)
        }
        #endif
        let env = ProcessInfo.processInfo.environment
        let matchCache = env["MATCH_PREFILL"] == "1"
        let unchunked = env["UNCHUNKED_PREFILL"] == "1"
        for k in args.dropFirst(4).map({ Int($0)! }) {
            var params = GenerateParameters(maxTokens: n, temperature: 0)
            if matchCache || unchunked {
                params.prefill = .init(stepSize: prompt.count + 1, chunking: .unchunked)
            }
            #if !STOCK_QWEN
            if draft != nil && matchCache && k == 0 {
                params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 4))
            }
            #endif
            Stream.defaultStream(.gpu).synchronize()
            let start = Date()
            var first = start
            var ids = [Int]()
            var accepted = 0
            var proposed = 0
            func append(_ id: Int) {
                ids.append(id)
                if ids.count == 1 { first = Date() }
            }
            if k == 0 {
                var it = try TokenIterator(input: input, model: target, parameters: params)
                while ids.count < n, let t = it.next() { append(t) }
            } else {
                #if STOCK_QWEN
                guard k == 1 else {
                    throw ModelFactoryError.invalidConfiguration("Stock width is two")
                }
                var it = try MTPSpeculativeTokenIterator(
                    input: input, mainModel: target, drafter: draft, parameters: params,
                    blockSize: k + 1)
                while ids.count < n, let t = it.next() { append(t) }
                if let reason = it.passthroughReason { print("FALLBACK", reason) }
                accepted = it.acceptedCount
                proposed = it.proposedCount
                #else
                if let h = head, let qwen = target as? Qwen4ExpModel {
                    let it = try Qwen4MTPGreedyIterator(
                        target: qwen, head: h, prompt: prompt, draftCount: k)
                    while ids.count < n, let t = it.next() { append(t) }
                    accepted = it.accepted
                    proposed = it.proposed
                } else if let p = predictor {
                    let it = try NemoChonkMTPGreedyIterator(
                        predictor: p, prompts: [prompt], draftCount: k)
                    while ids.count < n, let t = it.next() { append(t[0]) }
                    accepted = it.accepted
                    proposed = it.proposed
                } else {
                    guard let draft else {
                        throw ModelFactoryError.invalidConfiguration("Missing draft model")
                    }
                    let rewind = unchunked ? max(4, k + 1) : k + 1
                    params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: rewind))
                    var it = try MTPSpeculativeTokenIterator(
                        input: input, mainModel: target, drafter: draft, parameters: params,
                        blockSize: k + 1
                    )
                    while ids.count < n, let t = it.next() { append(t) }
                    if let reason = it.passthroughReason { print("FALLBACK", reason) }
                    accepted = it.acceptedCount
                    proposed = it.proposedCount
                }
                #endif
            }
            Stream.defaultStream(.gpu).synchronize()
            let elapsed = Date().timeIntervalSince(first)
            print(
                "BENCH", k, first.timeIntervalSince(start), Double(ids.count - 1) / elapsed,
                accepted,
                proposed, ids)
            fflush(stdout)
        }
    }
}
