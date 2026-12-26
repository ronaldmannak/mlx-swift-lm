// Copyright © 2026 PicoMLX. All rights reserved.

import BenchmarkHelpers
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// Decodes the same tokenized chats, one of text and one with an image and a clip, on a whole
/// model or one rank of a distributed group. As in a cluster, only the host loads the vision
/// tower. The text prompt comes from the checkpoint's chat template with thinking disabled.
func reportQwen4Checkpoint(at directory: URL) async throws {
    let group =
        ProcessInfo.processInfo.environment["MLX_RANK"] == nil
        ? nil : try MLXDistributed.initialize(backend: .ring, strict: true)
    var configuration = ResolvedModelConfiguration(directory: directory)
    configuration.tensorParallelGroup = group
    let host = try group?.rank ?? 0 == 0
    let context =
        if host {
            try await VLMModelFactory.shared._load(
                configuration: configuration, tokenizerLoader: NoOpTokenizerLoader())
        } else {
            try await LLMModelFactory.shared._load(
                configuration: configuration, tokenizerLoader: NoOpTokenizerLoader())
        }
    let model = context.model
    guard host ? model is Qwen4MoE : model is Qwen4ExpModel else {
        throw ModelFactoryError.invalidConfiguration("Expected a Qwen4 MoE checkpoint")
    }

    if let group {
        // Both ranks must finish loading before either schedules the first GPU forward.
        eval(MLXDistributed.allSum(MLXArray(Int32(1)), group: group))
    }

    let parameters = model.parameters().flattened()
    let gate = parameters.first { $0.0 == "model.layers.0.mlp.switch_mlp.gate_proj.weight" }
    guard let gate, gate.1.ndim == 3 else {
        throw ModelFactoryError.invalidConfiguration("Missing routed expert gate projection")
    }
    let bytes = parameters.reduce(0) { $0 + $1.1.nbytes }
    // “What is the capital of France? Answer in one short sentence.”
    var tokens: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846,
        198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 2716, 11316, 13, 248046,
        198, 248045, 74455, 198, 248068, 248069,
    ]
    let cache = try model.newCache(parameters: nil)
    var generated = [Int]()
    for _ in 0 ..< 16 {
        let logits = model.nextTokenLogits(
            LMInput.Text(tokens: MLXArray(tokens).reshaped(1, -1)), cache: cache, state: nil)
        let next = argMax(logits.logits[0, -1]).item(Int.self)
        generated.append(next)
        if context.configuration.eosTokenIds.contains(next) { break }
        tokens = [Int32(next)]
    }
    var report: [String: Any] = try [
        "rank": group?.rank ?? 0, "size": group?.size ?? 1, "expertWidth": gate.1.dim(1),
        "parameterBytes": bytes, "tokens": generated,
        "endedOnEOS": generated.last.map(context.configuration.eosTokenIds.contains) ?? false,
    ]

    // “Describe the image and the video.” Each temporal group has its own vision markers.
    func vision(_ token: Int32) -> [Int32] {
        [248053] + [Int32](repeating: token, count: 4) + [248054]
    }
    let user: [Int32] = [248045, 846, 198]
    let question: [Int32] = [72240, 279, 2099, 321, 279, 2678, 13, 248046, 198]
    let assistant: [Int32] = [248045, 74455, 198, 248068, 248069]
    let ids =
        user + vision(248056) + vision(248057) + vision(248057) + question + assistant
    try report.merge(
        mediaReport(
            model: model, ids: ids, media: [248056, 248057], image: THW(1, 4, 4),
            video: THW(2, 4, 4), patchWidth: 2 * 3 * 16 * 16, stepSize: 8, group: group)
    ) { $1 }
    let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
}
