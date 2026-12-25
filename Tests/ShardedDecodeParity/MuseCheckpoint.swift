// Copyright © 2026 PicoMLX. All rights reserved.

import BenchmarkHelpers
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// Load the real Muse checkpoint through the same two factory paths as the cluster.
func reportMuseCheckpoint(at directory: URL) async throws {
    let group =
        ProcessInfo.processInfo.environment["MLX_RANK"] == nil
        ? nil : try MLXDistributed.initialize(backend: .ring, strict: true)
    let rank = try group?.rank ?? 0
    var configuration = ResolvedModelConfiguration(directory: directory)
    configuration.tensorParallelGroup = group
    let context: ModelContext
    if rank == 0 {
        context = try await VLMModelFactory.shared._load(
            configuration: configuration, tokenizerLoader: NoOpTokenizerLoader())
    } else {
        let registry = ModelTypeRegistry<any LanguageModel>(creators: [
            "muse_glimmer": { data in
                MuseGlimmer(
                    try JSONDecoder().decode(MuseGlimmerConfiguration.self, from: data),
                    languageOnly: true)
            }
        ])
        let factory = LLMModelFactory(typeRegistry: registry, modelRegistry: LLMRegistry.shared)
        context = try await factory._load(
            configuration: configuration, tokenizerLoader: NoOpTokenizerLoader())
    }
    guard let model = context.model as? MuseGlimmer else {
        throw ModelFactoryError.invalidConfiguration("Expected Muse-Glimmer")
    }
    let parameters = model.parameters().flattened()
    let gate = parameters.first {
        $0.0 == "language_model.model.layers.0.self_attn.gate_proj.weight"
    }
    guard let gate,
        group == nil || parameters.contains(where: { $0.0.hasPrefix("vision_") }) == (rank == 0)
    else {
        throw ModelFactoryError.invalidConfiguration("Invalid Muse shard")
    }
    // An image, then a clip of one temporal group. Muse Glimmer 1.5 averages 2x2 merged patches.
    let ids = MLXArray([Int32(200000), 200092, 16, 11, 200091, 17, 11]).reshaped(1, -1)
    let input = LMInput(
        text: .init(tokens: ids),
        image: .init(
            pixels: .ones([4, 2 * 3 * 14 * 14]), frames: [THW(1, 2, 2)]),
        video: .init(
            pixels: MLXArray.ones([16, 2 * 3 * 14 * 14]) * -0.5, frames: [THW(1, 4, 4)]))
    let cache = try model.newCache(parameters: nil)
    var logits: MLXArray
    if let group {
        let local =
            try rank == 0
            ? model.encodeImages(input).features.asType(.float32)
            : MLXArray.zeros([2, model.imageFeatureWidth])
        let features = MLXDistributed.allSum(local, group: group)
        eval(features)
        let image = TensorParallelImageInput(features: features, indices: [1, 4], positions: nil)
        _ = model.imageLogits(tokens: ids[0..., ..<3], input: image.slice(0 ..< 3), cache: cache)
        eval(cache)
        logits = model.imageLogits(
            tokens: ids[0..., 3...], input: image.slice(3 ..< 7), cache: cache)
    } else {
        guard
            case .logits(let result) = try model.prepare(
                input, cache: cache, state: nil, prefill: .init(stepSize: 3))
        else {
            throw ModelFactoryError.invalidConfiguration("Expected Muse image logits")
        }
        logits = result.logits
    }
    var generated = [Int]()
    for _ in 0 ..< 8 {
        let token = argMax(logits[0, -1]).item(Int.self)
        generated.append(token)
        logits = model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
    }
    let report: [String: Any] = try [
        "rank": rank, "size": group?.size ?? 1, "gateRows": gate.1.dim(0),
        "parameterBytes": parameters.reduce(0) { $0 + $1.1.nbytes }, "tokens": generated,
    ]
    let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
}
