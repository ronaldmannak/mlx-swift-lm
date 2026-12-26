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
    // An image, then a clip of two temporal groups. Muse Glimmer 1.5 averages 2x2 merged patches.
    let clip = [Int32](repeating: 200091, count: 4)
    let ids =
        [200000] + [Int32](repeating: 200092, count: 4) + [16, 11] + clip + [17] + clip
        + [17, 11]
    var report: [String: Any] = try [
        "rank": rank, "size": group?.size ?? 1, "gateRows": gate.1.dim(0),
        "parameterBytes": parameters.reduce(0) { $0 + $1.1.nbytes },
    ]
    try report.merge(
        mediaReport(
            model: model, ids: ids, media: [200092, 200091], image: THW(1, 4, 4),
            video: THW(2, 8, 8), patchWidth: 2 * 3 * 14 * 14, stepSize: 4, group: group)
    ) { $1 }
    let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
}

/// Decodes 8 tokens after a prompt with an image and a clip of two different temporal groups. The
/// host encodes the media, and every rank places the same rows. A whole model also reports the
/// logits with the clip's groups swapped, which shows how much their order matters.
func mediaReport(
    model: any LanguageModel, ids: [Int32], media: Set<Int32>, image: THW, video: THW,
    patchWidth: Int, stepSize: Int, group: MLXDistributed.Group?
) throws -> [String: Any] {
    /// Patches that differ in brightness, within a range of their own.
    func pixels(_ range: Range<Float>, _ patches: Int, key: UInt64) -> MLXArray {
        MLXRandom.uniform(range, [patches, 1], key: MLXRandom.key(key))
            + MLXRandom.uniform(-0.1 ..< 0.1, [patches, patchWidth], key: MLXRandom.key(key + 1))
    }
    let tokens = MLXArray(ids).reshaped(1, -1)
    let groups = [
        pixels(-0.9 ..< -0.2, video.h * video.w, key: 1),
        pixels(0.2 ..< 0.9, video.h * video.w, key: 3),
    ]
    func input(_ groups: [MLXArray]) -> LMInput {
        LMInput(
            text: .init(tokens: tokens),
            image: .init(pixels: pixels(-0.5 ..< 0.5, image.product, key: 5), frames: [image]),
            video: .init(pixels: concatenated(groups, axis: 0), frames: [video]))
    }
    let prefill = PrefillParameters(stepSize: stepSize)

    func whole(_ input: LMInput, _ cache: [KVCache]) throws -> MLXArray {
        guard
            case .logits(let result) = try model.prepare(
                input, cache: cache, state: nil, prefill: prefill)
        else {
            throw ModelFactoryError.invalidConfiguration("Expected logits for a media prompt")
        }
        return result.logits
    }

    /// The passes that ``whole(_:_:)`` makes: the last token has one of its own.
    func split(_ input: LMInput, _ cache: [KVCache], _ group: MLXDistributed.Group) throws
        -> MLXArray
    {
        guard let shard = model as? any TensorParallelImageModel else {
            throw ModelFactoryError.invalidConfiguration("Expected a model that takes media rows")
        }
        let encoded =
            try group.rank == 0
            ? (model as? any TensorParallelImageEncoder)?.encodeImages(input) : nil
        func broadcast(_ value: MLXArray?, _ shape: [Int], _ dtype: DType) -> MLXArray {
            let local = value?.asType(dtype) ?? .zeros(shape, dtype: dtype)
            eval(local)
            let sum = MLXDistributed.allSum(local, group: group)
            eval(sum)
            return sum
        }
        let indices = ids.indices.filter { media.contains(ids[$0]) }
        let width = shard.imagePositionWidth
        let rows = TensorParallelImageInput(
            features: broadcast(
                encoded?.features, [indices.count, shard.imageFeatureWidth], .float32),
            indices: indices,
            positions: width == 0
                ? nil : broadcast(encoded?.positions, [ids.count, width], .int32))
        func forward(_ range: Range<Int>) -> MLXArray {
            shard.imageLogits(tokens: tokens[0..., range], input: rows.slice(range), cache: cache)
        }
        let consumed = try prefill.forEachChunk(total: ids.count) { range in
            _ = forward(range)
            eval(cache)
        }
        return forward(consumed ..< ids.count)
    }

    func last(_ logits: MLXArray) -> [Float] {
        logits[0, -1].asType(.float32).asArray(Float.self)
    }
    let cache = try model.newCache(parameters: nil)
    var logits =
        if let group { try split(input(groups), cache, group) } else {
            try whole(input(groups), cache)
        }
    var report: [String: Any] = ["mediaLogits": last(logits)]
    var generated = [Int]()
    for _ in 0 ..< 8 {
        let token = argMax(logits[0, -1]).item(Int.self)
        generated.append(token)
        logits = model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
    }
    report["mediaTokens"] = generated
    if group == nil {
        report["swappedLogits"] = last(
            try whole(input(groups.reversed()), try model.newCache(parameters: nil)))
    }
    return report
}
