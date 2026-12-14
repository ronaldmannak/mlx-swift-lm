import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// The host encodes a 3 by 5 patch grid. A text-only peer sees just the projected rows.
func deepseekImageParity(group: MLXDistributed.Group) async throws -> [String: Any] {
    guard let path = ProcessInfo.processInfo.environment["MLX_TEST_CHECKPOINT_DIR"] else {
        throw ModelFactoryError.invalidConfiguration("Run Tests/ShardedDecodeParity/run.sh")
    }
    let directory = URL(fileURLWithPath: path).appending(component: "vision")
    let config = Data(
        """
        {
            "model_type": "deepseek_v41", "image_token_id": 127,
            "text_config": \(deepseekFixtureText),
            "vision_config": {
                "num_hidden_layers": 1, "num_attention_heads": 2, "hidden_size": 32,
                "intermediate_size": 64, "patch_size": 2, "downsample_ratio": 2
            }
        }
        """.utf8)
    // Two projected rows of three patches plus newlines, start and end delimiters.
    let ids: [Int] = [3, 17] + Array(repeating: 127, count: 10) + [8, 29]
    let tokens = MLXArray(ids).reshaped(1, -1)
    let next = MLXArray([Int32(23)]).reshaped(1, 1)
    let prefill = PrefillParameters(stepSize: 5)
    let host = try group.rank == 0
    let model: any LanguageModel & TensorParallelImageModel
    var expected: MLXArray?
    var prompt: LMInput?
    if host {
        let args = try JSONDecoder().decode(DeepseekV41VLMConfiguration.self, from: config)
        MLXRandom.seed(41)
        let reference = DeepseekV41VLM(args)
        try initializeDeepseekWeights(reference)
        reference.train(false)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try save(
            arrays: Dictionary(uniqueKeysWithValues: reference.parameters().flattened()),
            url: directory.appending(component: "model.safetensors"))

        let pixels = MLXArray((0 ..< 180).map { Float(($0 * 13) % 31 - 15) / 16 }).reshaped(15, 12)
        let input = LMInput(
            text: .init(tokens: tokens), image: .init(pixels: pixels, frames: [THW(1, 3, 5)]))
        prompt = input
        let cache = try reference.newCache(parameters: nil)
        let prepared = try reference.prepare(input, cache: cache, state: nil, prefill: prefill)
        guard case .logits(let output) = prepared else {
            throw ModelFactoryError.invalidConfiguration("Expected DeepSeek image logits")
        }
        expected = stacked([output.logits[0, -1], reference(next, cache: cache)[0, -1]])
        expected?.eval()
        model = DeepseekV41VLM(args)
    } else {
        model = DeepseekV41Model(
            try JSONDecoder().decode(DeepseekV41Configuration.self, from: config))
    }

    // The sum broadcasts the reference logits and waits for the checkpoint to be ready.
    let whole = MLXDistributed.allSum(expected ?? .zeros([2, 128]), group: group)
    eval(whole)
    try await loadShardedWeights(modelDirectory: directory, model: model, group: group)
    model.train(false)
    let indices = ids.indices.filter { ids[$0] == model.imagePlaceholderID }
    let shape = [indices.count, model.imageFeatureWidth]
    guard shape == [10, 64], model.imagePositionWidth == 0 else {
        throw ModelFactoryError.invalidConfiguration("Unexpected DeepSeek image geometry")
    }
    let local: MLXArray
    if let prompt, let encoder = model as? any TensorParallelImageEncoder {
        let encoded = try encoder.encodeImages(prompt)
        guard encoded.indices == indices, encoded.features.shape == shape, encoded.positions == nil
        else {
            throw ModelFactoryError.invalidConfiguration("Invalid DeepSeek image rows")
        }
        local = encoded.features
    } else {
        guard !host, !model.parameters().flattened().contains(where: { $0.0.hasPrefix("vision.") })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Expected the vision tower on rank zero only")
        }
        local = .zeros(shape)
    }
    let features = MLXDistributed.allSum(local, group: group)
    eval(features)
    let rows = TensorParallelImageInput(features: features, indices: indices, positions: nil)
    let cache = try model.newCache(parameters: nil)
    func forward(_ range: Range<Int>) -> MLXArray {
        model.imageLogits(tokens: tokens[0..., range], input: rows.slice(range), cache: cache)
    }
    let consumed = try prefill.forEachChunk(total: ids.count) { range in
        _ = forward(range)
        eval(cache)
    }
    let logits = forward(consumed ..< ids.count)
    let actual = [logits[0, -1], model(next, cache: cache)[0, -1]]
    eval(actual)
    let gate = "model.layers.0.mlp.experts.switch_mlp.gate_proj.weight"
    let key = host ? "language_model." + gate : gate
    let count = model.parameters().flattened().first { $0.0 == key }?.1.dim(1) ?? 0
    return parityReport(whole: [whole[0], whole[1]], sharded: actual, gateRows: count)
}
