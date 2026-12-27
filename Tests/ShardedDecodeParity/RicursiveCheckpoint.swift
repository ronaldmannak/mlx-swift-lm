import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Check the weight loader and uneven prompt positions through sliding-window rollover.
func ricursiveParity(group: MLXDistributed.Group, bits: Int?) async throws -> [String: Any] {
    let args = try JSONDecoder().decode(
        RicursiveConfiguration.self,
        from: Data(
            """
            {"model_type":"ricursive","vocab_size":128,"hidden_size":128,"intermediate_size":256,
             "num_hidden_layers":5,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,
             "sliding_window":8,"use_gated_attention":true,"gate_full_precision":true,
             "use_valres":true,"ffn_clamp_threshold":2.0,"embed_scale":11.313708}
            """.utf8))
    MLXRandom.seed(23)
    let reference = RicursiveModel(args)
    reference.train(false)
    if let bits { quantize(model: reference, groupSize: 64, bits: bits) }
    eval(reference)
    let whole = try decode(reference, batched: true)
    let original = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())

    guard let root = ProcessInfo.processInfo.environment["MLX_TEST_CHECKPOINT_DIR"] else {
        throw ModelFactoryError.invalidConfiguration("Run Tests/ShardedDecodeParity/run.sh")
    }
    let directory = URL(fileURLWithPath: root).appending(component: "ricursive-\(bits ?? 0)")
    if try group.rank == 0 {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try save(arrays: original, url: directory.appending(component: "model.safetensors"))
    }
    eval(MLXDistributed.allSum(MLXArray(Int32(1)), group: group))
    let model = RicursiveModel(args)
    try await loadShardedWeights(
        modelDirectory: directory, model: model, group: group,
        quantization: bits.map { .init(groupSize: 64, bits: $0) })
    model.train(false)

    let shard = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    let axes: [Substring: Int] = [
        "q_proj": 0, "k_proj": 0, "v_proj": 0, "g_proj": 0, "o_proj": 1,
        "gate_proj": 0, "up_proj": 0, "down_proj": 1,
    ]
    guard model.isSharded, shard.count == original.count, model.kvHeads == [1, 1, 1, 1, 1] else {
        throw ModelFactoryError.invalidConfiguration("Unexpected Ripple shard layout")
    }
    for (path, tensor) in original {
        var shape = tensor.shape
        if let key = path.split(separator: ".").dropLast().last, let axis = axes[key] {
            shape[axis] /= 2
        }
        guard shard[path]?.shape == shape else {
            throw ModelFactoryError.invalidConfiguration("Expected \(path) shape \(shape)")
        }
    }

    let cache = try model.newCache(parameters: nil)
    let logits = model(MLXArray([Int32(3), 17, 42]).reshaped(1, -1), cache: cache)
    eval(logits, cache)
    guard cache.allSatisfy({ $0.currentKeyValues()?.keys.shape == [1, 1, 3, 32] }) else {
        throw ModelFactoryError.invalidConfiguration("Unexpected Ripple KV shard")
    }
    let gateRows = shard["model.layers.0.mlp.gate_proj.weight"]?.dim(0) ?? 0
    return try parityReport(
        whole: whole, sharded: decode(model, batched: true), gateRows: gateRows)
}
