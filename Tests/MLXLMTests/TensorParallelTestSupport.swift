// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import XCTest

/// Checks every tensor-parallel model shares. One test process can only form a group of
/// one, where every shard is the whole weight, so these cover the sharded code path and its
/// checks; splitting weights across processes needs a multi-process run.
///
/// `makeModel(quantized)` builds a seeded model with evaluated random weights.
func assertShardingKeepsTheModel<Model: LanguageModel & TensorParallelModel>(
    _ makeModel: (Bool) throws -> Model, file: StaticString = #filePath, line: UInt = #line
) throws {
    for quantized in [false, true] {
        let model = try makeModel(quantized)
        let whole = try shardingLogits(model)
        try model.shard(group: MLXDistributed.initialize())
        assertClose(
            try shardingLogits(model), whole, tolerance: 1e-4,
            "\(quantized ? "4-bit" : "float") sharded path", file: file, line: line)
    }

    // Sharding again would split the shards a second time.
    let sharded = try makeModel(false)
    let group = try MLXDistributed.initialize()
    try sharded.shard(group: group)
    let shardedLogits = try shardingLogits(sharded)
    XCTAssertThrowsError(try sharded.shard(group: group), file: file, line: line) { error in
        XCTAssertEqual(error as? TensorParallelError, .alreadySharded, file: file, line: line)
    }
    assertClose(
        try shardingLogits(sharded), shardedLogits, tolerance: 0, "after a refused call",
        file: file, line: line)
}

/// Last-position logits after a prompt and after each of three decode steps.
func shardingLogits(_ model: any LanguageModel) throws -> [MLXArray] {
    let cache = try model.newCache(parameters: nil)
    return [[3, 17, 42, 8, 29, 51], [7], [23], [60]].map { (tokens: [Int32]) in
        let out = model(MLXArray(tokens).reshaped(1, -1), cache: cache)[0, -1]
        eval(out)
        return out
    }
}

func assertClose(
    _ actual: [MLXArray], _ expected: [MLXArray], tolerance: Float, _ label: String,
    file: StaticString = #filePath, line: UInt = #line
) {
    XCTAssertEqual(actual.count, expected.count, file: file, line: line)
    for (step, (a, e)) in zip(actual, expected).enumerated() {
        XCTAssertLessThanOrEqual(
            abs(a - e).max().item(Float.self), tolerance, "\(label), step \(step)",
            file: file, line: line)
    }
}

/// A model of `type` decoded from `json`, with seeded random weights, quantized if asked.
func makeShardingModel<Model: Module, Configuration: Decodable>(
    _ json: String, configuration: Configuration.Type, quantized: Bool,
    _ makeModel: (Configuration) -> Model
) throws -> Model {
    MLXRandom.seed(11)
    let model = makeModel(try JSONDecoder().decode(configuration, from: Data(json.utf8)))
    if quantized {
        quantize(model: model, groupSize: 64, bits: 4)
    }
    eval(model)
    return model
}

/// Run both roles in one process, or launch the same test twice with MLX_TEST_IMAGE_RING=1,
/// MLX_RANK=0/1 and a shared MLX_HOSTFILE to split the model across two local processes.
///
/// `videoToken` is the placeholder of a prompt with video. The members do not know it: they place
/// video rows by index.
func assertShardedImageParity(
    config: Data, processor: Data, input: LMInput, videoToken: Int? = nil,
    file: StaticString = #filePath, line: UInt = #line,
    fixture: () throws -> (any LanguageModel, [String: MLXArray])
) async throws -> TensorParallelImageInput {
    let env = ProcessInfo.processInfo.environment
    let ring = env["MLX_TEST_IMAGE_RING"] == "1"
    let directory: URL
    if ring {
        let hostfile = try XCTUnwrap(env["MLX_HOSTFILE"])
        directory = URL(fileURLWithPath: hostfile).appendingPathExtension("image-test")
    } else {
        directory = FileManager.default.temporaryDirectory
            .appending(component: "ShardedImage-\(UUID().uuidString)")
    }
    let group = try MLXDistributed.initialize(backend: ring ? .ring : .any, strict: ring)
    let rank = try group.rank
    guard try group.size == (ring ? 2 : 1) else {
        throw ModelFactoryError.invalidConfiguration("Unexpected image test group size")
    }
    if rank == 0 {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    }
    defer { if rank == 0 { try? FileManager.default.removeItem(at: directory) } }

    let prefill = PrefillParameters(stepSize: 4)
    let next = MLXArray([Int32(7)]).reshaped(1, 1)
    var expected: MLXArray?
    if rank == 0 {
        let (reference, weights) = try fixture()
        try config.write(to: directory.appending(component: "config.json"))
        try processor.write(to: directory.appending(component: "processor_config.json"))
        try save(arrays: weights, url: directory.appending(component: "model.safetensors"))

        let cache = try reference.newCache(parameters: nil)
        let result = try reference.prepare(input, cache: cache, state: nil, prefill: prefill)
        guard case .logits(let output) = result else {
            throw ModelFactoryError.invalidConfiguration("An image prompt should return logits")
        }
        expected = stacked([output.logits[0, -1], reference(next, cache: cache)[0, -1]])
        expected?.eval()
    }
    // Both ranks read the host's checkpoint. A sum with a zero peer broadcasts its tensors.
    eval(MLXDistributed.allSum(MLXArray(Int32(1)), group: group))
    func broadcast(_ value: MLXArray?, _ shape: [Int], _ dtype: DType = .float32) -> MLXArray {
        let result = MLXDistributed.allSum(value ?? .zeros(shape, dtype: dtype), group: group)
        eval(result)
        return result
    }

    var configuration = ResolvedModelConfiguration(directory: directory)
    configuration.tensorParallelGroup = group
    let tokens = input.text.tokens
    let ids = tokens.asArray(Int.self)
    var image: TensorParallelImageInput?
    for role in ring ? [rank] : [0, 1] {
        let context =
            if role == 0 {
                try await VLMModelFactory.shared._load(
                    configuration: configuration, tokenizerLoader: TestTokenizerLoader())
            } else {
                try await LLMModelFactory.shared._load(
                    configuration: configuration, tokenizerLoader: TestTokenizerLoader())
            }
        XCTAssertTrue(context.configuration.tensorParallelGroup === group, file: file, line: line)
        let model = try XCTUnwrap(context.model as? any (LanguageModel & TensorParallelImageModel))
        XCTAssertThrowsError(try model.shard(group: group), file: file, line: line) { error in
            XCTAssertEqual(error as? TensorParallelError, .alreadySharded, file: file, line: line)
        }
        if role == 0 {
            let host = try XCTUnwrap(model as? any TensorParallelImageEncoder)
            if let videoToken {
                XCTAssertEqual(host.videoPlaceholderID, videoToken, file: file, line: line)
            }
            image = try host.encodeImages(input)
        } else {
            XCTAssertFalse(model.parameters().flattened().contains { $0.0.contains("vision") })
        }
        let indices = ids.indices.filter {
            ids[$0] == model.imagePlaceholderID || ids[$0] == videoToken
        }
        if ring {
            let features = broadcast(image?.features, [indices.count, model.imageFeatureWidth])
            let width = model.imagePositionWidth
            let positions =
                width == 0 ? nil : broadcast(image?.positions, [ids.count, width], .int32)
            image = .init(
                features: features, indices: image?.indices ?? indices, positions: positions)
        }
        let rows = try XCTUnwrap(image)
        XCTAssertEqual(rows.indices, indices, file: file, line: line)
        XCTAssertEqual(rows.features.dim(1), model.imageFeatureWidth, file: file, line: line)
        XCTAssertEqual(
            rows.positions?.dim(1) ?? 0, model.imagePositionWidth, file: file, line: line)
        let cache = try model.newCache(parameters: nil)
        func forward(_ range: Range<Int>) -> MLXArray {
            model.imageLogits(tokens: tokens[0..., range], input: rows.slice(range), cache: cache)
        }
        let consumed = try prefill.forEachChunk(total: tokens.size) { range in
            _ = forward(range)
            eval(cache)
        }
        let logits = forward(consumed ..< tokens.size)
        let actual = stacked([logits[0, -1], model(next, cache: cache)[0, -1]])
        eval(actual)
        let target = broadcast(expected, actual.shape)
        assertClose(
            [actual], [target], tolerance: 1e-4, role == 0 ? "host" : "member",
            file: file, line: line)
    }
    return try XCTUnwrap(image)
}
