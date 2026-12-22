import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class LFM3ReferenceTests: XCTestCase {
    private func makeModel(
        configuration: String = LFM3ReferenceValues.configuration, residualScale: Float = 1
    ) throws -> LFM3Model {
        let config = try JSONDecoder().decode(
            LFM3Configuration.self, from: Data(configuration.utf8))
        let model = LFM3Model(config)
        var weights = [String: MLXArray]()
        // Match the Python oracle independently of module traversal order.
        for (i, entry) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }).enumerated() {
            let (name, parameter) = entry
            let shift: Float = parameter.ndim == 1 && parameter.size == config.hiddenSize ? 1 : 0
            let values = (0 ..< parameter.size).map { Float(($0 + i * 3) % 17 - 8) / 32 + shift }
            let scale: Float = name.contains(".post_") ? residualScale : 1
            weights[name] = MLXArray(values.map { $0 * scale }, parameter.shape)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return model
    }

    func testLongContextChunking() throws {
        guard ProcessInfo.processInfo.environment["MLX_LFM3_LONG_CONTEXT"] == "1" else {
            throw XCTSkip("Set MLX_LFM3_LONG_CONTEXT=1 for 4K, 16K and 32K cache checks")
        }
        let model = try makeModel()
        let config = model.configuration
        for length in [4096, 16384, 32768] {
            let tokens = MLXArray((0 ..< length).map { Int32(($0 * 7 + 3) % 16) }).reshaped(
                1, length)
            var results = [MLXArray]()
            for chunkSize in [257, 512] {
                let cache = try model.newCache(parameters: nil)
                for start in stride(from: 0, to: length, by: chunkSize) {
                    let hidden = model.hiddenStates(
                        tokens[0..., start ..< min(start + chunkSize, length)], cache: cache)
                    eval(hidden)
                }
                let output = model(MLXArray([Int32(1)]).reshaped(1, 1), cache: cache)
                eval(output)
                results.append(output)
                for (i, layerCache) in cache.enumerated() {
                    if config.layerTypes[i] == .conv {
                        XCTAssertEqual(
                            (layerCache as? MambaCache)?[0]?.dim(1), config.convLCache - 1)
                    } else {
                        XCTAssertEqual(layerCache.offset, length + 1)
                        if config.layerTypes[i] == .slidingAttention {
                            XCTAssertLessThanOrEqual(
                                layerCache.state[0].dim(2), config.slidingWindow)
                        }
                    }
                }
            }
            let error = abs(results[0] - results[1]).max().item(Float.self)
            print("LFM3 context \(length): final-logit max_abs=\(error)")
            XCTAssertLessThan(error, MatmulPrecision.splitTolerance)
            XCTAssertTrue(all(isFinite(results[0])).item(Bool.self))
        }
    }

    func testReplayResidualsAcrossSlidingWindows() throws {
        try Device.withDefaultDevice(.cpu) {
            // Bound rounding error through 24 residual blocks of width eight.
            let model = try makeModel(
                configuration: LFM3ReferenceValues.replayConfiguration, residualScale: 1 / 128)
            let tokens = MLXArray((0 ..< 513).map { Int32(($0 * 7 + 3) % 16) }).reshaped(1, 513)
            let layers = [2, 6, 10, 18, 22]
            let replay = model.replayHidden(tokens, cache: nil, layers: layers)
            let hidden = model.hiddenStates(tokens, cache: nil)
            XCTAssertEqual(replay.features.shape, [1, 513, 40])
            XCTAssertEqual(abs(replay.hidden - hidden).max().item(Float.self), 0)

            // Independent post-layer hooks in Liquid's 24-layer implementation.
            let rows = [0, 254, 255, 256, 510, 511, 512]
            let selected = concatenated(
                rows.map { replay.features[0..., $0 ..< ($0 + 1)] }, axis: 1)
            let expected = MLXArray(LFM3ReferenceValues.replayFeatures, selected.shape)
            let error = abs(selected - expected).max().item(Float.self)
            print("LFM3 FP32 replay features: max_abs=\(error)")
            XCTAssertLessThan(error, 2e-5)

            // Compare both multi-token and single-token calls across each cache wrap.
            for stops in [
                [253, 257, 509, 513], [253, 254, 255, 256, 257, 509, 510, 511, 512, 513],
            ] {
                let cache = try model.newCache(parameters: nil)
                var start = 0
                for end in stops {
                    let chunk = model.replayHidden(
                        tokens[0..., start ..< end], cache: cache, layers: layers)
                    let features = replay.features[0..., start ..< end]
                    let states = replay.hidden[0..., start ..< end]
                    XCTAssertLessThan(
                        abs(chunk.features - features).max().item(Float.self), 2e-5,
                        "\(start)..<\(end)")
                    XCTAssertLessThan(
                        abs(chunk.hidden - states).max().item(Float.self), 2e-5, "\(start)..<\(end)"
                    )
                    start = end
                }
            }
        }
    }

    func testOriginalHuggingFaceFloat32Parity() throws {
        // CPU pins IEEE FP32, including on devices that use TF32 for GPU matmuls.
        try Device.withDefaultDevice(.cpu) {
            let model = try makeModel()
            let config = model.configuration
            let tokens = MLXArray((0 ..< 38).map { Int32(($0 * 7 + 3) % 16) }).reshaped(2, 19)

            func compare(_ actual: MLXArray, _ key: String) throws {
                let values = try XCTUnwrap(LFM3ReferenceValues.outputs[key], key)
                XCTAssertEqual(actual.size, values.count, key)
                let expected = MLXArray(values, actual.shape)
                let maximum = abs(actual - expected).max().item(Float.self)
                print("LFM3 FP32 \(key): max_abs=\(maximum)")
                XCTAssertLessThan(maximum, 2e-5, key)
            }

            var h = model.model.embed(tokens)
            try compare(h, "model.embed_tokens")
            for (i, layer) in model.model.layers.enumerated() {
                let mask = makeAttentionMask(
                    n: tokens.dim(1), cache: nil,
                    windowSize: layer.layerType == .slidingAttention ? config.slidingWindow : nil)
                let normalized = layer.operatorNorm(h)
                if let conv = layer.conv {
                    try compare(conv(normalized, cache: nil), "model.layers.\(i).conv")
                } else if let attention = layer.attention {
                    try compare(
                        attention(normalized, mask: mask, cache: nil), "model.layers.\(i).self_attn"
                    )
                }
                h = layer(h, mask: mask, cache: nil)
                try compare(h, "model.layers.\(i)")
            }
            let order = [2, 0, 1]
            let replay = model.replayHidden(tokens, cache: nil, layers: order)
            for (i, layer) in order.enumerated() {
                let start = i * config.hiddenSize
                let feature = replay.features[.ellipsis, start ..< (start + config.hiddenSize)]
                try compare(feature, "model.layers.\(layer)")
            }
            let hidden = model.hiddenStates(tokens, cache: nil)
            try compare(hidden, "model.embedding_norm")
            let logits = model.projectLogits(hidden)
            try compare(logits, "logits")
            XCTAssertEqual(
                argMax(logits, axis: -1).asArray(Int.self),
                argMax(
                    MLXArray(try XCTUnwrap(LFM3ReferenceValues.outputs["logits"]), logits.shape),
                    axis: -1
                ).asArray(Int.self))

            let cache = try model.newCache(parameters: nil)
            var outputs = [MLXArray]()
            for (start, end) in [(0, 2), (2, 7), (7, 18), (18, 19)] {
                outputs.append(model(tokens[0..., start ..< end], cache: cache))
                eval(outputs.last!)
            }
            try compare(concatenated(outputs, axis: 1), "logits")
        }
    }
}
