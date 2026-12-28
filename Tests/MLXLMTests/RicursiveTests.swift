import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@_spi(Pico) @testable import MLXLMCommon

/// Ricursive against the author's `modeling_ricursive.py`, through `RicursiveReferenceValues`
/// from `tools/ricursive-reference.py`: 4 sliding + 1 full layer, 8-token window, 24-token prompt.
final class RicursiveTests: XCTestCase {

    private func tinyConfiguration() throws -> RicursiveConfiguration {
        let config = try JSONDecoder().decode(
            RicursiveConfiguration.self,
            from: Data(RicursiveReferenceValues.configuration.utf8))
        try config.validateModelConfiguration()
        return config
    }

    /// `formula_weights` in `tools/ricursive-reference.py`, keyed by the reference's names.
    private func tinyWeights() -> [String: MLXArray] {
        let seed = RicursiveReferenceValues.seed
        var weights = [String: MLXArray]()
        for (i, (name, shape)) in zip(
            RicursiveReferenceValues.parameterNames, RicursiveReferenceValues.parameterShapes
        ).enumerated() {
            let values = (0 ..< shape.reduce(1, *)).map { j -> Float in
                let v = (j * j * 7 + j * (13 + 2 * i) + i * 31 + seed) % 97 - 48
                if name.hasSuffix("value_res_lambda") {
                    return Float(v >= 0 ? 2 * v + 65 : 2 * v - 63) / 64
                } else if name.hasSuffix("norm.weight") {
                    return Float(v) / 128 + 1
                } else if name.hasSuffix("gate_proj.weight") || name.hasSuffix("up_proj.weight") {
                    return Float(v) / 64
                }
                return Float(v) / 256
            }
            weights[name] = MLXArray(values, shape)
        }
        return weights
    }

    private func makeTiny() throws -> RicursiveModel {
        let model = RicursiveModel(try tinyConfiguration())
        // The parameter names and shapes must be the reference model's.
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        XCTAssertEqual(parameters.map(\.0), RicursiveReferenceValues.parameterNames)
        XCTAssertEqual(parameters.map(\.1.shape), RicursiveReferenceValues.parameterShapes)
        try model.update(
            parameters: ModuleParameters.unflattened(tinyWeights()), verify: [.all])
        model.train(false)
        eval(model)
        return model
    }

    private func reference(_ values: [Float]) throws -> [[Float]] {
        let vocabulary = try tinyConfiguration().vocabularySize
        return stride(from: 0, to: values.count, by: vocabulary).map {
            Array(values[$0 ..< $0 + vocabulary])
        }
    }

    private func maxDifference(_ mine: [[Float]], _ theirs: [[Float]]) -> Float {
        XCTAssertEqual(mine.count, theirs.count)
        return zip(mine, theirs).map { a, b in
            XCTAssertEqual(a.count, b.count)
            return zip(a, b).map { abs($0 - $1) }.max() ?? 0
        }.max() ?? 0
    }

    private func rows(_ array: MLXArray) -> [[Float]] {
        (0 ..< array.dim(0)).map { array[$0].asType(.float32).asArray(Float.self) }
    }

    private func decode(_ model: RicursiveModel, prompt: [Int], step: Int, count: Int) throws -> (
        [Int], [[Float]]
    ) {
        let cache = try model.newCache(parameters: nil)
        var rest = prompt[...]
        while rest.count > 1 {
            let n = min(step, rest.count - 1)
            let chunk = MLXArray(rest.prefix(n).map(Int32.init)).reshaped(1, n)
            eval(model(chunk, cache: cache))
            eval(cache)
            rest = rest.dropFirst(n)
        }
        var input = MLXArray(rest.map(Int32.init)).reshaped(1, 1)
        var tokens = [Int]()
        var logits = [[Float]]()
        for _ in 0 ..< count {
            let row = model(input, cache: cache)[0, -1]
            eval(row)
            eval(cache)
            let token = argMax(row, axis: -1).item(Int.self)
            tokens.append(token)
            logits.append(row.asType(.float32).asArray(Float.self))
            input = MLXArray([Int32(token)]).reshaped(1, 1)
        }
        return (tokens, logits)
    }

    func testUncachedForwardMatchesReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeTiny()
            let prompt = RicursiveReferenceValues.prompt
            let input = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
            let difference = maxDifference(
                rows(model(input, cache: nil)[0]),
                try reference(RicursiveReferenceValues.fullLogits))
            print("ricursive parity uncached: max |dlogit| = \(difference)")
            XCTAssertLessThan(difference, 2e-5)
        }
    }

    func testCachedGreedyDecodeMatchesReferenceAtEveryChunking() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeTiny()
            let prompt = RicursiveReferenceValues.prompt
            let expected = try reference(RicursiveReferenceValues.decodeLogits)
            XCTAssertGreaterThan(prompt.count, model.configuration.slidingWindow)
            for step in RicursiveReferenceValues.prefillSteps {
                let (tokens, logits) = try decode(
                    model, prompt: prompt, step: step, count: expected.count)
                XCTAssertEqual(tokens, RicursiveReferenceValues.greedy, "prefill step \(step)")
                let difference = maxDifference(logits, expected)
                print("ricursive parity step \(step): max |dlogit| = \(difference)")
                XCTAssertLessThan(difference, 2e-5, "prefill step \(step)")
            }
        }
    }

    func testUnequalBatchPositionsMatchReferenceThroughWindowAndFilter() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeTiny()
            let prompt = RicursiveReferenceValues.prompt
            let expected = try reference(RicursiveReferenceValues.fullLogits)
            // The short row still has padding when the long row has wrapped its window.
            var starts = [3, 13]
            let singles = try starts.map { length in
                let cache = try model.newCache()
                eval(model(MLXArray(prompt.prefix(length).map(Int32.init))[.newAxis], cache: cache))
                eval(cache)
                return cache
            }
            let batch = try singles[0].indices.map { layer in
                try mergeCaches(singles.map { $0[layer] })
            }
            func check(_ length: Int) {
                let tokens = starts.flatMap { start in
                    prompt[start ..< start + length].map(Int32.init)
                }
                let logits = model(MLXArray(tokens).reshaped(starts.count, length), cache: batch)
                for (row, start) in starts.enumerated() {
                    let difference = maxDifference(
                        rows(logits[row]), Array(expected[start ..< start + length]))
                    XCTAssertLessThan(difference, 2e-5, "row \(row) at position \(start)")
                }
                starts = starts.map { $0 + length }
            }
            check(1)
            check(2)
            for _ in 0 ..< 4 { check(1) }
            for layer in batch { layer.filter(batchIndices: MLXArray([Int32(0)])) }
            starts.removeLast()
            check(1)
        }
    }

    func testPrepareLeavesTheLastTokenAndKeepsParity() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeTiny()
            let prompt = RicursiveReferenceValues.prompt
            let cache = try model.newCache(parameters: nil)
            let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
            // Chunks wider than the sliding window, and a prompt longer than one chunk, so
            // the default `LLMModel.prepare` chunks it and leaves the last token.
            let step = model.configuration.slidingWindow + 3
            XCTAssertGreaterThan(prompt.count, step)
            guard
                case .tokens(let rest) = try model.prepare(
                    input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: step))
            else {
                return XCTFail("prepare should hand tokens to the iterator")
            }
            XCTAssertEqual(rest.tokens.size, 1)
            let logits = model(rest.tokens.reshaped(1, 1), cache: cache)[0, -1]
            eval(logits)
            let difference = maxDifference(
                [logits.asArray(Float.self)],
                [try reference(RicursiveReferenceValues.decodeLogits)[0]])
            print("ricursive parity prepare: max |dlogit| = \(difference)")
            XCTAssertLessThan(difference, 2e-5)
        }
    }

    func testShardingKeepsGatesAndCustomCaches() throws {
        try Device.withDefaultDevice(.cpu) {
            try assertShardingKeepsTheModel { packed in
                let model = try makeTiny()
                if packed {
                    quantize(model: model) { path, _ in
                        (32, path.hasSuffix("g_proj") ? 8 : 4, .affine)
                    }
                    eval(model)
                }
                return model
            }
            var args = try tinyConfiguration()
            args.useGatedAttention = false
            let model = RicursiveModel(args)
            let baseline = try shardingLogits(model)
            try model.shard(group: MLXDistributed.initialize())
            XCTAssertTrue(model.isSharded)
            XCTAssertEqual(model.kvHeads, [2, 2, 2, 2, 2])
            let decoder: any LanguageModel = model
            let caches = try decoder.newCache(parameters: nil)
            XCTAssertEqual(caches.map(\.maxSize), [8, 8, 8, 8, nil])
            XCTAssertEqual((caches.last as? KVCacheSimple)?.step, 1024)
            assertClose(try shardingLogits(model), baseline, tolerance: 1e-4, "ungated Ripple")
        }
    }

    func testShardingRejectsInvalidHeadCountsAndPartialGroups() throws {
        var args = try tinyConfiguration()
        args.kvHeads = 1
        XCTAssertThrowsError(try RicursiveModel(args).validateSharding(size: 2)) { error in
            XCTAssertEqual(
                error as? ShardingError,
                .indivisible(dimension: "key-value heads", of: 1, across: 2))
        }
        args.kvHeads = 2
        args.hiddenSize = 128
        for attention in [true, false] {
            // The output projection or down projection would split three packed groups.
            args.headDim = attention ? 48 : 32
            args.intermediateSize = attention ? 256 : 192
            let model = RicursiveModel(args)
            quantize(model: model, groupSize: 64, bits: 4)
            XCTAssertThrowsError(try model.validateSharding(size: 2)) { error in
                XCTAssertEqual(
                    error as? ShardingError,
                    .quantizationGroup(inputDimensions: 192, groupSize: 64, across: 2))
            }
            XCTAssertThrowsError(try model.validateSharding(size: 3))
            XCTAssertFalse(model.isSharded)
            XCTAssertEqual(model.kvHeads, [2, 2, 2, 2, 2])
            XCTAssertNoThrow(try model.validateSharding(size: 1))
        }
    }

    func testCacheTypesFollowLayerTypes() throws {
        let caches = try RicursiveModel(try tinyConfiguration()).newCache(parameters: nil)
        XCTAssertEqual(caches.count, 5)
        for cache in caches.prefix(4) {
            XCTAssertTrue(cache is RotatingKVCache)
            XCTAssertEqual(cache.maxSize, 8)
        }
        XCTAssertTrue(caches[4] is KVCacheSimple)
    }

    func testRejectsInconsistentConfiguration() throws {
        func configuration(_ change: (inout [String: Any]) -> Void) throws -> RicursiveConfiguration
        {
            let data = Data(RicursiveReferenceValues.configuration.utf8)
            var json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            change(&json)
            return try JSONDecoder().decode(
                RicursiveConfiguration.self,
                from: JSONSerialization.data(withJSONObject: json))
        }
        XCTAssertThrowsError(
            try configuration { $0["layer_types"] = ["full_attention"] }
                .validateModelConfiguration())
        XCTAssertThrowsError(
            try configuration { $0["num_key_value_heads"] = 3 }.validateModelConfiguration())
        XCTAssertThrowsError(
            try configuration { $0["hidden_act"] = "gelu" }.validateModelConfiguration())
        XCTAssertNoThrow(
            try configuration { $0.removeValue(forKey: "layer_types") }
                .validateModelConfiguration())
    }

    func testMixedPrecisionQuantizedCheckpointLoads() throws {
        try Device.withDefaultDevice(.cpu) {
            let source = try makeTiny()
            let quantization: (String, Module) -> (Int, Int, QuantizationMode)? = { path, _ in
                path == "lm_head" || path.hasSuffix("embed_tokens")
                    || path.hasSuffix("g_proj") ? (32, 8, .affine) : (32, 4, .affine)
            }
            quantize(model: source, filter: quantization)
            eval(source)

            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("ricursive-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
            XCTAssertNotNil(weights["lm_head.scales"])
            XCTAssertNotNil(weights["model.layers.0.self_attn.value_res_lambda"])
            XCTAssertNil(weights["model.layers.0.input_layernorm.scales"])
            try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))

            let per: [String: BaseConfiguration.QuantizationOption] = [
                "lm_head": .quantize(.init(groupSize: 32, bits: 8)),
                "model.embed_tokens": .quantize(.init(groupSize: 32, bits: 8)),
            ]
            var layers = per
            for i in 0 ..< 5 {
                layers["model.layers.\(i).self_attn.g_proj"] = .quantize(
                    .init(groupSize: 32, bits: 8))
            }
            let loaded = RicursiveModel(try tinyConfiguration())
            try loadWeights(
                modelDirectory: directory, model: loaded,
                perLayerQuantization: .init(
                    quantization: .init(groupSize: 32, bits: 4), perLayerQuantization: layers))
            loaded.train(false)

            let input = MLXArray((0 ..< 12).map { Int32($0) }).reshaped(1, 12)
            let (a, b) = (source(input, cache: nil), loaded(input, cache: nil))
            let difference = abs(a - b).max().item(Float.self)
            print("ricursive quantized reload: max |dlogit| = \(difference)")
            XCTAssertLessThan(difference, 1e-5)

            // With a quantized lm_head, `nextTokenLogits` projects only trailing rows; the
            // last row must stay bitwise equal to the full forward pass.
            for length in [97, 200] {
                let text = LMInput.Text(
                    tokens: MLXArray((0 ..< length).map { Int32(($0 * 7 + 3) % 64) })
                        .reshaped(1, length))
                let expected = loaded(text.tokens, cache: nil)[0..., -1, 0...]
                let actual = loaded.nextTokenLogits(text, cache: nil, state: nil).logits
                XCTAssertLessThan(actual.dim(1), length)
                XCTAssertTrue(
                    arrayEqual(actual[0..., -1, 0...], expected).item(Bool.self),
                    "length \(length)")
            }
        }
    }

    /// Positions above 256 are not exact in bfloat16, so RoPE must build them in float32.
    /// Like the reference, cos and sin are rounded to the input precision.
    func testRoPEKeepsPositionsInFloat32() throws {
        try Device.withDefaultDevice(.cpu) {
            let x = MLXRandom.normal([1, 2, 3, 16], key: MLXRandom.key(0)).asType(.bfloat16)
            let inverseFrequencies =
                1
                / pow(
                    MLXArray(Float(10_000)),
                    MLXArray(
                        stride(from: 0, to: 16, by: 2).map {
                            Float($0) / 16
                        }))
            let angles =
                MLXArray([Float(300), 301, 302])[0..., .newAxis]
                * inverseFrequencies[.newAxis, 0...]
            let both = concatenated([angles, angles], axis: -1)
            let cosine = cos(both).asType(.bfloat16).asType(.float32)
            let sine = sin(both).asType(.bfloat16).asType(.float32)
            let source = x.asType(.float32)
            let rotated = concatenated(
                [-source[.ellipsis, 8...], source[.ellipsis, ..<8]], axis: -1)
            let expected = (source * cosine + rotated * sine).asType(.bfloat16)
            let tables = ricursiveRoPETables(
                offset: .scalar(300), length: 3, inverseFrequencies: inverseFrequencies)
            let actual = ricursiveRoPE(x, cosine: tables.cosine, sine: tables.sine)
            XCTAssertEqual(actual.dtype, .bfloat16)
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    /// With `gate_full_precision`, the sigmoid runs in float32 and is rounded once, then the
    /// product is rounded once. The expected values are computed in double on the host.
    func testGateRunsInFloat32() throws {
        try Device.withDefaultDevice(.cpu) {
            let output = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(1)).asType(.bfloat16)
            let gate = (6 * MLXRandom.normal([1, 4, 64], key: MLXRandom.key(2))).asType(.bfloat16)
            let expected = zip(values(output), values(gate)).map { o, g in
                bfloat16(1 / (1 + Foundation.exp(-g))).flatMap { bfloat16(o * Double($0)) }
            }
            let actual = ricursiveGate(output, gate: gate, fullPrecision: true)
            XCTAssertEqual(actual.dtype, .bfloat16)
            assertMatches(actual, expected)
        }
    }

    /// PyTorch multiplies a bfloat16 tensor by a Python float in float32 and rounds once.
    func testEmbedScaleRoundsOnce() throws {
        try Device.withDefaultDevice(.cpu) {
            let h = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(3)).asType(.bfloat16)
            let scale = Float(5120).squareRoot()
            let expected = (h.asType(.float32) * scale).asType(.bfloat16)
            XCTAssertFalse(
                arrayEqual(h * MLXArray(scale).asType(.bfloat16), expected).item(Bool.self))
            let actual = ricursiveEmbedScale(h, scale: scale)
            XCTAssertEqual(actual.dtype, .bfloat16)
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    /// Bit patterns of `1.0 / (10000.0 ** (torch.arange(0, 128, 2).float() / 128))` from
    /// PyTorch 2.15 on CPU, the reference's RoPE frequencies for Ripple's theta and head size.
    func testInverseFrequenciesMatchTorch() throws {
        let torch: [UInt32] = [
            0x3F80_0000, 0x3F5D_AFD7, 0x3F3F_F911, 0x3F26_3DE0, 0x3F0F_F59A, 0x3EF9_53CF,
            0x3ED7_E89B, 0x3EBA_F81B, 0x3EA1_E89B, 0x3E8C_3504, 0x3E72_D423, 0x3E52_47ED,
            0x3E36_1887, 0x3E1D_B040, 0x3E08_8D77, 0x3DEC_7FD6, 0x3DCC_CCCD, 0x3DB1_5978,
            0x3D99_940D, 0x3D84_FE4D, 0x3D66_55C2, 0x3D47_763F, 0x3D2C_BA15, 0x3D15_9348,
            0x3D01_86E3, 0x3CE0_54D2, 0x3CC2_434F, 0x3CA8_398B, 0x3C91_AD39, 0x3C7C_4D33,
            0x3C5A_7BF2, 0x3C3D_3311, 0x3C23_D70A, 0x3C0D_E12D, 0x3BF5_B9B0, 0x3BD4_CA15,
            0x3BB8_449C, 0x3B9F_91CC, 0x3B8A_2E77, 0x3B6F_520E, 0x3B4F_3E38, 0x3B33_770F,
            0x3B1B_690D, 0x3B06_946F, 0x3AE9_1528, 0x3AC9_D75C, 0x3AAE_C98E, 0x3A97_5C0E,
            0x3A83_126F, 0x3A63_01E2, 0x3A44_948C, 0x3A2A_3B44, 0x3A13_6A16, 0x39FF_4FAC,
            0x39DD_1725, 0x39BF_74D7, 0x39A5_CB60, 0x398F_9272, 0x3978_A815, 0x3957_53E4,
            0x393A_7753, 0x3921_7916, 0x390B_D472, 0x38F2_2CE2,
        ]
        let frequencies = ricursiveInverseFrequencies(theta: 10_000, dimensions: 128)
        XCTAssertEqual(frequencies.asArray(Float.self).map(\.bitPattern), torch)
    }

    /// `torch.lerp` on bfloat16 computes in float32 and rounds once, with the blend weight
    /// rounded to bfloat16. Expected values are computed in double on the host.
    func testValueResidualBlendRoundsOnce() throws {
        try Device.withDefaultDevice(.cpu) {
            let x = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(4)).asType(.bfloat16)
            let residual = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(5)).asType(.bfloat16)
            for value: Float in [-2, 0.7, 2.39] {
                let lambda = MLXArray([value]).asType(.bfloat16)
                let weight = try XCTUnwrap(
                    bfloat16(1 / (1 + Foundation.exp(-values(lambda)[0]))), "lambda \(value)")
                let expected = zip(values(residual), values(x)).map { start, end in
                    bfloat16(start + Double(weight) * (end - start))
                }
                let actual = ricursiveValueInput(
                    x, start: residual.asType(.float32), lambda: lambda)
                XCTAssertEqual(actual.dtype, .bfloat16)
                assertMatches(actual, expected, "lambda \(value)")
            }
        }
    }

    private func values(_ array: MLXArray) -> [Double] {
        array.asType(.float32).asArray(Float.self).map(Double.init)
    }

    /// `value` rounded to the nearest bfloat16 (ties to even), or nil within 1/4096 of a step
    /// from a tie (not on it), where a float32 computation may round either way.
    private func bfloat16(_ value: Double) -> Float? {
        let truncated = Float(bitPattern: Float(value).bitPattern & 0xFFFF_0000)
        let next = Float(bitPattern: truncated.bitPattern &+ 0x1_0000)
        let step = abs(Double(next) - Double(truncated))
        let boundary = (Double(truncated) + Double(next)) / 2
        if value == boundary { return truncated.bitPattern & 0x1_0000 == 0 ? truncated : next }
        guard abs(value - boundary) >= step / 4096 else { return nil }
        return abs(value - Double(truncated)) < abs(value - Double(next)) ? truncated : next
    }

    /// Every element with an expected value must match it exactly; at most 1% may be skipped.
    private func assertMatches(
        _ actual: MLXArray, _ expected: [Float?], _ message: String = "",
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let values = actual.asType(.float32).asArray(Float.self)
        XCTAssertEqual(values.count, expected.count, message, file: file, line: line)
        let checked = zip(values, expected).compactMap { a, e in e.map { (a, $0) } }
        XCTAssertGreaterThanOrEqual(
            checked.count * 100, expected.count * 99, message, file: file, line: line)
        let wrong = checked.filter { $0.0 != $0.1 }.count
        XCTAssertEqual(
            wrong, 0, "\(wrong) of \(checked.count) differ \(message)", file: file, line: line)
    }

    func testRippleQuantizedVerificationMatchesOrdinaryAfterRejection() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeTiny()
            quantize(model: model, groupSize: 32, bits: 4)
            eval(model)
            let ordinary = try model.newCache()
            let scratch = ordinary.map { _ in KVCacheSimple() }
            let tokens = MLXArray(RicursiveReferenceValues.prompt.prefix(7).map(Int32.init))
                .reshaped(1, 7)
            let prompt = tokens[0..., ..<3]
            let expected = model(prompt, cache: ordinary)
            let initial = model.dflash2Prefill(prompt, cache: scratch, captureLayers: [0, 4])
            XCTAssertTrue(arrayEqual(initial.logits, expected).item(Bool.self))

            func verify(_ block: MLXArray, start: Int, upper: Int) -> DFlash2VerifyResult {
                model.dflash2Verify(
                    .init(
                        tokens: block, position: MLXArray([Int32(start)]),
                        positionUpperBound: upper, captureLayers: [0, 4]), cache: scratch)
            }

            // Accept just the anchor, then replace both rejected rows and continue.
            let first = verify(
                concatenated([tokens[0..., 3 ..< 4], tokens[0..., ..<2]], axis: 1),
                start: 3, upper: 3)
            let anchor = model(tokens[0..., 3 ..< 4], cache: ordinary)
            XCTAssertTrue(arrayEqual(first.logits[0..., ..<1], anchor).item(Bool.self))
            XCTAssertTrue(scratch.allSatisfy { $0.offset == 3 })
            // Rejection at the first or second prediction must leave the
            // correction logits available without running the rejected suffix.
            let firstID = argMax(anchor, axis: -1).item(Int32.self)
            let startID = tokens[0, 3].item(Int32.self)
            let matched = verify(MLXArray([startID, firstID]).reshaped(1, 2), start: 3, upper: 6)
            let secondID = argMax(matched.logits[0, 1], axis: -1).item(Int32.self)
            XCTAssertNil(matched.orderedAcceptance)
            let accepted = model.verifyInOrder(
                .init(
                    tokens: MLXArray([startID, firstID]).reshaped(1, 2),
                    position: MLXArray([Int32(3)]), positionUpperBound: 6, captureLayers: [0, 4]),
                cache: scratch, stopAtRejection: true)
            XCTAssertEqual(accepted.orderedAcceptance?.tokens, [firstID, secondID])
            for prefix in 0 ... 1 {
                let wrong = (prefix == 0 ? firstID : secondID) == 0 ? Int32(1) : Int32(0)
                let ids = [startID] + (prefix == 0 ? [] : [firstID]) + [wrong, wrong]
                let result = model.verifyInOrder(
                    .init(
                        tokens: MLXArray(ids).reshaped(1, -1), position: MLXArray([Int32(3)]),
                        positionUpperBound: 6, captureLayers: [0, 4]),
                    cache: scratch, stopAtRejection: true)
                XCTAssertEqual(result.logits.dim(1), prefix + 1)
                XCTAssertEqual(
                    result.orderedAcceptance?.tokens, prefix == 0 ? [firstID] : [firstID, secondID])
                XCTAssertTrue(
                    arrayEqual(result.logits, matched.logits[0..., ..<(prefix + 1)]).item(Bool.self)
                )
                XCTAssertTrue(result.hidden.allSatisfy { $0.dim(1) == prefix + 1 })
                XCTAssertTrue(scratch.allSatisfy { $0.offset == 3 })
            }

            let next = verify(tokens[0..., 4...], start: 4, upper: 6)
            XCTAssertTrue(scratch.allSatisfy { $0.offset == 3 })
            for i in 4 ..< 7 {
                let row = model(tokens[0..., i ..< (i + 1)], cache: ordinary)
                XCTAssertTrue(arrayEqual(next.logits[0, i - 4], row[0, 0]).item(Bool.self))
            }
            for (layer, baseline) in zip(scratch, ordinary) {
                layer.commitRows(count: 7)
                let observed = try XCTUnwrap(layer.currentKeyValues())
                let reference = try XCTUnwrap(baseline.currentKeyValues())
                XCTAssertTrue(arrayEqual(observed.keys, reference.keys).item(Bool.self))
                XCTAssertTrue(arrayEqual(observed.values, reference.values).item(Bool.self))
            }
        }
    }

    func testRipplePairedQ4VerificationKeepsExactPrefixesAndContinuation() throws {
        try Device.withDefaultDevice(.gpu) {
            var config = try tinyConfiguration()
            config.hiddenSize = 512
            config.intermediateSize = 1024
            config.headDim = 128
            config.slidingWindow = 1024
            config.embedScale = sqrt(Float(config.hiddenSize))
            let model = withRandomState(MLXRandom.RandomState(seed: 491)) {
                RicursiveModel(config)
            }
            model.apply { $0.asType(.bfloat16) }
            quantize(model: model, groupSize: 64, bits: 4)
            model.train(false)
            eval(model)

            // The first pair straddles a scratch allocation and the BF16 position boundary.
            let start = 255
            let prompt = MLXArray((0 ..< start).map { Int32($0 % config.vocabularySize) })
                .reshaped(1, start)
            let ordinary = try model.newCache()
            let scratch = ordinary.map { _ in KVCacheSimple() }
            let taps = [4, 0]
            let initial = model.dflash2Prefill(prompt, cache: ordinary, captureLayers: taps)
            let warm = model.dflash2Prefill(prompt, cache: scratch, captureLayers: taps)
            XCTAssertTrue(arrayEqual(initial.logits, warm.logits).item(Bool.self))
            var ids = [argMax(initial.logits[0, -1]).item(Int32.self)]
            var logits = [MLXArray]()
            var hidden = taps.map { _ in [MLXArray]() }
            for i in 0 ..< 4 {
                let row = model.dflash2Prefill(
                    MLXArray([ids[i]]).reshaped(1, 1), cache: ordinary, captureLayers: taps)
                ids.append(argMax(row.logits, axis: -1).item(Int32.self))
                logits.append(row.logits)
                for layer in taps.indices { hidden[layer].append(row.hidden[layer]) }
            }

            func check(_ block: [Int32], rows: Range<Int>) throws {
                let position = start + rows.lowerBound
                var request = DFlash2VerifyRequest(
                    tokens: MLXArray(block).reshaped(1, -1), position: MLXArray([Int32(position)]),
                    positionUpperBound: start + 8, captureLayers: taps)
                request.pairedRows = true
                let counter = DFlash2Profile.ProjectionCounter()
                let result = DFlash2Profile.$projectionCounter.withValue(counter) {
                    model.verifyInOrder(request, cache: scratch, stopAtRejection: true)
                }
                XCTAssertGreaterThan(counter.count.withLock { $0 }, 0)
                let accepted = try XCTUnwrap(result.orderedAcceptance)
                XCTAssertEqual(accepted.tokens, rows.map { ids[$0 + 1] })
                XCTAssertEqual(accepted.targetModelCalls, (rows.count + 1) / 2)
                XCTAssertEqual(
                    accepted.verifiedRows, min(block.count, 2 * accepted.targetModelCalls))
                XCTAssertEqual(result.logits.dim(1), rows.count)
                let expected = concatenated(Array(logits[rows]), axis: 1)
                XCTAssertTrue(arrayEqual(result.logits, expected).item(Bool.self))
                XCTAssertEqual(result.hidden.count, taps.count)
                for layer in taps.indices {
                    let reference = concatenated(Array(hidden[layer][rows]), axis: 1)
                    XCTAssertEqual(result.hidden[layer].dim(1), rows.count)
                    XCTAssertTrue(arrayEqual(result.hidden[layer], reference).item(Bool.self))
                }
                XCTAssertTrue(scratch.allSatisfy { $0.offset == position })
            }

            // Reject on either row and in the next pair. Commit only the final anchor.
            for wrong in (1 ... 3).reversed() {
                var block = Array(ids.prefix(4))
                block[wrong] = (block[wrong] + 1) % Int32(config.vocabularySize)
                try check(block, rows: 0 ..< wrong)
            }
            for layer in scratch { layer.commitRows(count: start + 1) }
            try check(Array(ids[1 ..< 4]), rows: 1 ..< 4)
            for (layer, baseline) in zip(scratch, ordinary) {
                layer.commitRows(count: start + 4)
                let observed = try XCTUnwrap(layer.currentKeyValues())
                let reference = try XCTUnwrap(baseline.currentKeyValues())
                XCTAssertTrue(arrayEqual(observed.keys, reference.keys).item(Bool.self))
                XCTAssertTrue(arrayEqual(observed.values, reference.values).item(Bool.self))
            }
        }
    }

    func testRippleDFlashScratchRowsAndCaptureOrder() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeTiny()
            XCTAssertThrowsError(try model.rippleDFlashCache())
            XCTAssertFalse(model.dflash2SupportsCache(try model.newCache()))
            let cache: [KVCache] = (0 ..< 5).map { _ in KVCacheSimple() }
            let tokens = MLXArray(RicursiveReferenceValues.prompt.prefix(5).map(Int32.init))
                .reshaped(1, 5)
            let reference = model.dflash2Prefill(
                tokens, cache: try model.newCache(), captureLayers: [0, 4])
            let expected = model(tokens, cache: nil)
            let prefill = model.dflash2Prefill(
                tokens[0..., ..<2], cache: cache, captureLayers: [4, 0])
            XCTAssertLessThan(
                (prefill.logits - expected[0..., ..<2]).abs().max().item(Float.self), 1e-4)

            // Verify a wrong suffix, keep the first token and overwrite the rejected rows.
            let first = model.dflash2Verify(
                DFlash2VerifyRequest(
                    tokens: concatenated([tokens[0..., 2 ..< 3], tokens[0..., ..<2]], axis: 1),
                    position: MLXArray([Int32(2)]), positionUpperBound: 2, captureLayers: [4, 0]),
                cache: cache)
            XCTAssertTrue(first.recurrentCaptures.isEmpty)
            XCTAssertLessThan(
                (first.logits[0, 0] - expected[0, 2]).abs().max().item(Float.self), 1e-4)
            XCTAssertTrue(cache.allSatisfy { $0.offset == 2 })

            let next = model.dflash2Verify(
                DFlash2VerifyRequest(
                    tokens: tokens[0..., 3...], position: MLXArray([Int32(2)]) + Int32(1),
                    positionUpperBound: 5, captureLayers: [4, 0]), cache: cache)
            XCTAssertLessThan(
                (next.logits - expected[0..., 3...]).abs().max().item(Float.self), 1e-4)
            XCTAssertEqual(next.hidden.count, 2)
            for (actual, full) in zip(next.hidden, reference.hidden.reversed()) {
                XCTAssertLessThan((actual - full[0..., 3...]).abs().max().item(Float.self), 1e-4)
            }
            XCTAssertTrue(cache.allSatisfy { $0.offset == 2 })
        }
    }
}
