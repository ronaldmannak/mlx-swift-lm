// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// Expected weights follow the formulas in the checkpoint's `packed_quant_config.json`.
struct PackedQ4CheckpointTests {
    private final class Projection: Module, BaseLanguageModel {
        @ModuleInfo var fc: Linear

        init(_ inputs: Int, _ outputs: Int) {
            _fc.wrappedValue = Linear(inputs, outputs, bias: false)
        }

        func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
            checkpoint.convertingPackedQ4()
        }
    }

    /// Codes `0...15` in an order that differs between rows, and their packed bytes.
    private func codes(rows: Int, columns: Int) -> (values: [Float], packed: MLXArray) {
        let values = (0 ..< rows * columns).map { UInt8(($0 * 7 + $0 / columns) % 16) }
        let packed = stride(from: 0, to: values.count, by: 2).map {
            values[$0] | values[$0 + 1] << 4
        }
        return (values.map(Float.init), MLXArray(packed, [rows, columns / 2]))
    }

    private func load(_ weights: [String: MLXArray], inputs: Int, outputs: Int) throws
        -> QuantizedLinear
    {
        let model = Projection(inputs, outputs)
        try applyCheckpoint(model.prepareCheckpoint(.init(weights: weights)), to: model)
        return try #require(model.fc as? QuantizedLinear)
    }

    private func weight(_ layer: QuantizedLinear) -> MLXArray {
        dequantized(
            layer.weight, scales: layer.scales.asType(.float32),
            biases: layer.biases?.asType(.float32), groupSize: layer.groupSize, bits: layer.bits)
    }

    @Test func fractionalOffsetsKeepTheirCodesOnANarrowerGrid() throws {
        let (values, packed) = codes(rows: 2, columns: 512)
        // Powers of two and eighths survive the conversion to bfloat16 exactly.
        let scale: [Float] = [0.5, 0.25, 0.125, 2]
        let offset: [Float] = [-7.5, -8.125, -6.25, -7.875]
        let layer = try load(
            [
                "fc.weight_packed": packed,
                "fc.weight_scale": MLXArray(scale, [2, 2]).asType(.float16),
                "fc.weight_offset": MLXArray(offset, [2, 2]).asType(.float16),
            ], inputs: 512, outputs: 2)
        #expect(layer.groupSize == 128)
        #expect(layer.bits == 4)
        #expect(layer.scales.dtype == .bfloat16)
        #expect(all(layer.weight.view(dtype: .uint8) .== packed).item())
        let expected = values.enumerated().map { ($1 + offset[$0 / 256]) * scale[$0 / 256] }
        #expect(weight(layer).asArray(Float.self) == expected)
    }

    @Test func minimumsBecomeBiases() throws {
        let (values, packed) = codes(rows: 2, columns: 64)
        let scale: [Float] = [0.5, 0.25, 0.125, 2]
        let minimum: [Float] = [-3.5, -2, -0.75, -15]
        let layer = try load(
            [
                "fc.weight_packed": packed,
                "fc.weight_scale": MLXArray(scale, [2, 2]).asType(.float16),
                "fc.weight_min": MLXArray(minimum, [2, 2]).asType(.float16),
            ], inputs: 64, outputs: 2)
        #expect(layer.groupSize == 32)
        let expected = values.enumerated().map { $1 * scale[$0 / 32] + minimum[$0 / 32] }
        #expect(weight(layer).asArray(Float.self) == expected)
    }

    @Test func signedBytesStaySymmetric() throws {
        let values = (0 ..< 128).map { Int8($0 * 2 - 127) }
        let scale: [Float] = [0.5, 0.25, 0.125, 2]
        let layer = try load(
            [
                "fc.weight": MLXArray(values, [2, 64]),
                "fc.weight_scale": MLXArray(scale, [2, 2]).asType(.float16),
            ], inputs: 64, outputs: 2)
        #expect(layer.bits == 8)
        #expect(layer.groupSize == 32)
        let expected = values.enumerated().map { Float($1) * scale[$0 / 32] }
        #expect(weight(layer).asArray(Float.self) == expected)
    }

    @Test func otherTensorsAndSettingsAreUnchanged() {
        let checkpoint = ModelCheckpoint(
            weights: ["norm.weight": MLXArray.ones([4]), "fc.weight": MLXArray.ones([4, 4])],
            perLayerQuantization: .init(
                quantization: .init(groupSize: 64, bits: 4), perLayerQuantization: [:]))
        let converted = checkpoint.convertingPackedQ4()
        #expect(Set(converted.weights.keys) == ["norm.weight", "fc.weight"])
        #expect(converted.perLayerQuantization?.quantization(layer: "fc")?.groupSize == 64)
    }

    @Test func museTargetAndDrafterReadPackedNames() throws {
        func packed(_ name: String) -> [String: MLXArray] {
            [
                "\(name).weight_packed": MLXArray.zeros([2, 128], type: UInt8.self),
                "\(name).weight_scale": MLXArray.ones([2, 1], type: Float16.self),
                "\(name).weight_offset": MLXArray.zeros([2, 1], type: Float16.self),
            ]
        }
        let target = try MuseGlimmerForwardTests.model().prepareCheckpoint(
            .init(
                weights: packed("model.language_model.layers.0.mlp.up_proj")
                    .merging(packed("lm_head")) { $1 }))
        let names = ["language_model.model.layers.0.mlp.up_proj", "language_model.lm_head"]
        #expect(
            Set(target.weights.keys)
                == Set(names.flatMap { ["\($0).weight", "\($0).scales", "\($0).biases"] }))
        for name in names {
            #expect(target.perLayerQuantization?.quantization(layer: name)?.groupSize == 128)
        }

        let draft = try MuseGlimmerDFlashDraftModel(
            configuration: Data(MuseGlimmerForwardTests.tinyDFlashJSON.utf8)
        ).prepareCheckpoint(.init(weights: packed("layers.0.mlp.up_proj")))
        #expect(draft.weights["layers.0.mlp.up_proj.scales"]?.shape == [2, 2])
        #expect(
            draft.perLayerQuantization?.quantization(layer: "layers.0.mlp.up_proj")?.bits == 4)
    }
}
