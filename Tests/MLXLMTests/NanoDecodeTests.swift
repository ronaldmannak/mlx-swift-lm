// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct NanoDecodeTests {
    @Test("Resident Nano scopes independent rows to repeatable decoding")
    func streamingDefaults() throws {
        var fields = try #require(
            JSONSerialization.jsonObject(with: Data(NemoChonkTests.configJSON.utf8))
                as? [String: Any])
        func config() throws -> NemoChonkConfiguration {
            try JSONDecoder().decode(
                NemoChonkConfiguration.self, from: JSONSerialization.data(withJSONObject: fields))
        }
        fields["hidden_size"] = 3072
        fields["num_attention_heads"] = 16
        fields["head_dim"] = 256
        var moe = try #require(fields["moe"] as? [String: Any])
        moe["expert_latent_dim"] = 768
        fields["moe"] = moe
        let nano = try config()
        let resident = NanoDecode.resident(nano)
        #expect(resident.quantized == .rows && resident.dense && !resident.reusePrefill)
        RepeatableDecode.$isOn.withValue(false) { #expect(!resident.padding) }
        RepeatableDecode.$isOn.withValue(true) { #expect(resident.padding) }
        let selected = try NanoDecode.streaming(nano, override: nil)
        #expect(selected.quantized == .share)
        #expect(selected.dense && selected.padding && selected.reusePrefill)
        #expect(try NanoDecode.streaming(nano, override: .stock) == .stock)
        for field in ["hidden_size", "num_attention_heads", "head_dim"] {
            let saved = fields[field]
            fields[field] = 128
            let other = try config()
            #expect(NanoDecode.resident(other) == .stock)
            #expect(try NanoDecode.streaming(other, override: nil) == .stock)
            #expect(throws: (any Error).self) {
                try NanoDecode.streaming(other, override: .standard)
            }
            fields[field] = saved
        }
        moe["expert_latent_dim"] = 1536
        fields["moe"] = moe
        let flashExperts = try config()
        #expect(NanoDecode.resident(flashExperts) == .stock)
        #expect(try NanoDecode.streaming(flashExperts, override: nil) == .stock)
    }

    @Test(
        "Default projections preserve serial rows and leave prefill and biased layers alone",
        .enabled(if: Device.defaultDevice().deviceType == .gpu))
    func projections() {
        let w = MLXRandom.normal([256, 1024], key: MLXRandom.key(72)).asType(.bfloat16)
        let x = MLXRandom.normal([7, 1, 1024], key: MLXRandom.key(12)).asType(.bfloat16)
        let layers: [Linear] = [
            Linear(weight: w, bias: nil),
            QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 4),
            QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 8),
        ]
        let decode = NanoDecode.standard
        for layer in layers {
            let expected = concatenated((0 ..< 7).map { layer(x[$0 ..< ($0 + 1)]) }, axis: 0)
            #expect(arrayEqual(expected, decode.project(layer, x)).item(Bool.self))
            let resident = NanoDecode(
                quantized: .rows, dense: true, padding: true, repeatableOnly: true)
            RepeatableDecode.$isOn.withValue(true) {
                #expect(arrayEqual(expected, resident.project(layer, x)).item(Bool.self))
            }
            RepeatableDecode.$isOn.withValue(false) {
                #expect(arrayEqual(layer(x), resident.project(layer, x)).item(Bool.self))
            }
            #expect(arrayEqual(layer(x), NanoDecode.stock.project(layer, x)).item(Bool.self))
            for input in [x[0 ..< 1], concatenated([x, x], axis: 1)] {
                #expect(arrayEqual(layer(input), decode.project(layer, input)).item(Bool.self))
            }
        }
        let biased = Linear(weight: w, bias: MLXArray.ones([256], dtype: .bfloat16))
        #expect(arrayEqual(biased(x), decode.project(biased, x)).item(Bool.self))
    }

    @Test(
        "Shared projections preserve each decode row, including partial tiles",
        .enabled(if: Device.defaultDevice().deviceType == .gpu), arguments: [2, 4, 7, 13, 16],
        [4, 8])
    func sharedDecode(rows: Int, tile: Int) throws {
        let w = MLXRandom.normal([1024, 3072], key: MLXRandom.key(71)).asType(.bfloat16)
        let layer = QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 8)
        let x = MLXRandom.normal([rows, 1, 3072], key: MLXRandom.key(11)).asType(.bfloat16)
        let expected = concatenated((0 ..< rows).map { layer(x[$0 ..< ($0 + 1)]) }, axis: 0)
        let actual = try #require(nemoSharedDecodeProjection(layer, x, tile: tile))
        #expect(arrayEqual(expected, actual).item(Bool.self))
        #expect(nemoSharedDecodeProjection(layer, x.swappedAxes(0, 1)) == nil)
        #expect(nemoSharedDecodeProjection(layer, x.asType(.float32)) == nil)
    }
}
