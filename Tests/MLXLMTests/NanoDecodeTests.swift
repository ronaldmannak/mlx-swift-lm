// Copyright © 2026 PicoMLX

import MLX
import MLXNN
import Testing

@testable import MLXLLM

struct NanoDecodeTests {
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
