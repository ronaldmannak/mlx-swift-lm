import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

struct NemoExpertPagesTests {
    @Test func protectEntireBatch() {
        var cache = NemoExpertPages.Slots(3)
        #expect(cache.select([1, 2, 3]).rows == [0, 1, 2])
        let batch = cache.select([4, 1, 4, 3])
        #expect(batch.rows == [1, 0, 1, 2])
        #expect(batch.copies.count == 1)
        #expect(batch.copies[0].0 == 4)
        #expect(cache.select([1, 3, 4]).copies.isEmpty)
    }

    @Test(arguments: [false, true])
    func copyFromShard(direct: Bool) throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        var data = withUnsafeBytes(of: UInt64(2).littleEndian) { Data($0) }
        data.append(Data("{}".utf8))
        data.append(contentsOf: [5, 6, 7, 8, 9])
        try data.write(to: url)
        let shard = try NemoExpertPages.Mapping(url, direct: direct)
        var output = [UInt8](repeating: 0, count: 5)
        output.withUnsafeMutableBytes { buffer in
            shard.copy(to: buffer.baseAddress! + 1, offset: shard.start + 2, bytes: 3)
        }
        #expect(output == [0, 7, 8, 9, 0])
    }

    @Test func invalidBounds() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let metadata = Data(#"{"w":{"dtype":"U8","shape":[1,2,3],"data_offsets":[0,6]}}"#.utf8)
        var data = withUnsafeBytes(of: UInt64(metadata.count).littleEndian) { Data($0) }
        data.append(metadata)
        try data.write(to: url)
        let shard = try NemoExpertPages.Mapping(url)
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Tensor(shard, "w", [1, 2, 3], .uint8)
        }
    }
}

extension NemoExpertPagesTests {
    @Test func supportedDimensions() throws {
        let nano = try NemoExpertPages.Layout(width: 4096, latent: 768, layerCount: 28)
        let flash = try NemoExpertPages.Layout(width: 7168, latent: 1536, layerCount: 36)
        #expect(nano.projections.first?.1 == 768)
        #expect(flash.projections.last?.1 == 7168)
        #expect(flash.projections.last?.2 == 1536)
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Layout(width: 4096, latent: 768, layerCount: 36)
        }
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Layout(width: 7168, latent: 768, layerCount: 36)
        }
    }

    // Optional full-size comparison with a single local Flash oQ4e shard.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["NEMO_FLASH_LAYER"] != nil))
    func realFlashLayer() throws {
        let path = try #require(ProcessInfo.processInfo.environment["NEMO_FLASH_LAYER"])
        let url = URL(fileURLWithPath: path)
        let layout = try NemoExpertPages.Layout(width: 7168, latent: 1536, layerCount: 36)
        let file = try NemoExpertPages.Mapping(url, direct: true)
        let prefix = "language_model.model.layers.7.mlp.switch_mlp."
        var tensors = [NemoExpertPages.Tensor]()
        for (part, input, output) in layout.projections {
            let name = prefix + part
            tensors.append(try .init(file, name + ".weight", [512, output, input / 8], .uint32))
            tensors.append(try .init(file, name + ".scales", [512, output, input / 32], .uint8))
        }
        let resident = try loadArrays(url: url)
        let layer = NemoExpertPages.Layer(
            tensors: tensors, budget: 256 << 20, layerCount: layout.layerCount, prefetch: true,
            limit: 16, pressure: NemoExpertPages.Pressure())
        func check(_ ids: [Int32], rows: Int) {
            let routes = MLXArray(ids).reshaped(rows, -1, 10).asType(.uint32)
            let x = (MLXArray(0 ..< (ids.count / 10 * layout.latent)).asType(.float32) * 0.01)
            let latent = sin(x).asType(.bfloat16).reshaped(rows, -1, layout.latent)
            func mm(_ value: MLXArray, _ part: String) -> MLXArray {
                gatherQuantizedMM(
                    value, resident[prefix + part + ".weight"]!,
                    scales: resident[prefix + part + ".scales"]!, rhsIndices: routes,
                    transpose: true, groupSize: 32, bits: 4, mode: .mxfp4)
            }
            let hidden = mm(expandedDimensions(latent, axes: [-2, -3]), "w1")
            let expected = mm(squaredReLU(hidden, limit: 16), "w2").squeezed(axis: -2)
            eval(expected)
            let actual = layer.project(latent, indices: routes)
            #expect(actual.shape == expected.shape)
            #expect(allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self))
        }
        let first = Array(Int32(0) ..< 10)
        check(first, rows: 1)
        check(first + Array(Int32(502) ..< 512), rows: 2)
        // Touch all 512 experts without evicting the two decode rows.
        check(Array(Int32(0) ..< 512) + Array(Int32(0) ..< 8), rows: 1)
        check(first, rows: 1)
        #expect(layer.stats.0 == 40)
        #expect(layer.stats.1 == 20)
        #expect(layer.staged.prefill == 512 * layer.bytes)
        #expect(layer.staged.decode == 20 * layer.bytes)
    }
}
