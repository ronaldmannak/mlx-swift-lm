// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Darwin)
import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class Qwen4NGramStorageTests: XCTestCase {
    private let prefix = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_"

    /// Two five-row shards, two heads of three and six rows, and a final padding row.
    /// The biases and weights for a given shard are in different files.
    private func files(overlap: Bool = false, wrongShape: Bool = false) throws -> [URL] {
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        return try (0 ..< 2).map { shard in
            let url = directory.appending(component: "\(shard).safetensors")
            let path = prefix + String(shard)
            let bias = prefix + String(1 - shard)
            let header: [String: Any] = [
                "other": ["shape": [1], "dtype": "U8", "data_offsets": [0, 1]],
                path + ".weight": [
                    "shape": wrongShape ? [4, 10] : [5, 8], "dtype": "U32",
                    "data_offsets": [1, 161],
                ],
                path + ".scales": [
                    "shape": [5, 1], "dtype": "BF16", "data_offsets": [161, 171],
                ],
                bias + ".biases": [
                    "shape": [5, 1], "dtype": "BF16",
                    "data_offsets": overlap ? [161, 171] : [171, 181],
                ],
            ]
            let json = try JSONSerialization.data(withJSONObject: header)
            var size = UInt64(json.count).littleEndian
            var data = withUnsafeBytes(of: &size) { Data($0) }
            data.append(json)
            data.append(0)
            for row in 0 ..< 5 {
                data.append(Data(repeating: UInt8(shard * 5 + row), count: 32))
            }
            // BF16 2.0 and 1.0. The unaligned spans must be copied as bytes.
            for _ in 0 ..< 5 { data.append(contentsOf: [0, 0x40]) }
            for _ in 0 ..< 5 { data.append(contentsOf: [0x80, 0x3F]) }
            try data.write(to: url)
            return url
        }
    }

    private func open(_ files: [URL], bits: Int = 8) throws -> Qwen4NGramStorage? {
        let settings = BaseConfiguration.PerLayerQuantization(
            quantization: .init(groupSize: 64, bits: 4),
            perLayerQuantization: [
                prefix + "0": .quantize(.init(groupSize: 32, bits: bits)),
                prefix + "1": .quantize(.init(groupSize: 32, bits: bits)),
            ])
        return try Qwen4NGramStorage.open(
            files: files, layerIndex: 3, sizes: [3, 6], headDim: 32, quantization: settings)
    }

    func testGathersShardsInHashOrderAcrossFiles() throws {
        try Device.withDefaultDevice(.cpu) {
            let urls = try files()
            let store = try XCTUnwrap(open(Array(urls.reversed())))
            XCTAssertEqual(store.byteCount, 360)
            XCTAssertEqual(store.names.count, 6)
            XCTAssertTrue(store.names.contains(prefix + "1.biases"))
            XCTAssertEqual(store.quantization.bits, 8)
            try store.validateFiles()
            let ids: [Int64] = [0, 0, 2, 1, 0, 2, 1, 5, 2, 1, -1, -1, .max, .min]
            let result = store.lookup(MLXArray(ids).reshaped(1, 7, 2))
            XCTAssertEqual(result.shape, [1, 7, 64])
            XCTAssertEqual(result.dtype, .bfloat16)
            let rows = [0, 3, 2, 4, 0, 5, 1, 8, 2, 4, 2, 8, 2, 3]
            let expected = rows.flatMap { Array(repeating: Float($0 * 2 + 1), count: 32) }
            XCTAssertEqual(result.asArray(Float.self), expected)
        }
    }

    func testRejectsReplacedFileEvenOfSameSize() throws {
        let urls = try files()
        let store = try XCTUnwrap(open(urls))
        try Data(contentsOf: urls[0]).write(to: urls[0], options: .atomic)
        XCTAssertThrowsError(try store.validateFiles())
    }

    func testRejectsOverlapsWrongShapeDuplicatesAndTruncation() throws {
        XCTAssertThrowsError(try open(files(overlap: true)))
        XCTAssertThrowsError(try open(files(wrongShape: true)))
        let urls = try files()
        XCTAssertThrowsError(try open(urls + [urls[0]]))
        XCTAssertNil(try open(urls, bits: 6))
        try Data(contentsOf: urls[0]).dropLast().write(to: urls[0])
        XCTAssertThrowsError(try open(urls))
    }
}
#endif
