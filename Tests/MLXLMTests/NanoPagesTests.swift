import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

struct NanoPagesTests {
    @Test func protectEntireBatch() {
        var cache = NanoPages.Slots(3)
        #expect(cache.select([1, 2, 3]).rows == [0, 1, 2])
        let batch = cache.select([4, 1, 4, 3])
        #expect(batch.rows == [1, 0, 1, 2])
        #expect(batch.copies.count == 1)
        #expect(batch.copies[0].0 == 4)
        #expect(cache.select([1, 3, 4]).copies.isEmpty)
    }

    @Test func invalidBounds() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let metadata = Data(#"{"w":{"dtype":"U8","shape":[1,2,3],"data_offsets":[0,6]}}"#.utf8)
        var data = withUnsafeBytes(of: UInt64(metadata.count).littleEndian) { Data($0) }
        data.append(metadata)
        try data.write(to: url)
        let shard = try NanoPages.Mapping(url)
        #expect(throws: ModelFactoryError.self) {
            try NanoPages.Tensor(shard, "w", [1, 2, 3], .uint8)
        }
    }
}
