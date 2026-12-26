// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

struct ExpertCacheTests {
    private let planes: [ExpertBank.Plane] = [
        .init(shape: [2, 3], dtype: .uint32), .init(shape: [5], dtype: .uint8),
    ]

    /// Every byte of an expert holds its ID, so a wrong row or stale copy shows up.
    private func load(_ bank: ExpertBank, _ ids: [Int], heat: ExpertHeat? = nil) -> (
        rows: [Int], loaded: Int
    ) {
        bank.select(ids, heat: heat, group: 1) { id, _, rows in
            _ = rows[0].initializeMemory(as: UInt8.self, repeating: UInt8(id))
        }
    }

    private func contents(_ bank: ExpertBank, _ rows: [Int]) -> [[UInt8]] {
        rows.map { bank.weights[1][$0].asArray(UInt8.self) }
    }

    @Test func rowsKeepRouteOrderAndLoadEachExpertOnce() {
        let bank = ExpertBank(capacity: 3, planes: planes)
        #expect(bank.byteCount == 3 * 29)
        let first = load(bank, [7, 8, 7, 9])
        #expect(first.rows == [0, 1, 0, 2])
        #expect(first.loaded == 3)
        #expect(contents(bank, first.rows) == [7, 8, 7, 9].map { Array(repeating: $0, count: 5) })
        #expect(bank.weights[0][1].asArray(UInt32.self) == Array(repeating: 0x0808_0808, count: 6))
        // Views see the refill, and the routed expert 7 is not evicted.
        let second = load(bank, [4, 7])
        #expect(second.loaded == 1)
        #expect(contents(bank, second.rows) == [4, 7].map { Array(repeating: $0, count: 5) })
        #expect(bank.slots[8] == nil)
    }

    @Test(arguments: [false, true])
    func resizingKeepsTheRightExpertsAndTheOldBank(frequency: Bool) {
        let heat = frequency ? ExpertHeat(expertCount: 16) : nil
        for _ in 0 ..< 8 { heat?.record([0, 1]) }
        let bank = ExpertBank(capacity: 8, planes: planes)
        for start in stride(from: 0, to: 8, by: 2) {
            _ = load(bank, [start, start + 1], heat: heat)
        }

        let small = bank.resized(to: 4, heat: heat)
        let kept = frequency ? [0, 1, 6, 7] : [4, 5, 6, 7]
        #expect((0 ..< 8).filter { small.slots[$0] != nil } == kept)
        let hit = load(small, kept, heat: heat)
        #expect(hit.loaded == 0)
        #expect(
            contents(small, hit.rows) == kept.map { Array(repeating: UInt8($0), count: 5) })

        // The larger bank still serves work that reads it.
        _ = load(small, [12, 13], heat: heat)
        #expect(contents(bank, [0, 7]) == [0, 7].map { Array(repeating: $0, count: 5) })
        let grown = small.resized(to: 6, heat: heat)
        #expect(grown.slots.count == 4)
        #expect(load(grown, [12, 13], heat: heat).loaded == 0)
    }

    @Test func rowGroupsFitTheBank() {
        let ids = [0, 1, 2, 1, 3, 4, 4, 3, 5, 5]
        #expect(expertRowGroups(ids, rows: 5, capacity: 6) == [0 ..< 5])
        #expect(expertRowGroups(ids, rows: 5, capacity: 3) == [0 ..< 2, 2 ..< 5])
        #expect(
            expertRowGroups(ids, rows: 5, capacity: 2) == [0 ..< 1, 1 ..< 2, 2 ..< 4, 4 ..< 5])
        // Without a cache every row runs alone.
        #expect(expertRowGroups(ids, rows: 5, capacity: 0) == (0 ..< 5).map { $0 ..< $0 + 1 })
        #expect(expertRowGroups([7, 7], rows: 1, capacity: 1) == [0 ..< 1])
    }

    @Test func readsReportMissingBytes() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try Data([1, 2, 3, 4, 5]).write(to: url)
        let file = try FileHandle(forReadingFrom: url)
        var bytes = [UInt8](repeating: 0, count: 3)
        bytes.withUnsafeMutableBytes {
            #expect(readExpert(file.fileDescriptor, at: 2, count: 3, to: $0.baseAddress!))
            #expect(!readExpert(file.fileDescriptor, at: 3, count: 3, to: $0.baseAddress!))
        }
        #expect(bytes == [4, 5, 5])
    }
}
