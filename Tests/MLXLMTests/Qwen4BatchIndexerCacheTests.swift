// Copyright © 2026 Apple Inc.

import MLX
import XCTest

@testable import MLXLMCommon

final class Qwen4BatchIndexerCacheTests: XCTestCase {
    private func append(_ values: [Int32], to cache: Qwen4ExpIndexerKeyCache) {
        _ = cache.append(MLXArray(values).reshaped(1, -1, 1), positions: nil)
    }

    func testMergeExtendFilterAndExtractKeepIndependentHistories() throws {
        let first = Qwen4ExpIndexerKeyCache()
        let second = Qwen4ExpIndexerKeyCache()
        append([11, 12, 13], to: first)
        let batch = try XCTUnwrap(mergeCaches([first, second]) as? Qwen4ExpBatchIndexerKeyCache)
        XCTAssertEqual(batch.rows.map(\.offset), [3, 0])
        append([14], to: batch.rows[0])
        append([21], to: batch.rows[1])
        XCTAssertEqual(first.offset, 3)
        XCTAssertEqual(second.offset, 0)

        let joining = try XCTUnwrap(mergeCaches([first]) as? Qwen4ExpBatchIndexerKeyCache)
        try batch.validateExtension(other: joining)
        batch.extend(other: joining)
        append([99], to: joining.rows[0])
        XCTAssertEqual(batch.rows.map(\.offset), [4, 1, 3])

        batch.filter(batchIndices: MLXArray([Int32(2), 1]))
        let snapshot = try XCTUnwrap(batch.copy() as? Qwen4ExpBatchIndexerKeyCache)
        let extracted = try XCTUnwrap(batch.extract(0) as? Qwen4ExpIndexerKeyCache)
        append([98], to: extracted)
        XCTAssertEqual(batch.rows[0].state[0].asArray(Int32.self), [11, 12, 13])
        XCTAssertEqual(batch.trim(2), 1)
        XCTAssertEqual(snapshot.rows.map(\.offset), [3, 1])
        batch.filter(batchIndices: MLXArray([Int32(0)]))
        XCTAssertEqual(batch.offset, 2)
        XCTAssertEqual(batch.rows[0].state[0].asArray(Int32.self), [11, 12])
        XCTAssertEqual(extracted.state[0].asArray(Int32.self), [11, 12, 13, 98])
    }

    func testRaggedFinalizationDiscardsProvisionalIndexerBlocks() throws {
        let batch = try XCTUnwrap(
            mergeCaches([Qwen4ExpIndexerKeyCache(), Qwen4ExpIndexerKeyCache()])
                as? Qwen4ExpBatchIndexerKeyCache)
        batch.prepare(lengths: [2, 4])
        append([1, 2, 9, 9], to: batch.rows[0])
        append([3, 4, 5, 6], to: batch.rows[1])
        func pool(_ keys: MLXArray, _: Int, _: MLXArray?) -> MLXArray {
            keys.reshaped(1, -1, 2, 1).sum(axis: 2)
        }
        XCTAssertEqual(
            batch.rows[0].pooledBlocks(ratio: 2, pool: pool).asArray(Int32.self), [3, 18])
        batch.finalize()
        XCTAssertEqual(batch.rows.map(\.offset), [2, 4])
        append([7, 8], to: batch.rows[0])
        XCTAssertEqual(
            batch.rows[0].pooledBlocks(ratio: 2, pool: pool).asArray(Int32.self), [3, 15])

        // Reordering retains the tokens that follow each row's own prompt.
        batch.filter(batchIndices: MLXArray([Int32(1), 0]))
        XCTAssertEqual(batch.rows[0].state[0].asArray(Int32.self), [3, 4, 5, 6])
        XCTAssertEqual(batch.rows[1].state[0].asArray(Int32.self), [1, 2, 7, 8])
    }

    func testIncompatibleRowsAreRejectedBeforeExtension() throws {
        let valid = Qwen4ExpIndexerKeyCache()
        append([1], to: valid)
        let wrongWidth = Qwen4ExpIndexerKeyCache()
        _ = wrongWidth.append(MLXArray.zeros([1, 1, 2], dtype: .int32), positions: nil)
        let batch = try mergeCaches([valid])
        XCTAssertThrowsError(try mergeCaches([valid, wrongWidth]))
        XCTAssertThrowsError(try batch.validateExtension(other: mergeCaches([wrongWidth])))
        XCTAssertEqual(batch.extract(0).offset, 1)

        let multiple = Qwen4ExpIndexerKeyCache()
        _ = multiple.append(MLXArray.zeros([2, 1, 1], dtype: .int32), positions: nil)
        XCTAssertThrowsError(try mergeCaches([multiple]))
    }
}
