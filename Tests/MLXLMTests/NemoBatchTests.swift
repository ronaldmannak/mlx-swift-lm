import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

struct NemoBatchTests {
    @Test func indexEvaluationBeforeSparseCutoff() throws {
        let model = try NemoChonkTests.makeModel()
        let rows = try (0 ..< 2).map { _ in try model.newCache(parameters: nil) }
        let merged = try rows[0].indices.map { i in try mergeCaches(rows.map { $0[i] }) }
        eval(model(MLXArray([Int32(3), 4]).reshaped(2, 1), cache: merged))
        let index = try #require((merged[1] as? CacheList)?[1])
        #expect(index.state.first?.dim(0) == 2)
        #expect(!index.copy().state.isEmpty)
    }

    @Test("Padded decode matches solo rows at and beyond the sparse cutoff", arguments: [3, 4, 7])
    func unequalPrefixes(longer: Int) throws {
        let model = try NemoChonkTests.makeModel()
        let a = try model.newCache(parameters: nil)
        let b = try model.newCache(parameters: nil)
        let x = NemoChonkTests.tokens
        eval(model(x[0..., ..<2], cache: a), model(x[0..., ..<longer], cache: b))
        let merged = try a.indices.map { try mergeCaches([a[$0], b[$0]]) }
        let one = MLXArray([Int32(5)]).reshaped(1, 1)
        let together = model(concatenated([one, one]), cache: merged)
        let solo = concatenated([model(one, cache: a), model(one, cache: b)])
        let scale = abs(solo).max().item(Float.self)
        #expect(abs(together - solo).max().item(Float.self) < 0.005 * scale)
        #expect(
            argMax(together, axis: -1).asArray(Int.self) == argMax(solo, axis: -1).asArray(Int.self)
        )
        for layer in merged { layer.filter(batchIndices: MLXArray([Int32(1)])) }
        let row = merged.map { $0.extract(0) }
        #expect(abs(model(one, cache: row) - model(one, cache: b)).max().item(Float.self) < 0.002)
    }
}
