import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct NemoMTPTests {
    @Test(arguments: [1, 2, 3, 4])
    func rollback(kept: Int) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let warm = MLXArray([3, 7, 9, 1, 5]).reshaped(1, -1)
        let batch = MLXArray([8, 5, 9, 6]).reshaped(1, -1)
        let caches = try target.newCache(parameters: nil)
        eval(target(warm, cache: caches))
        let ref = try target.newCache(parameters: nil)
        eval(target(warm, cache: ref))
        let log = NemoVerification()
        let all = target.predictionHidden(batch, cache: caches, verification: log)
        eval(all)
        log.commit(kept, count: 4, cache: caches)
        let real = target.predictionHidden(batch[0..., ..<kept], cache: ref)
        let next = MLXArray([4]).reshaped(1, 1)
        // A single accepted position uses the vector matmul path on the reference side.
        let tolerance = kept == 1 ? MatmulPrecision.splitTolerance : 1e-4
        #expect(abs(all[0..., ..<kept, 0...] - real).max().item(Float.self) < tolerance)
        for (left, right) in zip(caches, ref) {
            #expect(left.state.count == right.state.count)
            for (a, b) in zip(left.state, right.state) {
                try #require(a.shape == b.shape)
                #expect(abs(a - b).max().item(Float.self) < tolerance)
            }
        }
        let committed = target(next, cache: caches)
        let replay = target(next, cache: ref)
        #expect(abs(committed - replay).max().item(Float.self) < tolerance)
    }

    @Test func savedRecurrentStates() {
        let q = MLXArray(0 ..< 192).asType(.float32).reshaped(2, 3, 1, 32) / 256
        let k = MLXArray(0 ..< 384).asType(.float32).reshaped(2, 6, 1, 32) / 1024
        let v = MLXArray(0 ..< 48).asType(.float32).reshaped(2, 6, 1, 4) / 32
        let state = MLXArray.ones([2, 1, 4, 32])
        func run(_ length: Int, capture: Bool) -> MLXArray {
            nemoDeltaProduct(
                q: q[0..., ..<length], k: k[0..., ..<(2 * length)], v: v[0..., ..<(2 * length)],
                decay: MLXArray.ones([2, length, 1]) * 0.75,
                beta: MLXArray.ones([2, 2 * length, 1]) * 0.5,
                state: state, capture: capture
            ).1
        }
        let saved = run(3, capture: true)
        for length in 1 ... 3 {
            #expect(arrayEqual(saved[length - 1], run(length, capture: false)).item(Bool.self))
        }
    }

    @Test(arguments: [1, 2], [1, 2, 3, 4])
    func greedy(rows: Int, depth: Int) throws {
        let target = try NemoChonkTests.makeModel()
        target.train(false)
        let cfg = target.configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: true, quantization: nil)
        head.train(false)
        let predictor = NemoChonkPredictor(target: target, head: head)
        let prompts = Array([[3, 7, 11], [5, 9, 17]].prefix(rows))
        let cache = try target.newCache(parameters: nil)
        var x = MLXArray(prompts.flatMap { $0 }).reshaped(rows, -1)
        let iterator = try NemoChonkMTPGreedyIterator(
            predictor: predictor, prompts: prompts, draftCount: depth)
        for _ in 0 ..< 9 {
            x = argMax(target(x, cache: cache)[0..., -1, 0...], axis: -1).reshaped(rows, 1)
            #expect(iterator.next() == x.asArray(Int.self))
        }
        #expect(iterator.proposed > 0)
        #expect(iterator.accepted < iterator.proposed)
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPGreedyIterator(predictor: predictor, prompts: prompts, draftCount: 5)
        }
    }

    @Test func packedProjection() throws {
        let cfg = try NemoChonkTests.makeModel().configuration
        let head = NemoPredictionHead(cfg, dsa: cfg.dsa, shortcut: false, quantization: nil)
        let name = "language_model.mtp.layers.0.self_attn.qkv_proj.weight"
        let ckpt = try head.prepareCheckpoint(
            .init(weights: [name: MLXArray(0 ..< 192).reshaped(192, 1)]))
        #expect(ckpt.weights["layer.self_attn.v_proj.weight"]?.shape == [32, 1])
        #expect(ckpt.weights["layer.self_attn.v_proj.weight"]?[0, 0].item(Int.self) == 160)
        #expect(throws: ModelFactoryError.self) {
            try head.prepareCheckpoint(.init(weights: [name: MLXArray(0)]))
        }
    }
}
