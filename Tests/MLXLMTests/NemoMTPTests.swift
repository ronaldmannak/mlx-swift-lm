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
        // The verifier must match the arithmetic of successive decode steps.
        let real = concatenated(
            (0 ..< kept).map { i in
                target.predictionHidden(batch[0..., i ..< (i + 1)], cache: ref)
            }, axis: 1)
        let next = MLXArray([4]).reshaped(1, 1)
        #expect(arrayEqual(all[0..., ..<kept, 0...], real).item(Bool.self))
        for (left, right) in zip(caches, ref) {
            #expect(left.state.count == right.state.count)
            for (a, b) in zip(left.state, right.state) {
                try #require(a.shape == b.shape)
                #expect(arrayEqual(a, b).item(Bool.self))
            }
        }
        let committed = target(next, cache: caches)
        let replay = target(next, cache: ref)
        #expect(arrayEqual(committed, replay).item(Bool.self))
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

    @Test(arguments: [1, 2], [0, 1, 2, 3, 4])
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
            predictor: predictor, prompts: prompts, policy: depth == 0 ? .adaptive : .fixed(depth))
        for _ in 0 ..< (depth == 0 ? 64 : 9) {
            x = argMax(target(x, cache: cache)[0..., -1, 0...], axis: -1).reshaped(rows, 1)
            #expect(iterator.next() == x.asArray(Int.self))
        }
        if depth == 0 {
            #expect(iterator.roundsByDepth[0] >= 9)
            #expect(iterator.roundsByDepth[1] > 0)
        } else {
            #expect(iterator.roundsByDepth[depth] == iterator.rounds)
        }
        #expect(iterator.roundsByDepth.reduce(0, +) == iterator.rounds)
        let drafted = iterator.roundsByDepth.enumerated().reduce(0) { $0 + $1.offset * $1.element }
        #expect(iterator.proposed == rows * drafted)
        #expect(iterator.proposed > 0)
        #expect(iterator.accepted < iterator.proposed)
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPGreedyIterator(predictor: predictor, prompts: prompts, draftCount: 5)
        }
    }

    @Test func adaptiveDepth() {
        var controller = NemoDraftController(limit: 3)
        func run(_ rounds: Int, kept: Int, cost: UInt64) {
            for _ in 0 ..< rounds {
                controller.observe(kept: kept, nanoseconds: cost)
            }
        }
        run(9, kept: 1, cost: 100)
        #expect(controller.depth == 1)
        // The first probe includes deferred predictor work.
        run(1, kept: 2, cost: 10_000)
        run(8, kept: 2, cost: 160)
        #expect(controller.depth == 2)
        run(8, kept: 3, cost: 210)
        #expect(controller.depth == 3)
        run(8, kept: 4, cost: 320)
        #expect(controller.depth == 2)
        // Even perfect acceptance can't justify slower decode.
        run(8, kept: 3, cost: 330)
        #expect(controller.depth == 0)
        run(31, kept: 1, cost: 100)
        #expect(controller.depth == 0)
        run(1, kept: 1, cost: 100)
        #expect(controller.depth == 1)
    }

    @Test func refreshGreedyCost() {
        var controller = NemoDraftController(limit: 1)
        for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 100) }
        for _ in 0 ..< 33 { controller.observe(kept: 2, nanoseconds: 160) }
        #expect(controller.depth == 0)
        for _ in 0 ..< 8 { controller.observe(kept: 1, nanoseconds: 70) }
        #expect(controller.depth == 1)
        for _ in 0 ..< 9 { controller.observe(kept: 2, nanoseconds: 160) }
        #expect(controller.depth == 0)
    }

    @Test func adaptiveDepthRequiresAcceptanceAndSavings() {
        for limit in [1, 3] {
            var controller = NemoDraftController(limit: limit)
            for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 100) }
            for _ in 0 ..< 9 { controller.observe(kept: 1, nanoseconds: 80) }
            #expect(controller.depth == 1)
            for _ in 0 ..< 8 { controller.observe(kept: 2, nanoseconds: 160) }
            #expect(controller.depth == min(2, limit))
            let kept = controller.depth + 1
            for _ in 0 ..< 8 { controller.observe(kept: kept, nanoseconds: UInt64(kept * 98)) }
            #expect(controller.depth == 0)
        }
    }

    @Test(arguments: [4, 6, 8], [1, 2])
    func verificationProjection(bits: Int, rows: Int) {
        let weight = MLXRandom.normal([1024, 2048], key: MLXRandom.key(17)).asType(.bfloat16)
        let layer = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: bits)
        let x = MLXRandom.normal([rows, 5, 2048], key: MLXRandom.key(23)).asType(.bfloat16)
        let expected = concatenated(
            (0 ..< 5).map { i in
                layer(x[0..., i ..< (i + 1), 0...].contiguous())
            }, axis: 1)
        let actual = nemoProject(layer, x, verifying: true)
        #expect(arrayEqual(actual, expected).item(Bool.self))
    }

    @Test(arguments: [1, 2, 3, 4])
    func fusedRollback(kept: Int) throws {
        let json = NemoChonkTests.configJSON
            .replacingOccurrences(of: "\"qk_head_dim\": 32", with: "\"qk_head_dim\": 128")
            .replacingOccurrences(of: "\"v_head_dim\": 32", with: "\"v_head_dim\": 64")
        let cfg = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let layer = withRandomState(MLXRandom.RandomState(seed: 17)) { NemoGDP(cfg) }
        layer.train(false)
        let x = MLXRandom.normal([1, 4, cfg.hiddenSize], key: MLXRandom.key(39))
        let accepted = MambaCache()
        let reference = MambaCache()
        let log = NemoVerification()
        let all = layer(x, cache: accepted, verification: log)
        log.commit(kept, count: 4, cache: [accepted])
        let expected = concatenated(
            (0 ..< kept).map { i in
                layer(x[0..., i ..< (i + 1), 0...], cache: reference)
            }, axis: 1)
        #expect(arrayEqual(all[0..., ..<kept, 0...], expected).item(Bool.self))
        try #require(accepted.state.count == 2 && reference.state.count == 2)
        for (a, b) in zip(accepted.state, reference.state) {
            #expect(arrayEqual(a, b).item(Bool.self))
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

extension NemoMTPTests {
    @Test func chunkedDraftProjection() throws {
        let values = MLXRandom.normal([19, 128], key: MLXRandom.key(7)).asType(.bfloat16)
        let target = QuantizedLinear(weight: values, bias: nil, groupSize: 64, bits: 8)
        let inputs = MLXArray.ones([2, 1, 128], dtype: .bfloat16)
        let before = target(inputs)
        eval(before)
        let draft = try NemoChonkPredictor.makeDraftProjection(target, chunkRows: 8)
        let whole = try NemoChonkPredictor.makeDraftProjection(target)
        #expect(draft.bits == 4)
        #expect(target.bits == 8)
        #expect(arrayEqual(before, target(inputs)).item(Bool.self))
        #expect(arrayEqual(draft(inputs), whole(inputs)).item(Bool.self))
        #expect(arrayEqual(draft.weight, whole.weight).item(Bool.self))
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkPredictor.makeDraftProjection(draft)
        }
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkPredictor.makeDraftProjection(Linear(128, 19))
        }
    }
}

extension NemoMTPTests {
    @Test(arguments: [2, 3, 4, 5])
    func sharedQ8Head(rows: Int) throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let w = MLXRandom.normal([1024, 3072], key: MLXRandom.key(71)).asType(.bfloat16)
        let layer = QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: 8)
        let x = MLXRandom.normal([1, rows, 3072], key: MLXRandom.key(11)).asType(.bfloat16)
        let expected = concatenated(
            (0 ..< rows).map { layer(x[0..., $0 ..< ($0 + 1)].contiguous()) }, axis: 1)
        let shared = try #require(nemoSharedVerificationHead(layer, x))
        #expect(arrayEqual(expected, shared).item(Bool.self))
        #expect(nemoSharedVerificationHead(layer, x.asType(.float32)) == nil)
        #expect(nemoSharedVerificationHead(layer, x[0..., ..<1]) == nil)
        #expect(nemoSharedVerificationHead(layer, concatenated([x, x], axis: 0)) == nil)
        #expect(nemoSharedVerificationHead(QuantizedLinear(3072, 8, bias: false), x) == nil)
    }
}
