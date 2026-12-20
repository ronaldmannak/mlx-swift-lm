// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite(.serialized, .enabled(if: Device.defaultDevice().deviceType == .gpu))
struct Qwen4BatchDecodeTests {
    @Test func recurrentFoldAfterPrefill() {
        let (batch, hk, hv, d) = (2, 16, 32, 128)
        let channels = (2 * hk + hv) * d
        let dtype = DType.bfloat16
        let zeros = MLXArray.zeros([hv], dtype: dtype)
        func update(_ rows: Int, _ length: Int, _ gate: Float, _ state: MLXArray) -> MLXArray {
            let qk = MLXArray.zeros([rows, length, hk, d], dtype: dtype)
            return gatedDeltaUpdate(
                q: qk, k: qk, v: .zeros([rows, length, hv, d], dtype: dtype),
                a: MLXArray.full([rows, length, hv], values: MLXArray(gate), dtype: dtype),
                b: .zeros([rows, length, hv], dtype: dtype), aLog: zeros, dtBias: zeros,
                state: state
            ).1
        }

        // Run in a fresh process to exercise MLX's cached prefill chunk size.
        // Zero projected inputs isolate decay below the chunk kernel's 1e-6 floor.
        let history = update(1, 16, -80, .ones([1, hv, d, d]))
        eval(history)
        let state = broadcast(history, to: [batch, hv, d, d])
        let expected = update(batch, 1, 80, state)
        let result = qwen4ExpGatedDeltaNetDecode(
            qkv: .zeros([batch, 1, channels], dtype: dtype),
            z: .zeros([batch, 1, hv * d], dtype: dtype),
            b: .zeros([batch, 1, hv], dtype: dtype),
            a: MLXArray.full([batch, 1, hv], values: MLXArray(Float(80)), dtype: dtype),
            convState: .zeros([batch, 3, channels], dtype: dtype),
            convWeight: .ones([channels, 4, 1], dtype: dtype), aLog: zeros, dtBias: zeros,
            state: state, normWeight: .ones([d], dtype: dtype),
            keyHeads: hk, valueHeads: hv, keyHeadDim: d, valueHeadDim: d, normEps: 1e-6)
        #expect(arrayEqual(result.state, expected).item(Bool.self))
    }

    @Test(arguments: [DType.bfloat16, .float16])
    func recurrentFoldMatchesOutputAndBothStates(_ dtype: DType) {
        let (batch, hk, hv, d) = (8, 16, 32, 128)
        let channels = (2 * hk + hv) * d
        func input(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * 0.4).asType(dtype)
        }
        let qkv = input([batch, 1, channels], 0)
        let z = input([batch, 1, hv * d], 1)
        let b = input([batch, 1, hv], 2)
        let a = input([batch, 1, hv], 3)
        let conv = input([batch, 3, channels], 4)
        let weight = input([channels, 4, 1], 5)
        let log = input([hv], 6)
        let bias = input([hv], 7)
        let norm = input([d], 8) + 1
        let state = MLXRandom.normal([batch, hv, d, d], key: MLXRandom.key(9)) * 0.1
        func supports(_ enabled: Bool) -> Bool {
            qwen4ExpSupportsGatedDeltaNetDecode(
                qkv: qkv, convState: conv, state: state, convWeight: weight,
                parameters: [z, b, a, log, bias, norm], keyHeads: hk, valueHeads: hv,
                keyHeadDim: d, valueHeadDim: d, sigmoidGate: true, allowBatch: enabled)
        }
        #expect(!supports(false))
        #expect(supports(true))
        let result = qwen4ExpGatedDeltaNetDecode(
            qkv: qkv, z: z, b: b, a: a, convState: conv, convWeight: weight, aLog: log,
            dtBias: bias, state: state, normWeight: norm, keyHeads: hk, valueHeads: hv,
            keyHeadDim: d, valueHeadDim: d, normEps: 1e-6)

        let history = concatenated([conv, qkv], axis: 1)
        let projected = silu(conv1d(history, weight, groups: channels))
        let parts = MLX.split(projected, indices: [hk * d, 2 * hk * d], axis: -1)
        let scale = pow(Float(d), -0.5)
        func normalized(_ input: MLXArray, _ factor: Float) -> MLXArray {
            MLXArray(factor).asType(dtype)
                * MLXFast.rmsNorm(
                    input.reshaped(batch, 1, hk, d), weight: .mlxNone, eps: 1e-6 * scale * scale)
        }
        let (output, recurrent) = gatedDeltaUpdate(
            q: normalized(parts[0], scale * scale), k: normalized(parts[1], scale),
            v: parts[2].reshaped(batch, 1, hv, d), a: a, b: b, aLog: log, dtBias: bias, state: state
        )
        let y = MLXFast.rmsNorm(output, weight: norm, eps: 1e-6)
        let gated = (y * sigmoid(z.reshaped(batch, 1, hv, d).asType(.float32))).asType(dtype)
        #expect(arrayEqual(result.y, gated.reshaped(-1)).item(Bool.self))
        #expect(arrayEqual(result.convState, history[0..., 1...]).item(Bool.self))
        #expect(arrayEqual(result.state, recurrent).item(Bool.self))
    }

    @Test(arguments: [DType.bfloat16, .float16])
    func groupedNormAndMixKeepNativePrecision(_ dtype: DType) {
        let (batch, d) = (8, 2048)
        let hyper = MLXRandom.normal([batch, 1, 4 * d], key: MLXRandom.key(11)).asType(dtype)
        let weight = MLXRandom.normal([4 * d], key: MLXRandom.key(12)).asType(dtype)
        let up = MLXRandom.normal(hyper.shape, key: MLXRandom.key(13)).asType(dtype)
        #expect(Qwen4ExpBatchHC.supports(hyper, weight: weight, streams: 4))
        #expect(!Qwen4ExpBatchHC.supports(hyper[..<7], weight: weight, streams: 4))
        #expect(!Qwen4ExpBatchHC.supports(hyper, weight: weight, streams: 2))
        let n = Qwen4ExpBatchHC.norm(hyper, weight: weight, eps: 1e-6)
        let result = Qwen4ExpBatchHC.mix(up, normed: n)
        let grouped = hyper.reshaped(batch, 1, 4, d)
        let expected =
            MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: 1e-6)
            .reshaped(hyper.shape) * weight
        let mix = (sigmoid(up) * expected).reshaped(grouped.shape).mean(axis: -2)
        #expect(arrayEqual(n, expected).item(Bool.self))
        #expect(arrayEqual(result, mix).item(Bool.self))
    }

    @Test(arguments: [2, 7, 8, 16, 32])
    func packedRoutesMatchStableSort(_ batch: Int) throws {
        let random = MLXRandom.normal([batch, 1, 256], key: MLXRandom.key(17))
        let ties = (MLXArray.arange(0, batch * 256, dtype: .int32) % 7)
            .reshaped(batch, 1, 256).asType(.float32)
        for logits in [random, ties, MLXArray.zeros(random.shape)] {
            let actual = try #require(Qwen4ExpBatchRoutes.pack(logits, k: 8))
            let indices = argPartition(-logits, kth: 7, axis: -1)[.ellipsis, ..<8]
            let scores = takeAlong(logits, indices, axis: -1)
            let order = argSort(indices.flattened())
            #expect(arrayEqual(actual.selected, indices).item(Bool.self))
            #expect(arrayEqual(actual.scores, scores).item(Bool.self))
            #expect(arrayEqual(actual.experts, indices.flattened()[order]).item(Bool.self))
            #expect(arrayEqual(actual.inverse, argSort(order)).item(Bool.self))
            #expect(arrayEqual(actual.rows, order.floorDivide(8)).item(Bool.self))
        }
    }

    @Test func packedProjectionKeepsExpertOutputs() throws {
        let mlp = SwitchGLU(inputDims: 64, hiddenDims: 64, numExperts: 256)
        mlp.update(parameters: mlp.mapParameters { $0.asType(.bfloat16) })
        quantize(model: mlp, groupSize: 64, bits: 4)
        mlp.train(false)
        let x = MLXRandom.normal([8, 1, 64], key: MLXRandom.key(19)).asType(.bfloat16)
        let logits = MLXRandom.normal([8, 1, 256], key: MLXRandom.key(20))
        let routes = try #require(Qwen4ExpBatchRoutes.pack(logits, k: 8))
        let expected = try #require(mlp.sortedExpertOutputs(x, routes.selected))
        let actual = routes.project(x, using: mlp)
        #expect(arrayEqual(actual.output, expected.output).item(Bool.self))
        #expect(arrayEqual(actual.inverseOrder, expected.inverseOrder).item(Bool.self))
    }

    @Test func unsupportedRouterLayoutsFallBack() {
        for shape in [[1, 1, 256], [33, 1, 256], [8, 2, 256], [8, 1, 512]] {
            #expect(Qwen4ExpBatchRoutes.pack(.zeros(shape), k: 8) == nil)
        }
        #expect(Qwen4ExpBatchRoutes.pack(.zeros([8, 1, 256]), k: 4) == nil)
    }
}
