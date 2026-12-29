// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A small text configuration with `Hq` query and `Hkv` key-value heads of `D` dimensions.
private func textConfiguration(
    hiddenSize: Int = 64, Hq: Int = 8, Hkv: Int = 2, D: Int = 128, R: Int = 24, window: Int = 0,
    experts: Int = 2, topK: Int = 1, routeScale: Float = 1
) throws -> Inkling2TextConfiguration {
    try JSONDecoder().decode(
        Inkling2TextConfiguration.self,
        from: Data(
            """
            {"hidden_size": \(hiddenSize), "num_hidden_layers": 1, "vocab_size": 8,
             "num_attention_heads": \(Hq), "num_key_value_heads": \(Hkv), "head_dim": \(D),
             "swa_num_attention_heads": \(Hq), "swa_num_key_value_heads": \(Hkv),
             "swa_head_dim": \(D), "sliding_window_size": \(max(window, 1)),
             "local_layer_ids": \(window > 0 ? "[0]" : "[]"), "d_rel": 4, "rel_extent": \(R),
             "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
             "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8,
             "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 6,
             "n_routed_experts": \(experts), "num_experts_per_tok": \(topK),
             "intermediate_size": 64, "mlp_gate_softcap": 4, "mlp_up_softcap": 25,
             "route_scale": \(routeScale), "final_logit_softcapping": 30}
            """.utf8))
}

/// Whether `a` and `b` hold the same bits.
private func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
    guard a.dtype == b.dtype, a.shape == b.shape else { return false }
    let width: DType =
        switch a.dtype.size {
        case 1: .uint8
        case 2: .uint16
        case 4: .uint32
        default: .uint64
        }
    return arrayEqual(a.view(dtype: width), b.view(dtype: width)).item(Bool.self)
}

/// Inkling 2's Metal kernels against the reference ops they replace.
@Suite(.serialized)
struct Inkling2KernelTests {
    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    @Test("Depth attention matches the reference", arguments: [(1, 1), (3, 1), (4, 3), (2, 4)])
    func depthAttention(blocks: Int, queries: Int) throws {
        MLXRandom.seed(7)
        let D = 2304
        let blockStates = inkling2UnitRMS(MLXRandom.normal([blocks, 2, 5, D]))
        let partial = inkling2UnitRMS(MLXRandom.normal([2, 5, D]))
        let query = MLXRandom.normal([queries, D]) * 0.05
        let kernel = inkling2DepthAttentionKernel(
            blocks: blockStates, partial: partial, query: query, scale: pow(Float(D), -0.5))
        let reference = Device.withDefaultDevice(.cpu) {
            inkling2DepthAttention(blocks: blockStates, partial: partial, query: query)
        }
        #expect(kernel.shape == [2, 5, queries, D])
        #expect(maxDifference(kernel, reference) < 1e-4)
    }

    /// Prefill attention of `L` queries at the end of `S` keys, against the reference path.
    @Test(
        "Relative attention matches the reference",
        arguments: [(37, 37, 0, 0), (40, 100, 16, 0), (9, 60, 0, 0), (33, 45, 8, 5)])
    func relativeAttention(L: Int, S: Int, window: Int, padding: Int) throws {
        MLXRandom.seed(11)
        let (B, Hq, Hkv, D, R) = (2, 8, 2, 128, 24)
        let args = try textConfiguration(Hq: Hq, Hkv: Hkv, D: D, R: R, window: window)
        let attention = Inkling2Attention(args, sliding: window > 0)
        func clipped(_ shape: [Int]) -> MLXArray {
            let x = MLXRandom.normal(shape)
            return (x / sqrt((x * x).sum(axis: -1, keepDims: true)) * 3).asType(.bfloat16)
        }
        let queries = clipped([B, Hq, L, D])
        let keys = clipped([B, Hkv, S, D])
        let values = inkling2UnitRMS(MLXRandom.normal([B, Hkv, S, D])).asType(.bfloat16)
        let bias = (MLXRandom.normal([B, L, Hq, R]) * 0.5).asType(.bfloat16)
        let sinks = (MLXRandom.normal([B, L, Hq]) * 0.5).asType(.bfloat16)
        // Row 1 starts after `padding` keys that hold no position.
        let lastPosition = MLXArray([Float(S - 1), Float(S - 1 - padding)]).reshaped(B, 1)
        let queryPositions = lastPosition - Float(L - 1) + MLXArray(0 ..< L).asType(.float32)
        var stored = lastPosition - Float(S - 1) + MLXArray(0 ..< S).asType(.float32) + 1
        stored = MLX.maximum(stored, MLXArray(Float(0)))

        let kernel = inkling2RelativeAttentionKernel(
            queries: queries, keys: keys, values: values, positionBias: bias, sinks: sinks,
            keyStart: MLXArray([Int32(0), Int32(padding)]), scale: attention.scale,
            window: window)
        let reference = Device.withDefaultDevice(.cpu) {
            attention.attention(
                queries: queries, keys: keys, values: values, positionBias: bias, sinks: sinks,
                queryPositions: queryPositions, storedKeyPositions: stored, forceReference: true)
        }
        #expect(kernel.shape == [B, L, Hq, D])
        // The kernel holds q, k, v and the probabilities in half precision.
        #expect(maxDifference(kernel, reference) < 2e-2)
    }

    /// `L` queries over keys in ring order, as an `Inkling2RingCache` holds them: each
    /// position at its slot, stale keys ahead of the queries, two empty slots and keys past
    /// the window, then the zero slot, against the reference path, which needs no zero slot.
    @Test("Ring attention matches the reference", arguments: [1, 2, 5, 8, 9])
    func ringAttention(L: Int) throws {
        MLXRandom.seed(13)
        let (Hq, Hkv, D, R, window) = (8, 2, 128, 24, 16)
        let capacity = window + 9
        let args = try textConfiguration(Hq: Hq, Hkv: Hkv, D: D, R: R, window: window)
        let attention = Inkling2Attention(args, sliding: true)
        attention.train(false)
        func clipped(_ shape: [Int]) -> MLXArray {
            let x = MLXRandom.normal(shape)
            return (x / sqrt((x * x).sum(axis: -1, keepDims: true)) * 3).asType(.bfloat16)
        }
        let zeroSlot = MLXArray.zeros([1, Hkv, 1, D], dtype: .bfloat16)
        let queries = clipped([1, Hq, L, D])
        let keys = concatenated([clipped([1, Hkv, capacity, D]), zeroSlot], axis: 2)
        let values = concatenated(
            [
                inkling2UnitRMS(MLXRandom.normal([1, Hkv, capacity, D])).asType(.bfloat16),
                zeroSlot,
            ],
            axis: 2)
        let bias = (MLXRandom.normal([1, L, Hq, R]) * 0.5).asType(.bfloat16)
        let sinks = (MLXRandom.normal([1, L, Hq]) * 0.5).asType(.bfloat16)
        // Queries at 40 ..< 40 + L; the ring was last written three positions past them.
        let queryPositions = (MLXArray(0 ..< L).asType(.float32) + 40).reshaped(1, L)
        var stored = [Float](repeating: 0, count: capacity + 1)
        let newest = 40 + L - 1 + 3
        for position in (newest - capacity + 1) ... newest {
            stored[position % capacity] = Float(position + 1)
        }
        stored[(newest - 4) % capacity] = 0
        stored[(newest - 11) % capacity] = 0
        let storedKeyPositions = MLXArray(stored).reshaped(1, -1)

        let ring = attention.ringAttention(
            queries: queries, keys: keys, values: values, positionBias: bias, sinks: sinks,
            queryPositions: queryPositions, storedKeyPositions: storedKeyPositions)
        let reference = Device.withDefaultDevice(.cpu) {
            attention.attention(
                queries: queries, keys: keys, values: values, positionBias: bias, sinks: sinks,
                queryPositions: queryPositions, storedKeyPositions: storedKeyPositions,
                keyOrder: .other, forceReference: true)
        }
        #expect(ring.shape == [1, L, Hq, D])
        #expect(maxDifference(ring, reference) < 2e-2)
        // Single-token dispatch uses separate sinks; verification uses the ring's zero slot.
        let dispatched = attention.attention(
            queries: queries, keys: keys, values: values, positionBias: bias, sinks: sinks,
            queryPositions: queryPositions, storedKeyPositions: storedKeyPositions,
            keyOrder: .ring)
        #expect(dispatched.shape == ring.shape)
        #expect(maxDifference(dispatched, reference) < 2e-2)
        if L > 1 {
            #expect(sameBits(dispatched, ring))
        }
    }

    /// A small bfloat16 Inkling 2 Mini whose looped layers complete depth blocks, with the
    /// router, depth queries and experts in float32 as the checkpoints keep them.
    private func bfloat16Model(experts: Int = 2, topK: Int = 2) throws -> Inkling2Model {
        let model = Inkling2Model(
            try JSONDecoder().decode(
                Inkling2Configuration.self,
                from: Data(
                    """
                    {"model_type": "inkling2_loop", "text_config": {
                        "hidden_size": 256, "num_hidden_layers": 8, "vocab_size": 128,
                        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
                        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
                        "swa_head_dim": 64, "sliding_window_size": 16,
                        "local_layer_ids": [0, 1, 2, 3, 4, 6], "d_rel": 8, "rel_extent": 32,
                        "log_scaling_n_floor": 16, "log_scaling_alpha": 0.1,
                        "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 3.0,
                        "rel_l2_clip_threshold": 2.0, "sconv_kernel_size": 4,
                        "n_layers_per_attn_res_block": 3, "n_routed_experts": \(experts),
                        "num_experts_per_tok": \(topK), "intermediate_size": 128,
                        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 2.0,
                        "final_logit_softcapping": 30.0,
                        "loop_config": {"core_start": 3, "core_end": 6, "num_passes": 3,
                            "gate_rank": 8}}}
                    """.utf8)))
        let weights = model.parameters().flattened().map { name, value -> (String, MLXArray) in
            if name.hasSuffix("norm.weight") || name.hasSuffix("l2_clip.scale") {
                return (name, (1 + 0.1 * MLXRandom.normal(value.shape)).asType(.bfloat16))
            }
            let fanIn = value.ndim > 1 ? value.dim(-1) : 16
            let random = MLXRandom.normal(value.shape) * pow(Float(fanIn), -0.5)
            // The router and the depth queries stay float32, as in the checkpoints, and so do
            // the experts: the CPU's gathered matmul takes float32 only.
            let keepsFloat32 =
                name.contains("mlp.gate.") || name.contains(".mlp.experts.")
                || name.hasSuffix(".query")
            return (name, keepsFloat32 ? random : random.asType(.bfloat16))
        }
        model.update(parameters: ModuleParameters.unflattened(weights))
        eval(model)
        return model
    }

    @Test("Decode buffer tuning skips other Inkling geometries")
    func miniDecodeBuffers() throws {
        let model = try bfloat16Model()
        model.train(false)
        #expect(model.decodeBufferOperations == nil)
        var params = GenerateParameters(maxTokens: 2, temperature: 0)
        params.useModelDecodeCommandBuffers = true
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(1), 2])), model: model, parameters: params)
        #expect(iterator.decodeBufferOperations == nil)
    }

    @Test("A bfloat16 model prefills through the kernels as through the reference path")
    func modelPrefill() throws {
        // Tests in other suites draw from the shared random state at the same time.
        let (model, tokens) = try withRandomState(MLXRandom.RandomState(seed: 0)) {
            (try bfloat16Model(), MLXRandom.randInt(Int32(0) ..< 120, [2, 48]))
        }

        func prefill() throws -> [MLXArray] {
            let cache = try model.newCache(parameters: nil)
            let chunked = [
                model(tokens[0..., ..<20], cache: cache), model(tokens[0..., 20...], cache: cache),
            ]
            return [model(tokens, cache: nil), concatenated(chunked, axis: 1)]
        }
        let kernels = try prefill()
        let reference = try Device.withDefaultDevice(.cpu) { try prefill() }
        for (kernel, expected) in zip(kernels, reference) {
            // bfloat16 activations through eight layers and a loop, on two devices. With the
            // kernels off the GPU and CPU already differ by about 0.18 here. Every token takes
            // both experts, so no near tie in routing can flip and amplify the difference.
            #expect(maxDifference(kernel, expected) < 0.3)
        }
    }

    @Test(
        "The short convolution kernel matches its ops",
        arguments: [(1, true), (1, false), (2, true), (5, true), (33, false), (33, true)])
    func shortConvolution(length: Int, hasState: Bool) throws {
        MLXRandom.seed(3)
        for (channels, dtype) in [(1024, DType.bfloat16), (2304, .bfloat16), (64, .float32)] {
            let convolution = Inkling2ShortConvolution(dimensions: channels, kernelSize: 4)
            // A new module starts in training, which skips the kernels; loading ends it.
            convolution.train(false)
            convolution.conv1d.update(
                parameters: ModuleParameters.unflattened([
                    "weight": (MLXRandom.normal([channels, 4, 1]) * 0.5).asType(dtype)
                ]))
            let x = MLXRandom.normal([2, length, channels]).asType(dtype)
            let state = hasState ? MLXRandom.normal([2, 3, channels]) : nil
            let (out, next) = convolution(x, state: state, mask: nil)
            let (expected, expectedNext) = convolution(
                x, state: state, mask: nil, forceReference: true)
            #expect(sameBits(out, expected))
            #expect(sameBits(next, expectedNext))
        }
    }

    /// Keys at random positions, some empty (0) and some ahead of the query, as a wrapped
    /// rotating cache holds them.
    @Test(
        "The decode mask kernel matches its ops",
        arguments: [(0, 40, 24), (16, 40, 24), (16, 10, 32), (0, 300, 64)])
    func decodeMask(window: Int, keys: Int, extent: Int) throws {
        MLXRandom.seed(5)
        let args = try textConfiguration(R: extent, window: window)
        let attention = Inkling2Attention(args, sliding: window > 0)
        attention.train(false)
        let query = Float(keys + 7)
        let bias = MLXRandom.normal([1, 1, 8, extent]).asType(.bfloat16)
        let stored = MLXRandom.randInt(0 ..< Int32(query + 4), [1, keys]).asType(.float32)
        let positions = MLXArray([query]).reshaped(1, 1)
        let mask = attention.decodeMask(
            positionBias: bias, queryPositions: positions, storedKeyPositions: stored)
        let expected = attention.decodeMask(
            positionBias: bias, queryPositions: positions, storedKeyPositions: stored,
            forceReference: true)
        #expect(sameBits(mask, expected))
    }

    @Test(
        "Verification projections match independent matrix-vector products", arguments: [2, 3, 4])
    func verifyProjection(width: Int) {
        MLXRandom.seed(140)
        for layer: Linear in [
            Linear(2304, 128, bias: false), Linear(64, 2304, bias: false),
            Linear(128, 32, bias: true), QuantizedLinear(2304, 128, bias: false, bits: 8),
        ] {
            layer.train(false)
            let x = MLXRandom.normal([1, width, layer.shape.1])
            let result = decodeOrderProjection(layer, x, decodeOrder: true)
            let expected = concatenated(
                (0 ..< width).map { i in layer(x[0..., i ..< (i + 1), 0...]) }, axis: 1)
            #expect(sameBits(result, expected))
            #expect(sameBits(decodeOrderProjection(layer, x, decodeOrder: false), layer(x)))
        }
    }

    @Test(
        "Verification uses the decode reduction and each query's own sink",
        arguments: [
            (2, 40, false), (3, 513, false), (4, 516, false), (4, 1025, false),
            (4, 1029, true), (4, 2048, false),
        ])
    func verifiedAttention(width: Int, keys count: Int, ring: Bool) throws {
        MLXRandom.seed(143)
        let args = try textConfiguration(Hq: 6, Hkv: 2, D: 128, R: 16, window: ring ? 1024 : 0)
        let attention = Inkling2Attention(args, sliding: ring)
        attention.train(false)
        func values(_ shape: [Int]) -> MLXArray {
            MLXRandom.normal(shape).asType(.bfloat16)
        }
        let q = values([1, 6, width, 128])
        let k = values([1, 2, count, 128])
        let v = values([1, 2, count, 128])
        let bias = values([1, width, 6, 16])
        let sinks = values([1, width, 6])
        let last = ring ? 2 * count : count
        let positions = MLXArray(((last - width) ..< last).map(Float.init)).reshaped(1, width)
        var slots = ((last - count + 1) ... last).map(Float.init)
        if ring { slots = Array(slots.suffix(9)) + Array(slots.dropLast(9)) }
        let stored = MLXArray(slots).reshaped(1, count)
        let verified = attention.verifyAttention(
            queries: q, keys: k, values: v, positionBias: bias, sinks: sinks,
            queryPositions: positions, storedKeyPositions: stored,
            keyOrder: ring ? .ring : .temporal)
        for i in 0 ..< width {
            let row = i ..< (i + 1)
            let n = ring ? count : count - width + i + 1
            let single = attention.attention(
                queries: q[0..., 0..., row], keys: k[0..., 0..., ..<n], values: v[0..., 0..., ..<n],
                positionBias: bias[0..., row], sinks: sinks[0..., row],
                queryPositions: positions[0..., row],
                storedKeyPositions: stored[0..., ..<n], keyOrder: ring ? .ring : .temporal)
            #expect(sameBits(verified[0..., row], single))
        }
    }

    @Test(
        "Rewindable verification matches one-token attention across a sliding window",
        arguments: [(1022, 4), (1024, 3), (2047, 1), (2081, 4)])
    func rotatingVerification(prompt: Int, width: Int) throws {
        MLXRandom.seed(714)
        let window = 1024
        let args = try textConfiguration(Hq: 6, Hkv: 2, D: 128, R: 16, window: window)
        let attention = Inkling2Attention(args, sliding: true)
        attention.train(false)
        func values(_ shape: [Int]) -> MLXArray {
            MLXRandom.normal(shape).asType(.bfloat16)
        }
        let count = prompt + width
        let q = values([1, 6, width, 128])
        let k = values([1, 2, count, 128])
        let v = values([1, 2, count, 128])
        let bias = values([1, width, 6, 16])
        let sinks = values([1, width, 6])
        let positions = MLXArray((1 ... count).map(Float.init)).reshaped(1, 1, count, 1)
        let query = positions.reshaped(1, count)[0..., prompt...] - 1
        let ring = Inkling2RingCache(window: window, reserve: 3)
        let indices = Inkling2RingCache(window: window, reserve: 3)
        let ordinary = RotatingKVCache(maxSize: window)
        let ordinaryIndices = RotatingKVCache(maxSize: window)
        for cache: KVCache in [ring, ordinary] {
            _ = cache.update(keys: k[0..., 0..., ..<prompt], values: v[0..., 0..., ..<prompt])
        }
        for cache: KVCache in [indices, ordinaryIndices] {
            let prior = positions[0..., 0..., ..<prompt]
            _ = cache.update(keys: prior, values: prior)
        }
        let (keys, storedValues) = ring.update(
            keys: k[0..., 0..., prompt...], values: v[0..., 0..., prompt...])
        let current = positions[0..., 0..., prompt...]
        let (stored, _) = indices.update(keys: current, values: current)
        let verified = attention.verifyAttention(
            queries: q, keys: keys, values: storedValues, positionBias: bias, sinks: sinks,
            queryPositions: query, storedKeyPositions: stored.reshaped(1, -1),
            keyOrder: ring.returnedRing(writing: width) ? .ring : .temporal, ring: ring)
        for i in 0 ..< width {
            let row = i ..< (i + 1)
            let step = (prompt + i) ..< (prompt + i + 1)
            let (key, value) = ordinary.update(
                keys: k[0..., 0..., step], values: v[0..., 0..., step])
            let position = positions[0..., 0..., step]
            let (history, _) = ordinaryIndices.update(keys: position, values: position)
            let single = attention.attention(
                queries: q[0..., 0..., row], keys: key, values: value,
                positionBias: bias[0..., row], sinks: sinks[0..., row],
                queryPositions: query[0..., row], storedKeyPositions: history.reshaped(1, -1))
            #expect(sameBits(verified[0..., row], single))
        }
    }

    @Test("Packed decode windows agree with a gather after a wrap and a rejected suffix")
    func decodeWindows() {
        MLXRandom.seed(219)
        let ring = Inkling2RingCache(window: 1024, reserve: 3)
        let positions = Inkling2RingCache(window: 1024, reserve: 3)
        func append(_ count: Int) -> (MLXArray, MLXArray, MLXArray) {
            let shape = [1, 8, count, 128]
            let (k, v) = ring.update(
                keys: MLXRandom.normal(shape).asType(.bfloat16),
                values: MLXRandom.normal(shape).asType(.bfloat16))
            let offset = positions.offset
            let p = MLXArray(((offset + 1) ... (offset + count)).map(Float.init))
                .reshaped(1, 1, count, 1)
            return (k, v, positions.update(keys: p, values: p).0.reshaped(1, -1))
        }
        // Start two rows short, so the first full windows use a slice of the
        // backing arrays. A second long write resets the rotation at a new offset.
        _ = append(1022)
        for (count, reject) in [(4, 1), (3, 2), (2, 0), (1, 0), (1027, 0), (4, 3), (4, 0)] {
            let (keys, values, stored) = append(count)
            if count > 4 { continue }
            let rows = min(count, ring.offset - ring.window + 1)
            let actual = ring.decodeWindows(
                keys: keys, values: values, positions: stored, count: rows)
            let slots = ring.decodeSlots(count: rows)
            for r in 0 ..< rows {
                #expect(sameBits(actual.keys[r], keys.take(slots[r], axis: 2)[0]))
                #expect(sameBits(actual.values[r], values.take(slots[r], axis: 2)[0]))
                #expect(sameBits(actual.positions[r], stored.take(slots[r], axis: 1)[0]))
            }
            #expect(ring.trim(reject) == reject)
            #expect(positions.trim(reject) == reject)
        }
    }

    @Test("Ordered fused attention gates preserve single-row vocabulary logits")
    func orderedGateLogits() throws {
        try withRandomState(MLXRandom.RandomState(seed: 11)) {
            // Match Inkling 2 Mini's gate dimensions and affine 8-bit weights.
            let config = try textConfiguration(hiddenSize: 2304, Hq: 24, window: 128)
            let attention = Inkling2Attention(config, sliding: true)
            attention.apply { $0.asType(.bfloat16) }
            quantize(model: attention, groupSize: 64, bits: 8) { path, _ in path == "gate_proj" }
            attention.train(false)
            try #require(attention.gateProjection is QuantizedLinear)
            let head = Linear(config.hiddenSize, config.vocabularySize, bias: false)
            head.apply { $0.asType(.bfloat16) }

            // Hold the attention result fixed to isolate the gate's reduction order.
            let input = MLXRandom.normal([8, 1, config.hiddenSize], key: MLXRandom.key(212)).asType(
                .bfloat16)
            let attended = MLXRandom.normal(
                [8, 1, attention.heads, attention.headDim], key: MLXRandom.key(25)
            ).asType(.bfloat16)

            func logits(_ rows: Range<Int>) throws -> MLXArray {
                let x = input[rows]
                let state = MLXArray.zeros(
                    [rows.count, config.convKernelSize - 1, attention.kvHeads * attention.headDim],
                    dtype: .float32)
                let ordered = rows.count > 1
                let fused = try #require(
                    attention.fusedDecodePrologue(
                        query: x, key: x, value: x, states: (state, state), mask: nil,
                        lengths: nil, orderRows: ordered))
                let hidden = attention.output(
                    attended[rows], gate: fused.gate, decodeOrder: ordered)
                return inkling2Logits(
                    hidden, lmHead: head, configuration: config, decodeOrder: ordered)
            }
            let solo = try concatenated((0 ..< 8).map { try logits($0 ..< $0 + 1) })
            for width in [2, 8] {
                let batch = try logits(0 ..< width)
                let expected = solo[0 ..< width]
                let maximum = maxDifference(batch, expected)
                #expect(sameBits(batch, expected), "Width \(width), max difference \(maximum)")
            }
        }
    }

    @Test("Repeatable SDPA drops padding after a longer row leaves", arguments: [false, true])
    func compactSurvivor(wrapped: Bool) throws {
        let window = 128
        let width = wrapped ? window : 91
        let live = 39
        let attention = Inkling2Attention(try textConfiguration(window: window), sliding: true)
        attention.train(false)
        let padding = [width - live, 0]
        let global = BatchKVCache(leftPadding: padding)
        let ring = BatchRotatingKVCache(maxSize: window, leftPadding: padding)
        let positions = BatchRotatingKVCache(maxSize: window, leftPadding: padding)
        let keys = MLXRandom.normal([2, 2, width + 1, 128]).asType(.bfloat16)
        let values = MLXRandom.normal(keys.shape).asType(.bfloat16)
        let stored = MLXArray(
            padding.flatMap { pad in (1 ... width).map { Float(max(0, $0 - pad)) } }
        ).reshaped(2, 1, width, 1)
        _ = global.update(keys: stored, values: stored)
        _ = positions.update(keys: stored, values: stored)
        _ = ring.update(
            keys: keys[.ellipsis, ..<width, 0...], values: values[.ellipsis, ..<width, 0...])
        let keep = MLXArray([Int32(0)])
        global.filter(batchIndices: keep)
        ring.filter(batchIndices: keep)
        positions.filter(batchIndices: keep)
        let inputs = MLXArray.zeros([1, 1, 64])
        let ordinary = RepeatableDecode.$isOn.withValue(false) {
            Inkling2DecodeRows(embeddings: inputs, cache: [global, ring])
        }
        #expect(ordinary == nil)
        let rows = try #require(
            RepeatableDecode.$isOn.withValue(true) {
                Inkling2DecodeRows(embeddings: inputs, cache: [global, ring])
            })
        let (k, v) = ring.update(
            keys: keys[0 ..< 1, 0..., width..., 0...], values: values[0 ..< 1, 0..., width..., 0...]
        )
        let position = MLXArray([Float(live)]).reshaped(1, 1)
        let updated = Inkling2Attention.storePositions(
            (position + 1).reshaped(1, 1, 1, 1), in: positions
        ).reshaped(1, -1)
        let query = MLXRandom.normal([1, 8, 1, 128]).asType(.bfloat16)
        let bias = MLXRandom.normal([1, 1, 8, window]).asType(.bfloat16)
        let sinks = MLXRandom.normal([1, 1, 8]).asType(.bfloat16)
        #expect(rows.needsCompactAttention(width: k.dim(2), cache: ring))
        let result = rows.attend(
            attention, cache: ring, queries: query, keys: k, values: v, positionBias: bias,
            sinks: sinks, positions: position, stored: updated)
        let solo = attention.decodeAttention(
            queries: query, keys: keys[0 ..< 1, 0..., (width - live)..., 0...],
            values: values[0 ..< 1, 0..., (width - live)..., 0...],
            positionBias: bias, sinks: sinks, queryPositions: position,
            storedKeyPositions: MLXArray((1 ... live + 1).map(Float.init)).reshaped(1, -1))
        #expect(sameBits(result, solo))
    }

    /// Three rows with keys at random positions, some empty (0), as batched caches hold
    /// them. 2048 keys take MLX's two-pass attention.
    @Test(
        "Batched decode attention gives each row its solo bits",
        arguments: [(0, 40), (16, 40), (0, 300), (16, 2048), (0, 2048)])
    func batchedDecodeAttention(window: Int, keys S: Int) throws {
        MLXRandom.seed(13)
        let (B, Hq, Hkv, D, R) = (3, 8, 2, 128, 24)
        let args = try textConfiguration(Hq: Hq, Hkv: Hkv, D: D, R: R, window: window)
        let attention = Inkling2Attention(args, sliding: window > 0)
        attention.train(false)
        func clipped(_ shape: [Int]) -> MLXArray {
            let x = MLXRandom.normal(shape)
            return (x / sqrt((x * x).sum(axis: -1, keepDims: true)) * 3).asType(.bfloat16)
        }
        let queries = clipped([B, Hq, 1, D])
        let keys = clipped([B, Hkv, S, D])
        let values = inkling2UnitRMS(MLXRandom.normal([B, Hkv, S, D])).asType(.bfloat16)
        let bias = (MLXRandom.normal([B, 1, Hq, R]) * 0.5).asType(.bfloat16)
        let sinks = (MLXRandom.normal([B, 1, Hq]) * 0.5).asType(.bfloat16)
        let positions = MLXArray([Float(S + 3), Float(S - 1), Float(S / 2)]).reshaped(B, 1)
        let stored = MLXRandom.randInt(0 ..< Int32(S + 4), [B, S]).asType(.float32)
        func attend(_ rows: Range<Int>, forceReference: Bool = false) -> MLXArray {
            attention.attention(
                queries: queries[rows], keys: keys[rows], values: values[rows],
                positionBias: bias[rows], sinks: sinks[rows], queryPositions: positions[rows],
                storedKeyPositions: stored[rows], forceReference: forceReference)
        }

        let mask = attention.decodeMask(
            positionBias: bias, queryPositions: positions, storedKeyPositions: stored)
        let expectedMask = attention.decodeMask(
            positionBias: bias, queryPositions: positions, storedKeyPositions: stored,
            forceReference: true)
        #expect(sameBits(mask, expectedMask))

        let batched = attend(0 ..< B)
        #expect(batched.shape == [B, 1, Hq, D])
        for row in 0 ..< B {
            #expect(sameBits(batched[row ..< row + 1], attend(row ..< row + 1)))
        }
        let reference = Device.withDefaultDevice(.cpu) { attend(0 ..< B, forceReference: true) }
        #expect(maxDifference(batched, reference) < 2e-2)
    }

    @Test(
        "The router kernel matches the fused router it replaces",
        arguments: [(128, 8), (16, 4), (2, 2)])
    func router(experts: Int, topK: Int) throws {
        MLXRandom.seed(9)
        let router = Inkling2Router(
            try textConfiguration(experts: experts, topK: topK, routeScale: 2.5))
        router.train(false)
        // Each expert's twin ties it, so the order of equal scores is checked too.
        func twins(_ x: MLXArray) -> MLXArray {
            concatenated([x[..<(experts / 2)], x[..<(experts / 2)]], axis: 0)
        }
        router.update(
            parameters: ModuleParameters.unflattened([
                "weight": twins(MLXRandom.normal([experts, 64]) * 0.2),
                "e_score_correction_bias": twins(MLXRandom.normal([experts]) * 0.01),
            ]))
        for _ in 0 ..< 16 {
            let x = MLXRandom.normal([1, 1, 64]).asType(.bfloat16)
            let (indices, weights) = router(x)
            let (expectedIndices, expectedWeights) = router(x, forceReference: true)
            #expect(sameBits(indices, expectedIndices))
            #expect(sameBits(weights, expectedWeights))
        }
    }

    @Test(
        "The expert combine kernel matches its ops",
        arguments: [[1, 1, 8, 2304], [2, 3, 8, 64], [1, 5, 2, 128]])
    func expertCombine(shape: [Int]) throws {
        MLXRandom.seed(13)
        let moe = Inkling2SparseMoE(try textConfiguration())
        moe.train(false)
        let outputs = MLXRandom.normal(shape).asType(.bfloat16)
        let weights = MLXRandom.uniform(0 ..< 2, Array(shape.dropLast()))
        for dtype in [DType.bfloat16, .float32] {
            #expect(
                sameBits(
                    moe.combine(outputs, weights: weights, dtype: dtype),
                    moe.combine(outputs, weights: weights, dtype: dtype, forceReference: true)))
        }
    }

    /// Rows of 16 and 64 values are summed in order; longer rows in runs of four per lane.
    @Test(
        "The L2 clip kernel matches its ops",
        arguments: [(24, 16), (24, 64), (8, 128), (24, 128), (3, 200)])
    func l2Clip(heads: Int, dimensions: Int) throws {
        MLXRandom.seed(19)
        let x = (MLXRandom.normal([1, 1, heads, dimensions]) * 3).asType(.bfloat16)
        let scale = (1 + 0.1 * MLXRandom.normal([heads, dimensions])).asType(.bfloat16)
        // A low threshold clips some rows and leaves others.
        let threshold = Float(dimensions).squareRoot() * 3
        #expect(inkling2L2ClipKernelTakes(x))
        for scale in [scale, nil] {
            #expect(
                sameBits(
                    inkling2L2Clip(x, scale: scale, threshold: threshold),
                    inkling2L2Clip(x, scale: scale, threshold: threshold, useKernel: false)))
        }
    }

    /// Hundreds of rows, since a rounding difference in one row's norm can be rare.
    @Test("Norms without a ones weight, and with the weight after, give MLX's bits")
    func rmsNorm() throws {
        MLXRandom.seed(17)
        for dimensions in [16, 128, 2304] {
            let x = MLXRandom.normal([1, 512, dimensions]) * 3
            #expect(
                sameBits(
                    inkling2UnitRMS(x),
                    MLXFast.rmsNorm(x, weight: MLXArray.ones([dimensions]), eps: 1e-6)))
            for (weightType, dtype) in [
                (DType.bfloat16, DType.bfloat16), (.bfloat16, .float32), (.float32, .bfloat16),
            ] {
                let norm = RMSNorm(dimensions: dimensions, eps: 1e-6)
                norm.update(
                    parameters: ModuleParameters.unflattened([
                        "weight": (1 + 0.1 * MLXRandom.normal([dimensions])).asType(weightType)
                    ]))
                #expect(sameBits(inkling2Normed(norm, x, dtype: dtype), norm(x).asType(dtype)))
            }
        }
    }

    /// Prepared lengths give every decode step a mask, which sends it down the general
    /// path. One token per row is valid, so the mask hides nothing.
    @Test("Compiled decode steps give the general path's bits", arguments: [1, 2])
    func compiledDecode(batch: Int) throws {
        MLXRandom.seed(0)
        let model = try bfloat16Model(experts: 8, topK: 2)
        model.train(false)
        let tokens = MLXRandom.randInt(Int32(0) ..< 120, [batch, 60])
        func decode(general: Bool) throws -> [MLXArray] {
            let cache = try model.newCache(parameters: nil)
            var logits = [model(tokens[0..., ..<20], cache: cache)]
            for step in 20 ..< 60 {
                if general {
                    for case let convolution as ArraysCache in cache {
                        convolution.prepare(lengths: Array(repeating: 1, count: batch))
                    }
                }
                logits.append(model(tokens[0..., step ..< step + 1], cache: cache))
                eval(logits.last!)
            }
            return logits
        }
        let compiled = try decode(general: false)
        let general = try decode(general: true)
        for (a, b) in zip(compiled, general) {
            #expect(sameBits(a, b))
        }
    }

    /// A rewind window sends a few tokens of one row through the compiled traces, as a
    /// speculative round's verify does. The same attention caches with plain convolution
    /// states send them down the general path.
    @Test("Compiled verify passes give the general path's bits")
    func compiledVerify() throws {
        MLXRandom.seed(0)
        let model = try bfloat16Model(experts: 8, topK: 2)
        model.train(false)
        let tokens = MLXRandom.randInt(Int32(0) ..< 120, [1, 96])
        var parameters = GenerateParameters(temperature: 0)
        parameters.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 16))
        let rewindable = try model.newCache(parameters: parameters)
        #expect(rewindable[2] is Inkling2ConvolutionCache)
        let reference = try model.newCache(parameters: parameters)
        let plain = stride(from: 0, to: reference.count, by: 6).flatMap {
            [reference[$0], reference[$0 + 1], ArraysCache(size: 4)]
        }
        // Past the sliding window and the bias extent, through the loop.
        var start = 0
        for length in [20, 2, 9, 1, 3, 16, 5, 8, 1, 7, 4, 6, 9, 5] {
            let chunk = tokens[0..., start ..< start + length]
            let a = model(chunk, cache: rewindable)
            let b = model(chunk, cache: plain)
            eval(a, b)
            #expect(sameBits(a, b), "\(length) tokens at \(start)")
            start += length
        }
        #expect(start == tokens.dim(1))
    }

    @Test("Training takes the reference paths, so gradients flow through attention")
    func trainingGradients() throws {
        MLXRandom.seed(0)
        let model = try bfloat16Model()
        // On the GPU, a bfloat16 prefill would take both kernels, which have no gradient.
        let tokens = MLXRandom.randInt(Int32(0) ..< 120, [2, 24])
        model.train()
        let lossAndGradient = valueAndGrad(model: model) { model, tokens, _ in
            model(tokens, cache: nil).asType(.float32).square().mean()
        }
        let (loss, gradients) = try withError {
            let (loss, gradients) = lossAndGradient(model, tokens, MLXArray(0))
            let flat = gradients.flattened()
            eval([loss] + flat.map(\.1))
            return (loss, flat)
        }
        #expect(loss.item(Float.self).isFinite)
        #expect(gradients.allSatisfy { all(isFinite($0.1)).item(Bool.self) })
        // The depth queries only reach the loss through depth attention.
        let depthQueries = gradients.filter { $0.0.hasSuffix(".query") }
        #expect(!depthQueries.isEmpty)
        #expect(depthQueries.contains { abs($0.1).max().item(Float.self) > 0 })
    }
}
