// Copyright © 2026 PicoMLX
// Sabi-Noema 1.5 LoopRes R=2. Reference: sabicap/sabi-noema-1.5/vllm-loopres.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct NoemaSettings: Decodable, Equatable {
    let loop_start, loop_end, num_loops, max_loops: Int
    let state_policy, mixer_type, loopres_granularity: String
    let loopres_include_prelude, loopres_exit_attn: Bool
    let loopres_window, loopres_query_rank, loopres_num_heads, lora_rank: Int

    func validate(_ text: Qwen35TextConfiguration) throws {
        guard num_loops == 2, max_loops == 3, state_policy == "A_FULL", lora_rank == 0,
            mixer_type == "loopres", loopres_granularity == "superblock",
            loopres_include_prelude, loopres_exit_attn, loopres_window == 2,
            loop_start == 16, loop_end == 48, text.hiddenLayers == 64,
            loopres_num_heads == 8, loopres_query_rank == 128,
            text.hiddenSize > 0, text.hiddenSize.isMultiple(of: 8), text.numExperts == 0,
            text.mtpNumHiddenLayers == 0, !text.tieWordEmbeddings,
            text.resolvedLayerTypes.enumerated().allSatisfy({
                $0.element == ($0.offset % 4 == 3 ? "full_attention" : "linear_attention")
            })
        else {
            throw ModelFactoryError.invalidConfiguration("Unsupported Sabi-Noema LoopRes layout")
        }
    }
}

private struct NoemaEnvelope: Decodable {
    struct Nested: Decodable { let loopres_config: NoemaSettings? }
    let text_config: Nested?
    let loopres_config: NoemaSettings?
}

func makeQwenOrNoema(_ data: Data) throws -> any LanguageModel {
    let decoder = JSONDecoder.json5()
    let config = try decoder.decode(Qwen35Configuration.self, from: data)
    let envelope = try decoder.decode(NoemaEnvelope.self, from: data)
    let nested = envelope.text_config?.loopres_config
    guard let settings = envelope.loopres_config ?? nested else { return Qwen35Model(config) }
    if let nested, nested != settings {
        throw ModelFactoryError.invalidConfiguration("Conflicting LoopRes configurations")
    }
    try settings.validate(config.textConfig)
    return SabiNoemaModel(config.textConfig)
}

final class NoemaRouter: Module {
    let width: Int
    let epsilon: Float
    @ParameterInfo(key: "norm_key") var normKey: MLXArray
    @ParameterInfo(key: "norm_query") var normQuery: MLXArray
    @ParameterInfo(key: "k_loop") var keys: MLXArray
    @ParameterInfo(key: "w_pseudo") var pseudo: MLXArray
    @ParameterInfo(key: "rel_bias") var bias: MLXArray
    @ParameterInfo(key: "A_q") var down: MLXArray
    @ParameterInfo(key: "B_q") var up: MLXArray

    init(width: Int, epsilon: Float) {
        self.width = width
        self.epsilon = epsilon
        _normKey.wrappedValue = .zeros([width])
        _normQuery.wrappedValue = .zeros([width])
        _keys.wrappedValue = .zeros([25, width])
        _pseudo.wrappedValue = .zeros([2, 9, width])
        _bias.wrappedValue = .zeros([9, 8, 25])
        _down.wrappedValue = .zeros([9, 128, width])
        _up.wrappedValue = .zeros([9, width, 128])
    }

    func normalized(_ value: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(value.asType(.float32), weight: 1 + normKey, eps: epsilon)
    }

    // Values are ordered by depth. Bias slots encode pass lag, so their
    // order is prelude, previous-pass blocks, then current-pass blocks.
    func route(_ values: [MLXArray], _ normalized: [MLXArray], site: Int) -> MLXArray {
        let current = values[8 + site]
        let d = width / 8
        let query = MLXFast.rmsNorm(current.asType(.float32), weight: 1 + normQuery, eps: epsilon)
        let low = silu(matmul(query, down[site].T))
        let q = (matmul(low, up[site].T) + pseudo[0, site]).reshaped(-1, 8, d)
        let relative = [0] + Array(9 ... 16) + (0 ..< site).map { $0 + 1 }
        let count = values.count
        let keyBank = stacked(normalized, axis: 0).reshaped(count, -1, 8, d)
        let allKeys = keyBank + keys[..<count].reshaped(count, 1, 8, d)
        let scores = (q * allKeys).sum(axis: -1).transposed(1, 2, 0) * (1 / sqrt(Float(d)))
        let adjustment = take(bias[site], MLXArray(relative), axis: 1)
        let weights = softmax(scores + adjustment, axis: -1).transposed(2, 0, 1)
        let bank = stacked(values, axis: 0).asType(.float32).reshaped(count, -1, 8, d)
        let mixed = (weights[.ellipsis, .newAxis] * bank).sum(axis: 0)
        return mixed.reshaped(current.shape).asType(current.dtype)
    }
}

/// LoopRes decoder for the MLX conversion that embeds the 23 FP32 router tensors.
public final class SabiNoemaModel: Module, LLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "language_model") var languageModel: Qwen35TextModel
    @ModuleInfo var router: NoemaRouter
    public var toolCallFormat: ToolCallFormat? { languageModel.toolCallFormat }
    public var reasoningConfig: ReasoningConfig? { languageModel.reasoningConfig }
    public var vocabularySize: Int { languageModel.vocabularySize }
    public var loraLayers: [Module] { languageModel.model.layers }
    public let kvHeads: [Int]
    static let visits = Array(0 ..< 48) + Array(16 ..< 64)

    private let mediaRoPE: Qwen4ExpMRoPE
    private let verifyLinear = KeyedCompiledTraces<Int, Qwen35DecoderLayer>()
    private let verifyPair = KeyedCompiledTraces<Int, Qwen35DecoderLayer>()

    init(_ config: Qwen35TextConfiguration) {
        mediaRoPE = Qwen4ExpMRoPE(dimensions: 64, base: config.ropeTheta, sections: [11, 11, 10])
        _languageModel.wrappedValue = Qwen35TextModel(config)
        _router.wrappedValue = NoemaRouter(width: config.hiddenSize, epsilon: config.rmsNormEps)
        kvHeads = Array(repeating: config.kvHeads, count: Self.visits.count)
    }

    public func prepare() throws { try languageModel.prepare() }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try Self.visits.map { i -> any KVCache in
            if languageModel.model.layers[i].isLinear { return MambaCache() }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, lastOnly: false).logits
    }

    public func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        .init(logits: forward(input.tokens, cache: cache, lastOnly: true).logits)
    }

    private func forward(
        _ inputs: MLXArray, cache: [KVCache]?, lastOnly: Bool,
        image: TensorParallelImageInput? = nil, captureLayers: [Int] = []
    ) -> (logits: MLXArray, hidden: [MLXArray]) {
        let x = languageModel.model.embedTokens(inputs)
        image?.insert(into: x)
        let media = image?.positions.map { (mediaRoPE, $0[.newAxis]) }
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = createAttentionMask(
            h: x, cache: cache?[3])
        let recurrent = createSSMMask(h: x, cache: cache?[0] as? MambaCache)
        return runVisits(x, captureLayers: captureLayers, lastOnly: lastOnly) { layer, x, visit in
            layer(
                x, attentionMask: layer.isLinear ? .none : mask,
                ssmMask: layer.isLinear ? recurrent : nil, cache: cache?[visit], media: media)
        }
    }

    private func runVisits(
        _ input: MLXArray, captureLayers: [Int], lastOnly: Bool = false, paired: Bool = false,
        step: (Qwen35DecoderLayer, MLXArray, Int) -> MLXArray
    ) -> (logits: MLXArray, hidden: [MLXArray]) {
        let model = languageModel.model
        var x = input
        var bank = [MLXArray]()
        var normalized = [MLXArray]()
        var captured = [Int: MLXArray]()
        for (visit, physical) in Self.visits.enumerated() {
            if visit >= 16 && visit <= 80 && visit.isMultiple(of: 4) {
                bank.append(x)
                normalized.append(router.normalized(x))
                if visit >= 48 {
                    let site = (visit - 48) / 4
                    if paired {
                        // Keep the FP32 routing projections and depth reductions at one row.
                        let rows = (0 ..< 2).map { i in
                            let row = i ..< (i + 1)
                            return router.route(
                                bank.map { $0[0..., row] }, normalized.map { $0[0..., row] },
                                site: site)
                        }
                        x = concatenated(rows, axis: 1)
                    } else {
                        x = router.route(bank, normalized, site: site)
                    }
                }
                // Sabi's vllm-loopres reports layer 47 after the exit router.
                if visit == 80 && captureLayers.contains(47) { captured[47] = x }
            }
            x = step(model.layers[physical], x, visit)
            // The drafter sees physical layers on their final pass only.
            if (visit < 16 || visit >= 48) && physical != 47 && captureLayers.contains(physical) {
                captured[physical] = x
            }
        }
        let head = languageModel.lmHead!
        let hidden = model.norm(x)
        let logits =
            paired
            ? dflash2Projection(head, hidden)
            : head(lastOnly ? quantizedVocabularyProjectionInput(hidden, projection: head) : hidden)
        return (logits, captureLayers.map { captured[$0]! })
    }

    public func prepareCheckpoint(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        var result = source
        let prefix = "language_model.model.loopres."
        let width = router.width
        func require(_ name: String, _ shape: [Int]) throws -> MLXArray {
            guard let array = result.weights.removeValue(forKey: prefix + name),
                array.dtype == .float32, array.shape == shape
            else {
                throw ModelFactoryError.invalidConfiguration("Invalid FP32 LoopRes tensor \(name)")
            }
            return array
        }
        var routing = [String: MLXArray]()
        routing["router.norm_key"] = try require("norm_key.weight", [width])
        routing["router.norm_query"] = try require("norm_query.weight", [width])
        routing["router.k_loop"] = try require("k_loop", [25, width])
        routing["router.w_pseudo"] = try require("w_pseudo", [2, 9, width])
        routing["router.rel_bias"] = try require("rel_bias", [9, 8, 25])
        routing["router.A_q"] = try stacked(
            (0 ..< 9).map { try require("A_q.\($0)", [128, width]) })
        routing["router.B_q"] = try stacked(
            (0 ..< 9).map { try require("B_q.\($0)", [width, 128]) })
        result = try Qwen35CheckpointPolicy.prepareTarget(
            result, layout: .wrappedText, tiedWordEmbeddings: false)
        result.weights = languageModel.sanitize(weights: result.weights)
        result.weights.merge(routing) { _, new in new }
        return result
    }
}

extension SabiNoemaModel: BatchDecodableModel, ResumablePrefillModel, TensorParallelImageModel {
    public var imageFeatureWidth: Int { router.width }
    public var imagePositionWidth: Int { 3 }
    public var imagePlaceholderID: Int { 248056 }
    public func imageLogits(tokens: MLXArray, input: TensorParallelImageInput, cache: [KVCache])
        -> MLXArray
    {
        forward(tokens, cache: cache.isEmpty ? nil : cache, lastOnly: true, image: input).logits
    }

    /// Shard the physical blocks exactly once. Each rank sees the reduced hidden
    /// states at all nine routing sites, so the depth mixer stays replicated.
    public func shard(group: MLXDistributed.Group) throws {
        try languageModel.shard(group: group)
    }
}

extension Qwen35DecoderLayer {
    // Noema only has dense MLPs. Share the weights while retaining one-token reductions.
    fileprivate func pairedNoemaMLP(_ x: MLXArray, first: MLXArray, second: MLXArray) -> MLXArray {
        let dense = mlp as! Qwen3NextMLP
        let h = x + concatenated([first, second], axis: 1)
        let input = postAttentionLayerNorm(h)
        let gate = dflash2Projection(dense.gateProj, input)
        let up = dflash2Projection(dense.upProj, input)
        return h + dflash2Projection(dense.downProj, swiGLU(gate, up))
    }

    fileprivate func pairedNoemaLinear(_ x: MLXArray, conv: MLXArray, recurrent: MLXArray)
        -> [MLXArray]
    {
        let gdn = linearAttn!
        let first = gdn.verifyForward(
            inputLayerNorm(x[0..., ..<1]), convState: conv, recState: recurrent)
        let second = gdn.verifyForward(
            inputLayerNorm(x[0..., 1...]), convState: first.convState, recState: first.recurrent)
        let out = pairedNoemaMLP(x, first: first.output, second: second.output)
        let states = [first.recurrent, first.convState, second.recurrent, second.convState]
        return [out] + states + first.capture.arrays + second.capture.arrays
    }
}

extension SabiNoemaModel: DFlash2TargetModel, DFlash2NextTokenTarget, OrderedDFlash2Target {
    // The drafter targets 64 physical blocks. Cache state follows all 96 visits.
    public var dflash2Geometry: DFlash2Geometry { languageModel.dflash2Geometry }
    public var dflash2Embedding: Embedding { languageModel.dflash2Embedding }
    public var dflash2Head: Linear? { languageModel.dflash2Head }

    public func dflash2SupportsCache(_ cache: [KVCache]) -> Bool {
        let model = languageModel.model
        guard !model.isSharded, cache.count == Self.visits.count else { return false }
        return zip(Self.visits, cache).allSatisfy { physical, entry in
            model.layers[physical].dflash2SupportsCache(entry)
        }
    }

    public func dflash2Prefill(
        _ tokens: MLXArray, cache: [KVCache], captureLayers: [Int]
    ) -> (logits: MLXArray, hidden: [MLXArray]) {
        forward(tokens, cache: cache, lastOnly: false, captureLayers: captureLayers)
    }

    package func dflash2NextTokenPrefill(
        _ tokens: MLXArray, cache: [KVCache], captureLayers: [Int]
    ) -> (logits: MLXArray, hidden: [MLXArray]) {
        forward(tokens, cache: cache, lastOnly: true, captureLayers: captureLayers)
    }

    /// Greedy verification keeps one recurrent prefix per visit. The two visits
    /// to a repeated block share its weights and trace, never its cache.
    package func verifyInOrder(
        _ request: DFlash2VerifyRequest, cache: [KVCache], stopAtRejection: Bool
    ) -> DFlash2VerifyResult {
        let start = request.position.item(Int.self)
        let attention = cache.compactMap { $0 as? KVCacheSimple }
        let offsets = attention.map(\.offset)
        for entry in attention { entry.commitRows(count: start) }
        defer {
            for (entry, offset) in zip(attention, offsets) { entry.commitRows(count: offset) }
        }

        var scratch = cache.compactMap { $0 as? MambaCache }.map {
            (recurrent: $0[1]!, conv: $0[0]!)
        }
        var captures = scratch.map { _ in [GatedDeltaCapture]() }
        var acceptance = stopAtRejection ? OrderedDFlash2Acceptance() : nil
        var logits = [MLXArray]()
        var taps = request.captureLayers.map { _ in [MLXArray]() }
        let width = stopAtRejection && request.pairedRows && !languageModel.model.isSharded ? 2 : 1
        let count = request.tokens.dim(1)
        for i in stride(from: 0, to: count, by: width) {
            let end = min(i + width, count)
            let paired = end - i == 2
            let input = dflash2Embedding(request.tokens[0..., i ..< end])
            var firstStates: [(recurrent: MLXArray, conv: MLXArray)] = []
            var slot = 0
            let row = runVisits(
                input, captureLayers: request.captureLayers, lastOnly: true, paired: paired
            ) { layer, x, visit in
                if paired {
                    if let gdn = layer.linearAttn {
                        let trace = verifyPair.trace(Self.visits[visit]) {
                            CompiledTrace<Qwen35DecoderLayer>(
                                state: { [$0] + $0.linearAttn!.fusedProjectionTraceState },
                                body: { layer, args in
                                    layer.pairedNoemaLinear(
                                        args[0], conv: args[1], recurrent: args[2])
                                })
                        }
                        let state = scratch[slot]
                        let output = trace(layer, [x, state.conv, state.recurrent])
                        firstStates.append((recurrent: output[1], conv: output[2]))
                        scratch[slot] = (recurrent: output[3], conv: output[4])
                        let arrays = output.dropFirst(5)
                        let size = arrays.count / 2
                        captures[slot].append(
                            GatedDeltaCapture(
                                arrays: Array(arrays.prefix(size)), aLog: gdn.aLog,
                                dtBias: gdn.dtBias, initialState: state.recurrent))
                        captures[slot].append(
                            GatedDeltaCapture(
                                arrays: Array(arrays.suffix(size)), aLog: gdn.aLog,
                                dtBias: gdn.dtBias, initialState: output[1]))
                        slot += 1
                        return output[0]
                    }
                    // Each query attends to precisely its own prefix without a mask.
                    let first = layer.decodeAttentionStep(
                        x[0..., ..<1], mask: .none, cache: cache[visit])
                    let second = layer.decodeAttentionStep(
                        x[0..., 1...], mask: .none, cache: cache[visit])
                    let trace = verifyPair.trace(Self.visits[visit]) {
                        CompiledTrace<Qwen35DecoderLayer> { layer, args in
                            let attention = layer.selfAttn!
                            let a = attention.mergeHeadsAndProject(
                                attention: args[1], gate: args[2])
                            let b = attention.mergeHeadsAndProject(
                                attention: args[3], gate: args[4])
                            return [layer.pairedNoemaMLP(args[0], first: a, second: b)]
                        }
                    }
                    return trace(
                        layer, [x, first.attention, first.gate, second.attention, second.gate])[0]
                }
                guard let gdn = layer.linearAttn else {
                    return layer(x, attentionMask: .none, ssmMask: nil, cache: cache[visit])
                }
                let trace = verifyLinear.trace(Self.visits[visit]) {
                    CompiledTrace<Qwen35DecoderLayer>(
                        state: { [$0] + $0.linearAttn!.fusedProjectionTraceState },
                        body: { layer, args in
                            let step = layer.linearLayerDFlashBody(
                                x: args[0], convState: args[1], recState: args[2])
                            return [step.out, step.recurrent, step.convState] + step.capture.arrays
                        })
                }
                let state = scratch[slot]
                let output = trace(layer, [x, state.conv, state.recurrent])
                scratch[slot] = (recurrent: output[1], conv: output[2])
                captures[slot].append(
                    GatedDeltaCapture(
                        arrays: Array(output.dropFirst(3)), aLog: gdn.aLog, dtBias: gdn.dtBias,
                        initialState: state.recurrent))
                slot += 1
                return output[0]
            }
            let more = acceptance?.advance(row.logits, request: request) ?? true
            if paired, acceptance!.tokens.count < end {
                // A first-row rejection leaves the second row entirely speculative.
                scratch = firstStates
                logits.append(row.logits[0..., ..<1])
                for layer in taps.indices { taps[layer].append(row.hidden[layer][0..., ..<1]) }
                for index in captures.indices { captures[index].removeLast() }
                break
            }
            logits.append(row.logits)
            for layer in taps.indices { taps[layer].append(row.hidden[layer]) }
            if !more { break }
        }
        var result = DFlash2VerifyResult(
            logits: concatenated(logits, axis: 1),
            hidden: taps.map { concatenated($0, axis: 1) },
            recurrentCaptures: captures.map { GatedDeltaCapture(orderedRows: $0) })
        acceptance?.finalStates = scratch
        result.orderedAcceptance = acceptance
        return result
    }

    public func dflash2Verify(
        _ request: DFlash2VerifyRequest, cache: [KVCache]
    ) -> DFlash2VerifyResult {
        let attention = Qwen35DFlashAttention(request)
        let input = dflash2Embedding(request.tokens)
        var captures = [GatedDeltaCapture]()
        let result = runVisits(input, captureLayers: request.captureLayers) { layer, x, visit in
            if layer.isLinear {
                let state = cache[visit] as! MambaCache
                let step = layer.linearLayerDFlashBody(
                    x: x, convState: state[0]!, recState: state[1]!)
                captures.append(step.capture)
                return step.out
            }
            let (queries, gate, keys, values) = layer.verifyAttentionPreBody(
                x: x, position: request.position)
            let output = attention(
                queries: queries, keys: keys, values: values,
                cache: cache[visit] as! KVCacheSimple, scale: layer.selfAttn!.scale)
            return layer.attentionPostBody(x: x, attention: output, gate: gate)
        }
        return DFlash2VerifyResult(
            logits: result.logits, hidden: result.hidden, recurrentCaptures: captures)
    }
}
