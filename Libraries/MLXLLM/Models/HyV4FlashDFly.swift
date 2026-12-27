// Copyright © 2026 Apple Inc.
//
// DFly2.1, the block drafter in Tencent's Hy4.1-flash releases.
// Port of omlx/patches/hy_v4/dfly.py (jundot/omlx#7000, Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension HyV4FlashConfiguration {
    /// Names under which the target shares a layer with the drafter: its cached keys, and the
    /// slots that each query picked among them.
    func draftEntries(_ layer: Int) -> (keys: String, picks: String) {
        // The iterator looks for this name before it drafts.
        let keys = layer == draftLayers.last ? "full_attention" : "full_attention.\(layer)"
        return (keys, keys + ".picks")
    }
}

/// The drafter's settings in a Hy4.1-flash `config.json`.
public struct HyV4FlashDFlyConfiguration: Decodable, Sendable {
    let target: HyV4FlashConfiguration
    let layers: Int
    /// The token that starts a block, plus the drafts.
    let blockSize: Int
    let maskToken: Int
    let intermediateSize: Int
    let correctionSize: Int
    let correctionRank: Int
    let correctionSlots: Int

    private enum CodingKeys: String, CodingKey {
        case layers = "dfly_num_hidden_layers"
        case blockSize = "dfly_block_size"
        case maskToken = "dfly_mask_token_id"
        case intermediateSize = "dfly_intermediate_size"
        case correctionSize = "dfly_logit_correction_intermediate_size"
        case correctionRank = "dfly_logit_correction_rank"
        case correctionSlots = "dfly_logit_correction_num_slots"
        case indexLayers = "dfly_target_index_layer"
        case indexTopk = "dfly_target_index_topk"
        case fusion = "dfly_mtp_fusion"
        case sampleFromAnchor = "dfly_sample_from_anchor"
        case logitCorrection = "dfly_enable_logit_correction"
        case hiddenCorrection = "dfly_enable_hidden_correction"
        case causal = "dfly_attn_causal"
        case postNorm = "dfly_attn_post_proj_norm"
        case localWindow = "dfly_context_local_window"
        case hyperConnections = "dfly_enable_ihc"
    }

    public init(from decoder: Decoder) throws {
        let target = try HyV4FlashConfiguration(from: decoder)
        self.target = target
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func flag(_ key: CodingKeys) throws -> Bool {
            try c.decodeIfPresent(Bool.self, forKey: key) ?? false
        }
        layers = try c.decode(Int.self, forKey: .layers)
        maskToken = try c.decode(Int.self, forKey: .maskToken)

        let sources = target.draftLayers
        let indexLayers = try c.decodeIfPresent([Int].self, forKey: .indexLayers) ?? sources
        let indexTopk = try c.decodeIfPresent(Int.self, forKey: .indexTopk) ?? target.indexTopk
        // Hy4-flash has the older DFly2, which corrects hidden states instead of logits.
        let supported = [
            "layout": try c.decodeIfPresent(String.self, forKey: .fusion) == "fuse012"
                && flag(.sampleFromAnchor) && flag(.logitCorrection) && !flag(.hiddenCorrection),
            "attention": try flag(.causal) && flag(.postNorm) && !flag(.hyperConnections)
                && c.decodeIfPresent(Int.self, forKey: .localWindow) == nil,
            "target layers": layers > 0 && sources.count == layers && indexLayers == sources
                && indexTopk == target.indexTopk
                && sources.allSatisfy {
                    target.layerTypes.indices.contains($0) && target.layerTypes[$0] == .sparse
                },
            "mask token": (0 ..< target.vocabSize).contains(maskToken),
        ]
        if let name = supported.filter({ !$0.value }).keys.min() {
            throw HyV4FlashError("Unsupported DFly \(name) in config.json")
        }

        blockSize = try c.decode(Int.self, forKey: .blockSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        correctionSize = try c.decode(Int.self, forKey: .correctionSize)
        correctionRank = try c.decode(Int.self, forKey: .correctionRank)
        correctionSlots = try c.decode(Int.self, forKey: .correctionSlots)
        guard blockSize >= 2, correctionSlots >= blockSize - 1 else {
            throw HyV4FlashError("Unsupported DFly block size in config.json")
        }
    }
}

/// Adds the target's last hidden state to the first positions of a block.
private final class HyV4FlashDraftFusion: Module {
    @ModuleInfo(key: "enorm") var embeddingNorm: RMSNorm
    @ModuleInfo(key: "hnorm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "eh_proj") var projection: Linear
    /// One gate per position.
    @ParameterInfo(key: "gates") var gates: MLXArray

    init(_ args: HyV4FlashConfiguration) {
        let width = args.hiddenSize
        _embeddingNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _projection.wrappedValue = Linear(2 * width, width, bias: false)
        _gates.wrappedValue = MLXArray.zeros([3, width])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, hidden: MLXArray) -> MLXArray {
        let fused = projection(
            concatenated([embeddingNorm(x[0..., ..<1]), hiddenNorm(hidden)], axis: -1))
        let count = min(gates.dim(0), x.dim(1))
        let first =
            x[0..., ..<count].asType(.float32)
            + gates[..<count].asType(.float32) * fused.asType(.float32)
        return concatenated([first.asType(x.dtype), x[0..., count...]], axis: 1)
    }
}

/// Corrects a draft's logits for the token before it, which the parallel block has not seen.
private final class HyV4FlashDraftCorrection: Module {
    @ModuleInfo(key: "hidden_norm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "embed_norm") var embeddingNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ParameterInfo(key: "slot_scale") var slotScale: MLXArray

    init(_ configuration: HyV4FlashDFlyConfiguration) {
        let args = configuration.target
        let (width, size) = (args.hiddenSize, configuration.correctionSize)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _embeddingNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _gateProj.wrappedValue = Linear(2 * width, size, bias: false)
        _upProj.wrappedValue = Linear(2 * width, size, bias: false)
        _downProj.wrappedValue = Linear(size, configuration.correctionRank, bias: false)
        _outProj.wrappedValue = Linear(configuration.correctionRank, args.vocabSize, bias: false)
        _slotScale.wrappedValue = MLXArray.ones([configuration.correctionSlots])
        super.init()
    }

    func callAsFunction(_ hidden: MLXArray, previous: MLXArray, slot: Int) -> MLXArray {
        let x = concatenated([hiddenNorm(hidden), embeddingNorm(previous)], axis: -1)
        let y = downProj(silu(gateProj(x)) * upProj(x))
        return outProj(y * slotScale[slot].asType(y.dtype))
    }
}

private final class HyV4FlashDraftLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: HyV4FlashAttention
    @ModuleInfo(key: "mlp") var mlp: HyV4FlashMLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

    init(_ configuration: HyV4FlashDFlyConfiguration) {
        let args = configuration.target
        _attention.wrappedValue = HyV4FlashAttention(args, kind: .sparse, indexed: false)
        _mlp.wrappedValue = HyV4FlashMLP(args, width: configuration.intermediateSize)
        _inputNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, history: HyV4FlashHistory, offset: Int) -> MLXArray {
        let x = x + attention.draft(inputNorm(x), history: history, offset: offset)
        return x + mlp(postNorm(x))
    }
}

/// Tencent's DFly2.1 drafter for Hy4.1-flash.
///
/// It drafts up to seven tokens in one pass over a block of mask tokens. Each layer reads the
/// keys that one of the target's sparse layers cached, at the slots that layer picked for the
/// last token. So the drafter has no cache, and works with any cache the target can continue.
///
/// The released drafter has its own copy of the vocabulary projection, rounded to FP8. This port
/// uses the target's.
public final class HyV4FlashDFlyDraftModel: Module, MTPDrafterModel {
    private static let namespace = "model.dfly_layers."

    public let configuration: HyV4FlashDFlyConfiguration
    public var maximumBlockSize: Int? { configuration.blockSize }

    @ModuleInfo(key: "layers") private var layers: [HyV4FlashDraftLayer]
    @ModuleInfo(key: "mtp_fusion") private var fusion: HyV4FlashDraftFusion
    @ModuleInfo(key: "final_norm") private var norm: RMSNorm
    @ModuleInfo(key: "logit_correction") private var correction: HyV4FlashDraftCorrection

    public init(_ configuration: HyV4FlashDFlyConfiguration) {
        self.configuration = configuration
        let args = configuration.target
        _layers.wrappedValue = (0 ..< configuration.layers).map { _ in
            HyV4FlashDraftLayer(configuration)
        }
        _fusion.wrappedValue = HyV4FlashDraftFusion(args)
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _correction.wrappedValue = HyV4FlashDraftCorrection(configuration)
        super.init()
    }

    /// Load the drafter from the target's checkpoint directory.
    public static func loadBundled(from directory: URL) throws -> HyV4FlashDFlyDraftModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let drafter = HyV4FlashDFlyDraftModel(
            try JSONDecoder.json5().decode(HyV4FlashDFlyConfiguration.self, from: data))
        let parts =
            (0 ..< drafter.configuration.layers).map(String.init)
            + ["mtp_fusion", "final_norm", "logit_correction"]
        try loadCheckpointComponent(
            drafter, from: directory, namespaces: parts.map { namespace + $0 })
        drafter.train(false)
        return drafter
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        let args = configuration.target
        guard let model = target as? HyV4FlashModel, !model.isSharded, model.expertPages == nil,
            model.configuration.vocabSize == args.vocabSize,
            model.configuration.hiddenSize == args.hiddenSize,
            model.configuration.layerTypes == args.layerTypes,
            model.configuration.kvLoraRank == args.kvLoraRank,
            model.configuration.draftLayers == args.draftLayers
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "HyV4FlashDFlyDraftModel",
                expected: "the unsharded Hy4.1 Flash model with resident experts",
                actual: String(describing: type(of: target)))
        }
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        guard let target = target as? HyV4FlashModel else {
            preconditionFailure("DFly requires the matching Hy4.1 Flash target")
        }
        let count = blockSize - 1
        precondition((1 ..< configuration.blockSize).contains(count))
        let hidden = block(
            target: target, token: lastToken, hidden: lastHidden, sharedKV: sharedKV,
            offset: queryOffset, count: count)
        let logits = target.logits(hidden)
        var previous = lastToken.reshaped(1)
        var tokens = [MLXArray]()
        for slot in 0 ..< count {
            let change = correction(
                hidden[0..., slot], previous: target.embed(previous), slot: slot)
            previous = sampler.sample(logits: logits[0..., slot] + change.asType(logits.dtype))
                .reshaped(1)
            tokens.append(previous)
        }
        return stacked(tokens, axis: 1)
    }

    /// The hidden states that predict `count` drafts. The first belongs to `token`.
    private func block(
        target: HyV4FlashModel, token: MLXArray, hidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], offset: Int, count: Int
    ) -> MLXArray {
        let mask = MLXArray.full(
            [1, count - 1], values: MLXArray(Int32(configuration.maskToken)))
        var x = target.embed(
            concatenated([token.reshaped(1, 1).asType(.int32), mask], axis: 1))
        x = fusion(x, hidden: hidden.asType(x.dtype))
        for (layer, source) in zip(layers, configuration.target.draftLayers) {
            let names = configuration.target.draftEntries(source)
            guard let (latent, rope) = sharedKV[names.keys] else {
                preconditionFailure("The target did not share layer \(source)")
            }
            // The last row belongs to the last token in the cache.
            let picks = sharedKV[names.picks].map { $0.0[.ellipsis, (-1)..., 0...] }
            x = layer(
                x, history: HyV4FlashHistory(latent: latent, rope: rope, picks: picks),
                offset: offset)
        }
        return norm(x)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var result = try checkpoint.mapNames { name in
            guard name.hasPrefix(Self.namespace), !name.hasSuffix(".weight_shape") else {
                return nil
            }
            let name = String(name.dropFirst(Self.namespace.count))
            return name.first?.isNumber == true ? "layers." + name : name
        }.convertingHyV4FlashFormats()
        for i in layers.indices {
            try configuration.target.splitKeyValueProjection(
                &result.weights, "layers.\(i).self_attn.", heads: configuration.target.sparseHeads)
        }
        let gates = ["gate", "gate1", "gate2"].compactMap {
            result.weights.removeValue(forKey: "mtp_fusion." + $0)
        }
        if !gates.isEmpty { result.weights["mtp_fusion.gates"] = stacked(gates) }
        return result
    }
}
