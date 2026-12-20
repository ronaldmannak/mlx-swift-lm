// Copyright © 2026 Apple Inc.
//
// DeepSeek's projection names follow mlx-lm/models/deepseek_v41/checkpoint.py.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension DeepseekV41Model {
    public var excludedCheckpointNamespaces: [String] {
        var excluded =
            ["vision", "aligner", "image_start", "image_end", "image_newline", "mtp", "dspark"]
            + configuration.engramLayerIds.map { "layers.\($0).engram.embed" }
        if expertDirectory != nil {
            excluded += (0 ..< configuration.numHiddenLayers).map { "layers.\($0).ffn.experts" }
        }
        return excluded + excluded.map { "language_model." + $0 } + excluded.map { "model." + $0 }
    }

    static func checkpointName(_ raw: String, imageBias: Bool = false) -> String? {
        var parts = raw.split(separator: ".").map(String.init)
        if parts.first == "language_model" { parts.removeFirst() }
        guard let root = parts.first else { return nil }
        if ["vision", "aligner", "mtp", "dspark"].contains(root) || root.hasPrefix("image_")
            || raw.contains(".engram.embed.")
            || (!imageBias && raw.hasSuffix(".gate.bias_vl"))
        {
            return nil
        }
        switch root {
        case "head": parts[0] = "lm_head"
        case "embed", "embed_tokens": parts[0] = "model.embed_tokens"
        case "norm": parts[0] = "model.norm"
        case "layers":
            guard parts.count >= 3 else { return raw }
            parts[0] = "model.layers"
            if parts[2].hasPrefix("hc_") {
                parts[2] = parts[2].replacingOccurrences(of: "hc_attn_", with: "attn_hc.")
                    .replacingOccurrences(of: "hc_ffn_", with: "ffn_hc.")
            }
            guard parts.count > 3 else { return parts.joined(separator: ".") }
            switch parts[2] {
            case "attn_norm": parts[2] = "input_layernorm"
            case "ffn_norm": parts[2] = "post_attention_layernorm"
            case "attn":
                parts[2] = "self_attn"
                for i in 3 ..< parts.count {
                    switch parts[i] {
                    case "attn_sink": parts[i] = "sinks"
                    case "wq_a": parts[i] = "q_a_proj"
                    case "wq_b": parts[i] = "q_b_proj"
                    case "q_norm": parts[i] = "q_a_norm"
                    case "wo_a": parts[i] = "o_a_proj"
                    case "wo_b": parts[i] = "o_b_proj"
                    case "wkv": parts[i] = "kv_proj"
                    case "wgate": parts[i] = "gate_proj"
                    case "wk": parts[i] = "k_proj"
                    case "norm" where parts[3] == "compressor": parts[i] = "kv_norm"
                    default: break
                    }
                }
            case "ffn":
                parts[2] = "mlp"
                if parts[3] == "gate" && parts.count == 5 && parts[4] == "bias" {
                    parts[4] = "e_score_correction_bias"
                }
                if parts[3] == "experts" || parts[3] == "shared_experts" {
                    if parts[3] == "experts" { parts[3] = "experts.switch_mlp" }
                    for i in 4 ..< parts.count {
                        switch parts[i] {
                        case "w1": parts[i] = "gate_proj"
                        case "w2": parts[i] = "down_proj"
                        case "w3": parts[i] = "up_proj"
                        default: break
                        }
                    }
                }
            default: break
            }
        default: break
        }
        return parts.joined(separator: ".")
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try prepareCheckpoint(checkpoint, visionRoot: nil)
    }

    package func prepareCheckpoint(_ checkpoint: ModelCheckpoint, visionRoot: Module?) throws
        -> ModelCheckpoint
    {
        func isVision(_ key: String) -> Bool {
            key.hasPrefix("vision.") || key.hasPrefix("aligner.") || key.hasPrefix("image_")
        }
        // Attach oMLX settings before remapping so the same exclusions and LLM/VLM
        // prefixes apply to both the tensors and their quantization descriptors.
        var source = checkpoint
        if let omlx = configuration.omlx {
            source.perLayerQuantization = .init(
                perLayerQuantization: omlx.quantizedModules.mapValues {
                    .quantize(.init(groupSize: $0.groupSize, bits: $0.bits, mode: $0.mode))
                })
        }
        let mapped = try source.mapNames { name in
            if expertDirectory != nil, name.contains(".ffn.experts.") { return nil }
            if visionRoot != nil, isVision(name) {
                // oMLX uses ffn for the two projections of each vision block.
                return name.hasPrefix("vision.blocks.")
                    ? name.replacingOccurrences(of: ".ffn.", with: ".mlp.") : name
            }
            return Self.checkpointName(name, imageBias: configuration.imageTokenId != nil)
        }
        var result = try Self.stackDecoderWeights(mapped, configuration: configuration)
        if visionRoot != nil {
            result = try result.mapNames { isVision($0) ? $0 : "language_model." + $0 }
        }
        try Self.resolveQuantization(
            &result, root: visionRoot ?? self, requireDeclaredLayout: configuration.omlx != nil)
        return result
    }

    static func stackDecoderWeights(
        _ checkpoint: ModelCheckpoint, configuration: DeepseekV41Configuration
    ) throws -> ModelCheckpoint {
        var result = checkpoint
        var clean = [String: MLXArray]()
        var experts = [String: [Int: MLXArray]]()
        for (name, value) in result.weights {
            if name.contains(".mlp.experts.switch_mlp.") {
                let path = name.split(separator: ".")
                if path.count == 9, let index = Int(path[6]) {
                    let destination = (path.prefix(6) + path.suffix(2)).joined(separator: ".")
                    guard
                        experts[destination, default: [:]].updateValue(value, forKey: index) == nil
                    else {
                        throw DeepseekV41Error("Duplicate expert at \(name)")
                    }
                    continue
                }
            }
            if name.contains(".self_attn.o_a_proj.") && value.ndim == 2 {
                guard value.dim(0) == configuration.oGroups * configuration.oLoraRank else {
                    throw DeepseekV41Error("Invalid output group shape at \(name)")
                }
                clean[name] = value.reshaped(configuration.oGroups, configuration.oLoraRank, -1)
            } else {
                clean[name] = value
            }
        }
        for (path, rows) in experts {
            let ordered = (0 ..< configuration.nRoutedExperts).compactMap { rows[$0] }
            guard clean[path] == nil, ordered.count == configuration.nRoutedExperts,
                rows.count == ordered.count, let first = ordered.first,
                ordered.allSatisfy({ $0.shape == first.shape && $0.dtype == first.dtype })
            else { throw DeepseekV41Error("Incomplete or inconsistent experts at \(path)") }
            clean[path] = stacked(ordered)
        }
        result.weights = clean
        return result
    }

    /// MLX Community's 4-bit release stores 8-bit attention, shared experts and
    /// Engram projections. Infer each affine layer from the actual packed widths.
    static func resolveQuantization(
        _ checkpoint: inout ModelCheckpoint, root: Module, requireDeclaredLayout: Bool = false
    ) throws {
        let weights = checkpoint.weights
        if requireDeclaredLayout, let settings = checkpoint.perLayerQuantization {
            for path in settings.perLayerQuantization.keys where weights[path + ".scales"] == nil {
                throw DeepseekV41Error("Missing oMLX scales at \(path)")
            }
        }
        guard weights.keys.contains(where: { $0.hasSuffix(".scales") }) else { return }
        let shapes = Dictionary(
            uniqueKeysWithValues: root.parameters().flattened().map { ($0.0, $0.1.shape) })
        var settings = checkpoint.perLayerQuantization ?? .init(perLayerQuantization: [:])
        for (name, scales) in weights where name.hasSuffix(".scales") {
            let path = String(name.dropLast(".scales".count))
            let key = path + ".weight"
            guard let packed = weights[key], let width = shapes[key]?.last, width > 0,
                packed.dtype == .uint32, packed.ndim >= 2, scales.ndim == packed.ndim,
                packed.shape.dropLast() == scales.shape.dropLast(), scales.dim(-1) > 0,
                width.isMultiple(of: scales.dim(-1)), (packed.dim(-1) * 32).isMultiple(of: width)
            else { throw DeepseekV41Error("Invalid packed projection at \(path)") }
            let bits = packed.dim(-1) * 32 / width
            let group = width / scales.dim(-1)
            if requireDeclaredLayout {
                guard let declared = settings.quantization(layer: path),
                    declared.bits == bits, declared.groupSize == group,
                    (declared.mode == .affine) == (weights[path + ".biases"] != nil),
                    declared.mode == .affine
                        ? [.float16, .bfloat16, .float32].contains(scales.dtype)
                        : scales.dtype == .uint8
                else { throw DeepseekV41Error("Inconsistent oMLX layout at \(path)") }
            }
            guard let biases = weights[path + ".biases"] else {
                guard let declared = settings.quantization(layer: path), declared.mode != .affine,
                    declared.bits == bits, declared.groupSize == group
                else {
                    throw DeepseekV41Error("Missing quantization settings or biases at \(path)")
                }
                continue
            }
            guard biases.shape == scales.shape, biases.dtype == scales.dtype,
                [2, 3, 4, 5, 6, 8].contains(bits),
                [32, 64, 128].contains(group)
            else { throw DeepseekV41Error("Unsupported affine layout at \(path)") }
            settings.perLayerQuantization[path] = .quantize(.init(groupSize: group, bits: bits))
        }
        checkpoint.perLayerQuantization = settings
    }
}
