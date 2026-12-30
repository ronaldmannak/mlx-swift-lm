// Copyright © 2026 PicoMLX

import Foundation
import MLX
import MLXLMCommon

extension NemoChonkModel {
    // oMLX stores the text configuration under the vision wrapper. Its layer count
    // describes blocks, while the original NemoChonk pattern counts both sublayers.
    convenience init(mlxConfiguration data: Data) throws {
        self.init(try Self.parseConfig(data))
    }
    /// Create the model and load the same immutable snapshot for both resident and routed tensors.
    public static func streaming(directory: URL, cacheBytes: Int, prefetch: Bool) throws
        -> NemoChonkModel
    {
        try streaming(
            directory: directory, cacheBytes: cacheBytes, prefetch: prefetch, packLayers: [],
            flashCachePolicy: .frequencyMLX)
    }

    /// Stream Flash with a fixed total cache budget. The first prefill guides
    /// the per-layer split. Decode reuse guides eviction. No additional on-disk expert files are required.
    public static func streamingFlash(directory: URL, cacheBytes: Int, prefetch: Bool) throws
        -> NemoChonkModel
    {
        try streaming(
            directory: directory, cacheBytes: cacheBytes, prefetch: prefetch,
            packLayers: [], flashCachePolicy: .frequencyMLX)
    }

    // Benchmark opt-in. Packing incurs a full scan and temporary disk space for each layer.
    package static func streaming(
        directory: URL, cacheBytes: Int, prefetch: Bool, packLayers: Set<Int>,
        adaptive: NemoFlashPacking? = nil, nanoDecode: NanoDecode? = nil,
        flashCachePolicy: NemoFlashCachePolicy? = nil
    ) throws -> NemoChonkModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let args = try parseConfig(data)
        let decode = try NanoDecode.streaming(args, override: nanoDecode)
        let pages = try NemoExpertPages(
            directory: directory, args: args, budget: cacheBytes, prefetch: prefetch,
            quantization: base.perLayerQuantization, wrapped: base.modelType == "mistral_large5",
            packLayers: packLayers, adaptive: adaptive, flashCachePolicy: flashCachePolicy)
        let model = NemoChonkModel(args, pages: pages, decode: decode)
        try loadWeights(
            modelDirectory: directory, model: model, perLayerQuantization: base.perLayerQuantization
        )
        // Materialize complete Nano banks while the loader still holds its reservation.
        for layer in pages.layers.keys.sorted() {
            try Task.checkCancellation()
            pages.layers[layer]?.prepareFullBank()
        }
        return model
    }
    package func savePackingProfile(_ config: NemoFlashPacking, cacheBytes: Int) throws {
        guard let pages, config.calibrate else {
            throw NemoExpertPages.invalid("Not calibrating Flash")
        }
        try config.save(pages, cacheBytes: cacheBytes)
    }

    package var flashCacheCounters: [Int] {
        var total = [Int](repeating: 0, count: 4)
        if let pages {
            for layer in pages.layers.values {
                let stats = layer.flashStats
                for i in total.indices { total[i] += stats[i] }
            }
        }
        return total
    }

    package func benchmarkExpertLayers() -> [[Int]] {
        guard let pages else { return [] }
        return pages.layers.keys.sorted().compactMap { id in
            guard let layer = pages.layers[id] else { return nil }
            let stats = layer.stats
            let direct = layer.directStats
            return [
                id, stats.0, stats.1, stats.2, layer.activeRecords, direct.0, direct.1, direct.3,
                layer.gpuDecodeRoutes,
            ]
        }
    }

    package var directExpertStatistics:
        (calls: Int, packedReads: Int, residentExperts: Int, savedBytes: Int)
    {
        var result = (0, 0, 0, 0)
        for layer in pages?.layers.values.compactMap({ $0.directStats }) ?? [] {
            result.0 += layer.0
            result.1 += layer.1
            result.2 += layer.2
            result.3 += layer.3
        }
        return result
    }

    package var packedExpertStatistics:
        (records: Int, bytes: Int, dense: Int, restored: Int, read: Int)
    {
        var result = (0, 0, 0, 0, 0)
        for layer in pages?.layers.values.compactMap({ $0.file }) ?? [] {
            let stats = layer.stats
            result.0 += stats.records
            result.1 += stats.bytes
            result.2 += layer.denseBytes
            result.3 += stats.restored
            result.4 += stats.readBytes
        }
        return result
    }

    static func parseConfig(_ data: Data) throws -> NemoChonkConfiguration {
        if let args = try? JSONDecoder.json5().decode(NemoChonkConfiguration.self, from: data) {
            try args.validateModelConfiguration()
            return args
        }
        let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        if var native = root, native["text_config"] == nil {
            // Native Mistral exports count sublayers and use the original dimension names.
            for (key, alias) in [
                "hidden_size": "dim", "num_hidden_layers": "n_layers",
                "intermediate_size": "hidden_dim",
                "num_attention_heads": "n_heads", "num_key_value_heads": "n_kv_heads",
                "rms_norm_eps": "norm_eps", "tie_word_embeddings": "tied_embeddings",
            ] where native[key] == nil { native[key] = native[alias] }
            let args = try JSONDecoder().decode(
                NemoChonkConfiguration.self, from: JSONSerialization.data(withJSONObject: native))
            try args.validateModelConfiguration()
            return args
        }
        guard var config = root?["text_config"] as? [String: Any],
            let pattern = config["hybrid_layer_pattern"] as? String,
            let count = config["num_hidden_layers"] as? Int,
            config["scoring_func"] as? String == "sigmoid",
            config["norm_topk_prob"] as? Bool == true,
            config["n_shared_experts"] as? Int == 1,
            config["wide_residual_max_forget"] as? Double == 0.1
        else { throw ModelFactoryError.invalidConfiguration("Unsupported Mistral 5 layout") }
        config["mtp"] = config["mtp_config"]
        config["num_hidden_layers"] = pattern.count
        config["squared_relu_tanh_clamp_scale"] = config["activation_tanh_clamp_scale"]
        var gdp = [String: Any]()
        for (name, key) in [
            "n_qk_heads": "num_key_heads", "n_v_heads": "num_value_heads",
            "qk_head_dim": "key_head_dim", "v_head_dim": "value_head_dim",
            "conv_kernel_size": "conv_kernel_dim", "num_householder": "num_householder",
        ] { gdp[name] = config["linear_" + key] }
        if let lower = config["linear_decay_lower_bound"] as? Double {
            gdp["decay"] = ["activation": "softplus", "lower_bound": lower] as [String: Any]
        }
        config["gdp"] = gdp
        var dsa = [String: Any]()
        for key in ["topk", "n_heads", "head_dim"] { dsa[key] = config["index_" + key] }
        dsa["norm_eps"] = config["indexer_norm_eps"]
        config["dsa"] = dsa
        var moe: [String: Any] = ["renorm_strategy": "NORMALIZED_SIGMOID"]
        for (name, key) in [
            "num_experts": "n_routed_experts", "num_experts_per_tok": "num_experts_per_tok",
            "expert_hidden_dim": "moe_intermediate_size", "expert_latent_dim": "moe_latent_size",
            "routed_scale": "routed_scaling_factor", "router_bias_space": "router_bias_space",
        ] { moe[name] = config[key] }
        config["moe"] = moe
        config["residual"] = ["wide_residual": ["num_residuals": config["num_residual_streams"]]]
        let args = try JSONDecoder().decode(
            NemoChonkConfiguration.self, from: JSONSerialization.data(withJSONObject: config))
        try args.validateModelConfiguration()
        guard args.blocks.count == count else {
            throw ModelFactoryError.invalidConfiguration("Mistral 5 block count mismatch")
        }
        return args
    }

    public func prepareCheckpoint(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        guard source.weights["language_model.model.embed_tokens.weight"] != nil else {
            return source
        }
        var result = source
        result.weights = [:]
        var quant = source.perLayerQuantization
        quant?.perLayerQuantization = [:]
        let blocks = configuration.blocks
        let g = configuration.gdp
        let h = g.nQkHeads
        let r = g.numHouseholder
        let q = h * g.qkHeadDim
        let v = h * g.vHeadDim
        let dim = configuration.headDim
        let widths = [q, q * r, v * r, v]
        for (key, tensor) in source.weights {
            guard key.hasPrefix("language_model.") else { continue }
            var name = String(key.dropFirst("language_model.".count))
            if pages != nil && name.contains(".mlp.switch_mlp.") { continue }
            if name.hasPrefix("mtp.") { continue }
            let fields = name.split(separator: ".")
            let layer = fields.count > 2 && fields[1] == "layers" ? Int(fields[2]) : nil
            if let layer, blocks.indices.contains(layer), blocks[layer].first == "M" {
                name = name.replacingOccurrences(of: ".self_attn.", with: ".linear_attn.")
            }
            for (old, new) in [
                "attention_wide_residual.": "attn_conn.", "ffn_wide_residual.": "ffn_conn.",
                "mlp.shortcut_wide_residual.read_logit": "shortcut_read_logit",
                "mlp.shortcut_norm.": "shortcut_pre_norm.",
                "wide_residual_readout.read_logit": "head_read_logit",
                "linear_attn.o_norm.weight": "linear_attn.o_norm",
            ] { name = name.replacingOccurrences(of: old, with: new) }
            func put(_ path: String, _ value: MLXArray) {
                result.weights[path] = value
                if path.hasSuffix(".scales") {
                    quant?.perLayerQuantization[String(path.dropLast(7))] =
                        source.perLayerQuantization?.perLayerQuantization[String(key.dropLast(7))]
                }
            }
            // The packed projections store [head, reflection, channel]. Swift's
            // recurrence reads [reflection, head, channel], including conv history.
            func unpack(_ field: String, _ names: [String], _ sizes: [Int]) throws {
                guard tensor.ndim > 0, tensor.dim(0) == sizes.reduce(0, +) else {
                    throw ModelFactoryError.invalidConfiguration("Invalid packed tensor \(key)")
                }
                var start = 0
                for (part, size) in zip(names, sizes) {
                    var slice = tensor[start ..< start + size]
                    if field != "qkv_proj" && ["k_proj", "v_proj", "beta_proj"].contains(part) {
                        slice = slice.reshaped(h, r, -1).swappedAxes(0, 1).reshaped(slice.shape)
                    }
                    put(name.replacingOccurrences(of: field, with: part), slice)
                    start += size
                }
            }
            if name.contains(".wqkv_gate.") {
                try unpack("wqkv_gate", ["q_proj", "k_proj", "v_proj", "o_gate"], widths)
            } else if name.contains(".w_decay_beta.") {
                try unpack("w_decay_beta", ["decay_proj", "beta_proj"], [h, h * r])
            } else if name.contains(".qkv_proj.") {
                try unpack(
                    "qkv_proj", ["q_proj", "k_proj", "v_proj"],
                    [configuration.numAttentionHeads * dim, dim, dim])
            } else if name.hasSuffix(".conv1d.weight") {
                guard tensor.shape == [q + (q + v) * r, g.convKernelSize, 1] else {
                    throw ModelFactoryError.invalidConfiguration("Invalid GDP convolution \(key)")
                }
                let pieces = split(tensor, indices: [q, q + q * r], axis: 0)
                put(
                    name,
                    concatenated(
                        [pieces[0]]
                            + pieces.dropFirst().map {
                                $0.reshaped(h, r, -1).swappedAxes(0, 1).reshaped($0.shape)
                            }, axis: 0))
            } else if name.hasSuffix("read_logit") {
                put(
                    name.replacingOccurrences(of: "read_logit", with: "read_weight"),
                    sigmoid(tensor))
            } else if name.hasSuffix("write_logit") {
                put(
                    name.replacingOccurrences(of: "write_logit", with: "write_weight"),
                    2 * sigmoid(tensor))
            } else if name.hasSuffix("retention_logit") {
                put(
                    name.replacingOccurrences(of: "retention_logit", with: "retain_weight"),
                    1 - 0.1 * sigmoid(-tensor))
            } else {
                put(name, tensor)
            }
        }
        result.perLayerQuantization = quant
        return result
    }
}
