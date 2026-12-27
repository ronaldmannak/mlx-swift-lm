// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

extension HyV4FlashNgramTable {
    private static func path(_ layer: Int) -> String { "model.layers.\(layer - 1).engram_layer." }

    static func tableNames(_ config: HyV4FlashConfiguration) -> [String] {
        config.engramLayerIds.flatMap {
            [path($0) + "multi_head_embedding", path($0) + "lookup_table"]
        }
    }

    /// Open the table of every Engram layer, by layer index.
    static func load(_ config: HyV4FlashConfiguration, directory: URL) throws
        -> [Int: HyV4FlashNgramTable]
    {
        guard !config.engramLayerIds.isEmpty else { return [:] }
        struct Index: Decodable {
            let files: [String: String]
            enum CodingKeys: String, CodingKey { case files = "weight_map" }
        }
        let index = try JSONDecoder().decode(
            Index.self,
            from: Data(
                contentsOf: directory.appendingPathComponent("model.safetensors.index.json")))
        func locate(_ name: String) throws -> (URL, SafetensorSpan) {
            guard let file = index.files[name], file == (file as NSString).lastPathComponent else {
                throw HyV4FlashError("Missing \(name)")
            }
            let url = directory.appendingPathComponent(file)
            guard
                let span = try safetensorSpansInFileOrder(url: url).first(where: { $0.name == name }
                )
            else { throw HyV4FlashError("Missing \(name) in \(file)") }
            return (url, span)
        }
        return try Dictionary(
            uniqueKeysWithValues: config.engramLayerIds.map { layer in
                let (mapFile, mapSpan) = try locate(path(layer) + "lookup_table")
                let handle = try FileHandle(forReadingFrom: mapFile)
                defer { try? handle.close() }
                try handle.seek(toOffset: UInt64(mapSpan.byteOffset))
                let bytes = try handle.read(upToCount: Int(mapSpan.byteCount)) ?? Data()
                guard bytes.count == mapSpan.byteCount, bytes.count.isMultiple(of: 4) else {
                    throw HyV4FlashError("Truncated \(mapSpan.name)")
                }
                let tokenMap = bytes.withUnsafeBytes { raw in
                    (0 ..< raw.count / 4).map {
                        Int32(
                            littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self))
                    }
                }
                let (file, span) = try locate(path(layer) + "multi_head_embedding.embedding.weight")
                let table = try HyV4FlashNgramTable(
                    ngrams: HyV4FlashNgrams(config, layer: layer, tokenMap: tokenMap),
                    file: file, span: span, width: config.engramHeadDim)
                return (layer - 1, table)
            })
    }
}

extension ModelCheckpoint {
    /// Expand Tencent's block-scaled FP8 weights to the type of their scales, and give the packed
    /// 4-bit ones MLX's layout.
    func convertingHyV4FlashFormats() throws -> ModelCheckpoint {
        var result = self
        for (name, scale) in weights where name.hasSuffix(".weight_scale") {
            let path = String(name.dropLast("_scale".count))
            guard let codes = weights[path], codes.dtype == .uint8 else { continue }
            result.weights[path] = try HyV4FlashModel.dequantizedFP8(
                codes, scale: scale, name: path)
            result.weights[name] = nil
        }
        // The codes are signed: a stored 0 stands for -8.
        for (name, codes) in weights where name.hasSuffix(".weight_packed") {
            let path = name.dropLast("_packed".count)
            guard let scale = weights[path + "_scale"] else { continue }
            result.weights[name] = codes.view(dtype: .uint8)
            result.weights[path + "_min"] = scale * -8
        }
        return result.convertingPackedQ4()
    }
}

extension HyV4FlashConfiguration {
    /// The latent's key and value projections share one matrix per head.
    func splitKeyValueProjection(
        _ weights: inout [String: MLXArray], _ path: String, heads: Heads
    ) throws {
        guard let weight = weights.removeValue(forKey: path + "kv_b_proj.weight") else { return }
        guard weight.shape == [heads.count * (heads.nope + heads.value), kvLoraRank] else {
            throw HyV4FlashError("Unexpected shape of \(path)kv_b_proj")
        }
        let perHead = weight.reshaped(heads.count, heads.nope + heads.value, kvLoraRank)
        weights[path + "k_b_proj.weight"] = perHead[0..., ..<heads.nope]
        weights[path + "v_b_proj.weight"] = perHead[0..., heads.nope...]
    }
}

extension HyV4FlashModel {
    /// E4M3 codes with one scale per 128 x 128 block.
    static func dequantizedFP8(_ codes: MLXArray, scale: MLXArray, name: String) throws -> MLXArray
    {
        let block = 128
        guard codes.ndim == 2, codes.shape == scale.shape.map({ $0 * block }) else {
            throw HyV4FlashError("Unexpected FP8 blocks in \(name)")
        }
        let (rows, columns) = scale.shape2
        let blocks = fromFP8(codes, dtype: .float32).reshaped(rows, block, columns, block)
        return (blocks * scale.asType(.float32).reshaped(rows, 1, columns, 1))
            .reshaped(codes.shape).asType(scale.dtype)
    }

    /// The vision encoder and the drafter are not part of the text model. The Engram tables are
    /// read from their files.
    public var excludedCheckpointNamespaces: [String] {
        ["vit", "model.dfly_layers"] + HyV4FlashNgramTable.tableNames(configuration)
            + (expertPages?.namespaces ?? [])
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    /// Accepts Tencent's BF16 release and its INT4 release, which stores the experts as packed
    /// 4-bit integers and most attention projections as block-scaled FP8.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var result = try checkpoint.mapNames { name in
            guard !name.hasPrefix("vit."), !name.hasPrefix("model.dfly_layers.") else { return nil }
            var name = name.replacingOccurrences(of: ".hc_pre.hc_", with: ".")
                .replacingOccurrences(of: ".hc_head.hc_head_", with: ".hc_head.")
            for projection in ["gate_up_proj", "down_proj"] {
                let path = ".mlp.experts." + projection
                if name.hasSuffix(path) { name += ".weight" }
                for part in ["packed", "scale"] where name.hasSuffix("\(path)_\(part)") {
                    name = name.dropLast(part.count + 1) + ".weight_" + part
                }
            }
            return name
        }
        result = try result.convertingHyV4FlashFormats()
        quantizeLayers(for: result)

        for layer in 0 ..< configuration.numHiddenLayers {
            let path = "model.layers.\(layer)."
            try configuration.splitKeyValueProjection(
                &result.weights, path + "self_attn.",
                heads: configuration.heads(
                    configuration.layerTypes[layer]))
            if configuration.engramLayer(at: layer) != nil {
                try joinEngram(&result.weights, path + "engram_layer.")
            }
        }
        if configuration.lmHeadFloat32, let weight = result.weights["lm_head.weight"] {
            result.weights["lm_head.weight"] = weight.asType(.float32)
        }
        return result
    }

    private func joinEngram(_ weights: inout [String: MLXArray], _ path: String) throws {
        func take(_ names: [String]) throws -> [MLXArray] {
            try names.map { name in
                guard let value = weights.removeValue(forKey: path + name) else {
                    throw HyV4FlashError("Missing \(path)\(name)")
                }
                return value
            }
        }
        let streams = 0 ..< configuration.hcMult
        let projections = streams.map { "key_projs.\($0)" } + ["value_proj"]
        weights[path + "kv_proj.weight"] = concatenated(
            try take(projections.map { $0 + ".weight" }))
        weights[path + "kv_proj.bias"] = concatenated(try take(projections.map { $0 + ".bias" }))
        weights[path + "head_norm"] = stacked(
            try take((0 ..< configuration.engramHeads).map { "lookup_per_head_norms.\($0).weight" })
        )
        weights[path + "key_norm"] = stacked(try take(streams.map { "norm_key.\($0).weight" }))
        weights[path + "query_norm"] = stacked(try take(streams.map { "norm_query.\($0).weight" }))
        weights[path + "stream_scale"] = stacked(
            try take(streams.map { "unified_per_hc_scales.\($0)" }))
        weights[path + "value_scale"] = try take(["unified_pre_gamma"])[0]
    }
}
