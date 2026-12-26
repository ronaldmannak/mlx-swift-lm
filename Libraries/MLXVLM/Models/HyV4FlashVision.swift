// Copyright © 2026 PicoMLX
// Adapted from Hugging Face Transformers, models/hy_v4_vl/modeling_hy_v4_vl.py
// (Tencent HunYuan Team and HuggingFace Inc., aac86b4686, Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

private func exactGELU(_ x: MLXArray) -> MLXArray {
    gelu(x.asType(.float32)).asType(x.dtype)
}

private final class HyVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patch: Linear
    @ModuleInfo(key: "position_embedding") var position: Embedding

    let edge: Int
    let patchSize: Int

    init(hiddenSize: Int, edge: Int, patchSize: Int) {
        self.edge = edge
        self.patchSize = patchSize
        _patch.wrappedValue = Linear(3 * patchSize * patchSize, hiddenSize)
        _position.wrappedValue = Embedding(embeddingCount: edge * edge + 1, dimensions: hiddenSize)
    }

    func callAsFunction(_ pixels: MLXArray, frame: THW) -> MLXArray {
        let patches = patch(pixels.asType(patch.weight.dtype))
        // The first row is reserved for the unused class token.
        let table = position.weight[1...].reshaped(edge, edge, -1)
        let grid = HyV4FlashVision.interpolate(table, frame: frame)
        return (patches + grid.reshaped(patches.shape).asType(patches.dtype))
            .expandedDimensions(axis: 0)
    }
}

private final class HyVisionMLP: Module {
    @ModuleInfo(key: "dense_h_to_4h") var expand: Linear
    @ModuleInfo(key: "dense_4h_to_h") var contract: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        _expand.wrappedValue = Linear(hiddenSize, intermediateSize)
        _contract.wrappedValue = Linear(intermediateSize, hiddenSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        contract(exactGELU(expand(x)))
    }
}

private final class HyVisionLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: LayerNorm
    @ModuleInfo(key: "self_attn") var attention: Siglip2NaFlex.Attention
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: LayerNorm
    let mlp: HyVisionMLP

    init(hiddenSize: Int, intermediateSize: Int, heads: Int, eps: Float) {
        _inputNorm.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: eps)
        _attention.wrappedValue = .init(dims: hiddenSize, numHeads: heads)
        _postNorm.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: eps)
        mlp = HyVisionMLP(hiddenSize: hiddenSize, intermediateSize: intermediateSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attention(inputNorm(x))
        return h + mlp(postNorm(h))
    }
}

private final class HyVisionProjector: Module {
    let norm: RMSNorm
    let merge: Linear
    let output: Linear
    @ParameterInfo(key: "image_newline") var newline: MLXArray

    init(hiddenSize: Int, width: Int, eps: Float) {
        norm = RMSNorm(dimensions: hiddenSize, eps: eps)
        merge = Linear(4 * hiddenSize, 4 * hiddenSize)
        output = Linear(4 * hiddenSize, width)
        _newline.wrappedValue = MLXArray.zeros([width])
    }

    func callAsFunction(_ x: MLXArray, frame: THW) -> MLXArray {
        let (rows, columns, width) = (frame.h / 2, frame.w / 2, newline.size)
        // Flatten each 2x2 block in the checkpoint's channel, row, column order.
        let grid = norm(x).reshaped(rows, 2, columns, 2, -1)
        let blocks = grid.transposed(0, 2, 4, 1, 3).reshaped(rows * columns, -1)
        let projected = output(exactGELU(merge(blocks))).reshaped(rows, columns, width)
        let last = broadcast(newline.asType(projected.dtype), to: [rows, 1, width])
        return concatenated([projected, last], axis: 1).reshaped(-1, width)
    }
}

final class HyV4FlashVision: Module, BaseLanguageModel {
    private let embeddings: HyVisionEmbeddings
    private let layers: [HyVisionLayer]
    private let perceive: HyVisionProjector

    private struct Config: Decodable {
        struct Vision: Decodable {
            let hiddenSize, intermediateSize, numHiddenLayers, numAttentionHeads: Int
            let patchSize, numChannels, maxImageSize, spatialMergeSize: Int
            let temporalPatchSize, spatialPatchSize, outHiddenSize, numKeyValueHeads: Int
            let perceivePreNorm, perceivePostNorm: Bool
            let videoSpatialCompression, videoTemporalCompression: Bool
            let hiddenAct, interpolateMode, projectorType: String
            let rmsNormEps: Float
        }
        let visionConfig: Vision
        let spatialMergeSize: Int
    }

    convenience init(directory: URL, width: Int) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Config.self, from: data)
        let v = config.visionConfig
        guard v.hiddenSize == 1152, v.intermediateSize == 4304, v.numHiddenLayers == 27,
            v.numAttentionHeads == 16, v.numKeyValueHeads == v.numAttentionHeads,
            v.numChannels == 3, v.patchSize == 16, v.spatialPatchSize == 1,
            v.perceivePreNorm, !v.perceivePostNorm,
            !v.videoSpatialCompression, !v.videoTemporalCompression,
            v.maxImageSize == 2048, v.temporalPatchSize == 1,
            v.spatialMergeSize == 2, config.spatialMergeSize == 2,
            v.outHiddenSize == width, width == 3072, v.hiddenAct == "gelu",
            v.interpolateMode == "bilinear", v.projectorType == "rmsnorm_mlp_adapter",
            v.rmsNormEps > 0
        else {
            throw VLMError.processing("Incompatible Hy4 Flash vision configuration")
        }
        self.init(
            width: width, hiddenSize: v.hiddenSize, intermediateSize: v.intermediateSize,
            layers: v.numHiddenLayers, heads: v.numAttentionHeads,
            edge: v.maxImageSize / v.patchSize, patchSize: v.patchSize, eps: v.rmsNormEps)
        try loadCheckpointComponent(self, from: directory, prefix: "vit")
        train(false)
    }

    init(
        width: Int, hiddenSize: Int, intermediateSize: Int, layers: Int, heads: Int, edge: Int,
        patchSize: Int = 16, eps: Float = 1e-5
    ) {
        embeddings = HyVisionEmbeddings(hiddenSize: hiddenSize, edge: edge, patchSize: patchSize)
        self.layers = (0 ..< layers).map { _ in
            HyVisionLayer(
                hiddenSize: hiddenSize, intermediateSize: intermediateSize, heads: heads, eps: eps)
        }
        perceive = HyVisionProjector(hiddenSize: hiddenSize, width: width, eps: eps)
    }

    func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        let kernelSizes = [
            "embeddings.patch_embedding.weight": embeddings.patchSize,
            "perceive.merge.weight": 2, "perceive.output.weight": 1,
        ]
        var result = [String: MLXArray]()
        for (key, value) in weights where key.hasPrefix("vit.") {
            let name = String(key.dropFirst(4))
                .replacingOccurrences(of: ".self_attn.o_proj.", with: ".self_attn.out_proj.")
                .replacingOccurrences(of: "perceive.proj.0.", with: "perceive.merge.")
                .replacingOccurrences(of: "perceive.proj.2.", with: "perceive.output.")
            guard value.dtype.isFloatingPoint, result[name] == nil else {
                throw VLMError.processing("Invalid or duplicate Hy4 Flash tensor \(key)")
            }
            // Each convolution applies a linear map to disjoint channel-first tiles.
            if let side = kernelSizes[name] {
                guard value.ndim == 4, value.dim(2) == side, value.dim(3) == side else {
                    throw VLMError.processing("Expected a convolution kernel at \(key)")
                }
                result[name] = value.flattened(start: 1)
            } else {
                result[name] = value
            }
        }
        return result
    }

    /// PyTorch bilinear interpolation with align_corners=false and Hy's explicit scale factor.
    static func interpolate(_ table: MLXArray, frame: THW) -> MLXArray {
        func resize(_ x: MLXArray, axis: Int, count: Int) -> MLXArray {
            let side = x.dim(axis)
            let scale = Float(Double(side) / (Double(count) + 0.1))
            let indices = MLXArray(0 ..< count).asType(.float32)
            let source = clip((indices + 0.5) * scale - 0.5, min: 0, max: side - 1)
            let lower = floor(source)
            let upper = ceil(source)
            let weight = (source - lower).reshaped(axis == 0 ? [count, 1, 1] : [1, count, 1])
            let a = take(x, lower.asType(.int32), axis: axis)
            let b = take(x, upper.asType(.int32), axis: axis)
            return a * (1 - weight) + b * weight
        }

        // Shrink the shorter edge first to bound the intermediate grid on panoramas.
        let x = table.asType(.float32)
        if frame.h <= frame.w {
            return resize(resize(x, axis: 0, count: frame.h), axis: 1, count: frame.w)
        }
        return resize(resize(x, axis: 1, count: frame.w), axis: 0, count: frame.h)
    }

    /// Encode one frame of row-major CHW patches, including each row's learned newline.
    func encode(_ pixels: MLXArray, frame: THW) -> MLXArray {
        let x = embeddings(pixels, frame: frame)
        return perceive(layers.reduce(x) { $1($0) }, frame: frame)
    }
}
