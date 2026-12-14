// Adapted from Neywa-Labs/nativ-sdk-swift, DeepSeekV41Vision.swift at 5fe52afa.
// MIT License
//
// Copyright (c) 2026 Prince Canuma
// Copyright (c) 2024 ml-explore
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

import Foundation
import MLX
import MLXNN

struct DeepseekV41VisionConfiguration: Decodable, Equatable, Sendable {
    let hiddenSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let intermediateSize: Int
    let patchSize: Int
    let ropeTheta: Float
    let downsampleRatio: Int
    let minPixels: Int
    let maxImageTokens: Int
    let maxWHRatio: Int?
    let imageTokenId: Int

    private enum Keys: String, CodingKey {
        case visionConfig = "vision_config"
        case imageTokenId = "image_token_id"
        case hiddenSize = "hidden_size"
        case visionHiddenSize = "vision_hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case visionNumLayers = "vision_num_layers"
        case numAttentionHeads = "num_attention_heads"
        case visionNumHeads = "vision_num_heads"
        case intermediateSize = "intermediate_size"
        case visionIntermediateSize = "vision_intermediate_size"
        case patchSize = "patch_size"
        case visionPatchSize = "vision_patch_size"
        case ropeTheta = "rope_theta"
        case visionRopeTheta = "vision_rope_theta"
        case downsampleRatio = "downsample_ratio"
        case visionDownsampleRatio = "vision_downsample_ratio"
        case minPixels = "min_pixels"
        case visionMinPixels = "vision_min_pixels"
        case maxImageTokens = "max_image_tokens"
        case visionMaxImageTokens = "vision_max_image_tokens"
        case maxWHRatio = "max_wh_ratio"
        case visionMaxWHRatio = "vision_max_wh_ratio"
    }

    init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: Keys.self)
        imageTokenId = try root.decode(Int.self, forKey: .imageTokenId)
        // Released MLX checkpoints flatten the tower into vision_* fields.
        let nested = root.contains(.visionConfig)
        let c = try nested ? root.nestedContainer(keyedBy: Keys.self, forKey: .visionConfig) : root
        hiddenSize = try c.decode(Int.self, forKey: nested ? .hiddenSize : .visionHiddenSize)
        numHiddenLayers = try c.decode(
            Int.self, forKey: nested ? .numHiddenLayers : .visionNumLayers)
        numAttentionHeads = try c.decode(
            Int.self, forKey: nested ? .numAttentionHeads : .visionNumHeads)
        intermediateSize = try c.decode(
            Int.self, forKey: nested ? .intermediateSize : .visionIntermediateSize)
        patchSize = try c.decode(Int.self, forKey: nested ? .patchSize : .visionPatchSize)
        ropeTheta =
            try c.decodeIfPresent(Float.self, forKey: nested ? .ropeTheta : .visionRopeTheta)
            ?? 10_000
        downsampleRatio = try c.decode(
            Int.self, forKey: nested ? .downsampleRatio : .visionDownsampleRatio)
        minPixels =
            try c.decodeIfPresent(Int.self, forKey: nested ? .minPixels : .visionMinPixels) ?? 544
            * 544
        maxImageTokens =
            try c.decodeIfPresent(
                Int.self, forKey: nested ? .maxImageTokens : .visionMaxImageTokens) ?? 1024
        maxWHRatio = try c.decodeIfPresent(
            Int.self, forKey: nested ? .maxWHRatio : .visionMaxWHRatio)

        let limit = Int(Int32.max)
        guard hiddenSize > 0, numHiddenLayers > 0, numAttentionHeads > 0,
            hiddenSize.isMultiple(of: numAttentionHeads),
            (hiddenSize / numAttentionHeads).isMultiple(of: 4),
            intermediateSize > 0, patchSize > 0, downsampleRatio > 0,
            hiddenSize <= limit / 3, intermediateSize <= limit / 2,
            patchSize <= limit / 3 / patchSize,
            hiddenSize <= limit / downsampleRatio / downsampleRatio,
            ropeTheta.isFinite, ropeTheta > 0, minPixels >= 0,
            maxImageTokens >= 4, (maxWHRatio ?? 1) > 0, imageTokenId >= 0
        else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: c.codingPath,
                    debugDescription: "Invalid DeepSeek V4.1 vision dimensions"))
        }
    }
}

/// Each half-head has one frequency bank for rows and one for columns.
private struct VisionRotary {
    let cosines: MLXArray
    let sines: MLXArray

    init(height: Int, width: Int, headDim: Int, theta: Float) {
        let bank = headDim / 4
        let inverse = pow(theta, -MLXArray(0 ..< bank).asType(.float32) / Float(bank))
        let index = MLXArray(0 ..< height * width)
        let positions = stacked([index.floorDivide(width), index % width], axis: -1)
        let angles = (positions.asType(.float32).expandedDimensions(axis: -1) * inverse)
            .reshaped(height * width, 1, headDim / 2)
        cosines = cos(angles)
        sines = sin(angles)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (a, b) = split(x.asType(.float32), axis: -1)
        return concatenated([a * cosines - b * sines, b * cosines + a * sines], axis: -1)
            .asType(x.dtype)
    }
}

private final class VisionPatchEmbedding: Module {
    @ModuleInfo var proj: Linear

    init(_ config: DeepseekV41VisionConfiguration) {
        _proj.wrappedValue = Linear(3 * config.patchSize * config.patchSize, config.hiddenSize)
    }

    func callAsFunction(_ patches: MLXArray) -> MLXArray {
        let dtype = proj.bias?.dtype ?? proj.weight.dtype
        return proj(patches.reshaped(patches.dim(0), -1).asType(dtype))
    }
}

private final class VisionAttention: Module {
    let heads: Int
    let scale: Float
    @ModuleInfo var wqkv: Linear
    @ModuleInfo var wo: Linear

    init(_ config: DeepseekV41VisionConfiguration) {
        heads = config.numAttentionHeads
        scale = 1 / sqrt(Float(config.hiddenSize / heads))
        _wqkv.wrappedValue = Linear(config.hiddenSize, 3 * config.hiddenSize)
        _wo.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
    }

    func callAsFunction(_ x: MLXArray, rotary: VisionRotary) -> MLXArray {
        let count = x.dim(0)
        let qkv = split(wqkv(x), parts: 3, axis: -1).map { $0.reshaped(count, heads, -1) }
        let output = MLXFast.scaledDotProductAttention(
            queries: rotary(qkv[0]).transposed(1, 0, 2).expandedDimensions(axis: 0),
            keys: rotary(qkv[1]).transposed(1, 0, 2).expandedDimensions(axis: 0),
            values: qkv[2].transposed(1, 0, 2).expandedDimensions(axis: 0),
            scale: scale, mask: .none)
        return wo(output[0].transposed(1, 0, 2).reshaped(count, -1))
    }
}

private final class VisionMLP: Module {
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear

    init(_ config: DeepseekV41VisionConfiguration) {
        _w1.wrappedValue = Linear(config.hiddenSize, 2 * config.intermediateSize, bias: false)
        _w2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (gate, up) = split(w1(x), axis: -1)
        return w2(silu(gate) * up)
    }
}

private final class VisionBlock: Module {
    let norm1: RMSNorm
    let attn: VisionAttention
    let norm2: RMSNorm
    let mlp: VisionMLP

    init(_ config: DeepseekV41VisionConfiguration) {
        norm1 = RMSNorm(dimensions: config.hiddenSize, eps: 1e-6)
        attn = VisionAttention(config)
        norm2 = RMSNorm(dimensions: config.hiddenSize, eps: 1e-6)
        mlp = VisionMLP(config)
    }

    func callAsFunction(_ x: MLXArray, rotary: VisionRotary) -> MLXArray {
        let h = x + attn(norm1(x), rotary: rotary)
        return h + mlp(norm2(h))
    }
}

final class DeepseekV41VisionEncoder: Module {
    @ModuleInfo(key: "patch_embed") private var patchEmbed: VisionPatchEmbedding
    private let blocks: [VisionBlock]
    private let norm: RMSNorm
    private let headDim: Int
    private let theta: Float

    init(_ config: DeepseekV41VisionConfiguration) {
        _patchEmbed.wrappedValue = VisionPatchEmbedding(config)
        blocks = (0 ..< config.numHiddenLayers).map { _ in VisionBlock(config) }
        norm = RMSNorm(dimensions: config.hiddenSize, eps: 1e-6)
        headDim = config.hiddenSize / config.numAttentionHeads
        theta = config.ropeTheta
    }

    /// One image in row-major patch order, with channels first within each patch.
    func callAsFunction(_ patches: MLXArray, height: Int, width: Int) -> MLXArray {
        let rotary = VisionRotary(height: height, width: width, headDim: headDim, theta: theta)
        var x = patchEmbed(patches)
        for block in blocks {
            x = block(x, rotary: rotary)
        }
        return norm(x)
    }
}

final class DeepseekV41Aligner: Module {
    private let ratio: Int
    @ModuleInfo private var w1: Linear
    @ModuleInfo private var w2: Linear

    init(_ config: DeepseekV41VisionConfiguration, textHiddenSize: Int) {
        ratio = config.downsampleRatio
        _w1.wrappedValue = Linear(config.hiddenSize * ratio * ratio, textHiddenSize)
        _w2.wrappedValue = Linear(textHiddenSize, textHiddenSize)
    }

    func callAsFunction(_ features: MLXArray, height: Int, width: Int) -> MLXArray {
        let rows = (height + ratio - 1) / ratio
        let columns = (width + ratio - 1) / ratio
        let padRows = rows * ratio - height
        let padColumns = columns * ratio - width
        var grid = features.reshaped(height, width, -1)
        if padRows > 0 || padColumns > 0 {
            grid = padded(
                grid, widths: [.init((0, padRows)), .init((0, padColumns)), .init((0, 0))])
        }
        // Match unfold's channel-major ordering inside each non-overlapping tile.
        let tiles = grid.reshaped(rows, ratio, columns, ratio, -1)
            .transposed(0, 2, 4, 1, 3)
            .reshaped(rows * columns, -1)
        // MLX-VLM and Nativ use the tanh (MLX “precise”) GELU approximation.
        return w2(geluApproximate(w1(tiles)))
    }
}
