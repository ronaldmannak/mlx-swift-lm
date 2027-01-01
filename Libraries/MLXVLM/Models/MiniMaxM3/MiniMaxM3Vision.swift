// Copyright © 2026 PicoMLX. All rights reserved.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct MiniMaxProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let vision: Bool

    static func size(width: Double, height: Double, video: Bool) throws -> CGSize {
        guard width.isFinite, height.isFinite, min(width, height) >= 1,
            max(width, height) <= 200 * min(width, height), max(width, height) <= 1_000_000
        else { throw VLMError.processing("Invalid MiniMax image size") }
        let maxPixels: Double = video ? 602112 : 451584
        var w = max(1, (width / 28).rounded(.toNearestOrEven))
        var h = max(1, (height / 28).rounded(.toNearestOrEven))
        if w * h * 784 > maxPixels {
            let scale = sqrt(maxPixels / (width * height)) / 28
            w = max(1, floor(width * scale))
            h = max(1, floor(height * scale))
        } else if w * h < 4 {
            let scale = sqrt(3136 / (width * height)) / 28
            w = ceil(width * scale)
            h = ceil(height * scale)
        }
        return CGSize(width: w * 28, height: h * 28)
    }

    private static func resize(_ image: CIImage, video: Bool) throws -> CIImage {
        let size = try size(width: image.extent.width, height: image.extent.height, video: video)
        return MediaProcessing.resampleBicubic(
            MediaProcessing.inSRGBToneCurveSpace(image), to: size)
    }

    private func patches(_ frames: [MLXArray]) throws -> (MLXArray, THW) {
        guard let first = frames.first, first.ndim == 4, first.dim(0) == 1, first.dim(1) == 3,
            first.dim(2).isMultiple(of: 28), first.dim(3).isMultiple(of: 28),
            frames.allSatisfy({ $0.shape == first.shape })
        else {
            throw VLMError.processing("Invalid MiniMax video frame geometry")
        }
        guard frames.count <= 768, first.dim(2) > 0, first.dim(3) > 0,
            first.dim(2) <= 301_056_000 / first.dim(3) / frames.count
        else {
            throw VLMError.processing("MiniMax clip exceeds the pixel budget")
        }
        let t = (frames.count + 1) / 2
        let h = first.dim(2) / 14
        let w = first.dim(3) / 14
        var pairs = frames
        if !pairs.count.isMultiple(of: 2) { pairs.append(pairs.last!) }
        let pixels = concatenated(pairs, axis: 0)
        let mean = MLXArray([Float(0.48145466), 0.4578275, 0.40821073]).reshaped(1, 3, 1, 1)
        let std = MLXArray([Float(0.26862954), 0.26130258, 0.27577711]).reshaped(1, 3, 1, 1)
        let x = ((pixels - mean) / std).reshaped([t, 2, 3, h / 2, 2, 14, w / 2, 2, 14])
        let packed = x.transposed(0, 3, 6, 4, 7, 2, 1, 5, 8).reshaped(-1, 1176)
        return (packed, THW(t, h, w))
    }

    static func expand(_ tokens: [Int], images: [[Int]], videos: [[Int]]) throws -> [Int] {
        var result = [Int]()
        var i = 0
        var v = 0
        for id in tokens {
            switch id {
            case 200025 where i < images.count:
                result += images[i]
                i += 1
            case 200026 where v < videos.count:
                result += videos[v]
                v += 1
            case 200025, 200026: throw VLMError.processing("Unexpected MiniMax media placeholder")
            default: result.append(id)
            }
        }
        guard i == images.count, v == videos.count else {
            throw VLMError.processing("MiniMax chat template omitted media")
        }
        return result
    }

    func prepare(input: UserInput) async throws -> LMInput {
        guard input.audios.isEmpty, vision || (input.images.isEmpty && input.videos.isEmpty) else {
            throw VLMError.processing("Unsupported media for this MiniMax export")
        }
        func message(_ chat: Chat.Message) -> Message {
            var result = DefaultMessageGenerator().generate(message: chat)
            let prefix =
                String(repeating: "]<]image[>[", count: chat.images.count)
                + String(repeating: "]<]video[>[", count: chat.videos.count)
            result["content"] = prefix + chat.content
            return result
        }
        let messages: [Message] =
            switch input.prompt {
            case .messages(let messages): messages
            case .text(let text): [message(.user(text, images: input.images, videos: input.videos))]
            case .chat(let chat): chat.map(message)
            }
        let tokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        if input.images.isEmpty && input.videos.isEmpty {
            return LMInput(tokens: MLXArray(try Self.expand(tokens, images: [], videos: [])))
        }
        let start = tokenizer.encode(text: "]<]start of image[>[", addSpecialTokens: false)
        let end = tokenizer.encode(text: "]<]end of image[>[", addSpecialTokens: false)
        guard start.count == 1, end.count == 1 else {
            throw VLMError.processing("Invalid MiniMax media markers")
        }
        var images = [MLXArray]()
        var videos = [MLXArray]()
        var imageGrids = [THW]()
        var videoGrids = [THW]()
        var imageTokens = [[Int]]()
        var videoTokens = [[Int]]()
        for image in input.images {
            let resized = try Self.resize(image.asCIImage(), video: false)
            let (x, grid) = try patches([MediaProcessing.asMLXArray(resized)])
            images.append(x)
            imageGrids.append(grid)
            imageTokens.append(start + Array(repeating: 200025, count: grid.h * grid.w / 4) + end)
        }
        for video in input.videos {
            let clip = try await MediaProcessing.asProcessedSequence(
                video, processing: input.processing.video, targetFPS: { _ in 2 }, maxFrames: 768,
                frameProcessing: { frame in
                    let resized = try Self.resize(frame.image.asCIImage(), video: true)
                    return .init(image: .ciImage(resized), timeStamp: frame.timeStamp)
                })
            let (x, grid) = try patches(clip.frames)
            videos.append(x)
            videoGrids.append(grid)
            var block = [Int]()
            for t in 0 ..< grid.t {
                if clip.timestamps.indices.contains(2 * t) {
                    let seconds = clip.timestamps[2 * t].seconds
                    if seconds.isFinite {
                        let label = String(
                            format: "]<]%.1f seconds[>[", locale: Locale(identifier: "en_US_POSIX"),
                            seconds)
                        block += tokenizer.encode(text: label, addSpecialTokens: false)
                    }
                }
                block += start + Array(repeating: 200026, count: grid.h * grid.w / 4) + end
            }
            videoTokens.append(block)
        }
        let ids = try Self.expand(tokens, images: imageTokens, videos: videoTokens)
        return LMInput(
            text: .init(tokens: MLXArray(ids)[.newAxis, 0...]),
            image: images.isEmpty
                ? nil : .init(pixels: concatenated(images, axis: 0), frames: imageGrids),
            video: videos.isEmpty
                ? nil : .init(pixels: concatenated(videos, axis: 0), frames: videoGrids))
    }
}

protocol MiniMaxMediaModel: ResumableMediaPrefillModel, TensorParallelImageEncoder {}

extension MiniMaxMediaModel {
    /// Encode once after admission and keep the projections through the final token.
    package func mediaPrefill(_ input: LMInput, prefill: PrefillParameters) throws
        -> BatchRowPrefill?
    {
        let ids = input.text.tokens
        guard input.audio == nil, input.text.masksNothing, ids.size > 0,
            ids.ndim == 1 || (ids.ndim == 2 && ids.dim(0) == 1)
        else { throw VLMError.processing("Expected one unpadded MiniMax prompt") }
        guard input.image != nil || input.video != nil else { return nil }
        let media = try encodeImages(input)
        let tokens = ids.reshaped(1, -1)
        let chunks = prefill.chunkRanges(total: ids.size, reserving: 1)
        return BatchRowPrefill(chunks: chunks) { [self] range, cache in
            LMOutput(
                logits: imageLogits(
                    tokens: tokens[0..., range], input: media.slice(range), cache: cache))
        }
    }
}

extension MiniMaxM3 {
    public func encodingBytes(images: [THW], video: [THW]) -> Int {
        // One four-frame segment at a time, plus retained projections and their reorder.
        let bytesPerPatch = 6144 * DType.bfloat16.size * 3 / 4
        var bytes = 1 << 30
        for grid in images + video {
            guard grid.t > 0, grid.h > 0, grid.w > 0,
                grid.t <= (Int.max - bytes) / bytesPerPatch / grid.h / grid.w
            else { return Int.max }
            bytes += grid.t * grid.h * grid.w * bytesPerPatch
        }
        return bytes
    }

    public func encodeImages(_ input: LMInput) throws -> TensorParallelImageInput {
        guard plan.vision, let config = plan.config.visionConfig, input.audio == nil,
            input.text.tokens.ndim == 1
                || (input.text.tokens.ndim == 2 && input.text.tokens.dim(0) == 1)
        else { throw VLMError.processing("Expected one MiniMax vision prompt") }
        let tokens = input.text.tokens.asArray(Int32.self)
        guard !tokens.isEmpty, tokens.allSatisfy({ (0 ..< 200064).contains($0) }) else {
            throw VLMError.processing("Invalid MiniMax media tokens")
        }
        var parts = [MLXArray]()
        var indices = [Int]()
        func append(_ pixels: MLXArray?, _ frames: [THW]?, _ id: Int32) throws {
            let locations = tokens.indices.filter { tokens[$0] == id }
            if pixels == nil && locations.isEmpty { return }
            guard let pixels, let frames, !frames.isEmpty,
                pixels.shape == [locations.count * 4, 1176]
            else {
                throw VLMError.processing("MiniMax media and placeholder counts differ")
            }
            var offset = 0
            for grid in frames {
                guard (1 ... 384).contains(grid.t), (2 ... 3072).contains(grid.h),
                    (2 ... 3072).contains(grid.w),
                    grid.h.isMultiple(of: 2), grid.w.isMultiple(of: 2), grid.h * grid.w <= 3072
                else { throw VLMError.processing("Invalid MiniMax patch grid") }
                for start in stride(from: 0, to: grid.t, by: 4) {
                    try Task.checkCancellation()
                    let t = min(4, grid.t - start)
                    let end = offset + t * grid.h * grid.w
                    guard end <= pixels.dim(0) else {
                        throw VLMError.processing("Incomplete MiniMax pixels")
                    }
                    let rows = segment(pixels[offset ..< end], THW(t, grid.h, grid.w), config)
                    eval(rows)
                    parts.append(rows)
                    offset = end
                }
            }
            guard offset == pixels.dim(0) else {
                throw VLMError.processing("Unmatched MiniMax pixels")
            }
            indices += locations
        }
        try append(input.image?.pixels, input.image?.frames, 200025)
        try append(input.video?.pixels, input.video?.frames, 200026)
        guard !parts.isEmpty else { throw VLMError.processing("Missing MiniMax media") }
        let features = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        // Most prompts contain only one medium or list all images first.
        // Keep those rows in encoder order without gathering another copy.
        if zip(indices, indices.dropFirst()).allSatisfy({ $0 < $1 }) {
            return .init(features: features, indices: indices, positions: nil)
        }
        let order = indices.indices.sorted { indices[$0] < indices[$1] }
        return .init(
            features: features[MLXArray(order)],
            indices: order.map { indices[$0] }, positions: nil)
    }

    private func segment(_ pixels: MLXArray, _ grid: THW, _ c: MiniMaxM3Configuration.Vision)
        -> MLXArray
    {
        let prefix = "vision_tower.vision_model."
        let patch = weights.arrays[prefix + "embeddings.patch_embedding.weight"]!
        let n = pixels.dim(0)
        func norm(_ name: String, _ x: MLXArray) -> MLXArray {
            MLXFast.layerNorm(
                x, weight: weights.arrays[name + ".weight"], bias: weights.arrays[name + ".bias"],
                eps: c.layerNormEps)
        }
        var x = norm(
            prefix + "pre_layrnorm", matmul(pixels.asType(patch.dtype), patch.reshaped(1280, -1).T))
        // Three 26-channel axes. The last two channels pass through unchanged.
        let coords = MLXArray.arange(n)
        let t = floorDivide(coords, grid.h * grid.w)
        let y =
            remainder(floorDivide(coords, 2 * grid.w), grid.h / 2) * 2
            + remainder(floorDivide(coords, 2), 2)
        let z = remainder(floorDivide(coords, 4), grid.w / 2) * 2 + remainder(coords, 2)
        let inv = MLXArray((0 ..< 13).map { pow(c.ropeTheta, -Float($0) / 13) })
        let angles = concatenated([t, y, z].map { outer($0.asType(.float32), inv) }, axis: -1)
        let cosines = cos(angles)[0..., .newAxis, 0...]
        let sines = sin(angles)[0..., .newAxis, 0...]
        func rotate(_ input: MLXArray) -> MLXArray {
            let a = input[.ellipsis, ..<39]
            let b = input[.ellipsis, 39 ..< 78]
            return concatenated(
                [
                    a * cosines - b * sines, b * cosines + a * sines,
                    input[.ellipsis, 78...],
                ], axis: -1
            ).asType(input.dtype)
        }
        for i in 0 ..< 32 {
            let layer = prefix + "encoder.layers.\(i)."
            let h = norm(layer + "layer_norm1", x)
            func heads(_ name: String) -> MLXArray {
                let p = weights.linear(layer + "self_attn." + name + "_proj", h).reshaped(n, 16, 80)
                return (name == "v" ? p : rotate(p)).transposed(1, 0, 2)[.newAxis, 0...]
            }
            let a = MLXFast.scaledDotProductAttention(
                queries: heads("q"), keys: heads("k"), values: heads("v"),
                scale: 1 / sqrt(Float(80)), mask: .none)
            x =
                x
                + weights.linear(
                    layer + "self_attn.out_proj", a.transposed(0, 2, 1, 3).reshaped(n, 1280))
            let u = weights.linear(layer + "mlp.fc1", norm(layer + "layer_norm2", x))
            x = x + weights.linear(layer + "mlp.fc2", gelu(u))
        }
        func project(_ name: String, _ input: MLXArray) -> MLXArray {
            weights.linear(name + ".linear_2", gelu(weights.linear(name + ".linear_1", input)))
        }
        return project("patch_merge_mlp", project("multi_modal_projector", x).reshaped(-1, 24576))
    }
}
