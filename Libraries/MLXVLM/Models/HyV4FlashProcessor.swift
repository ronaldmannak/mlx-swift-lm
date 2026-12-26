// Copyright © 2026 PicoMLX
//
// Adapted from Transformers' HYV4FlashProcessor and HYV4VL image and video processors
// (aac86b4686cb, Tencent HunYuan Team and Hugging Face, Apache-2.0).

import AVFoundation
import CoreImage
import Foundation
import MLX
import MLXLMCommon

struct HyV4FlashProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let text: any UserInputProcessor

    static let imageStart = 120118
    static let imageEnd = 120119
    static let imageToken = 120120
    static let videoStart = 120122
    static let videoEnd = 120123
    static let videoToken = 120124

    private static let maxImagePixels = 2048 * 2048
    private static let maxVideoFrames = 2048
    private static let maxVideoTokens = 60_000

    private struct Configuration: Decodable {
        struct Media: Decodable {
            let patchSize, mergeSize, temporalPatchSize, minPixels, maxPixels: Int
            let imageMean, imageStd: [Double]
            let doRescale, doNormalize: Bool
            let rescaleFactor: Double
            let minFrames, maxFrames, videoMaxImageSize: Int
            let fps: Double?

            var compatible: Bool {
                patchSize == 16 && mergeSize == 2 && temporalPatchSize == 1
                    && imageMean == [0.5, 0.5, 0.5] && imageStd == imageMean
                    && doRescale && doNormalize && rescaleFactor == 1.0 / 255
            }
        }
        let processorClass: String
        let imageProcessor, videoProcessor: Media
    }

    static func validate(directory: URL, tokenizer: any Tokenizer) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(
            Configuration.self,
            from: Data(contentsOf: directory.appendingPathComponent("processor_config.json")))
        let image = config.imageProcessor
        let video = config.videoProcessor
        guard config.processorClass == "HYV4FlashProcessor",
            image.compatible, image.minPixels == 4096, image.maxPixels == maxImagePixels,
            video.compatible, video.maxPixels == maxVideoTokens * 32 * 32,
            video.videoMaxImageSize == 1024, video.minFrames == 2,
            video.maxFrames == maxVideoFrames, video.fps == 2
        else { throw VLMError.processing("Incompatible Hy4 Flash media processor") }
        guard tokenizer.convertTokenToId("<｜hy_image▁start:opensource｜>") == imageStart,
            tokenizer.convertTokenToId("<｜hy_image▁end:opensource｜>") == imageEnd,
            tokenizer.convertTokenToId("<｜hy_image▁pad:opensource｜>") == imageToken,
            tokenizer.convertTokenToId("<｜hy_video▁start:opensource｜>") == videoStart,
            tokenizer.convertTokenToId("<｜hy_video▁end:opensource｜>") == videoEnd,
            tokenizer.convertTokenToId("<｜hy_video▁pad:opensource｜>") == videoToken
        else { throw VLMError.processing("Incompatible Hy4 Flash media tokens") }
    }

    private static func dimensions(_ size: CGSize) throws -> (Int, Int) {
        let range = CGFloat(1) ... CGFloat(Int32.max)
        guard range.contains(size.height), range.contains(size.width),
            max(size.height, size.width) <= 200 * min(size.height, size.width)
        else { throw VLMError.processing("Invalid Hy4 Flash media dimensions") }
        return (Int(size.height), Int(size.width))
    }

    static func imageGrid(_ size: CGSize, processing: UserInput.Processing = .init()) throws -> THW
    {
        let (height, width) = try dimensions(size)
        let (h, w) = try LFM3VLProcessor.targetSize(
            height: height, width: width, factor: 32,
            minPixels: processing.minPixels ?? 4096,
            maxPixels: min(processing.maxPixels ?? maxImagePixels, maxImagePixels))
        let grid = THW(1, h / 16, w / 16)
        _ = try tokenCount(grid, video: false)
        return grid
    }

    static func videoGrid(_ size: CGSize, frames: Int) throws -> THW {
        let (height, width) = try dimensions(size)
        guard (1 ... maxVideoFrames).contains(frames) else {
            throw VLMError.processing("Invalid Hy4 Flash frame count")
        }
        // Each frame has at most 1024 merged patches. Each row also costs a newline.
        let maxRows = min(max(1, height / 32), 1024)
        let maxCols = max(1, width / 32)
        for rows in stride(from: maxRows, through: 1, by: -1) {
            let low = rows == 1 ? 1 : max(1, width * rows / height)
            let high = min(maxCols, max(1, (width * (rows + 1) - 1) / height))
            let columns = min(high, maxVideoTokens / (frames * rows) - 1, 1024 / rows)
            if columns >= low { return THW(frames, rows * 2, columns * 2) }
        }
        throw VLMError.processing("Hy4 Flash video exceeds the visual token budget")
    }

    static func tokenCount(_ frame: THW, video: Bool) throws -> Int {
        let maxPatches = video ? 4096 : maxImagePixels / 256
        guard (1 ... (video ? maxVideoFrames : 1)).contains(frame.t),
            frame.h > 0, frame.w > 0, frame.h % 2 == 0, frame.w % 2 == 0,
            frame.h <= maxPatches / frame.w
        else { throw VLMError.processing("Invalid Hy4 Flash patch grid") }
        let count = frame.t * (frame.h / 2) * (frame.w / 2 + 1)
        guard !video || count <= maxVideoTokens else {
            throw VLMError.processing("Hy4 Flash clip exceeds the visual token budget")
        }
        return count
    }

    static func expand(_ ids: [Int], images: [THW], videos: [THW]) throws -> [Int] {
        let invalid = VLMError.processing("Hy4 Flash media does not match the prompt")
        var imageGrids = images.makeIterator()
        var videoGrids = videos.makeIterator()
        var prompt = ids.makeIterator()
        var result = [Int]()
        while let id = prompt.next() {
            result.append(id)
            guard id == imageStart || id == videoStart else {
                guard !(imageStart ... videoToken).contains(id) else { throw invalid }
                continue
            }
            let video = id == videoStart
            let pad = video ? videoToken : imageToken
            let end = video ? videoEnd : imageEnd
            guard prompt.next() == pad, prompt.next() == end,
                let grid = video ? videoGrids.next() : imageGrids.next()
            else { throw invalid }
            result += repeatElement(pad, count: try tokenCount(grid, video: video))
            result.append(end)
        }
        guard imageGrids.next() == nil, videoGrids.next() == nil else { throw invalid }
        return result
    }

    static func patchify(_ images: [MLXArray]) throws -> (MLXArray, THW) {
        guard images.count == 1, let image = images.first, image.ndim == 4,
            image.dim(0) == 1, image.dim(1) == 3,
            image.dim(2) % 32 == 0, image.dim(3) % 32 == 0
        else { throw VLMError.processing("Invalid Hy4 Flash image tensor") }
        let grid = THW(1, image.dim(2) / 16, image.dim(3) / 16)
        _ = try tokenCount(grid, video: false)
        // Keep row-major patch order. The tower merges 2x2 neighborhoods after attention.
        return try QwenVL.patchify(
            images: images, mergeSize: 1, patchSize: 16, temporalPatchSize: 1)
    }

    private static func process(_ image: UserInput.Image, processing: UserInput.Processing) throws
        -> (MLXArray, THW)
    {
        if case .ciImage(let source) = image.source {
            _ = try dimensions(source.extent.size)
        }
        let source = try OrientedImage(image)
        let size = CGSize(width: source.width, height: source.height)
        let target = processing.resize.map { MediaProcessing.bestFit(size, in: $0) } ?? size
        let grid = try imageGrid(target, processing: processing)
        let resized = source.resized(width: grid.w * 16, height: grid.h * 16, filter: .bicubic)
        let rgb = MLXArray(resized.bytes, [1, resized.height, resized.width, 3])
        return try patchify([(rgb.asType(.float32) / 127.5 - 1).transposed(0, 3, 1, 2)])
    }

    private static func process(_ video: UserInput.Video, processing: UserInput.Processing)
        async throws -> (MLXArray, THW)
    {
        var sampling = processing.video
        let fps = sampling.targetFramesPerSecond ?? 2
        guard fps.isFinite, fps > 0, (sampling.targetFrames ?? 1) > 0 else {
            throw VLMError.processing("Invalid Hy4 Flash video sampling")
        }
        var video = video
        if case .frames(let frames) = video.source {
            guard !frames.isEmpty else { throw VLMError.processing("Empty Hy4 Flash clip") }
            if sampling.sampling == nil {
                // Predecoded frames are already sampled. Equal timestamps must not drop frames.
                video.source = .frames(
                    frames.enumerated().map { index, frame in
                        VideoFrame(
                            image: frame.image, timeStamp: CMTime(value: Int64(index), timescale: 1)
                        )
                    })
                sampling.targetFrames = frames.count
            } else {
                guard frames.allSatisfy({ $0.timeStamp.seconds.isFinite }),
                    zip(frames, frames.dropFirst()).allSatisfy({ $0.timeStamp <= $1.timeStamp })
                else { throw VLMError.processing("Invalid Hy4 Flash frame timestamps") }
            }
        }
        sampling.targetFramesPerSecond = nil
        var target = CGSize.zero
        let clip = try await MediaProcessing.asPatchedSequence(
            video, processing: sampling,
            targetFPS: { duration in
                let seconds = max(duration.seconds, 0.001)
                return min(Double(maxVideoFrames), max(2, floor(seconds * fps))) / seconds
            },
            maxFrames: maxVideoFrames, temporalPatchSize: 1,
            frameProcessing: { frame, count in
                let image = MediaProcessing.apply(
                    try frame.image.asCIImage(), processing: processing)
                _ = try dimensions(image.extent.size)
                if target == .zero {
                    let grid = try videoGrid(image.extent.size, frames: count)
                    target = CGSize(width: grid.w * 16, height: grid.h * 16)
                }
                let resized = MediaProcessing.resampleBicubic(image.toSRGB(), to: target)
                let normalized = resized.normalized(mean: (0.5, 0.5, 0.5), std: (0.5, 0.5, 0.5))
                return VideoFrame(image: .ciImage(normalized), timeStamp: frame.timeStamp)
            }, patchify: patchify)
        return (clip.pixels, clip.grid)
    }

    func prepare(input: UserInput) async throws -> LMInput {
        guard input.audios.isEmpty else {
            throw VLMError.processing("Hy4 Flash does not accept audio")
        }
        guard !input.images.isEmpty || !input.videos.isEmpty else {
            return try await text.prepare(input: input)
        }
        let messages = Qwen2VLMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        let images = try input.images.map { try Self.process($0, processing: input.processing) }
        var clips = [(MLXArray, THW)]()
        for video in input.videos {
            clips.append(try await Self.process(video, processing: input.processing))
        }
        let frames = images.map(\.1)
        let grids = clips.map(\.1)
        let ids = try Self.expand(prompt, images: frames, videos: grids)
        var video: LMInput.ProcessedVideo?
        if !clips.isEmpty {
            video = .init(
                pixels: try await MediaProcessing.joinedClips(clips.map(\.0)), frames: grids)
        }
        return LMInput(
            text: .init(tokens: MLXArray(ids)),
            image: images.isEmpty
                ? nil : .init(pixels: concatenated(images.map(\.0)), frames: frames),
            video: video)
    }
}
