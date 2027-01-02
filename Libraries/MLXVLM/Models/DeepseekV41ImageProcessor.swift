// Copyright © 2026 Apple Inc.
//
// Geometry and patch order follow deepseek-ai/DeepSeek-V4.1-Flash's image_processor.py.

import CoreImage
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

struct DeepseekV41ProcessorResolver: VLMProcessorLoadingResolver {
    func fallbackProcessorConfiguration(for context: VLMProcessorLoadingContext)
        -> VLMProcessorConfiguration?
    {
        guard context.modelType == "deepseek_v41" else { return nil }
        return .init(data: context.configurationData, processorType: "DeepseekV41Processor")
    }
}

private struct DeepseekV41MessageGenerator: MessageGenerator {
    func generate(message: Chat.Message) -> Message {
        var raw = DefaultMessageGenerator().generate(message: message)
        if !message.images.isEmpty {
            raw["content"] = contentParts(for: message, layout: .imagesThenText)
        }
        return raw
    }
}

struct DeepseekV41ImageProcessor: UserInputProcessor {
    let config: DeepseekV41VisionConfiguration
    let tokenizer: any Tokenizer

    /// Fit the downsampled grid, row separators and two delimiters into the token budget.
    func plan(width: Int, height: Int) throws -> THW {
        guard width > 0, height > 0, width <= Int(Int32.max), height <= Int(Int32.max) else {
            throw VLMError.imageProcessingFailure("Invalid image size")
        }
        var w = Double(width)
        var h = Double(height)
        if let ratio = config.maxWHRatio { w = min(w, h * Double(ratio)) }
        if w * h < Double(config.minPixels) {
            let scale = sqrt(Double(config.minPixels) / (w * h))
            w = floor(w * scale)
            h = floor(h * scale)
        }
        let p = Double(config.patchSize)
        var frame = THW(1, Int(ceil(h / p)), Int(ceil(w / p)))
        let budget = config.maxImageTokens
        if config.tokenCount(frame) > budget {
            let aspect = h / w
            let columns = sqrt(Double(budget - 2) / aspect + 0.25) - 0.5
            let rows = columns * aspect
            let d = config.downsampleRatio
            if columns < 1 {
                frame = THW(1, (budget - 2) / 2 * d, d)
            } else if rows < 1 {
                frame = THW(1, d, (budget - 3) * d)
            } else {
                let scale = min(floor(columns) * p * Double(d) / w, floor(rows) * p * Double(d) / h)
                frame = THW(1, Int(floor(h * scale / p)), Int(floor(w * scale / p)))
            }
        }
        guard frame.h > 0, frame.w > 0, config.tokenCount(frame) <= budget,
            frame.h <= Int(Int32.max) / frame.w / config.patchSize / config.patchSize / 3
        else { throw VLMError.imageProcessingFailure("DeepSeek image exceeds patch budget") }
        return frame
    }

    func preprocess(_ image: CIImage, processing: UserInput.Processing) throws -> (MLXArray, THW) {
        let source = MediaProcessing.apply(image, processing: processing)
        let size = source.extent.size
        guard size.width >= 1, size.height >= 1, size.width <= CGFloat(Int32.max),
            size.height <= CGFloat(Int32.max)
        else {
            throw VLMError.imageProcessingFailure("Invalid image extent")
        }
        let frame = try plan(width: Int(size.width), height: Int(size.height))
        let p = config.patchSize
        let width = frame.w * p
        let height = frame.h * p
        let stretch = config.maxWHRatio.map { size.width >= size.height * CGFloat($0) } ?? false
        let scale = min(CGFloat(width) / size.width, CGFloat(height) / size.height)
        let w = stretch ? width : max(1, Int((size.width * scale).rounded(.toNearestOrEven)))
        let h = stretch ? height : max(1, Int((size.height * scale).rounded(.toNearestOrEven)))
        let origin = source.transformed(
            by: .init(translationX: -source.extent.minX, y: -source.extent.minY))
        let scaled = MediaProcessing.resampleBicubic(
            MediaProcessing.inSRGBToneCurveSpace(origin), to: CGSize(width: w, height: h))
        var rgb = clip(MediaProcessing.asMLXArray(scaled), min: 0, max: 1)
        if w != width || h != height {
            let x = Int((Double(width - w) / 2).rounded(.toNearestOrEven))
            let y = Int((Double(height - h) / 2).rounded(.toNearestOrEven))
            let padded = MLXArray.full([1, 3, height, width], values: MLXArray(Float(127) / 255))
            padded[0..., 0..., y ..< y + h, x ..< x + w] = rgb
            rgb = padded
        }
        let patches = (rgb * 2 - 1).reshaped(3, frame.h, p, frame.w, p)
            .transposed(1, 3, 0, 2, 4).reshaped(frame.product, 3 * p * p)
        return (patches, frame)
    }

    func prepare(input: UserInput) throws -> LMInput {
        guard input.videos.isEmpty, input.audios.isEmpty else {
            throw VLMError.processing("DeepSeek V4.1 supports images and text")
        }
        let generator = DeepseekV41MessageGenerator()
        let messages = generator.generate(from: input)
        let processor = DeepseekV41Processor(
            tokenizer: tokenizer, messageGenerator: generator
        )
        let (tokens, primed) = try processor.encode(
            input: input, messages: messages, allowImages: true)
        let id = config.imageTokenId
        guard tokens.filter({ $0 == id }).count == input.images.count else {
            throw VLMError.processing(
                "DeepSeek image placeholders do not match the supplied images")
        }
        if input.images.isEmpty {
            var result = LMInput(tokens: MLXArray(tokens))
            result.reasoningPrimed = primed
            result.toolCopySource = processor.toolSource(messages)
            return result
        }
        var pixels = [MLXArray]()
        var frames = [THW]()
        var expanded = [Int]()
        for token in tokens {
            if token == id {
                let (patches, frame) = try preprocess(
                    input.images[frames.count].asCIImage(), processing: input.processing)
                pixels.append(patches)
                frames.append(frame)
                expanded.append(contentsOf: repeatElement(id, count: config.tokenCount(frame)))
            } else {
                expanded.append(token)
            }
        }
        var result = LMInput(
            text: .init(tokens: MLXArray(expanded)),
            image: .init(pixels: concatenated(pixels), frames: frames))
        result.reasoningPrimed = primed
        return result
    }
}
