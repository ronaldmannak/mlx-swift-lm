// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class Qwen3VLProcessorTests: XCTestCase {

    private struct ProcessorTokenizer: Tokenizer {
        let promptTokens: [Int]

        var bosToken: String? = nil
        var eosToken: String? = nil
        var unknownToken: String? = nil

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            if text.contains("<|vision_start|>") {
                return [90, 91, 92] + (addSpecialTokens ? [99] : [])
            }
            return [1, 2, 3]
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            promptTokens
        }
    }

    private func makeProcessor(promptTokens: [Int]) throws -> Qwen3VLProcessor {
        let json = """
            {
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5],
              "min_pixels": 1024,
              "max_pixels": 1024,
              "merge_size": 2,
              "patch_size": 16,
              "temporal_patch_size": 2,
              "image_processor_type": "Qwen2VLImageProcessor"
            }
            """
        let config = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self, from: Data(json.utf8))
        return Qwen3VLProcessor(
            config, tokenizer: ProcessorTokenizer(promptTokens: promptTokens))
    }

    func testTextOnlyInputDoesNotCarryRedundantAttentionMask() async throws {
        let processor = try makeProcessor(promptTokens: [1, 2, 3])

        let prepared = try await processor.prepare(input: UserInput(prompt: "hello"))

        XCTAssertEqual(prepared.text.tokens.shape, [1, 3])
        XCTAssertNil(prepared.text.mask)
        XCTAssertNil(prepared.image)
        XCTAssertNil(prepared.video)
    }

    /// No Qwen VL model reads the mask, and a mask stops `ChatSession` from reusing the
    /// cache, so a follow-up to an image would prefill the whole conversation again.
    func testImageInputCarriesNoAttentionMaskAndKeepsMediaPayload() async throws {
        let json = Data(
            """
            {
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5],
              "min_pixels": 1024,
              "max_pixels": 1024,
              "merge_size": 2,
              "patch_size": 16,
              "temporal_patch_size": 2,
              "image_processor_type": "Qwen2VLImageProcessor"
            }
            """.utf8)
        let tokenizer = ProcessorTokenizer(promptTokens: [90, 91, 92])
        let processors: [(String, any UserInputProcessor)] = [
            (
                "Qwen2VL",
                Qwen2VLProcessor(
                    try JSONDecoder().decode(Qwen2VLProcessorConfiguration.self, from: json),
                    tokenizer: tokenizer)
            ),
            (
                "Qwen25VL",
                Qwen25VLProcessor(
                    try JSONDecoder().decode(Qwen25VLProcessorConfiguration.self, from: json),
                    tokenizer: tokenizer)
            ),
            (
                "Qwen3VL",
                Qwen3VLProcessor(
                    try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: json),
                    tokenizer: tokenizer)
            ),
        ]
        let image = CIImage(color: .black).cropped(
            to: CGRect(x: 0, y: 0, width: 32, height: 32))
        var input = UserInput(prompt: "describe", images: [.ciImage(image)])
        input.processing = .init(minPixels: 1024, maxPixels: 1024)

        for (name, processor) in processors {
            let prepared = try await processor.prepare(input: input)

            XCTAssertEqual(prepared.text.tokens.asArray(Int32.self), [90, 91, 92], name)
            XCTAssertNil(prepared.text.mask, name)
            XCTAssertNotNil(prepared.image, name)
            XCTAssertNil(prepared.video, name)
        }
    }

    /// Encodes the three vision tokens as one id each and other text by character.
    private struct VideoTokenizer: Tokenizer {
        static let special = [
            "<|vision_start|>": 90_000, "<|video_pad|>": 91_000, "<|vision_end|>": 92_000,
        ]

        var bosToken: String? = nil
        var eosToken: String? = nil
        var unknownToken: String? = nil

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var ids = [Int]()
            var rest = Substring(text)
            while let first = rest.unicodeScalars.first {
                if let (token, id) = Self.special.first(where: { rest.hasPrefix($0.key) }) {
                    ids.append(id)
                    rest = rest.dropFirst(token.count)
                } else {
                    ids.append(Int(first.value))
                    rest = rest.dropFirst()
                }
            }
            return ids
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            encode(text: "a<|vision_start|><|video_pad|><|vision_end|>b", addSpecialTokens: false)
        }
    }

    /// The reference puts the time before each pair of frames and wraps each pair on its own.
    func testVideoPromptShowsTheTimeOfEachFramePair() async throws {
        let config = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self,
            from: Data(
                """
                {
                  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                  "min_pixels": 65536, "max_pixels": 16777216, "merge_size": 2,
                  "patch_size": 16, "temporal_patch_size": 2,
                  "image_processor_type": "Qwen2VLImageProcessor"
                }
                """.utf8))
        let tokenizer = VideoTokenizer()
        let image = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
        // Four of the five frames are read, at 0, 0.5, 1 and 2 seconds.
        let frames = (0 ..< 5).map {
            VideoFrame(
                image: .ciImage(image), timeStamp: CMTime(value: Int64($0) * 300, timescale: 600))
        }
        let prepared = try await Qwen3VLProcessor(config, tokenizer: tokenizer).prepare(
            input: UserInput(prompt: "describe", videos: [.frames(frames)]))

        let grid = try XCTUnwrap(prepared.video?.frames?.first)
        XCTAssertEqual([grid.t, grid.h, grid.w], [2, 4, 4])
        let span =
            "<|vision_start|>" + String(repeating: "<|video_pad|>", count: 4) + "<|vision_end|>"
        XCTAssertEqual(
            prepared.text.tokens.asArray(Int.self),
            tokenizer.encode(
                text: "a<0.2 seconds>\(span)<1.5 seconds>\(span)b", addSpecialTokens: false))
    }

    func testVideoFramesShareTheClipBudget() {
        func tokens(_ frames: Int) -> Int {
            Qwen3VLProcessor.videoFramePixels(frames: frames, factor: 32, temporalPatchSize: 2)
                / 1024
        }
        XCTAssertEqual(tokens(4), 768)
        XCTAssertEqual(tokens(32), 768)
        XCTAssertEqual(tokens(96), 256)
        XCTAssertEqual(tokens(768), 32)
        XCTAssertEqual(tokens(3), 576)
    }

    func testVideoPositionsRestartAtEachFramePair() {
        let ids: [Int32] = [7, 1, 3, 3, 3, 3, 2, 8, 1, 3, 3, 3, 3, 2, 9]
        let (positions, deltas) = Qwen3VLLanguage.getRopeIndex(
            inputIds: MLXArray(ids).expandedDimensions(axis: 0), imageGridTHW: nil,
            videoGridTHW: [THW(2, 4, 4)], spatialMergeSize: 2, imageTokenId: 4, videoTokenId: 3,
            visionStartTokenId: 1)
        XCTAssertEqual(
            positions[0, 0].asArray(Int.self), [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 7, 7, 9, 10])
        XCTAssertEqual(
            positions[1, 0].asArray(Int.self), [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9, 10])
        XCTAssertEqual(
            positions[2, 0].asArray(Int.self), [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9, 10])
        XCTAssertEqual(deltas.asArray(Int.self), [-4])
    }
}
