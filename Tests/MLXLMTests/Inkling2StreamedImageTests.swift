// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Foundation
import MLX
import MLXScriptedLM
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Set PICO_INKLING_STREAM to the local Inkling 2 Mini oQ3e directory.
final class Inkling2StreamedImageTests: XCTestCase {
    private struct TokenizerLoaderStub: MLXLMCommon.TokenizerLoader {
        func load(from directory: URL) async throws -> any Tokenizer {
            PseudoWordTokenizer(vocabularySize: 65_536)
        }
    }

    private struct Run {
        let logits: MLXArray
        let tokens: [Int]
    }

    private func directory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["PICO_INKLING_STREAM"] else {
            throw XCTSkip("Set PICO_INKLING_STREAM to the local oQ3e directory")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    private func load(vision: Bool, streamed: Bool) async throws -> any LanguageModel {
        let directory = try directory()
        var configuration = ModelConfiguration(directory: directory)
        if streamed {
            configuration.inkling2ExpertPlan = try .prepare(in: directory, cacheBytes: 4 << 30)
        }
        let resolved = configuration.resolved(
            modelDirectory: directory, tokenizerDirectory: directory)
        if vision {
            return try await VLMModelFactory.shared._load(
                configuration: resolved, tokenizerLoader: TokenizerLoaderStub()
            ).model
        }
        return try await LLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: TokenizerLoaderStub()
        ).model
    }

    /// Greedy tokens after `input`, with the logits of the first one.
    private func generate(_ model: any LanguageModel, _ input: LMInput) throws -> Run {
        let cache = try model.newCache(parameters: nil)
        var logits: MLXArray
        switch try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: 128)) {
        case .logits(let output): logits = output.logits[0, -1]
        case .tokens(let rest):
            logits = model(rest.tokens.reshaped(1, -1), cache: cache)[0, -1]
        }
        let first = logits.asType(.float32)
        eval(first)
        var tokens = [Int]()
        for _ in 0 ..< 12 {
            let token = logits.argMax().item(Int.self)
            tokens.append(token)
            logits = model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)[0, -1]
        }
        return Run(logits: first, tokens: tokens)
    }

    private var textTokens: [Int32] { (0 ..< 300).map { Int32(1000 + ($0 * 37) % 5000) } }
    private var text: LMInput { LMInput(tokens: MLXArray(textTokens)) }

    /// Smooth ramps on a square image. Each 40-pixel block becomes one image token.
    private func image(_ config: Inkling2Configuration, phase: Float, blocks: Int = 10) -> LMInput {
        let side = blocks * 40
        let ramp = MLXArray(0 ..< 3 * side * side).asType(.float32)
        let placeholders = [Int32](
            repeating: Int32(config.imageTokenId), count: blocks * blocks)
        let tokens = textTokens.prefix(40) + placeholders + textTokens.suffix(20)
        return LMInput(
            text: .init(tokens: MLXArray(Array(tokens)).reshaped(1, -1)),
            image: .init(pixels: sin(ramp / 4096 + phase), frames: [THW(1, side, side)]))
    }

    private func check(_ a: Run, _ b: Run, _ name: String) {
        let difference = abs(a.logits - b.logits).max().item(Float.self)
        print("INKLING_IMAGE \(name) max logit difference=\(difference) tokens=\(a.tokens)")
        XCTAssertEqual(difference, 0, name)
        XCTAssertEqual(a.tokens, b.tokens, name)
    }

    func testStreamedImagesMatchResidentWeights() async throws {
        var streamed = [Run]()
        do {
            let loaded = try await load(vision: true, streamed: true)
            let model = try XCTUnwrap(loaded as? Inkling2VLM)
            streamed.append(try generate(model, text))
            let before = Memory.activeMemory
            for phase in [Float(0), 1.5] {
                streamed.append(try generate(model, image(model.configuration, phase: phase)))
            }
            print(
                "INKLING_IMAGE active MB text=\(before >> 20) images=\(Memory.activeMemory >> 20)")
            let effect = abs(streamed[1].logits - streamed[2].logits).max().item(Float.self)
            XCTAssertGreaterThan(effect, 0.1, "the image must change the reply")
            check(try generate(model, text), streamed[0], "text after images")
            for blocks in [10, 25, 35] {
                let input = image(model.configuration, phase: 0, blocks: blocks)
                eval(input.image!.pixels)
                Memory.clearCache()
                let active = Memory.activeMemory
                Memory.peakMemory = 0
                try eval(model.encodeImages(input).features)
                print(
                    "INKLING_IMAGE encoder pixels=\(blocks * 40) tokens=\(blocks * blocks)",
                    "peak MB=\((Memory.peakMemory - active) >> 20)")
            }
        }
        Memory.clearCache()
        do {
            let model = try await load(vision: false, streamed: true)
            check(try generate(model, text), streamed[0], "text factory")
        }
        Memory.clearCache()
        let loaded = try await load(vision: true, streamed: false)
        let model = try XCTUnwrap(loaded as? Inkling2VLM)
        check(try generate(model, text), streamed[0], "resident text")
        for (index, phase) in [Float(0), 1.5].enumerated() {
            check(
                try generate(model, image(model.configuration, phase: phase)), streamed[index + 1],
                "resident image \(index)")
        }
    }
}
#endif
