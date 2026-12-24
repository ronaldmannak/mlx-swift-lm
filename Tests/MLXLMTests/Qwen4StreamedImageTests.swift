// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS)
import Foundation
import MLX
import MLXScriptedLM
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Set PICO_QWEN4_STREAM to a local 35B A3B affine 4-bit directory.
final class Qwen4StreamedImageTests: XCTestCase {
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
        guard let path = ProcessInfo.processInfo.environment["PICO_QWEN4_STREAM"] else {
            throw XCTSkip("Set PICO_QWEN4_STREAM to a local 35B A3B 4-bit directory")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    private func load(vision: Bool, streamed: Bool) async throws -> any LanguageModel {
        let directory = try directory()
        var configuration = ModelConfiguration(directory: directory)
        if streamed {
            configuration.qwen4ExpertPlan = try .prepare(in: directory, cacheBytes: 2160 << 20)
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

    /// Smooth ramps on a square patch grid. Four patches become one image token.
    private func image(_ config: Qwen4MoEConfiguration, phase: Float, side: Int = 28) -> LMInput {
        let width = 3 * 2 * 16 * 16
        let ramp = MLXArray(0 ..< side * side * width).asType(.float32)
        let pixels = sin(ramp / 4096 + phase).reshaped(side * side, width)
        let placeholders = [Int32](
            repeating: Int32(config.imageTokenId), count: side * side / 4)
        let tokens =
            textTokens.prefix(40) + [Int32(config.visionStartTokenId)] + placeholders
            + textTokens.suffix(20)
        return LMInput(
            text: .init(tokens: MLXArray(Array(tokens)).reshaped(1, -1)),
            image: .init(pixels: pixels, frames: [THW(1, side, side)]))
    }

    private func check(_ a: Run, _ b: Run, _ name: String) {
        let difference = abs(a.logits - b.logits).max().item(Float.self)
        print("QWEN_IMAGE \(name) max logit difference=\(difference) tokens=\(a.tokens)")
        XCTAssertEqual(difference, 0, name)
        XCTAssertEqual(a.tokens, b.tokens, name)
    }

    func testStreamedImagesMatchResidentWeights() async throws {
        var streamed = [Run]()
        do {
            let loaded = try await load(vision: true, streamed: true)
            let model = try XCTUnwrap(loaded as? Qwen4MoE)
            let vision = model.onDemandComponents[0]
            streamed.append(try generate(model, text))
            XCTAssertFalse(vision.isLoaded, "the vision tower waits for the first image")
            let before = Memory.activeMemory
            for phase in [Float(0), 1.5] {
                streamed.append(try generate(model, image(model.config, phase: phase)))
            }
            XCTAssertTrue(vision.isLoaded)
            print("QWEN_IMAGE active MB text=\(before >> 20) images=\(Memory.activeMemory >> 20)")
            let effect = abs(streamed[1].logits - streamed[2].logits).max().item(Float.self)
            XCTAssertGreaterThan(effect, 0.1, "the image must change the reply")
            check(try generate(model, text), streamed[0], "text after images")
            for side in [28, 64, 128] {
                let input = image(model.config, phase: 0, side: side)
                eval(input.image!.pixels)
                Memory.clearCache()
                let active = Memory.activeMemory
                Memory.peakMemory = 0
                try eval(model.encodeImages(input).features)
                print(
                    "QWEN_IMAGE encoder pixels=\(side * 16) tokens=\(side * side / 4)",
                    "peak MB=\((Memory.peakMemory - active) >> 20)")
            }
            model.evict([.vision])
            check(
                try generate(model, image(model.config, phase: 0)), streamed[1], "reloaded vision")
        }
        Memory.clearCache()
        do {
            let model = try await load(vision: false, streamed: true)
            check(try generate(model, text), streamed[0], "text factory")
        }
        Memory.clearCache()
        let loaded = try await load(vision: true, streamed: false)
        let model = try XCTUnwrap(loaded as? Qwen4MoE)
        check(try generate(model, text), streamed[0], "resident text")
        for (index, phase) in [Float(0), 1.5].enumerated() {
            check(
                try generate(model, image(model.config, phase: phase)), streamed[index + 1],
                "resident image \(index)")
        }
    }
}
#endif
