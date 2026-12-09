// Copyright © 2026 PicoMLX. All rights reserved.

import CoreImage
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers
import XCTest

final class Qwen4BatchCheckpointTests: XCTestCase {
    func testTextRowsJoinAndFinishLikeSolo() async throws {
        try await checkBatchParity(withImage: false)
    }

    func testImageAndTextRowsJoinAndFinishLikeSolo() async throws {
        try await checkBatchParity(withImage: true)
    }

    /// The long row passes the sparse indexer's 2,048-token budget. In each order, the
    /// shorter generation finishes first, so the remaining row decodes after compaction.
    private func checkBatchParity(withImage: Bool) async throws {
        guard let path = ProcessInfo.processInfo.environment["MLX_QWEN4_MOE_CHECKPOINT"] else {
            throw XCTSkip("Set MLX_QWEN4_MOE_CHECKPOINT to the 4-bit Qwen4 MoE checkpoint")
        }
        let directory = URL(filePath: path)
        let loader = #huggingFaceTokenizerLoader()
        let context =
            withImage
            ? try await VLMModelFactory.shared.load(from: directory, using: loader)
            : try await LLMModelFactory.shared.load(from: directory, using: loader)
        XCTAssertTrue(context.model is any BatchDecodableModel)
        let questions = [
            withImage
                ? "Describe the shape, its color, and the background color in one sentence."
                : "List the months in order, starting with January. Use commas.",
            "Read this note: " + String(repeating: "amber maple ", count: 1025)
                + "\nNow list the numbers 1 through 30 in order, separated by commas.",
        ]
        let background = CIImage(color: .blue)
            .cropped(to: CGRect(x: 0, y: 0, width: 320, height: 224))
        let square = CIImage(color: .red)
            .cropped(to: CGRect(x: 104, y: 56, width: 112, height: 112))
        var inputs = [LMInput]()
        var prompts = [[Int]]()
        for (index, question) in questions.enumerated() {
            let input = try await context.processor.prepare(
                input: UserInput(
                    prompt: question,
                    images: withImage && index == 0
                        ? [.ciImage(square.composited(over: background))] : [],
                    additionalContext: ["enable_thinking": false, "reasoning_effort": "off"]))
            inputs.append(input)
            prompts.append(input.text.tokens.asArray(Int.self))
        }
        XCTAssertEqual(inputs[0].image != nil, withImage)
        XCTAssertGreaterThan(prompts[1].count, 2048)

        let limits = [14, 24]
        let expected = try prompts.indices.map { i in
            var iterator = try TokenIterator(
                input: inputs[i],
                model: context.model,
                parameters: GenerateParameters(maxTokens: limits[i], temperature: 0))
            var tokens = [Int]()
            while let token = iterator.next() { tokens.append(token) }
            return tokens
        }
        for first in prompts.indices {
            let second = 1 - first
            var batch = BatchTokenIterator(model: context.model)
            func insert(_ index: Int, into batch: inout BatchTokenIterator) -> Int {
                if inputs[index].image != nil {
                    return batch.insert(input: inputs[index], maxTokens: limits[index])
                }
                return batch.insert(prompt: prompts[index], maxTokens: limits[index])
            }
            let firstID = insert(first, into: &batch)
            var actual = [firstID: [Int]()]
            var sharedSteps = 0
            var survivorSteps = 0
            var finished = Set<Int>()
            var secondID: Int?

            while let events = try batch.next() {
                var decoded = Set<Int>()
                let finishedBeforeStep = finished.count
                for event in events {
                    switch event {
                    case .token(let id, let token):
                        actual[id, default: []].append(token)
                        decoded.insert(id)
                    case .finished(let id, let reason, _):
                        XCTAssertEqual(reason, .length)
                        finished.insert(id)
                    case .failed(_, let error):
                        throw error
                    case .prefill:
                        break
                    }
                }
                if decoded.count == 2 { sharedSteps += 1 }
                if finishedBeforeStep == 1 && decoded.count == 1 { survivorSteps += 1 }
                if secondID == nil, actual[firstID, default: []].count >= 2 {
                    secondID = insert(second, into: &batch)
                }
            }
            batch.synchronizeGeneration()
            print(
                "Qwen4 image=\(withImage), first row=\(first), shared decode steps=\(sharedSteps), "
                    + "survivor decode steps=\(survivorSteps)")
            XCTAssertGreaterThan(sharedSteps, 0)
            XCTAssertGreaterThan(survivorSteps, 0)
            XCTAssertEqual(finished.count, 2)
            XCTAssertEqual(actual[firstID], expected[first])
            XCTAssertEqual(actual[try XCTUnwrap(secondID)], expected[second])
        }
    }
}
