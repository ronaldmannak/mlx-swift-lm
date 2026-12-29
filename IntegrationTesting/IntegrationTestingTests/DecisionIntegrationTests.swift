// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

/// Skipped unless `MLX_RUN_DECISION_INTEGRATION=1`: it downloads d1-3B (6 GB), d1-omni-600M
/// (2.3 GB) and GLiDE-0.4B (0.8 GB). If you run `xcodebuild`, prefix the variable with
/// `TEST_RUNNER_`.
@Suite(
    .serialized,
    .timeLimit(.minutes(20)),
    .enabled(if: ProcessInfo.processInfo.environment["MLX_RUN_DECISION_INTEGRATION"] == "1"))
struct DecisionModelIntegrationTests {
    private let downloader = #hubDownloader()
    private let tokenizerLoader = #huggingFaceTokenizerLoader()

    @Test func d1ReadmeExamples() async throws {
        try await DecisionIntegrationTests.d1(
            downloader: downloader, tokenizerLoader: tokenizerLoader)
    }

    @Test func d1StillChats() async throws {
        try await DecisionIntegrationTests.d1Chat(
            downloader: downloader, tokenizerLoader: tokenizerLoader)
    }

    @Test func d1OmniReadmeExamples() async throws {
        try await DecisionIntegrationTests.d1Omni(
            downloader: downloader, tokenizerLoader: tokenizerLoader)
    }

    @Test func glideReadmeExample() async throws {
        try await DecisionIntegrationTests.glide(
            downloader: downloader, tokenizerLoader: tokenizerLoader)
    }
}

/// Exercise the same loader as a local checkpoint without downloading weights.
struct GLiNERTokenizerIntegrationTests {
    @Test func addedMarkersKeepTheirIDs() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        func write(_ name: String, _ contents: String) throws {
            try Data(contents.utf8).write(to: directory.appending(component: name))
        }
        try write("config.json", #"{"model_type":"gliner2","architecture":"boundary"}"#)
        try write(
            "tokenizer_config.json",
            #"{"tokenizer_class":"DebertaV2Tokenizer","bos_token":"[CLS]","unk_token":"[UNK]"}"#)
        let tokenizerJSON = """
            {
              "model":{"type":"Unigram","unk_id":0,"vocab":[["[UNK]",0],["[CLS]",0],["a",-1]]},
              "added_tokens":[
                {"id":1,"content":"[CLS]","special":true},
                {"id":3,"content":"[L]","special":true}
              ]
            }
            """
        try write("tokenizer.json", tokenizerJSON)

        let loader = #huggingFaceTokenizerLoader()
        let tokenizer = try await loader.load(from: directory)
        #expect(tokenizer.convertTokenToId("[CLS]") == 1)
        #expect(tokenizer.convertTokenToId("[L]") == 3)
        #expect(tokenizer.encode(text: "[L]", addSpecialTokens: false) == [3])
        #expect(
            try Data(contentsOf: directory.appending(component: "tokenizer.json"))
                == Data(tokenizerJSON.utf8))

        try write(
            "tokenizer.json", tokenizerJSON.replacingOccurrences(of: #""id":3"#, with: #""id":4"#))
        await #expect(throws: Tokenizers.TokenizerError.self) {
            try await loader.load(from: directory)
        }

        try write("tokenizer.json", tokenizerJSON)
        try write("config.json", #"{"model_type":"deberta-v2"}"#)
        await #expect(throws: Tokenizers.TokenizerError.self) {
            try await loader.load(from: directory)
        }
    }
}
