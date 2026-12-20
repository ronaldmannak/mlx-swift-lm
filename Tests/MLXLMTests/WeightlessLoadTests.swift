// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Declares its chat conventions the way a real architecture does.
private final class ConventionDeclaringModel: Module, LanguageModel, KVCacheDimensionProvider {
    let kvHeads: [Int] = []
    @ModuleInfo(key: "layer") var layer: Linear

    override init() {
        _layer.wrappedValue = Linear(2, 2, bias: false)
    }

    var toolCallFormat: ToolCallFormat? { .qwen35 }
    var reasoningConfig: ReasoningConfig? { .alwaysOnThinking }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray { input }
}

private struct WeightlessTokenizer: Tokenizer {
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [4, 5, 6] }
}

private struct WeightlessTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer { WeightlessTokenizer() }
}

private struct WeightlessProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([Int32(1)]))
    }
}

/// An app whose model another engine runs still gets the tokenizer, processor and chat
/// conventions a full load resolves, without reading the weights.
@Suite
struct WeightlessLoadTests {
    @Test("Both factories resolve conventions and read no weights", arguments: [false, true])
    func factoriesResolveWithoutWeights(vision: Bool) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "WeightlessLoad-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"weightless","eos_token_id":[7,8]}"#.utf8)
            .write(to: directory.appending(component: "config.json"))
        try Data(#"{"processor_class":"WeightlessProcessor"}"#.utf8)
            .write(to: directory.appending(component: "processor_config.json"))
        // Reading this file would throw, so a load that succeeds read no weights.
        try Data().write(to: directory.appending(component: "model.safetensors"))

        var configuration = ResolvedModelConfiguration(directory: directory)
        configuration.weightFileSelection = .none
        let registry = ModelTypeRegistry<LanguageModel>(creators: [
            "weightless": { _ in ConventionDeclaringModel() }
        ])
        let context: ModelContext
        if vision {
            let factory = VLMModelFactory(
                typeRegistry: registry,
                processorRegistry: ProcessorTypeRegistry(creators: [
                    "WeightlessProcessor": { _, _ in WeightlessProcessor() }
                ]), modelRegistry: AbstractModelRegistry(),
                processorLoadingRegistry: VLMProcessorLoadingRegistry())
            context = try await factory._load(
                configuration: configuration, tokenizerLoader: WeightlessTokenizerLoader())
        } else {
            let factory = LLMModelFactory(
                typeRegistry: registry, modelRegistry: AbstractModelRegistry())
            context = try await factory._load(
                configuration: configuration, tokenizerLoader: WeightlessTokenizerLoader())
        }

        #expect(context.configuration.toolCallFormat == .qwen35)
        #expect(context.configuration.reasoningConfig == .alwaysOnThinking)
        #expect(context.configuration.eosTokenIds == [7, 8])
        let prompt = try await context.processor.prepare(input: UserInput(prompt: "Hi"))
        #expect(prompt.text.tokens.size > 0)
    }
}
