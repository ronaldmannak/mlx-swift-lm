// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXVLM

/// Loads supported decision checkpoints behind one architecture-neutral container.
///
/// The factory reads the checkpoint's configuration and picks the matching
/// implementation. Callers do not provide prompts, answer tokens, or other model details.
public final class DecisionModelFactory: Sendable {
    /// Shared factory with the standard MLX model registries.
    public static let shared = DecisionModelFactory()

    /// Create a factory.
    public init() {}

    /// Download and load a decision model by its model identifier.
    ///
    /// - Parameters:
    ///   - downloader: Provider used to download model and tokenizer files.
    ///   - tokenizerLoader: Loader used to construct the model tokenizer.
    ///   - id: Model identifier, such as `LiquidAI/d1-3B`.
    ///   - revision: Model revision to download.
    ///   - useLatest: Whether to check for a newer cached revision.
    ///   - progressHandler: Callback that receives model download progress.
    /// - Returns: An architecture-neutral decision container.
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        id: String,
        revision: String = "main",
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
    ) async throws -> DecisionContainer {
        try await loadContainer(
            from: downloader,
            using: tokenizerLoader,
            configuration: ModelConfiguration(id: id, revision: revision),
            useLatest: useLatest,
            progressHandler: progressHandler)
    }

    /// Download and load a decision model.
    ///
    /// - Parameters:
    ///   - downloader: Provider used to download model and tokenizer files.
    ///   - tokenizerLoader: Loader used to construct the model tokenizer.
    ///   - configuration: Model and tokenizer source configuration.
    ///   - useLatest: Whether to check for a newer cached revision.
    ///   - progressHandler: Callback that receives model download progress.
    /// - Returns: An architecture-neutral decision container.
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
    ) async throws -> DecisionContainer {
        let resolved = try await resolve(
            configuration: configuration,
            from: downloader,
            useLatest: useLatest,
            progressHandler: progressHandler)
        return try await loadContainer(
            resolved: resolved, modelID: configuration.name, using: tokenizerLoader)
    }

    /// Load a decision model from a local model directory.
    ///
    /// - Parameters:
    ///   - directory: Directory containing the model configuration, tokenizer, and weights.
    ///   - tokenizerLoader: Loader used to construct the model tokenizer.
    /// - Returns: An architecture-neutral decision container.
    public func loadContainer(
        from directory: URL,
        using tokenizerLoader: any TokenizerLoader
    ) async throws -> DecisionContainer {
        let resolved = ResolvedModelConfiguration(directory: directory)
        return try await loadContainer(
            resolved: resolved, modelID: resolved.name, using: tokenizerLoader)
    }

    /// Whether `directory` holds a decision checkpoint this factory loads.
    ///
    /// Reads the model configuration and any required decision metadata.
    /// Loading also requires compatible weights and a tokenizer.
    ///
    /// - Parameter directory: Directory containing the model configuration.
    /// - Returns: `false` when the configuration names no supported decision model.
    /// - Throws: `ModelFactoryError` when `config.json` is missing or malformed, or when a
    ///   ModernBERT `decision_config.json` is present but malformed. Invalid Bison or Nemotron
    ///   metadata throws a decoding error.
    public func supports(_ directory: URL) throws -> Bool {
        try loadDescriptor(ResolvedModelConfiguration(directory: directory)).architecture != nil
    }

    private func loadContainer(
        resolved: ResolvedModelConfiguration,
        modelID: String,
        using tokenizerLoader: any TokenizerLoader
    ) async throws -> DecisionContainer {
        let descriptor = try loadDescriptor(resolved)
        switch descriptor.architecture {
        case .glide:
            guard let config = descriptor.glide else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try GLiDE(configurationData: $0, config: config) }
        case .d1:
            let (model, tokenizer) = try await loadD1(
                resolved: resolved, modelID: modelID, tokenizerLoader: tokenizerLoader)
            return DecisionModelContainer(model: model, tokenizer: tokenizer)
                .decisionContainer(modelID: modelID)
        case .oneJev:
            var resolved = resolved
            resolved.messageGenerator = nil
            let factory = VLMModelFactory(
                typeRegistry: .init(creators: [
                    "qwen3_5": { data in
                        let config = try JSONDecoder.json5().decode(
                            Qwen35Configuration.self, from: data)
                        return Qwen35(forDecisions: config)
                    }
                ]),
                processorRegistry: VLMProcessorTypeRegistry.shared,
                modelRegistry: VLMRegistry.shared)
            // The slot readout only touches a few rows of the 509 MB token table.
            if resolved.embeddingStorage == .automatic { resolved.embeddingStorage = .backed }
            let context = try await factory._load(
                configuration: resolved, tokenizerLoader: tokenizerLoader)
            guard let base = context.model as? Qwen35,
                let processor = context.processor as? Qwen3VLProcessor,
                base.config.textConfiguration.tieWordEmbeddings
            else {
                throw DecisionError.unsupportedModel(
                    "OneJev requires Qwen3.5 with tied embeddings.")
            }
            let model = try OneJev(base, processor: processor, tokenizer: context.tokenizer)
            return DecisionModelContainer(model: model, tokenizer: context.tokenizer)
                .decisionContainer(modelID: modelID)
        case .clef:
            guard let config = descriptor.qwen4, let head = descriptor.clef else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: ClefTokenizerLoader()
            ) { _ in try Clef(config, head: head) }
        case .qwenDecision:
            guard let config = descriptor.qwen, let format = descriptor.qwenFormat else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { _ in QwenDecision(config.text_config, format: format) }
        case .bison:
            guard let config = descriptor.bison else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { _ in Bison(config.text_config) }
        case .nemotron:
            guard let config = descriptor.nemotron, let format = descriptor.nemotronFormat else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { _ in try NemotronDecision(config, format: format) }
        case .gliner:
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try GLiNER(configurationData: $0) }
        case .d1Omni:
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try D1Omni(configurationData: $0) }
        case nil:
            throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
        }
    }

    /// d1-3B: the LFM2-VL model and processor settings that `VLMModelFactory` loads.
    func loadD1(
        resolved: ResolvedModelConfiguration, modelID: String, tokenizerLoader: any TokenizerLoader
    ) async throws -> (D1, any Tokenizer) {
        var resolved = resolved
        // Keeps the processor unwrapped.
        resolved.messageGenerator = nil
        let context = try await VLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: tokenizerLoader)
        guard let base = context.model as? LFM2VL,
            let processor = context.processor as? LFM2VLProcessor
        else {
            throw DecisionError.unsupportedModel("\(modelID) did not load as an LFM2-VL model.")
        }
        return (D1(base, imageSettings: processor.imageSettings), context.tokenizer)
    }

    /// Load a decision model that has no generative counterpart: build it from `config.json`
    /// with `create`, load its weights and tokenizer, and wrap it.
    func loadDecisionModel(
        resolved: ResolvedModelConfiguration,
        modelID: String,
        using tokenizerLoader: any TokenizerLoader,
        create: (Data) throws -> any DecisionModel
    ) async throws -> DecisionContainer {
        let modelDirectory = resolved.modelDirectory
        let configurationURL = modelDirectory.appending(component: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configurationURL)
        } catch {
            throw ModelFactoryError.configurationFileError(
                configurationURL.lastPathComponent, resolved.name, error)
        }

        let baseConfig: BaseConfiguration
        let model: any DecisionModel
        do {
            baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
            model = try create(configData)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, resolved.name, error)
        }

        async let tokenizerTask = tokenizerLoader.load(from: resolved.tokenizerDirectory)
        try await loadWeights(
            modelDirectory: modelDirectory, model: model,
            perLayerQuantization: baseConfig.perLayerQuantization,
            weightFileSelection: resolved.weightFileSelection,
            excludedComponents: resolved.excludedComponents,
            embeddingStorage: resolved.embeddingStorage)
        let tokenizer = try await tokenizerTask
        try model.validate(tokenizer: tokenizer)
        return DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: modelID)
    }

    private func loadDescriptor(_ resolved: ResolvedModelConfiguration) throws
        -> DecisionDescriptor
    {
        let url = resolved.modelDirectory.appending(component: "config.json")
        var descriptor: DecisionDescriptor
        do {
            descriptor = try JSONDecoder.json5().decode(
                DecisionDescriptor.self, from: Data(contentsOf: url))
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                url.lastPathComponent, resolved.name, error)
        } catch {
            throw ModelFactoryError.configurationFileError(
                url.lastPathComponent, resolved.name, error)
        }
        if let qwen4 = descriptor.qwen4, qwen4.text.hiddenSize == 2048,
            qwen4.text.vocabularySize == 248320, !qwen4.text.tieWordEmbeddings
        {
            let dir = resolved.modelDirectory
            if let data = try? Data(contentsOf: dir.appending(component: "joint_head_config.json")),
                let head = try? JSONDecoder().decode(ClefConfiguration.self, from: data),
                head.supported, (try? qwen4.validateModelConfiguration()) != nil,
                ["joint_head.safetensors", "tiktoken.model"].allSatisfy({
                    FileManager.default.fileExists(atPath: dir.appending(component: $0).path)
                })
            {
                descriptor.clef = head
            }
        }
        if descriptor.bison != nil {
            let url = resolved.modelDirectory.appending(component: "readout.json")
            if let data = try? Data(contentsOf: url) {
                descriptor.bisonReadout = try JSONDecoder().decode(
                    BisonConfiguration.Readout.self, from: data)
            }
        }
        if descriptor.nemotron?.supported == true {
            let url = resolved.modelDirectory.appending(component: "decision.json")
            if let data = try? Data(contentsOf: url) {
                descriptor.nemotronFormat = try JSONDecoder().decode(
                    NemotronDecisionFormat.self, from: data)
            }
        }
        if descriptor.modelType == "qwen3_5" {
            if let config = descriptor.qwen, config.supported {
                let directory = resolved.modelDirectory
                if let style = Decider.load(directory: directory, config: config.text_config) {
                    descriptor.qwenFormat = style
                }
                if let style = GLiDE27.load(directory: directory, config: config.text_config) {
                    descriptor.qwenFormat = style
                }
                if let style = Valen.load(directory: directory, config: config.text_config) {
                    descriptor.qwenFormat = style
                }
                let readout = directory.appending(component: "readout.json")
                if let layout = descriptor.baseLabs, let data = try? Data(contentsOf: readout),
                    let head = try? JSONDecoder().decode(
                        BisonConfiguration.Readout.self, from: data),
                    layout.supports(config.text_config, readout: head)
                {
                    descriptor.qwenFormat = layout
                }
            }
            struct DecisionConfig: Decodable {
                let format_id: String
            }
            let marker = resolved.modelDirectory.appending(component: "decision_config.json")
            descriptor.formatID = try? JSONDecoder().decode(
                DecisionConfig.self, from: Data(contentsOf: marker)
            ).format_id
        }
        if descriptor.modelType == "modernbert" {
            let sidecar = resolved.modelDirectory.appending(component: "decision_config.json")
            // Optional: a ModernBERT checkpoint without it is not a GLiDE decision model.
            if let data = try? Data(contentsOf: sidecar) {
                do {
                    descriptor.glide = try JSONDecoder().decode(
                        GLiDEConfiguration.self, from: data)
                } catch let error as DecodingError {
                    throw ModelFactoryError.configurationDecodingError(
                        sidecar.lastPathComponent, resolved.name, error)
                }
            }
        }
        return descriptor
    }
}

enum DecisionArchitecture: Sendable, Equatable {
    /// LiquidAI d1: LFM2-VL weights with an answer-slot readout.
    case d1
    /// LiquidAI d1-omni: a bidirectional trunk with a decision head.
    case d1Omni
    case glide
    /// OneJev reads answer labels from the tied Qwen3.5 embedding table.
    case oneJev
    case gliner
    case nemotron
    case bison
    case qwenDecision
    case clef
}

/// The configuration fields that select a decision architecture.
struct DecisionDescriptor: Decodable, Sendable {
    var modelType: String
    var autoModel: String?
    var glide: GLiDEConfiguration?
    var formatID: String?
    var qwen4: Qwen4ExpConfiguration?
    var clef: ClefConfiguration?
    var qwen: QwenDecisionConfig?
    var qwenFormat: (any QwenDecisionFormat)?
    var baseLabs: BaseLabs?
    var bison: BisonConfiguration?
    var bisonReadout: BisonConfiguration.Readout?
    var nemotron: NemotronDecisionConfiguration?
    var nemotronFormat: NemotronDecisionFormat?
    private var supportsGLiNER = false

    /// The decision architecture to load.
    var architecture: DecisionArchitecture? {
        switch modelType {
        case "lfm2_vl", "lfm2-vl":
            autoModel?.hasSuffix("D1Model") == true ? .d1 : nil
        case "modernbert":
            glide?.supported == true ? .glide : nil
        case "qwen3_5" where formatID == "onejev-slot-v2":
            .oneJev
        case "qwen4_moe" where clef?.supported == true:
            .clef
        case "qwen3_5" where qwenFormat != nil:
            .qwenDecision
        case "gemma4":
            if let bison, let bisonReadout, bison.supports(bisonReadout) { .bison } else { nil }
        case "ministral3" where nemotron?.supported == true && nemotronFormat?.supported == true:
            .nemotron
        case "gliner2":
            supportsGLiNER ? .gliner : nil
        case "d1_omni":
            .d1Omni
        default:
            nil
        }
    }

    var unsupportedMessage: String {
        let autoModel = autoModel.map { " with AutoModel '\($0)'" } ?? ""
        return "Unsupported decision model type '\(modelType)'\(autoModel)."
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case autoMap = "auto_map"
    }

    private enum AutoMapKeys: String, CodingKey {
        case autoModel = "AutoModel"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decode(String.self, forKey: .modelType)
        if modelType == "qwen4_moe" {
            qwen4 = try? Qwen4ExpConfiguration(from: decoder)
        }
        if modelType == "qwen3_5" {
            qwen = try? QwenDecisionConfig(from: decoder)
            baseLabs = try? BaseLabs(from: decoder)
        }
        if modelType == "gemma4" {
            bison = try? BisonConfiguration(from: decoder)
        }
        if modelType == "ministral3" {
            nemotron = try? NemotronDecisionConfiguration(from: decoder)
        }
        if modelType == "gliner2" {
            supportsGLiNER = (try? GLiNERConfiguration(from: decoder))?.supported == true
        }
        // auto_map entries can be lists; only a string AutoModel names a class.
        let autoMap = try? container.nestedContainer(keyedBy: AutoMapKeys.self, forKey: .autoMap)
        autoModel = try? autoMap?.decodeIfPresent(String.self, forKey: .autoModel)
    }
}
