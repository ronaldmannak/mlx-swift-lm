// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum VLMError: LocalizedError, Equatable {
    case imageRequired
    case maskRequired
    case singleImageAllowed
    case singleVideoAllowed
    case singleMediaTypeAllowed
    case imageProcessingFailure(String)
    case processing(String)
    case noVideoTrackFound
    case videoNotDecodable

    public var errorDescription: String? {
        switch self {
        case .imageRequired:
            return String(localized: "An image is required for this operation.")
        case .maskRequired:
            return String(localized: "An image mask is required for this operation.")
        case .singleImageAllowed:
            return String(localized: "Only a single image is allowed for this operation.")
        case .singleVideoAllowed:
            return String(localized: "Only a single video is allowed for this operation.")
        case .singleMediaTypeAllowed:
            return String(
                localized:
                    "Only a single media type (image or video) is allowed for this operation.")
        case .imageProcessingFailure(let details):
            return String(localized: "Failed to process the image: \(details)")
        case .processing(let details):
            return String(localized: "Processing error: \(details)")
        case .noVideoTrackFound:
            return String(localized: "Video file has no video tracks.")
        case .videoNotDecodable:
            return String(localized: "Video file not decodable.")
        }
    }
}

public struct BaseProcessorConfiguration: Codable, Sendable {
    public let processorClass: String

    enum CodingKeys: String, CodingKey {
        case processorClass = "processor_class"
    }
}

/// Creates a function that loads a configuration file and instantiates a model with the proper configuration
private func create<C: Decodable, M>(
    _ configurationType: C.Type, _ modelInit: @escaping (C) -> M
) -> (Data) throws -> M {
    { data in
        let configuration = try JSONDecoder.json5().decode(C.self, from: data)
        if let validating = configuration as? ModelConfigurationValidating {
            try validating.validateModelConfiguration()
        }
        return modelInit(configuration)
    }
}

private func create<C: Decodable, P>(
    _ configurationType: C.Type,
    _ processorInit:
        @escaping (
            C,
            any Tokenizer
        ) -> P
) -> (Data, any Tokenizer) throws -> P {
    { data, tokenizer in
        let configuration = try JSONDecoder.json5().decode(C.self, from: data)
        if let validating = configuration as? ModelConfigurationValidating {
            try validating.validateModelConfiguration()
        }
        return processorInit(configuration, tokenizer)
    }
}

/// Registry of model type, e.g 'llama', to functions that can instantiate the model from configuration.
///
/// Typically called via ``VLMModelFactory/load(from:using:configuration:useLatest:progress:)``.
public enum VLMTypeRegistry {

    /// Shared instance with default model types.
    public static let shared: ModelTypeRegistry<LanguageModel> = .init(creators: [
        "paligemma": create(PaliGemmaConfiguration.self, PaliGemma.init),
        "qwen2_vl": create(Qwen2VLConfiguration.self, Qwen2VL.init),
        "qwen2_5_vl": create(Qwen25VLConfiguration.self, Qwen25VL.init),
        "qwen3_vl": create(Qwen3VLConfiguration.self, Qwen3VL.init),
        "qwen3_vl_moe": create(Qwen3VLMoEConfiguration.self, Qwen3VLMoE.init),
        "qwen3_5": create(Qwen35Configuration.self, Qwen35.init),
        "qwen3_5_moe": create(Qwen35Configuration.self, Qwen35MoE.init),
        "qwen3_8": create(Qwen35Configuration.self, Qwen35.init),
        "qwen3_8_moe": create(Qwen35Configuration.self, Qwen35MoE.init),
        "deepseek_v41": create(DeepseekV41VLMConfiguration.self, DeepseekV41VLM.init),
        "qwen4_moe": create(Qwen4MoEConfiguration.self, Qwen4MoE.init),
        "prism_hadamard_qwen35": createPrismHadamardQwen35Model,
        "idefics3": create(Idefics3Configuration.self, Idefics3.init),
        "gemma3": create(Gemma3Configuration.self, Gemma3.init),
        "gemma4": create(Gemma4Configuration.self, Gemma4.init),
        "gemma4_unified": create(Gemma4UnifiedConfiguration.self, Gemma4Unified.init),
        "diffusion_gemma": create(DiffusionGemmaVLMConfiguration.self, DiffusionGemma.init),
        "smolvlm": create(SmolVLM2Configuration.self, SmolVLM2.init),
        "fastvlm": create(FastVLMConfiguration.self, FastVLM.init),
        "llava_qwen2": create(FastVLMConfiguration.self, FastVLM.init),
        "pixtral": create(PixtralConfiguration.self, PixtralVLM.init),
        "mistral3": create(Mistral3VLMConfiguration.self, Mistral3VLM.init),
        "lfm3_vl": create(LFM3VLConfiguration.self, LFM3VL.init),
        "lfm2_vl": create(LFM2VLConfiguration.self, LFM2VL.init),
        "lfm2-vl": create(LFM2VLConfiguration.self, LFM2VL.init),
        "glm_ocr": create(GlmOcrConfiguration.self, GlmOcr.init),
        "muse_glimmer": create(MuseGlimmerConfiguration.self, MuseGlimmer.init),
        "inkling2": create(Inkling2Configuration.self, Inkling2VLM.init),
        "inkling2_loop": create(Inkling2Configuration.self, Inkling2VLM.init),
        "granite_docling": create(GraniteDoclingConfiguration.self, GraniteDocling.init),
        "qwen4_exp": create(Qwen4MoEConfiguration.self, Qwen4MoE.init),
    ])
}

public enum VLMProcessorTypeRegistry {

    /// Shared instance with default processor types.
    public static let shared: ProcessorTypeRegistry = .init(creators: [
        "PaliGemmaProcessor": create(
            PaliGemmaProcessorConfiguration.self, PaliGemmaProcessor.init),
        "Qwen2VLProcessor": create(
            Qwen2VLProcessorConfiguration.self, Qwen2VLProcessor.init),
        "Qwen2_5_VLProcessor": create(
            Qwen25VLProcessorConfiguration.self, Qwen25VLProcessor.init),
        "Qwen3VLProcessor": create(
            Qwen3VLProcessorConfiguration.self, Qwen3VLProcessor.init),
        "Qwen3_5VLProcessor": create(
            Qwen3VLProcessorConfiguration.self, Qwen3VLProcessor.init),
        "Qwen3_5_VLProcessor": create(
            Qwen3VLProcessorConfiguration.self, Qwen3VLProcessor.init),
        "Qwen3_8VLProcessor": create(
            Qwen3VLProcessorConfiguration.self, Qwen3VLProcessor.init),
        "Qwen3_8_VLProcessor": create(
            Qwen3VLProcessorConfiguration.self, Qwen3VLProcessor.init),
        "DeepseekV41Processor": create(
            DeepseekV41VisionConfiguration.self, DeepseekV41ImageProcessor.init),
        "Idefics3Processor": create(
            Idefics3ProcessorConfiguration.self, Idefics3Processor.init),
        "Gemma3Processor": create(
            Gemma3ProcessorConfiguration.self, Gemma3Processor.init),
        "Gemma4Processor": create(
            Gemma4ProcessorConfiguration.self, Gemma4Processor.init),
        "Gemma4UnifiedProcessor": create(
            Gemma4UnifiedProcessorConfiguration.self, Gemma4UnifiedProcessor.init),
        "DiffusionGemma4Processor": create(
            DiffusionGemma4ProcessorConfiguration.self, DiffusionGemma4Processor.init),
        "SmolVLMProcessor": create(
            SmolVLMProcessorConfiguration.self, SmolVLMProcessor.init),
        "FastVLMProcessor": create(
            FastVLMProcessorConfiguration.self, FastVLMProcessor.init),
        "PixtralProcessor": create(
            PixtralProcessorConfiguration.self, PixtralProcessor.init),
        "Mistral3Processor": create(
            Mistral3VLMProcessorConfiguration.self, Mistral3VLMProcessor.init),
        "Lfm3VlProcessor": create(LFM3VLProcessorConfiguration.self, LFM3VLProcessor.init),
        "Lfm2VlProcessor": create(
            LFM2VLProcessorConfiguration.self, LFM2VLProcessor.init),
        "Glm46VProcessor": create(
            GlmOcrProcessorConfiguration.self, GlmOcrProcessor.init),
        "MuseGlimmerProcessor": create(
            MuseGlimmerProcessorConfiguration.self, MuseGlimmerProcessor.init),
        "Inkling2Processor": create(
            Inkling2ProcessorConfiguration.self, Inkling2Processor.init),
        "GraniteDoclingProcessor": create(
            GraniteDoclingProcessorConfiguration.self, GraniteDoclingProcessor.init),
    ])
}

/// Registry of models and any overrides that go with them, e.g. prompt augmentation.
/// If asked for an unknown configuration this will use the model/tokenizer as-is.
///
/// The python tokenizers have a very rich set of implementations and configuration. The
/// swift-tokenizers code handles a good chunk of that and this is a place to augment that
/// implementation, if needed.
public class VLMRegistry: AbstractModelRegistry, @unchecked Sendable {

    /// Shared instance with default model configurations.
    public static let shared: VLMRegistry = .init(modelConfigurations: all())

    static public let paligemma3bMix448_8bit = ModelConfiguration(
        id: "mlx-community/paligemma-3b-mix-448-8bit",
        defaultPrompt: "Describe the image in English"
    )

    static public let qwen2VL2BInstruct4Bit = ModelConfiguration(
        id: "mlx-community/Qwen2-VL-2B-Instruct-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen2_5VL3BInstruct4Bit = ModelConfiguration(
        id: "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen3VL4BInstruct4Bit = ModelConfiguration(
        id: "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen3VL4BInstruct8Bit = ModelConfiguration(
        id: "mlx-community/Qwen3-VL-4B-Instruct-8bit",
        defaultPrompt: "Write a haiku about Swift programming",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let smolvlminstruct4bit = ModelConfiguration(
        id: "mlx-community/SmolVLM-Instruct-4bit",
        defaultPrompt: "Describe the image in English"
    )

    static public let lfm2_5_vl_1_6B_4bit = ModelConfiguration(
        id: "mlx-community/LFM2.5-VL-1.6B-4bit",
        defaultPrompt: ""
    )

    static public let lfm2_vl_1_6B_4bit = ModelConfiguration(
        id: "mlx-community/LFM2-VL-1.6B-4bit",
        defaultPrompt: ""
    )

    static public let mistral3_3B_Instruct_4bit = ModelConfiguration(
        id: "mlx-community/Ministral-3-3B-Instruct-2512-4bit",
        defaultPrompt: ""
    )

    static public let gemma3_4B_qat_4bit = ModelConfiguration(
        id: "mlx-community/gemma-3-4b-it-qat-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<end_of_turn>"]
    )

    static public let gemma3_12B_qat_4bit = ModelConfiguration(
        id: "mlx-community/gemma-3-12b-it-qat-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<end_of_turn>"]
    )

    static public let gemma3_27B_qat_4bit = ModelConfiguration(
        id: "mlx-community/gemma-3-27b-it-qat-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<end_of_turn>"]
    )

    static public let gemma4_E2B_it_4bit = ModelConfiguration(
        id: "mlx-community/gemma-4-e2b-it-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<turn|>"]
    )

    static public let gemma4_E4B_it_4bit = ModelConfiguration(
        id: "mlx-community/gemma-4-e4b-it-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<turn|>"]
    )

    static public let gemma4_31B_it_4bit = ModelConfiguration(
        id: "mlx-community/gemma-4-31b-it-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<turn|>"]
    )

    static public let gemma4_26BA4B_it_4bit = ModelConfiguration(
        id: "mlx-community/gemma-4-26b-a4b-it-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<turn|>"]
    )

    static public let diffusionGemma_26BA4B_it_mxfp4 = ModelConfiguration(
        id: "mlx-community/diffusiongemma-26B-A4B-it-mxfp4",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<end_of_turn>"]
    )

    static public let smolvlm = ModelConfiguration(
        id: "HuggingFaceTB/SmolVLM2-500M-Video-Instruct-mlx",
        defaultPrompt:
            "What is the main action or notable event happening in this segment? Describe it in one brief sentence."
    )

    static public let fastvlm = ModelConfiguration(
        id: "mlx-community/FastVLM-0.5B-bf16",
        defaultPrompt: "Describe this image in detail."
    )

    static public let qwen3_5_27B_4bit = ModelConfiguration(
        id: "mlx-community/Qwen3.5-27B-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen3_5_35B_A3B_4bit = ModelConfiguration(
        id: "mlx-community/Qwen3.5-35B-A3B-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen4_35B_A3B_4bit = ModelConfiguration(
        id: "mlx-community/Qwen4-35B-A3B-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen3_8_27B_4bit = ModelConfiguration(
        id: "mlx-community/Qwen3.8-27B-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let qwen3_8_27B_8bit = ModelConfiguration(
        id: "mlx-community/Qwen3.8-27B-8bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let bonsai2_27B_ternary_2bit = ModelConfiguration(
        id: "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|im_end|>"]
    )

    static public let museGlimmer30B4bit = ModelConfiguration(
        id: "mlx-community/Muse-Glimmer-30B-4bit",
        defaultPrompt: "Describe the image in English",
        extraEOSTokens: ["<|eot|>", "<|end_of_text|>"],
        toolCallFormat: .atem,
        reasoningConfig: OnyxReasoningProtocol.glimmer
    )

    static public let graniteDoclingV2_500M = ModelConfiguration(
        id: "ibm-granite/granite-docling-v2-500m-mlx",
        defaultPrompt: "<doclang>"
    )

    static public let graniteDoclingV2_2B_8bit = ModelConfiguration(
        id: "ibm-granite/granite-docling-v2-2b-mlx",
        defaultPrompt: "<doclang>"
    )

    static public func all() -> [ModelConfiguration] {
        [
            paligemma3bMix448_8bit,
            qwen2VL2BInstruct4Bit,
            qwen2_5VL3BInstruct4Bit,
            qwen3VL4BInstruct4Bit,
            qwen3VL4BInstruct8Bit,
            smolvlminstruct4bit,
            gemma3_4B_qat_4bit,
            gemma3_12B_qat_4bit,
            gemma3_27B_qat_4bit,
            gemma4_E2B_it_4bit,
            gemma4_E4B_it_4bit,
            gemma4_26BA4B_it_4bit,
            diffusionGemma_26BA4B_it_mxfp4,
            gemma4_31B_it_4bit,
            smolvlm,
            fastvlm,
            qwen3_5_27B_4bit,
            qwen3_5_35B_A3B_4bit,
            qwen4_35B_A3B_4bit,
            qwen3_8_27B_4bit,
            qwen3_8_27B_8bit,
            bonsai2_27B_ternary_2bit,
            museGlimmer30B4bit,
            graniteDoclingV2_500M,
            graniteDoclingV2_2B_8bit,
        ]
    }

}

@available(*, deprecated, renamed: "VLMRegistry", message: "Please use VLMRegistry directly.")
public typealias ModelRegistry = VLMRegistry

/// Factory for creating new LLMs.
///
/// Callers can use the `shared` instance or create a new instance if custom configuration
/// is required.
///
/// ```swift
/// let modelContainer = try await VLMModelFactory.shared.loadContainer(
///     configuration: VLMRegistry.paligemma3bMix4488bit)
/// ```
public final class VLMModelFactory: GenericModelFactory {

    public typealias ContextType = ModelContext
    public typealias ContainerType = ModelContainer

    public init(
        typeRegistry: ModelTypeRegistry<LanguageModel>, processorRegistry: ProcessorTypeRegistry,
        modelRegistry: AbstractModelRegistry,
        conventionsRegistry: ChatConventionsRegistry = .shared,
        processorLoadingRegistry: VLMProcessorLoadingRegistry = .shared
    ) {
        self.typeRegistry = typeRegistry
        self.processorRegistry = processorRegistry
        self.modelRegistry = modelRegistry
        self.conventionsRegistry = conventionsRegistry
        self.processorLoadingRegistry = processorLoadingRegistry
    }

    /// Shared instance with default behavior.
    public static let shared = VLMModelFactory(
        typeRegistry: VLMTypeRegistry.shared, processorRegistry: VLMProcessorTypeRegistry.shared,
        modelRegistry: VLMRegistry.shared)

    /// registry of model type, e.g. configuration value `paligemma` -> configuration and init methods
    public let typeRegistry: ModelTypeRegistry<LanguageModel>

    /// registry of input processor type, e.g. configuration value `PaliGemmaProcessor` -> configuration and init methods
    public let processorRegistry: ProcessorTypeRegistry

    /// registry of model id to configuration, e.g. `mlx-community/paligemma-3b-mix-448-8bit`
    public let modelRegistry: AbstractModelRegistry

    /// resolvers for chat conventions that are keyed on model id rather than declared
    /// by the model itself, e.g. DeepSeek-R1
    public let conventionsRegistry: ChatConventionsRegistry

    /// resolvers for processor metadata that is absent or incorrect in a checkpoint
    public let processorLoadingRegistry: VLMProcessorLoadingRegistry

    /// Returns the model's LoRA metadata without loading checkpoint weights or a processor.
    ///
    /// Uses the registered model's `LoRAModel` conformance to select adapter targets.
    public func loraMetadata(configurationData: Data) async throws -> LoRAModelMetadata? {
        try await typeRegistry.loraMetadata(configurationData: configurationData)
    }

    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> sending ModelContext {
        try await loadContext(
            configuration: configuration, tokenizerLoader: tokenizerLoader, miniMax: nil)
    }

    /// Reuse the header scan that established the memory budget. A nil grant loads
    /// all local experts. Zero streams every routed row without retaining it.
    public func loadContainer(
        using tokenizerLoader: any TokenizerLoader, configuration: ModelConfiguration,
        checkpoint: MiniMaxM3Checkpoint, cacheBytes: Int?
    ) async throws -> ModelContainer {
        let resolved = try configuration.resolved(
            modelDirectory: configuration.modelDirectory,
            tokenizerDirectory: configuration.tokenizerDirectory)
        let context = try await loadContext(
            configuration: resolved, tokenizerLoader: tokenizerLoader,
            miniMax: (checkpoint, cacheBytes))
        return _wrap(context)
    }

    private func loadContext(
        configuration: ResolvedModelConfiguration, tokenizerLoader: any TokenizerLoader,
        miniMax: (checkpoint: MiniMaxM3Checkpoint, cacheBytes: Int?)?
    ) async throws -> sending ModelContext {
        guard configuration.hyV4FlashExpertPlan == nil else {
            throw ModelFactoryError.invalidConfiguration(
                "Hy4 expert streaming requires the text factory")
        }
        let modelDirectory = configuration.modelDirectory

        // Load config.json once and decode for both base config and model-specific config
        let configurationURL = modelDirectory.appending(component: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configurationURL)
        } catch {
            throw ModelFactoryError.configurationFileError(
                configurationURL.lastPathComponent, configuration.name, error)
        }
        let baseConfig: BaseConfiguration
        do {
            baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        let model: LanguageModel
        var miniMaxTokenizer: (any Tokenizer)?
        do {
            let modelConfigData = try configuration.applyingInkling2CacheMode(
                to: configData, modelType: baseConfig.modelType)
            if baseConfig.modelType == MiniMaxM3Configuration.type || miniMax != nil {
                let plan = try MiniMaxM3Checkpoint.resolve(
                    configuration, data: configData, admitted: miniMax?.checkpoint)
                // Reject an incompatible tokenizer before allocating the expert banks.
                let tokenizer = try await tokenizerLoader.load(
                    from: configuration.tokenizerDirectory)
                try plan.validate(tokenizer: tokenizer)
                miniMaxTokenizer = tokenizer
                model = try MiniMaxM3(
                    plan, cacheBytes: miniMax?.cacheBytes, group: configuration.tensorParallelGroup)
            } else if let plan = configuration.qwen4ExpertPlan {
                let pages = try plan.open(configuration, data: modelConfigData)
                let args = try JSONDecoder.json5().decode(
                    Qwen4MoEConfiguration.self, from: modelConfigData)
                try args.validateModelConfiguration()
                model = Qwen4MoE(args, pages: pages)
            } else if let plan = configuration.inkling2ExpertPlan {
                let pages = try plan.open(configuration, data: configData)
                let args = try JSONDecoder.json5().decode(
                    Inkling2Configuration.self, from: modelConfigData)
                model = Inkling2VLM(args, pages: pages)
            } else {
                model = try await typeRegistry.createModel(
                    configuration: modelConfigData, modelType: baseConfig.modelType)
            }
        } catch ModelFactoryError.unsupportedModelType
            where configuration.tensorParallelGroup != nil
        {
            throw ModelFactoryError.invalidConfiguration(
                "\(baseConfig.modelType) has no distributed vision backend")
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        // Load EOS token IDs from config.json, with optional override from generation_config.json
        let generationConfigURL = modelDirectory.appending(component: "generation_config.json")
        let generationConfig: GenerationConfigFile? =
            if let generationData = try? Data(contentsOf: generationConfigURL) {
                try? JSONDecoder.json5().decode(GenerationConfigFile.self, from: generationData)
            } else {
                nil
            }
        // Honor `suppress_tokens` from generation_config.json (transformers'
        // SuppressTokensLogitsProcessor): merge into the model's suppressed
        // token IDs so the token iterators mask them during sampling.
        mergeGenerationConfigSuppressedTokens(generationConfig, into: model)

        var mutableConfiguration = Self.applyingGenerationConfig(
            generationConfig, to: configuration, baseConfig: baseConfig)

        // Chat conventions. An explicit value on the configuration wins, followed
        // by a registered resolver that sees the repo id. Checkpoint metadata then
        // resolves the model declaration against the selected tool template.
        let modelId = configuration.name
        if mutableConfiguration.toolCallFormat == nil {
            mutableConfiguration.toolCallFormat =
                conventionsRegistry.toolCallFormat(
                    modelId: modelId, modelType: baseConfig.modelType)
                ?? ToolCallFormat.resolved(
                    forTokenizerDirectory: configuration.tokenizerDirectory,
                    modelFormat: model.toolCallFormat)
        }
        if mutableConfiguration.reasoningConfig == nil {
            mutableConfiguration.reasoningConfig =
                conventionsRegistry.reasoningConfig(
                    modelId: modelId, modelType: baseConfig.modelType)
                ?? model.reasoningConfig
        }

        // The checkpoint reader already loaded this rank's weights. The standard
        // loader would materialize every expert and try to shard the model again.
        if let miniMax = model as? MiniMaxM3, let tokenizer = miniMaxTokenizer {
            return Self.makeContext(
                configuration: mutableConfiguration, model: miniMax,
                baseProcessor: MiniMaxProcessor(
                    tokenizer: tokenizer, vision: miniMax.supportsVision),
                tokenizer: tokenizer)
        }

        // Load tokenizer from model directory (or alternate tokenizer repo),
        // processor config, and weights in parallel using async let.
        // Note: loadProcessorConfig does synchronous I/O but is marked async to enable
        // parallel scheduling. This may briefly block a cooperative thread pool thread,
        // but the config file is small and model loading is not a high-concurrency path.
        let processorLoadingContext = VLMProcessorLoadingContext(
            modelId: configuration.name,
            modelType: baseConfig.modelType,
            configurationData: configData)
        async let tokenizerTask = tokenizerLoader.load(
            from: configuration.tokenizerDirectory)
        async let processorConfigTask = resolveProcessorConfiguration(
            from: modelDirectory,
            context: processorLoadingContext,
            registry: processorLoadingRegistry)

        if configuration.tensorParallelGroup != nil {
            guard type(of: model) is any TensorParallelImageEncoder.Type,
                !configuration.excludedComponents.contains(.vision)
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "\(baseConfig.modelType) requires a shardable model with an image encoder")
            }
        }
        if let plan = configuration.qwen4ExpertPlan {
            mutableConfiguration.qwen4NGramPolicy = .fileBacked(plan.ngrams)
        }
        try await loadModelWeights(
            model: model, configuration: mutableConfiguration, baseConfig: baseConfig)

        let tokenizer = try await tokenizerTask
        try model.validate(tokenizer: tokenizer)
        let processorConfiguration: VLMProcessorConfiguration
        do {
            processorConfiguration = try await processorConfigTask
        } catch let error as ProcessorConfigError {
            if let decodingError = error.underlying as? DecodingError {
                throw ModelFactoryError.configurationDecodingError(
                    error.filename, configuration.name, decodingError)
            }
            throw ModelFactoryError.configurationFileError(
                error.filename, configuration.name, error.underlying)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        let baseProcessor = try await processorRegistry.createModel(
            configuration: processorConfiguration.data,
            processorType: processorConfiguration.processorType, tokenizer: tokenizer)
        return Self.makeContext(
            configuration: mutableConfiguration, model: model, baseProcessor: baseProcessor,
            tokenizer: tokenizer)
    }

    static func applyingGenerationConfig(
        _ generationConfig: GenerationConfigFile?, to configuration: ResolvedModelConfiguration,
        baseConfig: BaseConfiguration
    ) -> ResolvedModelConfiguration {
        var resolved = configuration
        // A generation file replaces the checkpoint EOS set, even when it specifies an empty list.
        resolved.eosTokenIds =
            generationConfig?.eosTokenIds.map { Set($0.values) }
            ?? baseConfig.effectiveEOSTokenIds
        resolved.stopStrings.formUnion(generationConfig?.stopStrings ?? [])
        if resolved.generationConfig == nil {
            resolved.generationConfig = generationConfig
        }
        return resolved
    }

    /// Native checkpoint readers and registry models share the resolved stop tokens and chat overrides.
    static func makeContext(
        configuration: ResolvedModelConfiguration, model: any LanguageModel,
        baseProcessor: any UserInputProcessor, tokenizer: any Tokenizer
    ) -> ModelContext {
        let modelDirectory = configuration.modelDirectory
        let tokenizerSource: TokenizerSource? =
            configuration.tokenizerDirectory == modelDirectory
            ? nil
            : .directory(configuration.tokenizerDirectory)
        var modelConfig = ModelConfiguration(
            directory: modelDirectory,
            tokenizerSource: tokenizerSource,
            defaultPrompt: configuration.defaultPrompt,
            extraEOSTokens: configuration.extraEOSTokens,
            stopStrings: configuration.stopStrings,
            eosTokenIds: configuration.eosTokenIds,
            toolCallFormat: configuration.toolCallFormat,
            reasoningConfig: configuration.reasoningConfig,
            messageGenerator: configuration.messageGenerator,
            generationConfig: configuration.generationConfig,
            inkling2RecurrentKVCacheMode: configuration.inkling2RecurrentKVCacheMode,
            embeddingStorage: configuration.embeddingStorage)
        modelConfig.tensorParallelGroup = configuration.tensorParallelGroup
        modelConfig.inkling2ExpertPlan = configuration.inkling2ExpertPlan

        let mediaProcessor: any UserInputProcessor
        if let messageGenerator = configuration.messageGenerator {
            mediaProcessor = MessageGeneratorUserInputProcessor(
                processor: baseProcessor, messageGenerator: messageGenerator, tokenizer: tokenizer)
        } else {
            mediaProcessor = baseProcessor
        }

        let processor: any UserInputProcessor
        // MiniMax and DeepSeek use their native renderers for distributed text turns.
        if configuration.tensorParallelGroup != nil, !(model is DeepseekV41VLM),
            !(model is MiniMaxM3)
        {
            processor = LLMUserInputProcessor(
                tokenizer: tokenizer,
                messageGenerator: configuration.messageGenerator
                    ?? DefaultMessageGenerator(),
                mediaProcessor: mediaProcessor)
        } else {
            processor = mediaProcessor
        }

        return .init(
            configuration: modelConfig, model: model, processor: processor,
            tokenizer: tokenizer)
    }

}

/// Error wrapper that includes the filename for better error messages.
struct ProcessorConfigError: Error {
    let filename: String
    let underlying: Error
}

/// Selects checkpoint processor metadata, then resolves the processor type.
func resolveProcessorConfiguration(
    from modelDirectory: URL,
    context: VLMProcessorLoadingContext,
    registry: VLMProcessorLoadingRegistry
) async throws -> VLMProcessorConfiguration {
    let configuration = try await loadProcessorConfig(from: modelDirectory) {
        try registry.fallbackProcessorConfiguration(for: context)
    }
    let processorType =
        try registry.processorType(
            for: context, declaredProcessorType: configuration.processorType)
        ?? configuration.processorType
    guard let processorType else {
        throw missingProcessorTypeError(filename: configuration.filename)
    }
    // LFM2-VL image settings can span both files.
    if processorType == "Lfm2VlProcessor",
        let data = try LFM2VLImageSettings.resolvedConfiguration(directory: modelDirectory)
    {
        return VLMProcessorConfiguration(data: data, processorType: processorType)
    }
    // Granite Docling declares its fine connector path in config.json.
    if processorType == "GraniteDoclingProcessor" {
        let data = try GraniteDoclingProcessorConfiguration.resolvedConfiguration(
            configuration.data, modelConfiguration: context.configurationData)
        return VLMProcessorConfiguration(data: data, processorType: processorType)
    }
    return VLMProcessorConfiguration(data: configuration.data, processorType: processorType)
}

/// Processor configuration selected from a checkpoint file or a generated fallback.
/// The type remains optional until loading resolvers have had a chance to supply one.
struct LoadedVLMProcessorConfiguration {
    let data: Data
    let processorType: String?
    let filename: String
}

/// Loads processor configuration, preferring preprocessor_config.json over processor_config.json.
/// Marked async to enable parallel scheduling via async let, though the underlying I/O is synchronous.
/// Throws ProcessorConfigError wrapping any underlying error with the filename.
func loadProcessorConfig(
    from modelDirectory: URL,
    fallback: () throws -> VLMProcessorConfiguration? = { nil }
) async throws -> LoadedVLMProcessorConfiguration {
    let processorConfigURL = modelDirectory.appending(component: "processor_config.json")
    let preprocessorConfigURL = modelDirectory.appending(component: "preprocessor_config.json")

    if FileManager.default.fileExists(atPath: preprocessorConfigURL.path) {
        return try readProcessorConfig(from: preprocessorConfigURL)
    }
    if FileManager.default.fileExists(atPath: processorConfigURL.path) {
        return try readProcessorConfig(from: processorConfigURL)
    }
    if let fallback = try fallback() {
        return LoadedVLMProcessorConfiguration(
            data: fallback.data,
            processorType: fallback.processorType,
            filename: "config.json")
    }

    return try readProcessorConfig(from: processorConfigURL)
}

private struct DeclaredProcessorConfiguration: Decodable {
    let processorClass: String?

    private enum CodingKeys: String, CodingKey {
        case processorClass = "processor_class"
    }
}

private enum ProcessorConfigurationCodingKey: String, CodingKey {
    case processorClass = "processor_class"
}

private func missingProcessorTypeError(filename: String) -> ProcessorConfigError {
    ProcessorConfigError(
        filename: filename,
        underlying: DecodingError.keyNotFound(
            ProcessorConfigurationCodingKey.processorClass,
            DecodingError.Context(
                codingPath: [],
                debugDescription:
                    "No processor_class was declared and no processor loading resolver supplied one."
            )))
}

private func readProcessorConfig(from url: URL) throws -> LoadedVLMProcessorConfiguration {
    do {
        let data = try Data(contentsOf: url)
        let config = try JSONDecoder.json5().decode(DeclaredProcessorConfiguration.self, from: data)
        return LoadedVLMProcessorConfiguration(
            data: data,
            processorType: config.processorClass,
            filename: url.lastPathComponent)
    } catch {
        throw ProcessorConfigError(filename: url.lastPathComponent, underlying: error)
    }
}

public class TrampolineModelFactory: NSObject, ModelFactoryTrampoline {
    public static func modelFactory() -> (any MLXLMCommon.ModelFactory)? {
        VLMModelFactory.shared
    }

    public static func drafters() -> [any MTPDrafterArchitecture.Type] {
        [
            Gemma4AssistantDraftModel.self, GraniteDoclingMTPDraftModel.self,
            Inkling2DSparkDraftModel.self,
            Qwen35VLMNextNDraftModel.self,
        ]
    }
}
