// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// The model metadata available while resolving how to load a VLM processor.
///
/// External model packages can decode ``configurationData`` into their own model
/// configuration type without introducing a dependency from MLXVLM back to that package.
public struct VLMProcessorLoadingContext: Sendable {
    public let modelId: String
    public let modelType: String
    public let configurationData: Data

    public init(modelId: String, modelType: String, configurationData: Data) {
        self.modelId = modelId
        self.modelType = modelType
        self.configurationData = configurationData
    }
}

/// Fully resolved input for constructing a VLM processor.
public struct VLMProcessorConfiguration: Sendable {
    public let data: Data
    public let processorType: String

    public init(data: Data, processorType: String) {
        self.data = data
        self.processorType = processorType
    }
}

/// Supplies model-specific processor loading policy that is not present in a checkpoint.
///
/// Both hooks are optional. A fallback is consulted only when neither
/// `preprocessor_config.json` nor `processor_config.json` exists. Processor type resolvers are
/// consulted after a configuration has been selected, so they can supply missing metadata or
/// correct metadata shipped by a checkpoint.
public protocol VLMProcessorLoadingResolver: Sendable {
    func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration?

    /// The processor type to use for this model, or `nil` to defer to another resolver or
    /// the checkpoint declaration. `declaredProcessorType` is `nil` when the selected
    /// processor configuration does not contain `processor_class`.
    func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String?
}

extension VLMProcessorLoadingResolver {
    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? { nil }

    public func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String? { nil }
}

/// Ordered registry of processor-loading resolvers used by ``VLMModelFactory``.
///
/// Most recently registered wins for each hook independently. This lets a downstream
/// package choose one value while deferring the other to an earlier resolver.
public final class VLMProcessorLoadingRegistry: @unchecked Sendable {

    /// Shared instance, preloaded with this package's built-in loading rules.
    public static let shared = VLMProcessorLoadingRegistry(resolvers: [
        Qwen35ProcessorLoadingResolver(),
        DeepseekV41ProcessorResolver(),
        MiniAndGlimmerProcessorResolver(),
        ModelTypeProcessorResolver(processorTypes: [
            "mistral3": "Mistral3Processor",
            "gemma4_unified": "Gemma4UnifiedProcessor",
            "diffusion_gemma": "DiffusionGemma4Processor",
            // The Qwen4 processor is the Qwen3-VL one; mlx-community conversions omit it.
            "qwen4_exp": "Qwen3VLProcessor",
            "qwen4_moe": "Qwen3VLProcessor",
        ]),
    ])

    private let lock = NSLock()
    private var resolvers: [any VLMProcessorLoadingResolver]

    public init(resolvers: [any VLMProcessorLoadingResolver] = []) {
        self.resolvers = resolvers
    }

    /// Add a resolver. It takes precedence over resolvers registered before it.
    public func register(_ resolver: any VLMProcessorLoadingResolver) {
        lock.withLock { resolvers.append(resolver) }
    }

    func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        for resolver in snapshot() {
            if let configuration = try resolver.fallbackProcessorConfiguration(for: context) {
                return configuration
            }
        }
        return nil
    }

    func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String? {
        for resolver in snapshot() {
            if let processorType = try resolver.processorType(
                for: context, declaredProcessorType: declaredProcessorType)
            {
                return processorType
            }
        }
        return nil
    }

    /// Copy under the lock, then execute external code outside it. A resolver may be slow
    /// or may re-enter this registry, neither of which should block registration.
    private func snapshot() -> [any VLMProcessorLoadingResolver] {
        lock.withLock { resolvers.reversed() }
    }
}

/// A reusable processor-type rule keyed by `model_type` from `config.json`.
public struct ModelTypeProcessorResolver: VLMProcessorLoadingResolver {
    public let processorTypes: [String: String]

    public init(processorTypes: [String: String]) {
        self.processorTypes = processorTypes
    }

    public func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String? {
        processorTypes[context.modelType]
    }
}

/// Reconstructs processor metadata omitted by Qwen3.5 checkpoints from their vision config.
public struct Qwen35ProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public init() {}

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard context.modelType == "qwen3_5" || context.modelType == "qwen3_5_moe" else {
            return nil
        }

        let modelConfiguration = try JSONDecoder.json5().decode(
            Qwen35Configuration.self, from: context.configurationData)
        let processorConfiguration = Qwen3VLProcessorConfiguration(
            qwen35VisionConfiguration: modelConfiguration.visionConfiguration)
        return VLMProcessorConfiguration(
            data: try JSONEncoder().encode(processorConfiguration),
            processorType: "Qwen3VLProcessor")
    }
}

/// Reuse the native image defaults only for exports with the original patch geometry.
/// Explicit processor files always take precedence.
public struct MiniAndGlimmerProcessorResolver: VLMProcessorLoadingResolver {
    public init() {}

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard ["muse_glimmer", "inkling2_loop"].contains(context.modelType),
            let root = try JSONSerialization.jsonObject(with: context.configurationData)
                as? [String: Any],
            let vision = root["vision_config"] as? [String: Any],
            root["model_type"] as? String == context.modelType
        else { return nil }
        let type: String
        if context.modelType == "muse_glimmer" {
            guard let info = root["optiq_vision"] as? [String: Any],
                info["sidecar"] as? String == "optiq/optiq_vision.safetensors",
                root["image_token_id"] as? Int == 200092,
                vision["patch_size"] as? Int == 14, vision["merge_size"] as? Int == 2,
                vision["patch_temporal"] as? Int == 2
            else { return nil }
            type = "MuseGlimmerProcessor"
        } else {
            guard let text = root["text_config"] as? [String: Any],
                text["num_hidden_layers"] as? Int == 24, text["hidden_size"] as? Int == 2304,
                let q = root["quantization"] as? [String: Any], q["bits"] as? Int == 4,
                q["group_size"] as? Int == 64, q["mode"] as? String == "affine",
                (root["image_token_id"] ?? 200054) as? Int == 200054,
                vision["native_patch_size"] as? Int == 20,
                vision["adapter_merge_size"] as? Int == 2,
                vision["temporal_patch_size"] as? Int == 2
            else { return nil }
            type = "Inkling2Processor"
        }
        return .init(data: Data(#"{"image_processor":{}}"#.utf8), processorType: type)
    }
}
