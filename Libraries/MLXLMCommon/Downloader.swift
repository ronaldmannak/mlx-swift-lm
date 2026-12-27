import Foundation
import MLX

/// A protocol for downloading model repository snapshots to local directories.
///
/// Conforming types encapsulate the full download lifecycle — cache check, network
/// download, and fallback to cache on failure. Each conformance owns its own caching
/// strategy. The return value is always a local directory URL containing the requested files.
///
/// The protocol is provider-agnostic. `id` is a plain `String` that each conformance
/// interprets however it wants (e.g. `"org/model"` for Hugging Face, a four-part
/// Kaggle handle, an S3 path). `revision` is optional for providers without versioning.
///
/// ## See Also
/// - ``ResolvedModelConfiguration``
/// - ``TokenizerSource``
public protocol Downloader: Sendable {
    /// Download (or retrieve from cache) a snapshot of a repository.
    ///
    /// - Parameters:
    ///   - id: Provider-specific repository identifier
    ///   - revision: Optional revision (branch, tag, commit hash, version number).
    ///     Providers without versioning receive `nil`.
    ///   - patterns: Glob patterns to filter which files to download
    ///     (e.g. `["*.safetensors", "*.json", "*.jinja"]`)
    ///   - useLatest: When `true`, check the provider for updates even if a cached
    ///     version exists. When `false`, return the cached version if available.
    ///   - progressHandler: Callback for download progress
    /// - Returns: Local directory URL containing the downloaded files
    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL
}

/// Identifies where a tokenizer should be loaded from.
///
/// Used by ``ModelConfiguration`` to specify an alternate tokenizer source
/// when the tokenizer files are not co-located with the model weights.
///
/// - ``id(_:revision:)`` downloads tokenizer files from a remote provider (requires a ``Downloader``)
/// - ``directory(_:)`` loads tokenizer files from a local path
///
/// When `nil` on a ``ModelConfiguration``, the tokenizer is loaded from the
/// same directory as the model.
public enum TokenizerSource: Sendable, Equatable {
    /// A provider-specific repository identifier for downloading tokenizer files.
    /// - Parameters:
    ///   - id: The repository identifier (e.g. `"org/tokenizer-name"`).
    ///   - revision: Optional revision (branch, tag, commit hash). When `nil`,
    ///     the ``Downloader`` decides the default (typically `"main"`).
    case id(String, revision: String? = nil)
    /// A local directory containing tokenizer files.
    case directory(URL)
}

/// A fully resolved model configuration where all sources have been resolved
/// to local directory paths.
///
/// Created by resolving a ``ModelConfiguration`` — downloading remote sources
/// via a ``Downloader`` and mapping behavioral properties. Factory implementations
/// receive this type in their `_load` method, so they work purely with local files.
///
/// ## See Also
/// - ``ModelConfiguration/resolved(modelDirectory:tokenizerDirectory:)``
/// - ``Downloader``
public struct ResolvedModelConfiguration: Sendable {
    public var modelDirectory: URL
    public var tokenizerDirectory: URL
    public var name: String
    public var defaultPrompt: String
    public var extraEOSTokens: Set<String>
    public var stopStrings: Set<String>
    public var eosTokenIds: Set<Int>
    public var toolCallFormat: ToolCallFormat?
    public var reasoningConfig: ReasoningConfig?
    public var messageGenerator: (any MessageGenerator)?
    public var generationConfig: GenerationConfigFile?

    /// An in-memory Inkling 2 cache-mode override, or `nil` to preserve the checkpoint setting.
    public var inkling2RecurrentKVCacheMode: Inkling2RecurrentKVCacheMode?

    /// How to choose the safetensors files holding the model's weights.
    ///
    /// ## See Also
    /// - ``ModelConfiguration/weightFileSelection``
    public var weightFileSelection: WeightFileSelection

    /// See ``ModelConfiguration/qwen4NGramPolicy``.
    public var qwen4NGramPolicy: Qwen4NGramPolicy
    public var qwen4ExpertPlan: Qwen4ExpertPlan?

    /// File-backed Inkling 2 Mini oQ3e experts for local inference.
    public var inkling2ExpertPlan: Inkling2ExpertPlan?

    /// Local, file-backed Hy4 Flash INT4 experts for text inference.
    public var hyV4FlashExpertPlan: HyV4FlashExpertPlan?

    /// Components to load the model without.
    ///
    /// ## See Also
    /// - ``ModelConfiguration/excludedComponents``
    public var excludedComponents: Set<ModelComponent>

    /// Storage for supported frozen, lookup-only embedding tables.
    public var embeddingStorage: EmbeddingStoragePolicy
    /// The distributed group to split the model's weights across.
    ///
    /// ## See Also
    /// - ``ModelConfiguration/tensorParallelGroup``
    public var tensorParallelGroup: MLXDistributed.Group?

    public init(
        modelDirectory: URL,
        tokenizerDirectory: URL,
        name: String,
        defaultPrompt: String,
        extraEOSTokens: Set<String>,
        stopStrings: Set<String>? = nil,
        eosTokenIds: Set<Int>,
        toolCallFormat: ToolCallFormat?,
        reasoningConfig: ReasoningConfig? = nil,
        messageGenerator: (any MessageGenerator)? = nil,
        generationConfig: GenerationConfigFile? = nil,
        weightFileSelection: WeightFileSelection = .automatic,
        qwen4NGramPolicy: Qwen4NGramPolicy = .automatic,
        qwen4ExpertPlan: Qwen4ExpertPlan? = nil,
        inkling2ExpertPlan: Inkling2ExpertPlan? = nil,
        hyV4FlashExpertPlan: HyV4FlashExpertPlan? = nil,
        excludedComponents: Set<ModelComponent> = [],
        tensorParallelGroup: MLXDistributed.Group? = nil,
        inkling2RecurrentKVCacheMode: Inkling2RecurrentKVCacheMode? = nil,
        embeddingStorage: EmbeddingStoragePolicy = .automatic
    ) {
        self.modelDirectory = modelDirectory
        self.tokenizerDirectory = tokenizerDirectory
        self.name = name
        self.defaultPrompt = defaultPrompt
        self.extraEOSTokens = extraEOSTokens
        self.stopStrings = stopStrings ?? extraEOSTokens
        self.eosTokenIds = eosTokenIds
        self.toolCallFormat = toolCallFormat
        self.reasoningConfig = reasoningConfig
        self.messageGenerator = messageGenerator
        self.generationConfig = generationConfig
        self.weightFileSelection = weightFileSelection
        self.qwen4NGramPolicy = qwen4NGramPolicy
        self.qwen4ExpertPlan = qwen4ExpertPlan
        self.inkling2ExpertPlan = inkling2ExpertPlan
        self.hyV4FlashExpertPlan = hyV4FlashExpertPlan
        self.excludedComponents = excludedComponents
        self.embeddingStorage = embeddingStorage
        self.tensorParallelGroup = tensorParallelGroup
        self.inkling2RecurrentKVCacheMode = inkling2RecurrentKVCacheMode
    }

    /// Refuses a ``tensorParallelGroup``, for a factory whose models cannot be sharded,
    /// rather than loading the whole model unasked.
    package func refuseTensorParallelism() throws {
        if tensorParallelGroup != nil {
            throw ModelFactoryError.invalidConfiguration(
                "\(name) cannot be split across a distributed group by this factory")
        }
    }
}

extension ResolvedModelConfiguration {
    /// Convenience for loading everything from a single local directory.
    public init(
        directory: URL, inkling2RecurrentKVCacheMode: Inkling2RecurrentKVCacheMode? = nil
    ) {
        self.init(
            modelDirectory: directory,
            tokenizerDirectory: directory,
            name: directory.deletingLastPathComponent().lastPathComponent + "/"
                + directory.lastPathComponent,
            defaultPrompt: "",
            extraEOSTokens: [],
            stopStrings: [],
            eosTokenIds: [],
            toolCallFormat: nil,
            reasoningConfig: nil,
            messageGenerator: nil,
            generationConfig: nil,
            inkling2RecurrentKVCacheMode: inkling2RecurrentKVCacheMode)
    }
}
