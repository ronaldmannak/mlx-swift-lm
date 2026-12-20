// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation

/// Scope Qwen4 serving paths to the task driving the iterator. The model and cache
/// must stay on one executor. Range and grouped prefill and MTP scratch are opt-in.
public struct Qwen4ServingOptions: Sendable, Equatable {
    @TaskLocal public static var current = Qwen4ServingOptions()

    /// Use the reference paths for all Qwen4 kernels in this task.
    /// Prompt snapshot sharing is controlled separately by the batch iterator.
    public static let disabled = Qwen4ServingOptions(enabled: false)

    /// Score eligible prefill blocks with the M5 tensor units.
    public var naxPrefillScoring: Bool
    /// Keep NAX on the shared bank when the tail needs MLX's narrow matmul.
    public var naxShortPrefillScoring: Bool
    public var rangePrefill = false
    /// Score a common QSA bank once for a batch of text readers.
    public var batchedIndexer: Bool
    /// Use stable hierarchical selection for long, sparse Qwen4 histories.
    public var fastBlockSelection: Bool
    public var gdn: Bool
    public var hyperConnection: Bool
    public var moe: Bool
    public var groupedPrefill = false
    public var mtpScratch = false

    public init() {
        self.init(enabled: true)
    }

    private init(enabled: Bool) {
        naxPrefillScoring = enabled
        naxShortPrefillScoring = enabled
        batchedIndexer = enabled
        fastBlockSelection = enabled
        gdn = enabled
        hyperConnection = enabled
        moe = enabled
    }
}
