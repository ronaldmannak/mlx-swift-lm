// Copyright © 2026 PicoMLX. All rights reserved.

import MLX

/// A prompt boundary captured before the first verification round. A caller
/// must serialize use, scope by user and keep its memory reservation alive.
/// No sampled token, processor, RNG or proposal history is retained.
@_spi(Pico) public final class VerifiedEditPrompt {
    package weak var target: AnyObject?
    package weak var predictor: AnyObject?
    package let tokens: [Int32]
    package let configuration: KVCacheConfiguration?
    package let cache: [KVCache]
    package let history: [KVCache]
    package let features: MLXArray

    public var tokenCount: Int { tokens.count }
    public let memoryBytes: Int

    package init(
        target: AnyObject, predictor: AnyObject, tokens: [Int32],
        configuration: KVCacheConfiguration?, cache: [KVCache], history: [KVCache],
        features: MLXArray
    ) {
        self.target = target
        self.predictor = predictor
        self.tokens = tokens
        self.configuration = configuration
        self.cache = cache.map { $0.copy() }
        self.history = history
        self.features = materializedCacheState(features)
        // Used-row views can retain full allocation steps. Include auxiliary
        // indexer banks and charge each actual backing buffer once.
        let arrays =
            KVCacheTree.leaves(in: self.cache + history, includingAuxiliary: true)
            .flatMap { leaf in
                (leaf.cache as? any KVCacheRetainedArrays)?.retainedArrays
                    ?? leaf.cache.innerState()
            } + [self.features]
        eval(arrays)
        self.memoryBytes = Memory.bufferSize(arrays) + tokens.count * MemoryLayout<Int32>.stride
    }

    package func matches(
        target: AnyObject, predictor: AnyObject, tokens: [Int32],
        configuration: KVCacheConfiguration?
    ) -> Bool {
        self.target === target && self.predictor === predictor
            && self.configuration == configuration && self.tokens.count < tokens.count
            && tokens.starts(with: self.tokens)
    }
}

/// Opt-in only for predictors fully rebuilt from an absolute-positioned
/// window of target features. No token from the old draft is replayed.
package protocol WindowedEditDrafter: WindowedMTPDrafterModel, PromptLookupDrafter {}
