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
    public var memoryBytes: Int {
        KVCacheStatus(cache: cache + history).memoryBytes + features.nbytes
            + tokens.count * MemoryLayout<Int32>.stride
    }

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
        eval(self.cache, history, self.features)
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
