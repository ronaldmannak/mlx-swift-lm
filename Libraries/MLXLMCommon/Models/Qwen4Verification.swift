// Copyright © 2026 PicoMLX. All rights reserved.

import MLX

/// Only explicit, unpadded Qwen4 MTP sessions can stage recurrent layers.
final class Qwen4RecurrentCache: ArraysCache, KVCacheRoundProviding {
    override func copy() -> any KVCache {
        let result = Qwen4RecurrentCache(size: 0)
        copyContents(to: result)
        return result
    }

    func makeRoundStrategy(slot: Int, maximumPositions: Int) -> (any KVCacheRoundStrategy)? {
        guard currentLengths == nil, leftPadding == nil else { return nil }
        if maximumPositions == 1 { return Qwen4DecodeRound(slot: slot, live: self) }
        guard (2 ... 16).contains(maximumPositions) else { return nil }
        return Qwen4RecurrentRound(slot: slot, live: self)
    }
}

/// Ordinary decode replaces each recurrent array, including both PLE slots.
/// Keeping the old handles avoids selecting verification kernels for a single row.
private final class Qwen4DecodeRound: KVCacheRoundStrategy {
    private struct Before: KVCacheLeafRestorePoint {
        let arrays: [MLXArray]

        func canRestore(into leaf: KVCache) -> Bool { leaf is Qwen4RecurrentCache }

        @discardableResult
        func restore(into leaf: KVCache, retaining count: Int) -> Bool {
            guard let live = leaf as? Qwen4RecurrentCache, count == 0 else { return false }
            live.state = arrays
            return true
        }
    }

    let slot: Int
    private let live: Qwen4RecurrentCache
    private let before: Before

    init?(slot: Int, live: Qwen4RecurrentCache) {
        let arrays = live.state
        // Only open on a populated, unpadded decode cache.
        guard !arrays.isEmpty, arrays.count == live.slotCount else { return nil }
        self.slot = slot
        self.live = live
        self.before = Before(arrays: arrays)
    }

    var presented: KVCache { live }
    var writtenPositions: Int { live[0] === before.arrays[0] ? 0 : 1 }
    var liveOffset: Int { live.offset }
    var attentionBound: Int? { nil }

    func commit(retaining: Int) {
        if retaining == 0 { before.restore(into: live, retaining: 0) }
    }

    func makeRestorePoint(retaining: Int) -> (any KVCacheLeafRestorePoint)? {
        retaining == 1 ? before : nil
    }
}

/// The live cache stays untouched until the iterator knows the accepted prefix.
/// Capture projected inputs once so rejecting a suffix only replays the recurrence.
final class Qwen4VerificationCache: ArraysCache, KVCacheLeafRestorePoint {
    var width = 0
    var convolution: MLXArray?
    var recurrent: ((Int) -> MLXArray)?
    var ple: MLXArray?
    var history: MLXArray?
    private let before: ArraysCache

    init(live: Qwen4RecurrentCache) {
        before = live.copy() as! ArraysCache
        super.init(size: 0)
        live.copyContents(to: self)
    }

    func canRestore(into leaf: KVCache) -> Bool { leaf is Qwen4RecurrentCache }

    @discardableResult
    func restore(into leaf: KVCache, retaining count: Int) -> Bool {
        guard let live = leaf as? Qwen4RecurrentCache, (0 ... width).contains(count) else {
            return false
        }
        if count == width {
            copyContents(to: live)
        } else if count == 0 {
            before.copyContents(to: live)
        } else {
            func window(_ x: MLXArray) -> MLXArray {
                x[0..., count ..< (count + x.dim(1) - width), .ellipsis]
            }
            live[0] = window(convolution!)
            live[1] = recurrent!(count)
            if let ple, let history {
                live[2] = window(ple)
                live[3] = window(history)
            }
        }
        return true
    }
}

private final class Qwen4RecurrentRound: KVCacheRoundStrategy {
    let slot: Int
    let live: Qwen4RecurrentCache
    let staged: Qwen4VerificationCache

    init(slot: Int, live: Qwen4RecurrentCache) {
        self.slot = slot
        self.live = live
        staged = Qwen4VerificationCache(live: live)
    }

    var presented: KVCache { staged }
    var writtenPositions: Int { staged.width }
    var liveOffset: Int { live.offset }
    var attentionBound: Int? { nil }

    func commit(retaining: Int) {
        if retaining > 0 { staged.restore(into: live, retaining: retaining) }
    }

    func makeRestorePoint(retaining: Int) -> (any KVCacheLeafRestorePoint)? {
        retaining > 0 ? staged : nil
    }
}

extension Qwen4ExpModelInner {
    package func isVerificationCache(_ cache: [KVCache]?) -> Bool {
        cache?[firstLinear] is Qwen4VerificationCache
    }
}
