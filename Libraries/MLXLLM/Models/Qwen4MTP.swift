// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon

/// Greedy text prediction using an independently loaded Qwen4 multi-token head.
/// Each iterator owns its target and draft histories. Tokens are returned only
/// after target verification. Sampling, EOS and output limits belong to the caller.
public final class Qwen4MTPGreedyIterator: IteratorProtocol {
    public enum Error: Swift.Error {
        case invalidPrompt, invalidDepth, incompatibleHead
    }

    private let target: Qwen4ExpModel
    private let head: Qwen4MTPHead
    private let cache: [KVCache]
    private let history: CacheList
    private let depth: Int
    private let scratch: Bool
    private var pending: [Int] = []
    private var bonus: Int32 = 0
    private var seed: MLXArray?
    public private(set) var proposed = 0
    public private(set) var accepted = 0

    /// A draft chain starts with the head's prediction for the last target token.
    /// Subsequent steps may write directly to a small private scratch buffer.
    public convenience init(
        target: Qwen4ExpModel, head: Qwen4MTPHead, prompt: [Int],
        draftCount: Int = 3, prefillStepSize: Int = 512,
        scratch: Bool = Qwen4ServingOptions.current.mtpScratch
    ) throws {
        try self.init(
            target: target, head: head, prompt: prompt, draftCount: draftCount,
            prefillStepSize: prefillStepSize, scratch: scratch, checkpoint: nil)
    }

    /// Continue a paired checkpoint. The history contains the target stream at
    /// each preceding position paired with the token one position ahead.
    package init(
        target: Qwen4ExpModel, head: Qwen4MTPHead, prompt: [Int],
        draftCount: Int, prefillStepSize: Int, scratch: Bool,
        checkpoint: (cache: [KVCache], history: CacheList)?
    ) throws {
        guard !prompt.isEmpty, prefillStepSize > 0,
            prompt.allSatisfy({ (0 ..< target.vocabularySize).contains($0) })
        else { throw Error.invalidPrompt }
        guard (1 ... 8).contains(draftCount) else { throw Error.invalidDepth }
        guard head.width == target.configuration.hiddenSize,
            head.streams == target.configuration.hcCount, head.vocabulary == target.vocabularySize
        else { throw Error.incompatibleHead }
        self.target = target
        self.head = head
        self.cache = try checkpoint?.cache.map { $0.copy() } ?? target.newCache(parameters: nil)
        self.history = checkpoint?.history.copy() as? CacheList ?? head.newHistory()
        self.depth = draftCount
        self.scratch = scratch

        // Keep the projection shapes identical to the target's ordinary prefill.
        var ranges = target.prefillChunks(
            for: .init(tokens: MLXArray(prompt.map { Int32($0) })),
            prefill: .init(stepSize: prefillStepSize))
        ranges.append((ranges.last?.upperBound ?? 0) ..< prompt.count)
        for range in ranges where !range.isEmpty {
            let start = range.lowerBound
            let end = range.upperBound
            let ids = MLXArray(prompt[start ..< end].map { Int32($0) }).reshaped(1, -1)
            let h = target.qwen4Backbone.forwardStreams(ids, cache: cache)
            var shifted = prompt[(start + 1) ..< min(end + 1, prompt.count)].map { Int32($0) }
            if end == prompt.count {
                bonus = greedy(h)
                shifted.append(bonus)
                pending = [Int(bonus)]
            }
            let next = advance(MLXArray(shifted).reshaped(1, -1), previous: h, cache: history)
            if end == prompt.count { seed = contiguous(next[0..., (-1)..., 0...]) }
            eval(cache, history, next)
        }
    }

    private func greedy(_ stream: MLXArray) -> Int32 {
        let hidden = target.qwen4Backbone.mix(stream)
        return argMax(target.mtpProjection(hidden, lastOnly: true)[0, -1]).item(Int32.self)
    }

    private func advance(_ ids: MLXArray, previous: MLXArray, cache: CacheList) -> MLXArray {
        head.advance(
            ids, embeddings: target.qwen4Backbone.embedTokens(ids),
            previous: previous, cache: cache)
    }

    /// The default verification path preserves the target's one-token forward
    /// order. A rejected chain never mutates the committed head or target.
    public func next() -> Int? {
        if !pending.isEmpty { return pending.removeFirst() }
        let draft = proposals()
        proposed += draft.count
        var tokens = [Int32]()
        var streams = [MLXArray]()
        for index in 0 ... draft.count {
            let input = MLXArray([bonus]).reshaped(1, 1)
            let stream = target.qwen4Backbone.forwardStreams(input, cache: cache)
            bonus = greedy(stream)
            streams.append(stream)
            tokens.append(bonus)
            guard index < draft.count, bonus == draft[index] else { break }
            accepted += 1
        }
        // Always use verified target streams to advance the committed history.
        let result = advance(
            MLXArray(tokens).reshaped(1, -1),
            previous: concatenated(streams, axis: 1), cache: history)
        seed = contiguous(result[0..., (-1)..., 0...])
        eval(cache, history, seed!)
        pending = tokens.dropFirst().map(Int.init)
        return Int(tokens[0])
    }

    /// Pure with respect to the committed histories. This can also be used to
    /// measure just the draft chain without conflating it with target verification.
    public func proposals(scratch override: Bool? = nil) -> [Int32] {
        var stream = seed!
        let draft = head.draftHistory(history, scratch: override ?? scratch)
        var tokens: [MLXArray] = []
        for index in 0 ..< depth {
            let next = argMax(target.mtpProjection(head.mix(stream)), axis: -1).asType(.int32)
            tokens.append(next)
            if index + 1 < depth {
                stream = advance(next, previous: stream, cache: draft)
            }
        }
        return concatenated(tokens, axis: 1).asArray(Int32.self)
    }
}
