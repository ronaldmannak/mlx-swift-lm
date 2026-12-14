// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite(.serialized) struct Qwen4MTPTests {
    private func fixture() throws -> (Qwen4ExpModel, Qwen4MTPHead) {
        let text = Qwen4MoEReferenceValues.configuration
            .replacingOccurrences(of: #""head_dim": 32"#, with: #""head_dim": 64"#)
            .replacingOccurrences(of: #""indexer_head_dim": 16"#, with: #""indexer_head_dim": 32"#)
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(text.utf8))
        let target = Qwen4ExpModel(config)
        let head = Qwen4MTPHead(config, deltaNorms: false)
        target.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        head.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        target.train(false)
        head.train(false)
        return (target, head)
    }

    @Test func scratchIsReadOnlyAcrossProposalChains() throws {
        let (target, head) = try fixture()
        let ids = MLXArray(Int32(0) ..< 25).reshaped(1, -1)
        let cache = try target.newCache(parameters: nil)
        eval(target(ids, cache: cache), cache)
        let layer = try #require(cache[3] as? CacheList)
        let frozen = try #require(Qwen4SharedPrefix(cache: cache, tokenCount: 25))
        let shared = try #require(frozen.makeCache()[3] as? CacheList)
        for original in [layer, shared] {
            let reference = original.copy() as! CacheList
            let draft = head.draftHistory(original, scratch: true)
            let split = try #require(draft[0] as? Qwen4SplitKV)
            #expect(split.tail.offset == 0)
            let before = original.state.map { $0.asData().data }
            for i in 0 ..< 4 {
                let id = MLXArray([Int32(72 + i)]).reshaped(1, 1)
                let previous = MLXArray.ones([1, 1, 256], dtype: .bfloat16)
                let embeddings = MLXArray.ones([1, 1, 64], dtype: .bfloat16)
                let a = head.advance(
                    id, embeddings: embeddings, previous: previous, cache: reference)
                let b = head.advance(id, embeddings: embeddings, previous: previous, cache: draft)
                #expect(arrayEqual(a, b).item(Bool.self))
            }
            #expect(split.tail.offset == 4)
            #expect(original[0].offset == 25 && original[1].offset == 25)
            #expect(original.state.map { $0.asData().data } == before)
        }
    }

    @Test func rejectedDraftsCannotChangeGreedyTokens() throws {
        let (target, head) = try fixture()
        let prompt = Array(8 ..< 33)
        let iterator = try Qwen4MTPGreedyIterator(
            target: target, head: head,
            prompt: prompt, draftCount: 4, prefillStepSize: 25, scratch: true)
        let cache = try target.newCache(parameters: nil)
        var tokens = MLXArray(prompt.map { Int32($0) }).reshaped(1, -1)
        for _ in 0 ..< 8 {
            let baseline = target.nextTokenLogits(.init(tokens: tokens), cache: cache, state: nil)
            let token = argMax(baseline.logits[0, -1]).item(Int32.self)
            let first = iterator.proposals(scratch: false)
            #expect(first == iterator.proposals(scratch: true))
            #expect(first == iterator.proposals(scratch: true))
            #expect(iterator.next() == Int(token))
            tokens = MLXArray([token]).reshaped(1, 1)
        }
        #expect(iterator.proposed > 0)
    }

    @Test func firstHeadKeyBlockStartsAtOne() throws {
        let (_, head) = try fixture()
        let cache = head.newHistory()
        let stream = head.advance(
            MLXArray(Int32(1) ..< 10).reshaped(1, 9),
            embeddings: .ones([1, 9, 64], dtype: .bfloat16),
            previous: .ones([1, 9, 256], dtype: .bfloat16), cache: cache)
        eval(stream, cache)
        let indexer = try #require(cache[1] as? Qwen4ExpIndexerKeyCache)
        #expect(!indexer.hasPositions && indexer.offset == 9)
        let pooled = indexer.pooledBlocks(ratio: 4) { _, _, _ in
            Issue.record("Expected two completed blocks")
            return .zeros([1, 2, 32])
        }
        let raw = indexer.state[0][0..., ..<8, 0...].reshaped(1, 2, 4, 32)
        let normalized = MLXFast.rmsNorm(
            raw.asType(.float32).mean(axis: 2).asType(.bfloat16),
            weight: .ones([32], dtype: .bfloat16), eps: 1e-6)
        let rope = RoPE(dimensions: 32, base: 10_000_000)
        for i in 0 ..< 2 {
            let expected = rope(normalized[0..., i ..< i + 1], offset: 1 + 4 * i)
            #expect(arrayEqual(pooled[0..., i ..< i + 1], expected).item(Bool.self))
        }
    }

    @Test func balancedPromptChunksMatchTarget() throws {
        let (target, head) = try fixture()
        let prompt = Array(9 ..< 36)
        let verified = try Qwen4MTPGreedyIterator(
            target: target, head: head, prompt: prompt, draftCount: 3,
            prefillStepSize: 12, scratch: true)
        var baseline = BatchTokenIterator(model: target, maxTokens: 6, prefill: .init(stepSize: 12))
        baseline.insert(prompt: prompt)
        var count = 0
        while let events = try baseline.next() {
            for event in events {
                if case .token(_, let token) = event {
                    #expect(verified.next() == token)
                    count += 1
                }
                if case .failed(_, let error) = event { throw error }
            }
        }
        #expect(count == 6)
    }

    @Test func continuingHeadAndTargetLeavesBothHistoriesUntouched() throws {
        let (target, head) = try fixture()
        let cache = try target.newCache(parameters: nil)
        let history = head.newHistory()
        let input = MLXArray(Int32(8) ..< 25).reshaped(1, -1)
        let shifted = input + Int32(1)
        let stream = target.qwen4Backbone.forwardStreams(input, cache: cache)
        let next = head.advance(
            shifted, embeddings: target.qwen4Backbone.embedTokens(shifted),
            previous: stream, cache: history)
        eval(cache, history, next)
        let before = (cache + [history]).flatMap { $0.state.map { $0.asData().data } }
        let iterator = try Qwen4MTPGreedyIterator(
            target: target, head: head, prompt: [25, 26], draftCount: 3, prefillStepSize: 512,
            scratch: true, checkpoint: (cache, history))
        let reference = cache.map { $0.copy() }
        var ids = MLXArray([Int32(25), 26]).reshaped(1, -1)
        for _ in 0 ..< 6 {
            let out = target.nextTokenLogits(.init(tokens: ids), cache: reference, state: nil)
            let token = argMax(out.logits[0, -1]).item(Int32.self)
            #expect(iterator.next() == Int(token))
            ids = MLXArray([token]).reshaped(1, 1)
        }
        #expect(history[0].offset == 17 && history[1].offset == 17)
        #expect(before == (cache + [history]).flatMap { $0.state.map { $0.asData().data } })
    }

    @Test func invalidInputsAndMissingHeadFailEarly() throws {
        let (target, head) = try fixture()
        #expect(throws: Qwen4MTPGreedyIterator.Error.self) {
            try Qwen4MTPGreedyIterator(target: target, head: head, prompt: [])
        }
        #expect(throws: Qwen4MTPGreedyIterator.Error.self) {
            try Qwen4MTPGreedyIterator(target: target, head: head, prompt: [1], draftCount: 0)
        }
        #expect(throws: ModelFactoryError.self) {
            try head.prepareCheckpoint(.init(weights: [:]))
        }
    }
}
