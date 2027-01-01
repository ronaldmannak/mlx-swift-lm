// Copyright © 2025 Apple Inc.

import Testing

@testable import MLXGuidedGeneration

@Suite
struct MaskSnapshotTests {

    @Test
    func captureWithNilMaskProducesNilHash() {
        let snapshot = MaskSnapshot.capture(sampleMask: nil, vocabSize: 100, tokenIndex: 0)
        let summary = snapshot.summary()
        #expect(summary.contains("maskHash=nil"))
        #expect(summary.contains("token=0"))
        #expect(summary.contains("isStop=F"))
    }

    @Test
    func captureWithNonNilMaskProducesHexHash() {
        // A single UInt32 word with all bits set
        let snapshot = MaskSnapshot.capture(sampleMask: [-1], vocabSize: 32, tokenIndex: 5)
        let summary = snapshot.summary()
        // Hash should be a hex string prefixed with 0x
        #expect(summary.contains("maskHash=0x"))
        #expect(summary.contains("token=5"))
        #expect(!summary.contains("maskHash=nil"))
    }

    @Test
    func stableHashForIdenticalMasks() {
        // Same mask data should produce identical hashes
        let words = [Int32(bitPattern: 0xDEAD_BEEF), Int32(bitPattern: 0xCAFE_BABE)]
        let snapshot1 = MaskSnapshot.capture(sampleMask: words, vocabSize: 64, tokenIndex: 0)
        let snapshot2 = MaskSnapshot.capture(sampleMask: words, vocabSize: 64, tokenIndex: 0)

        #expect(snapshot1.summary() == snapshot2.summary())
    }

    @Test
    func differentMasksProduceDifferentHashes() {
        let head = Int32(bitPattern: 0xDEAD_BEEF)
        let snapshot1 = MaskSnapshot.capture(
            sampleMask: [head, Int32(bitPattern: 0xCAFE_BABE)], vocabSize: 64, tokenIndex: 0)
        let snapshot2 = MaskSnapshot.capture(sampleMask: [head, 0], vocabSize: 64, tokenIndex: 0)

        #expect(snapshot1.summary() != snapshot2.summary())
    }

    @Test
    func summaryFormatIsFixedWidthForDiffing() {
        // The hash should be zero-padded to 16 hex digits for consistent width
        let snapshot = MaskSnapshot.capture(sampleMask: [1], vocabSize: 32, tokenIndex: 42)
        let summary = snapshot.summary()
        // Format: [Diag] token=NNN isStop=F maskHash=0x0000000000000000
        #expect(summary.hasPrefix("[Diag] "))
        #expect(summary.contains("token=42"))
        #expect(summary.contains("isStop=F"))
        // Hash should be exactly 16 hex chars (64-bit FNV-1a)
        let hashRange = summary.range(of: "0x")!
        let hashStart = hashRange.upperBound
        let hashString = String(summary[hashStart...])
        #expect(hashString.count == 16)
    }

    @Test
    func isStopTrueShowsInSummary() {
        let snapshot = MaskSnapshot.capture(
            sampleMask: nil, vocabSize: 100, tokenIndex: 10, isStop: true
        )
        let summary = snapshot.summary()
        #expect(summary.contains("isStop=T"))
    }

    @Test func shortMasksHashOnlyTheAvailableWords() {
        let word = Int32.min | 1
        let full = MaskSnapshot.capture(sampleMask: [word], vocabSize: 32, tokenIndex: 0)
        let short = MaskSnapshot.capture(sampleMask: [word], vocabSize: 97, tokenIndex: 0)
        let partial = MaskSnapshot.capture(sampleMask: [word, -1], vocabSize: 1, tokenIndex: 0)
        #expect(short.summary() == full.summary())
        #expect(partial.summary() == full.summary())
    }

    @Test func emptyRequiredMaskHasAnEmptyFNVHash() {
        let empty = MaskSnapshot.capture(sampleMask: [], vocabSize: 96, tokenIndex: 0)
        #expect(empty.summary().contains("maskHash=0xCBF29CE484222325"))
    }
}
