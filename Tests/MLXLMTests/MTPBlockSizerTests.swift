// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXLMCommon

@Suite("MTP block sizer")
struct MTPBlockSizerTests {
    /// A step costs 10 ms; a round costs 12 ms plus 1 ms for each draft.
    private static func roundTime(drafted: Int) -> Duration {
        drafted == 0 ? .milliseconds(10) : .milliseconds(12 + drafted)
    }

    /// Runs `count` rounds on `sizer` and returns the block size of each.
    private static func run(
        _ count: Int, on sizer: inout MTPBlockSizer, keeping kept: (Int) -> Int
    ) -> [Int] {
        (0 ..< count).map { _ in
            let blockSize = sizer.blockSize
            let drafted = blockSize - 1
            sizer.record(
                drafted: drafted, accepted: kept(drafted),
                duration: roundTime(drafted: drafted))
            return blockSize
        }
    }

    @Test("times plain steps first, then drafts the full block")
    func startsOptimistic() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(3, on: &sizer) { $0 }

        #expect(blockSizes == [1, 1, 9])
    }

    @Test func expensiveShortPrefixNeedsPlainProbe() {
        var parallel = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        var plain = MTPBlockSizer(maximumBlockSize: 16)
        func simulate(_ sizer: inout MTPBlockSizer, singleDraft: Int = 40) -> [Int] {
            (0 ..< 256).map { _ in
                let width = sizer.blockSize
                sizer.record(
                    drafted: width - 1, accepted: min(1, width - 1),
                    duration: .milliseconds(width == 1 ? 10 : width == 2 ? singleDraft : 40))
                return width
            }
        }
        let control = simulate(&plain)
        let widths = simulate(&parallel)
        #expect(control.suffix(32).contains(1))
        #expect(widths.prefix(8).contains(1))
        #expect(widths.filter { $0 == 1 }.count >= 240)

        var cheapDraft = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        let narrow = simulate(&cheapDraft, singleDraft: 12)
        #expect(narrow.prefix(8).contains(1))
        #expect(narrow.filter { $0 == 2 }.count >= 192)
    }

    @Test(arguments: [8, 16])
    func parallelDraftPricesNarrowerBlocksWithSustainedAcceptance(maximum: Int) {
        var sizer = MTPBlockSizer(maximumBlockSize: maximum, parallelDraft: true)
        let widths = (0 ..< 256).map { _ in
            let width = sizer.blockSize
            let cost = width == 1 ? 10 : width <= 4 ? 24 : 80
            sizer.record(
                drafted: width - 1, accepted: min(3, width - 1), duration: .milliseconds(cost))
            return width
        }
        #expect(widths.prefix(16).contains(1))
        #expect(widths.prefix(16).contains(4))
        #expect(widths.filter { $0 == 4 }.count >= 192)

        var cheap = MTPBlockSizer(maximumBlockSize: maximum, parallelDraft: true)
        let full = Self.run(64, on: &cheap) { $0 }
        #expect(full.suffix(32).allSatisfy { $0 == maximum })
    }

    @Test func parallelDraftUsesPrefixSurvivalBeforePlainSteps() {
        var sizer = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        let widths = Self.run(6, on: &sizer) { $0 }
        #expect(widths == [16, 16, 16, 16, 16, 16])
        var partial = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        #expect(Self.run(3, on: &partial) { _ in 2 } == [16, 8, 8])
        var shortPrefixes = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        #expect(Self.run(3, on: &shortPrefixes) { _ in 1 } == [16, 4, 4])
        var priced = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        for _ in 0 ..< 2 {
            priced.record(drafted: 15, accepted: 15, duration: .milliseconds(40))
            priced.record(drafted: 7, accepted: 7, duration: .milliseconds(10))
        }
        #expect(priced.blockSize == 8)
        var rejecting = MTPBlockSizer(maximumBlockSize: 16, parallelDraft: true)
        let narrow = Self.run(20, on: &rejecting) { _ in 0 }
        #expect(narrow.prefix(3) == [16, 1, 1])
        #expect(narrow.last == 1)
        var odd = MTPBlockSizer(maximumBlockSize: 9, parallelDraft: true)
        #expect(Self.run(3, on: &odd) { $0 } == [1, 1, 9])
        var short = MTPBlockSizer(maximumBlockSize: 4, parallelDraft: true)
        #expect(Self.run(3, on: &short) { $0 } == [1, 1, 4])
    }

    @Test("keeps the full block while every draft is kept")
    func keepsFullBlock() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(40, on: &sizer) { $0 }

        #expect(blockSizes.dropFirst(2).allSatisfy { $0 == 9 })
    }

    @Test("narrows the block when deep drafts are rejected")
    func narrowsBlock() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(40, on: &sizer) { Swift.min($0, 1) }

        #expect(blockSizes.suffix(30).allSatisfy { (2 ... 4).contains($0) })
    }

    @Test("decodes plainly while every draft is rejected, with rare drafting rounds")
    func fallsBackToPlainDecoding() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(100, on: &sizer) { _ in 0 }

        #expect(blockSizes.suffix(90).filter { $0 == 1 }.count >= 80)
    }

    @Test("drafts the full block again once drafts are kept after a rejected stretch")
    func returnsToDrafting() throws {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)
        _ = Self.run(100, on: &sizer) { _ in 0 }

        let blockSizes = Self.run(100, on: &sizer) { $0 }

        let plainSteps = try #require(blockSizes.firstIndex { $0 > 1 })
        #expect(plainSteps < 20)
        #expect(blockSizes.suffix(70).allSatisfy { $0 == 9 })
    }

    @Test("ignores a single stalled round")
    func ignoresStall() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)
        _ = Self.run(20, on: &sizer) { $0 }
        #expect(sizer.blockSize == 9)

        sizer.record(drafted: 8, accepted: 8, duration: .seconds(1))

        #expect(sizer.blockSize == 9)
    }

    @Test("does not price a block by its first round alone")
    func ignoresColdFirstRound() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
        }

        sizer.record(drafted: 8, accepted: 8, duration: .seconds(1))
        let blockSizes = Self.run(10, on: &sizer) { $0 }

        #expect(blockSizes.allSatisfy { $0 == 9 })
    }
}
