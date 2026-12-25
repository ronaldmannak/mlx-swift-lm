// Copyright © 2026 PicoMLX. All rights reserved.

/// A drafter whose commit can rebuild context from the target even when drafting was skipped.
package protocol PromptLookupDrafter: StatefulMTPDrafterModel {
    var maximumLookupWidth: Int { get }
}

/// Per-request history. Only the prompt and tokens chosen by the target enter this index.
package struct VerifiedPromptLookup {
    private struct Suffix: Hashable {
        let a, b, c: Int32
    }

    private var history = [Int32]()
    private var ends = [Suffix: [Int]]()
    private var copiedCount = 0
    private var widen = false
    private var cooldown = 0
    package private(set) var copyRounds = 0
    package private(set) var copyAccepted = 0

    package init() {}

    private var key: Suffix {
        let n = history.count
        return Suffix(a: history[n - 3], b: history[n - 2], c: history[n - 1])
    }

    package mutating func append(_ tokens: [Int32], accepted: Int = 0) {
        if copiedCount > 0 {
            widen = accepted == copiedCount && accepted >= 7
            copyAccepted += accepted
            if accepted == 0 { cooldown = 8 }
            copiedCount = 0
        }
        for token in tokens {
            history.append(token)
            if history.count >= 3 { ends[key, default: []].append(history.count) }
        }
    }

    /// Whether the last five tokens occur earlier, so that one more matching token starts a copy.
    package mutating func expectsCopy() -> Bool {
        if cooldown > 0 {
            cooldown -= 1
            return false
        }
        return source(matching: 5) != nil
    }

    /// Require a six-token verbatim suffix and two available source tokens.
    package mutating func copied(limit: Int) -> [Int32]? {
        guard limit >= 2, history.count >= 8 else { return nil }
        if cooldown > 0 {
            cooldown -= 1
            return nil
        }
        guard let source = source(matching: 6) else {
            widen = false
            return nil
        }
        // Only widen after the previous seven-token copy was accepted in full.
        copiedCount = min(limit, widen ? 15 : 7, history.count - source)
        copyRounds += 1
        return Array(history[source ..< source + copiedCount])
    }

    /// Where the tokens after the longest earlier match of the history's end start.
    private func source(matching minimum: Int) -> Int? {
        let n = history.count
        guard n >= minimum + 2 else { return nil }
        var best = minimum - 1
        var source: Int?
        for end in (ends[key] ?? []).suffix(33).reversed() where end <= n - 2 {
            var length = 3
            while length < min(64, end), history[n - length - 1] == history[end - length - 1] {
                length += 1
            }
            if length > best {
                best = length
                source = end
            }
        }
        return source
    }
}
