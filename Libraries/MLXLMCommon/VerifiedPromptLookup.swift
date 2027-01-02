// Copyright © 2026 PicoMLX. All rights reserved.

/// A drafter whose commit can rebuild context from the target even when drafting was skipped.
package protocol PromptLookupDrafter: StatefulMTPDrafterModel {
    var maximumLookupWidth: Int { get }
}

/// A target that can stage more copied rows than the predictor can generate.
package protocol WidePromptLookupDrafter: PromptLookupDrafter {
    static var maximumCopyRows: Int { get }
}

/// Per-request history. A normalized tool result is a separate proposal source.
/// Only prompt tokens and tokens chosen by the target enter the live history.
package struct VerifiedPromptLookup {
    private struct Suffix: Hashable {
        let a, b, c: Int32
    }

    private struct Index {
        var ids = [Int32]()
        var ends = [Suffix: [Int]]()

        var key: Suffix {
            let n = ids.count
            return Suffix(a: ids[n - 3], b: ids[n - 2], c: ids[n - 1])
        }

        mutating func append(_ tokens: [Int32]) {
            for token in tokens {
                ids.append(token)
                if ids.count >= 3 { ends[key, default: []].append(ids.count) }
            }
        }

        func match(_ tail: Index, minimum: Int) -> (end: Int, length: Int)? {
            var best = minimum - 1
            var source: Int?
            let n = tail.ids.count
            for end in (ends[tail.key] ?? []).suffix(33).reversed() where end <= ids.count - 2 {
                var length = 3
                while length < min(64, end, n), tail.ids[n - length - 1] == ids[end - length - 1] {
                    length += 1
                }
                if length > best {
                    best = length
                    source = end
                    if best == 64 { break }
                }
            }
            return source.map { ($0, best) }
        }
    }

    private var history = Index()
    private var tool = Index()
    private let wide: Bool
    private var continuation: (end: Int, length: Int, tool: Bool)?
    private var copiedCount = 0
    private var wholeCopies = 0
    private var misses = 0
    private var cooldown = 0
    package private(set) var copyRounds = 0
    package private(set) var copyAccepted = 0

    package init(wide: Bool = false, toolTokens: [Int32] = []) {
        self.wide = wide
        tool.append(toolTokens)
    }

    package mutating func append(_ tokens: [Int32], accepted: Int = 0) {
        if let next = continuation {
            let source = next.tool ? tool.ids : history.ids
            if copiedCount == 0 || accepted != copiedCount || tokens.count != accepted + 1
                || tokens.last != source[next.end - 1]
            {
                continuation = nil
            }
        }
        if copiedCount > 0 {
            wholeCopies = accepted == copiedCount && accepted >= 7 ? wholeCopies + 1 : 0
            copyAccepted += accepted
            misses = accepted == 0 ? misses + 1 : 0
            if misses >= (wide ? 4 : 1) {
                cooldown = 8
                misses = 0
            }
            copiedCount = 0
        }
        history.append(tokens)
    }

    /// Whether the last five tokens occur earlier, so that one more matching token starts a copy.
    package mutating func expectsCopy() -> Bool {
        if cooldown > 0 {
            cooldown -= 1
            return false
        }
        return history.ids.count >= 7 && history.match(history, minimum: 5) != nil
    }

    /// Require a six-token verbatim suffix and two available source tokens.
    package mutating func copied(limit: Int) -> [Int32]? {
        guard limit >= 2, history.ids.count >= 6 else { return nil }
        if cooldown > 0 {
            cooldown -= 1
            return nil
        }
        guard let match = continuation ?? bestMatch() else {
            wholeCopies = 0
            return nil
        }
        let source = match.tool ? tool.ids : history.ids
        let width: Int
        if wide {
            // Require both sustained acceptance and a long match before risking a large rollback.
            switch (wholeCopies, match.length) {
            case (4..., 64): width = 511
            case (3..., 64): width = 255
            case (2..., 30...): width = 63
            case (1..., 14...): width = 15
            default: width = 7
            }
        } else {
            width = wholeCopies > 0 ? 15 : 7
        }
        copiedCount = min(limit, width, source.count - match.end)
        copyRounds += 1
        let end = match.end + copiedCount
        // A fully verified copy and matching bonus identify the next source offset
        // even when many lines have identical suffixes.
        if wide, end + 3 <= source.count {
            continuation = (end + 1, min(64, match.length + copiedCount + 1), match.tool)
        } else {
            continuation = nil
        }
        return Array(source[match.end ..< end])
    }

    private func bestMatch() -> (end: Int, length: Int, tool: Bool)? {
        let live = history.match(history, minimum: 6)
        if !tool.ids.isEmpty, let alternate = tool.match(history, minimum: 6),
            alternate.length > (live?.length ?? 0)
        {
            return (alternate.end, alternate.length, true)
        }
        return live.map { ($0.end, $0.length, false) }
    }
}
