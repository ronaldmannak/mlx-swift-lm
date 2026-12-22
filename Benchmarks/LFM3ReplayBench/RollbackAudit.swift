// Integration checks using the real quantized target, separate from the timed runs.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private func checkStops() {
    let eos = 9
    for width in [7, 15] {
        let proposals = Array(repeating: Int32(1), count: width)
        for accepted in 0 ... width {
            var choices = Array(repeating: Int32(1), count: width + 1)
            choices[accepted] = 2
            let prefix = VerifiedPrefix(proposed: proposals, predicted: choices, eos: eos)
            precondition(prefix.accepted == accepted && prefix.emitted.last == 2)
            precondition(prefix.emitted.count == accepted + 1)
            choices[accepted] = Int32(eos)
            let stop = VerifiedPrefix(proposed: proposals, predicted: choices, eos: eos)
            precondition(stop.accepted == accepted && stop.emitted.count == accepted + 1)
            precondition(stop.emitted.last == eos)
            if accepted < width {
                var matching = proposals
                matching[accepted] = Int32(eos)
                let agreed = VerifiedPrefix(proposed: matching, predicted: choices, eos: eos)
                precondition(agreed.accepted == accepted + 1 && agreed.emitted == stop.emitted)
            }
        }
    }
}

private func checkWindow(
    before: [KVCache], verified: [KVCache], committed: [KVCache], count: Int, kept: Int
) {
    var errors = [MLXArray]()
    for i in before.indices {
        guard let prior = before[i].currentKeyValues() else { continue }
        let full = verified[i].currentKeyValues()!
        let final = committed[i].currentKeyValues()!
        let window = before[i].maxSize ?? (before[i].offset + kept)
        func check(_ previous: MLXArray, _ block: MLXArray, _ actual: MLXArray) {
            let start = block.dim(2) - count
            let appended = block[.ellipsis, start ..< start + kept, 0...]
            let expected = concatenated([previous, appended], axis: 2)
            let n = min(window, expected.dim(2))
            precondition(actual.dim(2) >= n)
            let reference = expected[.ellipsis, (expected.dim(2) - n)..., 0...]
            let live = actual[.ellipsis, (actual.dim(2) - n)..., 0...]
            errors.append(abs(reference - live).max())
        }
        check(prior.keys, full.keys, final.keys)
        check(prior.values, full.values, final.values)
    }
    precondition(!errors.isEmpty && stacked(errors).max().item(Float.self) == 0)
}

func auditRollback(target: LFM3Model) throws {
    checkStops()
    let verifier = try RowVerifier(target, shared: true)
    let layers = [2, 6, 10, 18, 22]
    let context = try LFM3DFlash2Replay.liveCache(target, parameters: nil)
    let tokens = MLXArray((0 ..< 1100).map { Int32(100 + ($0 * 1307) % 29000) }).reshaped(1, -1)
    let offsets = [241, 253, 256, 257, 509, 512, 513, 1021, 1024, 1025]
    let prompt = target.hiddenStates(tokens[0..., ..<offsets[0]], cache: context)
    eval(prompt, context)
    for offset in offsets {
        while context[0].offset < offset {
            let i = context[0].offset
            let h = target.hiddenStates(tokens[0..., i ..< i + 1], cache: context)
            eval(h, context)
        }
        for count in [8, 16] {
            let exact = count == 8
            let block = tokens[0..., offset ..< offset + count]
            let reference = context.map { $0.copy() }
            let verified = context.map { $0.copy() }
            let full = liveVerification(
                block: block, cache: verified, target: target, layers: layers,
                verifier: exact ? verifier : nil)
            eval(full.logits, full.features, verified)
            for kept in 1 ... count {
                autoreleasepool {
                    var candidate = context.map { $0.copy() }
                    let checkpoint = VerificationCheckpoint(
                        cache: candidate, count: count, exact: exact)
                    // Change every rejected row while preserving the native arithmetic shape.
                    let changed =
                        kept == count
                        ? block
                        : concatenated(
                            [block[0..., ..<kept], block[0..., kept...] + 41], axis: 1)
                    let result = liveVerification(
                        block: changed, cache: candidate, target: target, layers: layers,
                        verifier: exact ? verifier : nil)
                    eval(result.logits, result.features, candidate)
                    checkpoint.commit(kept, cache: &candidate)
                    checkWindow(
                        before: context, verified: verified, committed: candidate,
                        count: count, kept: kept)
                    let expected: [KVCache]
                    if exact {
                        let h = target.hiddenStates(
                            block[0..., kept - 1 ..< kept], cache: reference)
                        eval(h, reference)
                        expected = reference.map { $0.copy() }
                    } else {
                        // Native block reductions differ from serial. Compare the two suffixes.
                        var original = context.map { $0.copy() }
                        let restore = VerificationCheckpoint(
                            cache: original, count: count, exact: false)
                        let native = liveVerification(
                            block: block, cache: original, target: target, layers: layers,
                            verifier: nil)
                        eval(native.logits, original)
                        restore.commit(kept, cache: &original)
                        expected = original
                    }
                    let next = MLXArray([Int32(8123)]).reshaped(1, 1)
                    let a = target(next, cache: candidate)
                    let b = target(next, cache: expected)
                    let error = abs(a - b).max().item(Float.self)
                    precondition(error == 0, "Continuation error at offset \(offset), kept \(kept)")
                }
            }
            print("Verified all \(count) prefixes at \(offset) for \(exact ? "exact" : "fast")")
        }
    }
}
