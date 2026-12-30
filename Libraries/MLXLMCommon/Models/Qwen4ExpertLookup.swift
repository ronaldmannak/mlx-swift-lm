// Copyright © 2026 PicoMLX. All rights reserved.

import MLX

extension Qwen4ExpertPages {
    package enum LookupMode: String, Sendable {
        case cpu, automatic, single, paired

        // Paired ordinary decode pays off at the largest partial grant.
        // Verifying multiple positions together raises the chance of replay.
        var minimumSlots: Int { self == .automatic ? 192 : 8 }

        func width(slots: Int) -> Int {
            guard slots >= minimumSlots, slots < AdaptiveCache.fullCapacity else { return 0 }
            switch self {
            case .cpu: return 0
            case .single: return 1
            case .automatic, .paired: return 2
            }
        }
    }

    /// Only this forward may read the reserved bank until its projection completes.
    final class LookupStep {
        fileprivate let pool: DecodePool
        fileprivate let positions: Int
        fileprivate var projection: Projection?
        private var reserved = true
        var combine: ((MLXArray) -> MLXArray)?
        var inject: ((MLXArray) -> MLXArray)?

        fileprivate struct Projection {
            let codes: MLXArray
            let output: MLXArray
            let tensors: [Tensor]
            let builtTable: Bool
            let repair: ([Int]) -> MLXArray
        }

        fileprivate init?(pool: DecodePool, positions: Int) {
            guard pool.reserveLookup() else { return nil }
            self.pool = pool
            self.positions = positions
        }

        func project(_ expanded: MLXArray, indices: MLXArray, tensors: [Tensor]) -> MLXArray {
            precondition(reserved && projection == nil && indices.size == positions * 8)
            let bank = pool.lookupWeights(tensors)
            let codes = MLX.take(bank.table, indices, axis: 0)
            let rows = MLX.bitwiseAnd(codes, 255).asType(indices.dtype)
            let width = expanded.dim(-1)
            let count = positions
            let input = count == 1 ? expanded : expanded.reshaped(count, 1, 1, 1, width)
            func gather(_ rows: MLXArray) -> MLXArray {
                let slots = count == 1 ? rows : rows.reshaped(count, 1, 8)
                let output = DecodePool.project(
                    input, slots: slots, weights: bank.weights, sorted: false
                ).squeezed(axis: -2)
                return count == 1 ? output : output.reshaped(1, count, 8, width)
            }
            let output = gather(rows)
            projection = Projection(
                codes: codes, output: output, tensors: tensors, builtTable: bank.built
            ) { exact in
                gather(
                    MLXArray(exact.map(Int32.init)).asType(indices.dtype).reshaped(indices.shape))
            }
            return output
        }

        fileprivate func release(after output: MLXArray? = nil, forward: ExpertForward? = nil) {
            precondition(reserved)
            reserved = false
            if let output, let forward {
                forward.hold(output, release: pool.releaseBank)
            } else {
                if let output { eval(output) }
                pool.releaseBank()
            }
        }
    }

    /// A window commits through its first miss. Only the invalid suffix needs
    /// another attention pass. Its provisional routes never touch the LRU.
    final class LookupWindow {
        private let cache: AdaptiveCache
        private let steps: [LookupStep]
        private var finished = false

        var count: Int { steps.count }
        subscript(offset: Int) -> Access { .lookup(steps[offset]) }

        init?(cache: AdaptiveCache, positions: Int, first: DecodePool, second: DecodePool?) {
            guard !Task.isCancelled, let head = LookupStep(pool: first, positions: positions)
            else { return nil }
            self.cache = cache
            if let second, second.capacity == first.capacity,
                let tail = LookupStep(pool: second, positions: positions)
            {
                steps = [head, tail]
            } else {
                steps = [head]
            }
        }

        deinit {
            guard !finished else { return }
            // A cancelled forward may have built only part of the window.
            for step in steps { step.release(after: step.projection?.output) }
        }

        func finish(_ proposed: MLXArray, forward: ExpertForward?) -> (count: Int, output: MLXArray)
        {
            precondition(!finished)
            finished = true
            let projections = steps.map { $0.projection! }
            let codes = projections.map { $0.codes.reshaped(-1) }
            let packed = count == 1 ? codes[0] : concatenated(codes)
            // Finish every consumer of these planes before committing any writes.
            eval([proposed, packed] + projections.map(\.output))
            let words = packed.asArray(Int32.self)
            forward?.finish()

            let routes = steps[0].positions * 8
            var committed = count
            var result = proposed
            var loads = 0
            for (index, step) in steps.enumerated() {
                guard index < committed else {
                    step.release()
                    continue
                }
                let projection = projections[index]
                let slice = words[index * routes ..< (index + 1) * routes]
                let ids = slice.map { Int($0 >> 9) }
                let selection = step.pool.commitLookup(ids, tensors: projection.tensors)
                assert((selection.loaded > 0) == slice.contains { $0 & 256 != 0 })
                guard selection.loaded > 0 else {
                    step.release()
                    continue
                }
                committed = index + 1
                loads = selection.loaded
                let repaired = projection.repair(selection.rows)
                step.release(after: repaired, forward: forward)
                let combined = step.combine?(repaired) ?? repaired
                result = step.inject?(combined) ?? combined
            }
            cache.recordLookup(
                width: count, committed: committed, requests: committed * routes, loads: loads,
                tableBuilds: projections.count { $0.builtTable })
            return (committed, result)
        }
    }
}
