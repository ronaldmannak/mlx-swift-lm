// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Inference-only reader for local, immutable affine Mini shards. One pool per packed layout.
package struct Inkling2ExpertPages {
    package enum ReadMode: String, Sendable {
        case mapped, positional, uncached

        func read(_ tensor: Tensor, id: Int, into destination: UnsafeMutableRawPointer) {
            guard self == .mapped else { return tensor.read(id, to: destination) }
            tensor.shard.copy(
                at: tensor.spec.offset + id * tensor.stride, count: tensor.stride, to: destination)
        }
    }

    typealias Tensor = Qwen4ExpertPages.Tensor
    let layers: [Layer]
    package let decodeBudget: Int
    package let namespaces: [String]
    private let pools: [Pool]
    package var scratchBytes: Int { pools.reduce(0) { $0 + $1.experts * $1.stride } }
    var minimumCacheBytes: Int { pools.reduce(0) { $0 + 8 * $1.stride } }
    package var statistics: [String: Int] {
        pools.reduce(into: [:]) { $0.merge($1.statistics, uniquingKeysWith: +) }
    }

    static func invalid(_ detail: String) -> ModelFactoryError {
        .invalidConfiguration("Inkling 2 expert pages: \(detail)")
    }

    package init(
        directory: URL, configuration: Inkling2Configuration,
        quantization: BaseConfiguration.PerLayerQuantization, cacheBytes: Int,
        readMode: ReadMode = .mapped
    ) throws {
        let text = configuration.text
        guard configuration.modelType == "inkling2_loop", let loop = text.loop,
            text.hiddenLayers == 24, text.routedExperts == 128, text.expertsPerToken == 8,
            text.hiddenSize == 2304, text.intermediateSize == 1152,
            ((27 << 20) ... Inkling2ExpertPlan.maximumCacheBytes).contains(cacheBytes)
        else { throw Self.invalid("expected Mini with 27 to 10206 MiB of decode storage") }

        var tensors = [String: Tensor]()
        for url in try safetensorWeightURLs(in: directory) {
            guard
                let shard = try Qwen4ExpertPages.Shard.open(
                    url,
                    matching: {
                        $0.contains(".mlp.experts.")
                    })
            else { continue }
            #if os(macOS)
            if readMode == .uncached && fcntl(shard.file.fileDescriptor, F_NOCACHE, 1) != 0 {
                throw Self.invalid("unable to set F_NOCACHE on expert shard")
            }
            #endif
            for (name, spec) in shard.header {
                guard tensors[name] == nil else { throw Self.invalid("duplicate \(name)") }
                tensors[name] = Tensor(shard: shard, spec: spec)
            }
        }
        let names = (0 ..< text.hiddenLayers).map { "model.layers.\($0).mlp.experts" }
        let weights = try names.map { name in
            try Self.take(&tensors, name: name, quantization: quantization)
        }
        guard tensors.isEmpty else { throw Self.invalid("unexpected routed weights") }
        let byLayer = try Self.allocatePools(
            weights, cacheBytes: cacheBytes, readMode: readMode,
            pinned: Self.pinnedLayers(loop: loop, cacheBytes: cacheBytes, readMode: readMode))
        var seen = Set<ObjectIdentifier>()
        pools = byLayer.filter { seen.insert(ObjectIdentifier($0)).inserted }
        for pool in pools { pool.monitorPressure() }
        decodeBudget = min(
            cacheBytes, weights.reduce(0) { $0 + $1.reduce(0) { $0 + $1.spec.count } })
        namespaces = names
        layers = weights.enumerated().map { index, tensors in
            Layer(
                index: index, tensors: tensors, pool: byLayer[index], gateCap: text.gateSoftcap,
                upCap: text.upSoftcap)
        }
    }

    // A bank's planes have fixed strides. Share it only across layers with identical
    // packed shapes. Reserve one top-8 route per layout before splitting spare bytes.
    static func allocatePools(
        _ weights: [[Tensor]], cacheBytes: Int, readMode: ReadMode, pinned: Range<Int> = 0 ..< 0
    ) throws -> [Pool] {
        let layouts = Dictionary(grouping: weights.indices) { i in weights[i].map { $0.spec.shape }
        }
        let groups = layouts.values.map { indices in
            let layout = weights[indices[0]]
            let stride = layout.reduce(0) { $0 + $1.stride }
            let capacity = indices.count * layout[0].spec.shape[0]
            return (indices, stride, capacity)
        }
        let minimum = groups.reduce(0) { $0 + 8 * $1.1 }
        let full = groups.reduce(0) { $0 + $1.1 * $1.2 }
        guard cacheBytes >= minimum else {
            throw invalid("insufficient storage for all expert layouts")
        }
        let spare = min(full, cacheBytes) - minimum
        var result = [Int: Pool]()
        for (indices, stride, capacity) in groups {
            let slots = 8 + spare * (capacity - 8) / max(1, full - minimum)
            let pool = Pool(
                layout: weights[indices[0]], cacheBytes: slots * stride, readMode: readMode,
                layerIndices: indices, pinned: pinned)
            for i in indices { result[i] = pool }
        }
        return weights.indices.map { result[$0]! }
    }

    // Mini visits the core three times per token. Keep a measured prefix
    // resident and leave the rest of the grant for on-demand reads.
    static func pinnedLayers(
        loop: Inkling2LoopConfiguration, cacheBytes: Int, readMode: ReadMode
    ) -> Range<Int> {
        let full = Inkling2ExpertPlan.maximumCacheBytes
        guard readMode == .positional, loop.core == 6 ..< 18, loop.passes == 3,
            cacheBytes < full
        else { return 0 ..< 0 }

        let count: Int
        switch cacheBytes {
        case (8 << 30)...: return loop.core
        case (6 << 30)...: count = 10
        case (full / 2)...: count = 6
        case (4 << 30)...: count = 2
        default: return 0 ..< 0
        }
        return loop.coreStart ..< (loop.coreStart + count)
    }

    // A partial grant can release prompt scratch before allocating the decode bank.
    // A full grant keeps the immutable layers throughout prefill.
    package var prefillResidentBytes: Int { pools.reduce(0) { $0 + $1.prefillResidentBytes } }

    package static func prefillStep(
        ceiling: Int, available: Int, decodeBytes: Int, prefillBytes: Int = 0,
        scratchBytes: Int = 0
    ) throws -> Int {
        let space = available - (1280 << 20)
        let resident =
            decodeBytes == Inkling2ExpertPlan.maximumCacheBytes ? decodeBytes : prefillBytes
        guard space >= decodeBytes,
            let step = [4096, 2048, 1024, 512].map({ min($0, ceiling) })
                .first(where: {
                    resident + max(scratchBytes, 512 << 20) + $0 * (1536 << 10) <= space
                })
        else { throw invalid("insufficient headroom for this cache or prefill") }
        return step
    }

    static func take(
        _ tensors: inout [String: Tensor], name: String,
        quantization: BaseConfiguration.PerLayerQuantization
    ) throws -> [Tensor] {
        var result = [Tensor]()
        for (projection, input) in [("w13", 2304), ("w2", 1152)] {
            let path = name + "." + projection
            guard let q = quantization.quantization(layer: path), q.mode == .affine,
                q.bits == 2 || q.bits == 3, q.groupSize == 64
            else { throw invalid("expected 2- or 3-bit affine groups of 64 at \(path)") }
            for part in ["weight", "scales", "biases"] {
                let key = path + "." + part
                let packed = part == "weight"
                let width = packed ? input * q.bits / 32 : input / 64
                guard let tensor = tensors.removeValue(forKey: key),
                    tensor.spec.shape == [128, 2304, width],
                    tensor.spec.dtype == (packed ? "U32" : "BF16"),
                    tensor.spec.count == 128 * 2304 * width * (packed ? 4 : 2)
                else { throw invalid("invalid tensor \(key)") }
                result.append(tensor)
            }
        }
        return result
    }

    struct Layer {
        let index: Int
        let tensors: [Tensor]
        let pool: Pool
        let gateCap: Float
        let upCap: Float

        private static func project(
            _ weights: ArraySlice<MLXArray>, _ input: MLXArray, _ routes: MLXArray, _ sorted: Bool
        ) -> MLXArray {
            let part = Array(weights)
            // The loader checked the packed width against the descriptor for this projection.
            let bits = part[0].dim(-1) * 32 / input.dim(-1)
            return MLX.gatherQuantizedMM(
                input, part[0], scales: part[1], biases: part[2], rhsIndices: routes,
                transpose: true, groupSize: 64, bits: bits, sortedIndices: sorted)
        }

        func decodeWeights(batchSize: Int, topK: Int, forward: Forward?) -> [MLXArray]? {
            guard let weights = pool.decodeWeights(layer: index, requests: batchSize * topK)
            else { return nil }
            // Releasing a mutable bank takes the same lock as the lookup.
            forward?.finish()
            return weights
        }

        func project(
            _ x: MLXArray, indices: MLXArray, weights: [MLXArray],
            orderRows: Bool = false, prompt: Bool = false
        ) -> MLXArray {
            // Only prompts report sorted routes. MLX selects that kernel by bank size.
            Inkling2Experts.project(
                x, indices: indices, quantized: true,
                gateCap: gateCap, upCap: upCap, orderRows: orderRows,
                gateUp: { Self.project(weights[0 ..< 3], $0, $1, $2 && prompt) },
                down: { Self.project(weights[3 ..< 6], $0, $1, $2 && prompt) })
        }

        func callAsFunction(
            _ x: MLXArray, indices: MLXArray, orderRows: Bool = false, forward: Forward? = nil
        ) -> MLXArray {
            pool.withWeights(layer: index, tensors: tensors, x, indices: indices, forward: forward)
            {
                bank, x, routes, prompt in
                project(
                    x, indices: routes, weights: bank.weights, orderRows: orderRows, prompt: prompt)
            }
        }
    }

    typealias Forward = ExpertForward

    final class Pool: @unchecked Sendable {
        private let lock = NSCondition()
        private var busy = false
        private let maximum: Int
        private var pressure = ExpertPressure.normal
        private var trims = 0
        private var monitor: ExpertPressureMonitor?
        private let readMode: ReadMode
        fileprivate let experts: Int
        fileprivate let stride: Int
        private var rows: Int
        private let fits: Bool
        private let pinned: Set<Int>
        // Whole layers are immutable. MLX can keep using them after a pressure trim.
        private var complete = [Int: ExpertBank]()
        private var decode: ExpertBank?
        private var prompt: ExpertBank?
        /// Calls until MLX can give back a dropped bank.
        private var stale = 0
        private var requests = 0
        private var traceVisits = 0
        private var readbacks = 0
        private var misses = 0
        private var grouped = 0

        init(
            layout: [Tensor], cacheBytes: Int, readMode: ReadMode = .mapped,
            layerIndices: [Int] = [], pinned: Range<Int> = 0 ..< 0
        ) {
            self.readMode = readMode
            experts = layout[0].spec.shape[0]
            stride = layout.reduce(0) { $0 + $1.stride }
            maximum = max(8, cacheBytes / stride)
            fits = !layerIndices.isEmpty && maximum >= layerIndices.count * experts
            // Layer IDs are global. Reserve only this layout's share, leaving one mutable route.
            let limit = (maximum - 8) / experts
            self.pinned = fits ? [] : Set(layerIndices.filter(pinned.contains).prefix(limit))
            rows = maximum
        }

        var prefillResidentBytes: Int {
            // Partial grants only promote their pinned layers at decode.
            fits ? maximum * stride : 0
        }

        private func releaseBank() {
            lock.withLock {
                busy = false
                lock.broadcast()
            }
        }

        func monitorPressure() {
            monitor = ExpertPressureMonitor { [weak self] in self?.adjust(to: $0) }
        }

        /// Free the bank at once. Copying its experts would need more memory first.
        func adjust(to level: ExpertPressure) {
            lock.withLock {
                guard level != pressure else { return }
                pressure = level
                switch level {
                case .normal: break  // The next prompt restores the full size.
                case .warning: resize(max(8, rows / 2))
                case .critical: resize(8)
                }
            }
        }

        private func resize(_ count: Int) {
            guard count != rows else { return }
            if count < rows { trims += 1 }
            rows = count
            if decode != nil || !complete.isEmpty { stale = 2 }
            complete.removeAll()
            decode = nil
        }

        var statistics: [String: Int] {
            lock.withLock {
                [
                    "capacityBytes": rows * stride, "decodeRequests": requests,
                    "mutableBytes": decode?.byteCount ?? 0,
                    "decodeMisses": misses, "decodeBytes": misses * stride,
                    "completeLayers": complete.count, "decodeReadbacks": readbacks,
                    "groupedBytes": grouped * stride, "scratchBytes": experts * stride,
                    "decodeTraceVisits": traceVisits, "trims": trims,
                ]
            }
        }

        /// A trim can drop the bank while an in-flight trace still owns its arrays.
        func decodeWeights(layer: Int, requests count: Int) -> [MLXArray]? {
            guard fits || pinned.contains(layer) else { return nil }
            return lock.withLock {
                guard let bank = complete[layer] else { return nil }
                requests += count
                traceVisits += 1
                return bank.weights
            }
        }

        func withWeights(
            layer: Int, tensors: [Tensor], _ x: MLXArray, indices: MLXArray,
            forward: Forward?,
            project: (_ bank: ExpertBank, _ x: MLXArray, _ routes: MLXArray, _ prompt: Bool)
                -> MLXArray
        ) -> MLXArray {
            let planes = tensors.map(\.plane)
            let experts = experts
            let mode = readMode
            // Decode keys combine the layer and the expert.
            let read: @Sendable (Int, Int, [UnsafeMutableRawBufferPointer]) -> Void = {
                key, first, rows in
                for (i, row) in rows.enumerated() {
                    mode.read(tensors[first + i], id: key % experts, into: row.baseAddress!)
                }
            }
            let prefill = indices.dim(-2) != 1
            func projectComplete(_ bank: ExpertBank) -> MLXArray {
                if !prefill { requests += indices.size }
                let output = project(bank, x, indices, prefill)
                // Bound prompt activations as in the scratch path.
                if prefill || forward == nil { eval(output) }
                return output
            }
            // Partial grants first fill whole layers at decode. Subsequent prompts
            // can reuse them without reading routes on the CPU.
            let mayPromote = fits || (!prefill && pinned.contains(layer))
            var needsRoutes = true
            if fits || pinned.contains(layer) {
                let output = lock.withLock {
                    needsRoutes =
                        !mayPromote || pressure != .normal || (!prefill && rows != maximum)
                    return complete[layer].map(projectComplete)
                }
                if let output {
                    forward?.finish()
                    return output
                }
            }
            let routes = needsRoutes ? indices.asArray(Int32.self) : nil
            // Release our previous mutable bank before waiting for exclusive access.
            forward?.finish()
            return lock.withLock {
                while busy { lock.wait() }
                if !prefill && routes != nil { readbacks += 1 }
                // MLX keeps a dropped bank. It gets there shortly after the last output
                // that read it is done, so return it one call later.
                if stale > 0 {
                    stale -= 1
                    if stale == 0 { Memory.clearCache() }
                }
                if prefill && pressure == .normal { resize(maximum) }
                // Recheck after waiting. Any prompt length can start a fully cached
                // request, including a single position with no separate prefill.
                if mayPromote, pressure == .normal, rows == maximum {
                    if let bank = complete[layer] { return projectComplete(bank) }
                    // Only a full grant replaces the shared bank.
                    if fits, decode != nil {
                        decode = nil
                        Memory.clearCache()
                    }
                    let bank = prompt ?? ExpertBank(capacity: experts, planes: planes)
                    prompt = nil
                    bank.fill((0 ..< experts).map { ($0, $0) }, group: 3, read: read)
                    grouped += experts
                    complete[layer] = bank
                    return projectComplete(bank)
                }
                // Pressure may have withdrawn the full grant while we waited.
                if !prefill && routes == nil { readbacks += 1 }
                let ids = (routes ?? indices.asArray(Int32.self)).map(Int.init)
                precondition(ids.allSatisfy { (0 ..< experts).contains($0) })
                let result: MLXArray
                // Decoding feeds one position per row.
                if indices.dim(-2) == 1 {
                    prompt = nil
                    let reserved = rows == maximum ? pinned.count * experts : 0
                    let bank = decode ?? ExpertBank(capacity: rows - reserved, planes: planes)
                    decode = bank
                    let keys = ids.map { layer * experts + $0 }
                    let count = indices.dim(-1)
                    let groups = expertRowGroups(
                        keys, rows: keys.count / count, capacity: bank.capacity)
                    var outputs = [MLXArray]()
                    for group in groups {
                        // Finish a group before the next one replaces its experts.
                        if let last = outputs.last { eval(last) }
                        let selected = bank.select(
                            Array(keys[group.lowerBound * count ..< group.upperBound * count]),
                            group: 3, read: read)
                        misses += selected.loaded
                        let input = groups.count == 1 ? x : x[group]
                        let slots = MLXArray(selected.rows.map(Int32.init))
                            .asType(indices.dtype)
                            .reshaped(groups.count == 1 ? indices.shape : [group.count, 1, count])
                        outputs.append(project(bank, input, slots, false))
                    }
                    requests += ids.count
                    result = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
                } else {
                    // Preserve the full expert axis for MLX's sorted kernel selection.
                    let bank = prompt ?? ExpertBank(capacity: experts, planes: planes)
                    prompt = bank
                    let unique = Set(ids).sorted()
                    bank.fill(unique.map { ($0, $0) }, group: 3, read: read)
                    grouped += unique.count
                    result = project(bank, x, indices, true)
                }
                if let forward {
                    busy = true
                    forward.hold(result, release: releaseBank)
                } else {
                    eval(result)
                }
                return result
            }
        }
    }
}
