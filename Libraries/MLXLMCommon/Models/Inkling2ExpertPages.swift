// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Immutable layers can take ownership of the parallel loader's expert tensors.
package protocol Inkling2ExpertLoading {
    var inkling2Pages: Inkling2ExpertPages? { get }
}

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

    package var loadedExpertBytes: Int { pools.reduce(0) { $0 + $1.loadedExpertBytes } }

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
        let files = try safetensorWeightURLs(in: directory)
        for url in files {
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
        let bytes = weights.reduce(0) { $0 + $1.reduce(0) { $0 + $1.spec.count } }
        // Only the all-three-bit Mini has the layout used to tune partial grants.
        let uniform = bytes == Inkling2ExpertPlan.maximumCacheBytes
        let pinned = Self.pinnedLayers(
            loop: loop, cacheBytes: cacheBytes, readMode: readMode, uniform: uniform)
        let byLayer = try Self.allocatePools(
            weights, cacheBytes: cacheBytes, readMode: readMode, pinned: pinned,
            optimize: uniform && !pinned.isEmpty && cacheBytes >= 5 << 30)
        var seen = Set<ObjectIdentifier>()
        pools = byLayer.filter { seen.insert(ObjectIdentifier($0)).inserted }
        for pool in pools { pool.monitorPressure() }
        decodeBudget = min(cacheBytes, bytes)
        if pools.allSatisfy({ $0.loadsCompleteLayers }) {
            namespaces = []
        } else if readMode == .positional, pools.count == 1, let pool = pools.first,
            pool.supportsPinnedPrefill,
            Self.hasLoadHeadroom(
                files: files, expertBytes: bytes, grant: decodeBudget)
        {
            namespaces = names.indices.filter { !pool.pinned.contains($0) }.map { names[$0] }
        } else {
            namespaces = names
        }
        layers = weights.enumerated().map { index, tensors in
            Layer(
                index: index, tensors: tensors, pool: byLayer[index], gateCap: text.gateSoftcap,
                upCap: text.upSoftcap)
        }
    }

    // At checkpoint time the first prompt is unknown. Reserve non-expert
    // weights, the entire grant and a 4096-token prefill before taking pins.
    private static func hasLoadHeadroom(files: [URL], expertBytes: Int, grant: Int) -> Bool {
        let physical = Int(clamping: ProcessInfo.processInfo.physicalMemory)
        let limit = min(
            physical, GPU.maxRecommendedWorkingSetBytes() ?? physical, Memory.memoryLimit)
        let available = limit - Memory.activeMemory - Memory.cacheMemory
        let workspace = (1792 << 20) + 4096 * (1536 << 10)
        var checkpoint = 0
        for file in files {
            guard let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize,
                size >= 0, size <= Int.max - checkpoint
            else { return false }
            checkpoint += size
        }
        return checkpoint >= expertBytes
            && available - grant - workspace >= checkpoint - expertBytes
    }

    func loadExperts(from weights: inout [String: MLXArray]) throws {
        guard namespaces.count < layers.count else { return }
        let tensors = layers.map(\.tensors)
        for pool in pools {
            try pool.install(tensors, from: &weights, pinnedOnly: !namespaces.isEmpty)
        }
    }

    // A bank's planes have fixed strides. Share it only across layers with identical
    // packed shapes. Reserve one top-8 route per layout before splitting spare bytes.
    static func allocatePools(
        _ weights: [[Tensor]], cacheBytes: Int, readMode: ReadMode, pinned: Range<Int> = 0 ..< 0,
        optimize: Bool = false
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
                layerIndices: indices, pinned: pinned,
                retainPrefill: optimize && cacheBytes >= 7 << 30,
                prefillPins: optimize, compileProjection: optimize)
            for i in indices { result[i] = pool }
        }
        return weights.indices.map { result[$0]! }
    }

    // On oQ3e, extend the three-pass core toward the input first. Leaving the
    // last five layers mutable at 9 GiB lets solo decode check them together.
    static func pinnedLayers(
        loop: Inkling2LoopConfiguration, cacheBytes: Int, readMode: ReadMode,
        uniform: Bool = true
    ) -> Range<Int> {
        let full = Inkling2ExpertPlan.maximumCacheBytes
        guard readMode == .positional, loop.core == 6 ..< 18, loop.passes == 3,
            cacheBytes < full
        else { return 0 ..< 0 }

        let count: Int
        switch cacheBytes {
        case (9 << 30)... where uniform: return 0 ..< 19
        case (8 << 30)... where uniform: return 4 ..< 18
        case (8 << 30)...: return loop.core
        case (7 << 30)... where uniform: return loop.core
        case (6 << 30)...: count = 10
        case (full / 2)...: count = 6
        case (4 << 30)...: count = 2
        default: return 0 ..< 0
        }
        return loop.coreStart ..< (loop.coreStart + count)
    }

    // Prompt scratch and activations can coexist with layers filled before decode.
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
            if forward?.probe != nil { return nil }
            guard let weights = pool.decodeWeights(layer: index, requests: batchSize * topK)
            else { return nil }
            // The pipelined prefix uses only immutable weights. Any pending mutable
            // output is fenced before the next bank write or at forward exit.
            if !pool.pipelinesDecode { forward?.finish() }
            return weights
        }

        func project(
            _ x: MLXArray, indices: MLXArray, weights: [MLXArray],
            orderRows: Bool = false, prompt: Bool = false
        ) -> MLXArray {
            Self.project(
                x, indices: indices, weights: weights, orderRows: orderRows, prompt: prompt,
                gateCap: gateCap, upCap: upCap)
        }

        fileprivate static func project(
            _ x: MLXArray, indices: MLXArray, weights: [MLXArray], orderRows: Bool,
            prompt: Bool, gateCap: Float, upCap: Float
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
            if let probe = forward?.probe {
                return pool.projectCandidate(probe, layer: self, x: x, indices: indices)
            }
            return pool.withWeights(
                layer: index, tensors: tensors, x, indices: indices, forward: forward
            ) {
                weights, x, routes, prompt in
                if !prompt && !orderRows && pool.compilesMutable(layer: index) {
                    return pool.compiled(
                        x, slots: routes, weights: weights, gateCap: gateCap, upCap: upCap)
                }
                return project(
                    x, indices: routes, weights: weights, orderRows: orderRows, prompt: prompt)
            }
        }
    }

    final class Forward {
        private let normal = ExpertForward()
        fileprivate(set) var probe: Probe?

        func finish() { normal.finish() }

        func hold(_ output: MLXArray, release: @escaping () -> Void) {
            normal.hold(output, release: release)
        }
    }

    // A missing expert can change every subsequent route. Publish only the
    // leading layers whose expert rows were all present in this bank.
    final class Probe {
        fileprivate let bank: ExpertBank
        fileprivate var routes = [MLXArray]()
        fileprivate var projections = [MLXArray]()
        var writes = [(Inkling2VisitCache) -> Void]()

        fileprivate init(_ bank: ExpertBank) { self.bank = bank }
    }

    final class Pool: @unchecked Sendable {
        private var projection: (@Sendable ([MLXArray]) -> [MLXArray])?
        private var caps: (Float, Float)?
        private var compiledVisits = 0

        // Called under the pool lock. Each invocation receives the current weights
        // and slot IDs, so evictions and pressure recovery cannot leave stale inputs.
        fileprivate func compiled(
            _ x: MLXArray, slots: MLXArray, weights: [MLXArray], gateCap: Float, upCap: Float
        ) -> MLXArray {
            compiledVisits += 1
            if let caps, caps.0 == gateCap, caps.1 == upCap, let projection {
                return projection([x, slots] + weights)[0]
            }
            let run: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { inputs in
                [
                    Layer.project(
                        inputs[0], indices: inputs[1], weights: Array(inputs.dropFirst(2)),
                        orderRows: false, prompt: false, gateCap: gateCap, upCap: upCap)
                ]
            }
            projection = run
            caps = (gateCap, upCap)
            return run([x, slots] + weights)[0]
        }

        fileprivate func compilesMutable(layer: Int) -> Bool {
            compileProjection && !fits && !pinned.contains(layer)
        }

        // The first layer creates its own residual block. At 7 and 8 GiB
        // it streams experts just like the layers after the repeated core.
        func splitsRoute(_ layer: Int) -> Bool {
            supportsPinnedPrefill && (0 ..< 24).contains(layer) && !pinned.contains(layer)
        }

        private let lock = NSCondition()
        private var busy = false
        private var probeGroups = 0
        private var verifiedLayers = 0
        private let maximum: Int
        private var pressure = ExpertPressure.normal
        private var trims = 0
        private var monitor: ExpertPressureMonitor?
        private let readMode: ReadMode
        fileprivate let experts: Int
        fileprivate let stride: Int
        private var rows: Int
        private let fits: Bool
        fileprivate let pinned: Set<Int>
        private let layerIndices: [Int]
        // Whole layers are immutable. MLX can keep using them after a pressure trim.
        private var complete = [Int: [MLXArray]]()
        private var decode: ExpertBank?
        private var prompt: ExpertBank?
        /// Calls until MLX can give back a dropped bank.
        private var stale = 0
        private var requests = 0
        private var traceVisits = 0
        private var readbacks = 0
        private var misses = 0
        private var grouped = 0
        private var reusedRows = 0
        private let prefillPins: Bool
        private let compileProjection: Bool
        let supportsPinnedPrefill: Bool
        let pipelinesDecode: Bool
        private var prefillAllowed: Bool?
        private let retentionLimit: Int
        private var seededLayers = Set<Int>()
        private var beganDecode = false
        private var retainedRows = 0

        init(
            layout: [Tensor], cacheBytes: Int, readMode: ReadMode = .mapped,
            layerIndices: [Int] = [],
            pinned: Range<Int> = 0 ..< 0, retainPrefill: Bool = false,
            prefillPins: Bool = false, compileProjection: Bool = false
        ) {
            self.prefillPins = prefillPins
            self.compileProjection = compileProjection
            self.readMode = readMode
            experts = layout[0].spec.shape[0]
            stride = layout.reduce(0) { $0 + $1.stride }
            maximum = max(8, cacheBytes / stride)
            self.layerIndices = layerIndices
            fits = !layerIndices.isEmpty && maximum >= layerIndices.count * experts
            // Layer IDs are global. Reserve only this layout's share, leaving one mutable route.
            let limit = (maximum - 8) / experts
            self.pinned = fits ? [] : Set(layerIndices.filter(pinned.contains).prefix(limit))
            // At 7 and 8 GiB the immutable core has mutable layers on both sides.
            // Only the 9 GiB prefix can pipeline the last five layers.
            supportsPinnedPrefill =
                compileProjection && self.pinned.count == pinned.count
                && (pinned == 6 ..< 18 || pinned == 4 ..< 18 || pinned == 0 ..< 19)
            pipelinesDecode = supportsPinnedPrefill && pinned == 0 ..< 19
            let mutableLayers = layerIndices.count - self.pinned.count
            retentionLimit =
                retainPrefill && !fits && mutableLayers > 0
                ? (maximum - self.pinned.count * experts) / mutableLayers : 0
            rows = maximum
        }

        var prefillResidentBytes: Int {
            let fixed = pinned.count * experts
            let mutable = retentionLimit > 0 ? maximum - fixed : 0
            return (fits ? maximum : (prefillPins ? fixed : 0) + mutable) * stride
        }

        // PicoCore reserves the cache at admission, but prompt length is chosen later.
        // If the initial chunk needs that headroom, defer allocation until decode.
        private func canFillDuringPrefill(positions: Int) -> Bool {
            if let prefillAllowed { return prefillAllowed }
            let physical = Int(clamping: ProcessInfo.processInfo.physicalMemory)
            let limit = min(
                physical, GPU.maxRecommendedWorkingSetBytes() ?? physical, Memory.memoryLimit)
            let available = limit - Memory.activeMemory - Memory.cacheMemory
            // Active memory already includes any installed checkpoint planes.
            let remaining = max(0, prefillResidentBytes - complete.count * experts * stride)
            let allowed =
                available >= remaining + (1792 << 20) + positions * (1536 << 10)
            prefillAllowed = allowed
            return allowed
        }

        var loadsCompleteLayers: Bool { fits && readMode == .positional }

        var loadedExpertBytes: Int {
            lock.withLock { complete.count * experts * stride }
        }

        func install(
            _ layers: [[Tensor]], from weights: inout [String: MLXArray],
            pinnedOnly: Bool = false
        ) throws {
            let indices: [Int]
            if pinnedOnly {
                guard supportsPinnedPrefill, readMode == .positional, prefillPins,
                    pinned.count * experts + 8 <= maximum
                else { throw invalid("expert pins do not fit checkpoint") }
                indices = layerIndices.filter(pinned.contains)
            } else {
                guard loadsCompleteLayers, layerIndices.count * experts == maximum
                else { throw invalid("expert cache does not fit checkpoint") }
                indices = layerIndices
            }
            guard indices.allSatisfy(layers.indices.contains)
            else { throw invalid("missing checkpoint layer") }
            let suffixes = ["w13", "w2"].flatMap { projection in
                ["weight", "scales", "biases"].map { projection + "." + $0 }
            }
            var loaded = [Int: [MLXArray]]()
            for index in indices {
                let tensors = layers[index]
                guard tensors.count == suffixes.count else { throw invalid("missing planes") }
                loaded[index] = try zip(suffixes, tensors).map { suffix, tensor in
                    let name = "model.layers.\(index).mlp.experts." + suffix
                    guard let value = weights.removeValue(forKey: name),
                        value.shape == tensor.spec.shape, value.dtype == tensor.dtype,
                        value.nbytes == tensor.spec.count
                    else { throw invalid("missing or invalid \(name)") }
                    return value
                }
            }
            // A pressure notification can shrink the grant while the loader is reading.
            let installed = lock.withLock {
                guard pressure == .normal, rows == maximum, !busy, decode == nil,
                    prompt == nil, complete.isEmpty
                else { return false }
                complete = loaded
                return true
            }
            if !installed {
                loaded.removeAll()
                Memory.clearCache()
            }
        }

        // The lease keeps slot assignments stable. Row zero stands in for a
        // miss only until the CPU validates the original IDs.
        fileprivate func projectCandidate(
            _ probe: Probe, layer: Layer, x: MLXArray, indices: MLXArray
        ) -> MLXArray {
            let offset = layer.index * experts
            let table = MLXArray((0 ..< experts).map { UInt32(probe.bank.slots[offset + $0] ?? 0) })
            let slots = table.take(indices, axis: 0).asType(indices.dtype)
            let result = lock.withLock {
                compiled(
                    x, slots: slots, weights: probe.bank.weights,
                    gateCap: layer.gateCap, upCap: layer.upCap)
            }
            probe.routes.append(indices.asType(.uint32).reshaped(-1))
            probe.projections.append(result)
            return result
        }

        /// Check the five mutable layers with one host read. A trim can drop
        /// the bank during evaluation, but cannot change the leased arrays.
        func speculate(start: Int, forward: Forward, body: (Probe) -> Void) -> Int {
            forward.finish()
            let probe = lock.withLock { () -> Probe? in
                guard pipelinesDecode, !busy, pressure == .normal, rows == maximum,
                    let decode, experts == 128, start == 19, layerIndices.count == 24
                else { return nil }
                busy = true
                beganDecode = true
                prompt = nil
                return Probe(decode)
            }
            guard let probe else { return 0 }
            defer { releaseBank() }
            forward.probe = probe
            body(probe)
            forward.probe = nil
            guard !probe.routes.isEmpty else { return 0 }
            let routes = concatenated(probe.routes, axis: 0)
            // Even the rejected suffix must finish reading before any refill.
            eval(probe.projections + [routes])
            let ids = routes.asArray(UInt32.self)
            return lock.withLock {
                probeGroups += 1
                readbacks += 1
                guard decode === probe.bank, probe.routes.count == 5, ids.count == 40
                else { return 0 }
                for i in 0 ..< 5 {
                    let keys = ids[(i * 8) ..< (i * 8 + 8)].map { (start + i) * experts + Int($0) }
                    guard keys.allSatisfy({ probe.bank.slots[$0] != nil }) else { return i }
                    // Preserve ordinary LRU order without touching the rejected suffix.
                    _ = probe.bank.select(keys, group: 3) { _, _, _ in preconditionFailure() }
                    requests += 8
                    verifiedLayers += 1
                }
                return 5
            }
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
            prefillAllowed = nil
            seededLayers.removeAll()
            beganDecode = false
            complete.removeAll()
            decode = nil
        }

        var statistics: [String: Int] {
            lock.withLock {
                [
                    "compiledProjections": compiledVisits,
                    "probeGroups": probeGroups, "verifiedLayers": verifiedLayers,
                    "completeBytes": complete.count * experts * stride,
                    "capacityBytes": rows * stride, "decodeRequests": requests,
                    "mutableBytes": decode?.byteCount ?? 0,
                    "decodeMisses": misses, "decodeBytes": misses * stride,
                    "completeLayers": complete.count, "decodeReadbacks": readbacks,
                    "reusedRows": reusedRows,
                    "groupedBytes": grouped * stride, "scratchBytes": experts * stride,
                    "decodeTraceVisits": traceVisits, "trims": trims,
                    "retainedRows": retainedRows,
                ]
            }
        }

        /// Reserve complete layers first. A fresh mutable bank shares the remaining
        /// rows evenly during prefill, then returns to ordinary global LRU at decode.
        private func retain(
            _ ids: [Int], layer: Int, prompt: ExpertBank, planes: [ExpertBank.Plane]
        ) {
            guard retentionLimit > 0, pressure == .normal, rows == maximum,
                canFillDuringPrefill(positions: ids.count / 8),
                !beganDecode, !pinned.contains(layer), seededLayers.insert(layer).inserted
            else { return }
            var seen = Set<Int>()
            var recent = [Int]()
            for id in ids.reversed() where seen.insert(id).inserted {
                recent.append(id)
                if recent.count == retentionLimit { break }
            }
            let bank =
                decode ?? ExpertBank(capacity: maximum - pinned.count * experts, planes: planes)
            decode = bank
            retainedRows += bank.retainPromptRows(
                Array(recent.reversed()), offset: layer * experts, from: prompt)
        }

        /// A trim can drop the bank while an in-flight trace still owns its arrays.
        func decodeWeights(layer: Int, requests count: Int) -> [MLXArray]? {
            guard fits || pinned.contains(layer) else { return nil }
            return lock.withLock {
                guard let weights = complete[layer] else { return nil }
                requests += count
                traceVisits += 1
                return weights
            }
        }

        func withWeights(
            layer: Int, tensors: [Tensor], _ x: MLXArray, indices: MLXArray,
            forward: Forward?,
            project: (_ weights: [MLXArray], _ x: MLXArray, _ routes: MLXArray, _ prompt: Bool)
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
            func projectComplete(_ weights: [MLXArray]) -> MLXArray {
                if !prefill { requests += indices.size }
                let output = project(weights, x, indices, prefill)
                // Immutable weights need no fence. The forward still finishes
                // the previous mutable projection before reusing its bank.
                if forward == nil || (prefill && !loadsCompleteLayers && !supportsPinnedPrefill) {
                    eval(output)
                }
                return output
            }
            let mayPromote = fits || (pinned.contains(layer) && (!prefill || prefillPins))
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
            // Keep the fused router's unsigned IDs on both sides of the host read.
            let solo = supportsPinnedPrefill && indices.dim(0) == 1
            let direct = (pipelinesDecode || solo) && !prefill && indices.dtype == .uint32
            func routeIDs() -> [Int] {
                if direct { return indices.asArray(UInt32.self).map(Int.init) }
                return indices.asArray(Int32.self).map(Int.init)
            }
            let routes = needsRoutes ? routeIDs() : nil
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
                if !prefill { beganDecode = true }
                // Recheck after waiting. Any prompt length can start a fully cached
                // request, including a single position with no separate prefill.
                if mayPromote, pressure == .normal, rows == maximum,
                    fits || !prefill || canFillDuringPrefill(positions: indices.size / 8)
                {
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
                    complete[layer] = bank.weights
                    return projectComplete(bank.weights)
                }
                // Pressure may have withdrawn the full grant while we waited.
                if !prefill && routes == nil { readbacks += 1 }
                let ids = routes ?? routeIDs()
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
                    func slots(_ rows: [Int]) -> MLXArray {
                        if direct { return MLXArray(rows.map(UInt32.init)) }
                        return MLXArray(rows.map(Int32.init)).asType(indices.dtype)
                    }
                    requests += ids.count
                    if (pipelinesDecode || direct) && keys.count <= bank.capacity {
                        let selected = bank.select(keys, group: 3, read: read)
                        misses += selected.loaded
                        result = project(
                            bank.weights, x, slots(selected.rows).reshaped(indices.shape), false)
                    } else {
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
                            let shape = groups.count == 1 ? indices.shape : [group.count, 1, count]
                            outputs.append(
                                project(
                                    bank.weights, input, slots(selected.rows).reshaped(shape), false
                                ))
                        }
                        result = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
                    }
                } else {
                    // Preserve the full expert axis for MLX's sorted kernel selection.
                    let bank = prompt ?? ExpertBank(capacity: experts, planes: planes)
                    prompt = bank
                    let unique = Set(ids).sorted()
                    if supportsPinnedPrefill, let decode, beganDecode {
                        let reused = bank.fillPrompt(
                            unique, offset: layer * experts, from: decode, read: read)
                        grouped += unique.count - reused
                        reusedRows += reused
                    } else {
                        bank.fill(unique.map { ($0, $0) }, group: 3, read: read)
                        grouped += unique.count
                    }
                    if indices.dim(0) == 1 {
                        retain(ids, layer: layer, prompt: bank, planes: planes)
                    }
                    result = project(bank.weights, x, indices, true)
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
