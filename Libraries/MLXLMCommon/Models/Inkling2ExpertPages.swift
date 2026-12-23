// Copyright © 2026 PicoMLX. All rights reserved.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Inference-only reader for local, immutable oQ3e Mini shards. One pool per model.
package struct Inkling2ExpertPages {
    package enum ReadMode: String, Sendable {
        case mapped, positional, uncached

        func read(_ tensor: Tensor, id: Int, into destination: UnsafeMutableRawPointer) {
            let offset = tensor.spec.offset + id * tensor.stride
            if self != .mapped {
                let fd = tensor.shard.file.fileDescriptor
                var done = 0
                while done < tensor.stride {
                    let n = pread(
                        fd, destination + done, tensor.stride - done, off_t(offset + done))
                    if n < 0 && errno == EINTR { continue }
                    guard n > 0 else { break }
                    done += n
                }
                if done == tensor.stride { return }
            }
            // Keep the validated mapping as a fallback for unavailable positional I/O.
            tensor.shard.copy(at: offset, count: tensor.stride, to: destination)
        }
    }

    typealias Tensor = Qwen4ExpertPages.Tensor
    let layers: [Layer]
    package let decodeBudget: Int
    package let namespaces: [String]
    private let pool: Pool
    package var statistics: [String: Int] { pool.statistics }

    static func invalid(_ detail: String) -> ModelFactoryError {
        .invalidConfiguration("Inkling 2 expert pages: \(detail)")
    }

    package init(
        directory: URL, configuration: Inkling2Configuration,
        quantization: BaseConfiguration.PerLayerQuantization, cacheBytes: Int,
        readMode: ReadMode = .mapped
    ) throws {
        let text = configuration.text
        guard configuration.modelType == "inkling2_loop", text.loop != nil,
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
        let pool = Pool(layout: weights[0], cacheBytes: cacheBytes, readMode: readMode)
        pool.monitorPressure()
        self.pool = pool
        decodeBudget = cacheBytes
        namespaces = names
        layers = weights.enumerated().map { index, tensors in
            Layer(
                index: index, tensors: tensors, pool: pool, gateCap: text.gateSoftcap,
                upCap: text.upSoftcap)
        }
    }

    // A single request releases prompt scratch before allocating its decode bank.
    // Reserve the measured Mini workspace plus slack for the allocator and runtime.
    package static func prefillStep(ceiling: Int, available: Int, decodeBytes: Int) throws -> Int {
        let space = available - (1280 << 20)
        guard space >= decodeBytes,
            let step = [4096, 2048, 1024, 512].map({ min($0, ceiling) })
                .first(where: { (512 << 20) + $0 * (1536 << 10) <= space })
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
                q.bits == 3, q.groupSize == 64
            else { throw invalid("expected 3-bit affine groups of 64 at \(path)") }
            for part in ["weight", "scales", "biases"] {
                let key = path + "." + part
                let packed = part == "weight"
                let width = packed ? input * 3 / 32 : input / 64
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

        func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
            pool.withWeights(layer: index, tensors: tensors, indices: indices) { bank, routes in
                Inkling2Experts.project(
                    x, indices: routes, quantized: true,
                    gateCap: gateCap, upCap: upCap,
                    gateUp: { bank.project(0, $0, $1, $2) },
                    down: { bank.project(3, $0, $1, $2) })
            }
        }
    }

    // Buffer lifetime follows the last MLX view, even if it outlives the model.
    private final class Buffer: @unchecked Sendable {
        let address: UnsafeMutableRawPointer
        let bytes: Int

        init(_ count: Int) {
            let page = Int(getpagesize())
            bytes = (count + page - 1) / page * page
            address = .allocate(byteCount: bytes, alignment: page)
        }

        deinit { address.deallocate() }
    }

    final class Bank {
        private let buffers: [Buffer]
        private let weights: [MLXArray]

        init(_ layout: [Tensor], rows: Int) {
            buffers = layout.map { Buffer(rows * $0.stride) }
            weights = zip(layout, buffers).map { t, buffer in
                let words = MLXArray(rawPointer: buffer.address, [buffer.bytes / 4], dtype: .uint32)
                {
                    [buffer] in withExtendedLifetime(buffer) {}
                }
                return words[..<(rows * t.stride / 4)]
                    .view(dtype: t.spec.dtype == "U32" ? .uint32 : .bfloat16)
                    .reshaped([rows, t.spec.shape[1], t.spec.shape[2]])
            }
            eval(weights)
        }

        func fill(_ tensors: [Tensor], using mode: ReadMode, copies: [(id: Int, row: Int)]) {
            let buffers = self.buffers
            // Each worker owns a distinct projection and destination row.
            DispatchQueue.concurrentPerform(iterations: copies.count * 2) { i in
                let (id, row) = copies[i / 2]
                let start = (i % 2) * 3
                for j in start ..< start + 3 {
                    let t = tensors[j]
                    mode.read(t, id: id, into: buffers[j].address + row * t.stride)
                }
            }
        }

        func project(_ offset: Int, _ input: MLXArray, _ routes: MLXArray, _ sorted: Bool)
            -> MLXArray
        {
            MLX.gatherQuantizedMM(
                input, weights[offset], scales: weights[offset + 1],
                biases: weights[offset + 2], rhsIndices: routes, transpose: true,
                groupSize: 64, bits: 3, sortedIndices: sorted)
        }
    }

    final class Pool: @unchecked Sendable {
        typealias Pressure = Qwen4ExpertPages.AdaptiveCache.Pressure

        private let lock = NSLock()
        private let maximum: Int
        private var pressure = Pressure.normal
        private var trims = 0
        #if canImport(Darwin)
        private var source: DispatchSourceMemoryPressure?
        #endif
        private let readMode: ReadMode
        private let experts: Int
        private let stride: Int
        private var slots: Qwen4ExpertPages.ExpertSlots
        private var decode: Bank?
        private var prompt: Bank?
        private var lastOutput: MLXArray?
        private var requests = 0
        private var misses = 0
        private var grouped = 0

        init(layout: [Tensor], cacheBytes: Int, readMode: ReadMode = .mapped) {
            self.readMode = readMode
            experts = layout[0].spec.shape[0]
            stride = layout.reduce(0) { $0 + $1.stride }
            maximum = max(8, cacheBytes / stride)
            slots = .init(maximum)
        }

        #if canImport(Darwin)
        deinit { source?.cancel() }
        #endif

        func monitorPressure() {
            #if canImport(Darwin)
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.normal, .warning, .critical], queue: .global(qos: .utility))
            self.source = source
            source.setEventHandler { [weak self] in
                guard let events = self?.source?.data else { return }
                self?.adjust(
                    to: events.contains(.critical)
                        ? .critical : events.contains(.warning) ? .warning : .normal)
            }
            source.activate()
            #endif
        }

        /// Free the bank at once. Copying its experts would need more memory first.
        func adjust(to level: Pressure) {
            lock.withLock {
                guard level != pressure else { return }
                pressure = level
                switch level {
                case .normal: break  // The next prompt restores the full size.
                case .warning: resize(max(8, slots.capacity / 2))
                case .critical: resize(8)
                }
            }
        }

        private func resize(_ rows: Int) {
            guard rows != slots.capacity else { return }
            if rows < slots.capacity { trims += 1 }
            slots = .init(rows)
            decode = nil
        }

        var statistics: [String: Int] {
            lock.withLock {
                [
                    "capacityBytes": slots.capacity * stride, "decodeRequests": requests,
                    "decodeMisses": misses, "decodeBytes": misses * stride,
                    "groupedBytes": grouped * stride, "scratchBytes": experts * stride,
                    "trims": trims,
                ]
            }
        }

        func withWeights(
            layer: Int, tensors: [Tensor], indices: MLXArray,
            project: (Bank, MLXArray) -> MLXArray
        ) -> MLXArray {
            let ids = indices.asArray(Int32.self).map(Int.init)
            precondition(ids.allSatisfy { (0 ..< experts).contains($0) })
            return lock.withLock {
                // A lazy down projection may still read any of the six arrays.
                if let lastOutput { eval(lastOutput) }
                let result: MLXArray
                if ids.count == 8 {
                    prompt = nil
                    let bank = decode ?? Bank(tensors, rows: slots.capacity)
                    decode = bank
                    let selected = slots.select(ids.map { layer * experts + $0 })
                    bank.fill(
                        tensors, using: readMode,
                        copies: selected.copies.map { ($0.id % experts, $0.row) })
                    requests += ids.count
                    misses += selected.copies.count
                    let rows = MLXArray(selected.rows.map(Int32.init))
                        .asType(indices.dtype).reshaped(indices.shape)
                    result = project(bank, rows)
                } else {
                    if pressure == .normal { resize(maximum) }
                    // Preserve the full expert axis for MLX's sorted kernel selection.
                    let bank = prompt ?? Bank(tensors, rows: experts)
                    prompt = bank
                    let unique = Set(ids).sorted()
                    bank.fill(tensors, using: readMode, copies: unique.map { ($0, $0) })
                    grouped += unique.count
                    result = project(bank, indices)
                }
                lastOutput = result
                return result
            }
        }
    }
}
