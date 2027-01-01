// Copyright © 2026 PicoMLX

import Cmlx
import Foundation
import MLX
import MLXLMCommon

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// File-backed, two-projection experts for Nano oQ3e and Nano / Flash oQ4e.
final class NemoExpertPages {
    static func invalid(_ key: String) -> ModelFactoryError {
        .invalidConfiguration("Invalid NemoChonk expert checkpoint: " + key)
    }

    final class Mapping: @unchecked Sendable {
        let address: UnsafeMutableRawPointer
        let count: Int
        let start: Int
        let sourceID: String
        let header: [String: Any]

        // Flash's routed weights exceed the file cache on a 128 GB Mac.
        // Keep the shard open for concurrent, explicit-offset reads into the bank.
        private let reader: FileHandle?

        init(_ url: URL, direct: Bool = false) throws {
            let file = try FileHandle(forReadingFrom: url)
            reader = direct ? file : nil
            defer { if !direct { try? file.close() } }
            var statInfo = stat()
            guard fstat(file.fileDescriptor, &statInfo) == 0, statInfo.st_size > 8,
                let bytes = try file.read(upToCount: 8), bytes.count == 8
            else {
                throw invalid(url.lastPathComponent)
            }
            let length = bytes.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
            guard length < 100_000_000, length <= statInfo.st_size - 8,
                let data = try file.read(upToCount: Int(length)), data.count == Int(length),
                let header = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let ptr = mmap(
                    nil, Int(statInfo.st_size), PROT_READ, MAP_PRIVATE, file.fileDescriptor, 0),
                ptr != MAP_FAILED
            else { throw invalid(url.lastPathComponent) }
            let stamp = statInfo.st_mtimespec
            let change = statInfo.st_ctimespec
            sourceID = [
                String(statInfo.st_dev), String(statInfo.st_ino), String(statInfo.st_size),
                String(stamp.tv_sec), String(stamp.tv_nsec), String(change.tv_sec),
                String(change.tv_nsec),
            ].joined(separator: "-")
            self.header = header
            address = ptr
            count = Int(statInfo.st_size)
            start = 8 + Int(length)
        }
        func copy(to dst: UnsafeMutableRawPointer, offset: Int, bytes: Int) {
            if let reader, readExpert(reader.fileDescriptor, at: offset, count: bytes, to: dst) {
                return
            }
            // Covers files without positional I/O.
            dst.copyMemory(from: address + offset, byteCount: bytes)
        }

        deinit { munmap(address, count) }
    }

    struct Tensor: Sendable {
        let mapping: Mapping
        let offset: Int
        let stride: Int
        let dtype: DType
        let shape: [Int]

        init(_ file: Mapping, _ key: String, _ shape: [Int], _ dtype: DType) throws {
            let tag: String
            switch dtype {
            case .uint32: tag = "U32"
            case .uint8: tag = "U8"
            case .bfloat16: tag = "BF16"
            default: throw invalid(key)
            }
            guard let field = file.header[key] as? [String: Any],
                field["dtype"] as? String == tag,
                field["shape"] as? [Int] == shape,
                let range = field["data_offsets"] as? [Int], range.count == 2,
                range[0] >= 0, range[1] >= range[0], range[1] <= file.count - file.start,
                range[1] - range[0] == shape.reduce(dtype.size, *)
            else { throw invalid(key) }
            mapping = file
            offset = file.start + range[0]
            self.shape = shape
            self.dtype = dtype
            stride = (range[1] - range[0]) / shape[0]
        }

    }

    // A bank remains alive until MLX releases its last lazy view.
    final class Bank: @unchecked Sendable {
        let capacity: Int
        let address: UnsafeMutableRawPointer
        let count: Int
        let owner: MLXArray?

        private let mapped: Bool

        init(_ capacity: Int, bytes: Int, owned: Bool = false, temporary: Bool = false) {
            self.capacity = capacity
            let page = Int(getpagesize())
            count = (capacity * bytes + page - 1) / page * page
            if owned {
                // Only allocate writable, private MLX storage for persistent decode
                // banks. Raw-pointer wrappers bypass the MLX Metal residency sets.
                // Keep the owner and its views alive, never donate it to a mutable
                // operation. The layer lock evaluates the prior output before
                // staging disjoint rows, just as for the external buffer.
                let array = MLXArray.zeros([count / 4], dtype: .uint32)
                array.eval()
                precondition(mlx_array_strides(array.ctx)![0] == 1 && array.nbytes == count)
                owner = array
                mapped = false
                address = UnsafeMutableRawPointer(mutating: mlx_array_data_uint32(array.ctx)!)
            } else if temporary, count > 0,
                let ptr = mmap(nil, count, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
                ptr != MAP_FAILED
            {
                // Return multi-GiB staging pages as soon as the last view dies.
                owner = nil
                mapped = true
                address = ptr
            } else {
                mapped = false
                owner = nil
                address = .allocate(byteCount: count, alignment: page)
            }
        }
        /// One expert's bytes in each tensor.
        func row(_ row: Int, of tensors: [Tensor]) -> [UnsafeMutableRawBufferPointer] {
            var start = address
            return tensors.map { t in
                defer { start += capacity * t.stride }
                return UnsafeMutableRawBufferPointer(
                    start: start + row * t.stride, count: t.stride)
            }
        }

        func views(_ tensors: [Tensor]) -> [MLXArray] {
            // A full Flash layer is 5.58 GiB. A flat UInt8 shape overflows
            // MLX's Int32 dimensions. Each tensor starts on a page boundary.
            var offset = 0
            return tensors.map { t in
                defer { offset += capacity * t.stride }
                if let owner {
                    let start = offset / 4
                    let end = start + capacity * t.stride / 4
                    return owner[start ..< end].view(dtype: t.dtype)
                        .reshaped([capacity, t.shape[1], t.shape[2]])
                }
                return MLXArray(
                    rawPointer: address + offset, [capacity, t.shape[1], t.shape[2]], dtype: t.dtype
                ) { [self] in withExtendedLifetime(self) {} }
            }
        }
        deinit {
            if mapped { munmap(address, count) } else if owner == nil { address.deallocate() }
        }
    }

    // Apply pressure changes on the next bank access. The notification thread
    // must never mutate a bank while an MLX command still references it.
    final class Pressure: @unchecked Sendable {
        private let lock = NSLock()
        private var divisor = 1
        private var monitor: ExpertPressureMonitor?

        init() {
            monitor = ExpertPressureMonitor { [weak self] in self?.update($0) }
        }

        func update(_ level: ExpertPressure) {
            lock.withLock { divisor = level == .critical ? 0 : level == .warning ? 2 : 1 }
        }

        func adjust(_ budget: Int) -> Int {
            lock.withLock { divisor == 0 ? 0 : budget / divisor }
        }
    }

    final class Layer {
        let pressure: Pressure
        let tensors: [Tensor]
        let format: Format
        private let earlyRouting: Bool
        private let eligibleBytes: Int?
        private var fullBytes: Int? {
            guard let total = eligibleBytes else { return nil }
            if budget >= total { return total }
            // A skewed split may completely cover only the hottest layers.
            guard let grant = flashCache?.settledGrant(layerID), grant >= total else { return nil }
            return total
        }
        var prefetch: Bool {
            guard earlyRouting, let fullBytes else { return earlyRouting }
            return pressure.adjust(fullBytes) < fullBytes
        }
        let bytes: Int
        let limit: Float
        let budget: Int
        let layerCount: Int
        private let layerID: Int
        private let heat: ExpertHeat?
        private let flashCache: NemoFlashCache?
        let file: NemoExpertFile?
        let lock = NSLock()
        private var bank: ExpertBank?
        private let flashMode: NemoFlashSlots.Mode?
        private var flashSlots: NemoFlashSlots?
        private var seedRows = 0
        private var reusedRows = 0
        private var flashBlocks = 0
        private var hitBlocks = 0
        var flashStats: [Int] {
            lock.withLock { [seedRows, reusedRows, flashBlocks, hitBlocks] }
        }

        private let partialPolicy: NemoPartialRoutes.Policy?
        private var directory: NemoPartialRoutes?
        private(set) var stageMode: NemoExpertStaging.Mode?
        private var staging: NemoExpertStaging?
        private var issued = 0
        private var useful = 0
        private var ready = 0
        private var covered = 0
        private var missBlocks = 0
        private var actual = [[Int]]()
        private var forecasts = [[Int]]()
        private var spareRows = 0
        func configureStaging(
            _ mode: NemoExpertStaging.Mode, layout: NemoExpertStaging.Layout, trace: [[Int]]
        ) throws {
            try lock.withLock {
                guard partialPolicy == .cpuLRU, bank == nil, stageMode == nil else {
                    throw NemoExpertPages.invalid("staging requires a fresh Nano CPU LRU cache")
                }
                spareRows = layout.width(layer: layerID)
                if spareRows > 0 { stageMode = mode }
                forecasts = trace
            }
        }
        // The benchmark installs and removes this on the serial decode thread.
        var decodeProfile: NemoDecodeProfile?
        private var cursor = 0
        var routeLog: [[Int]] { lock.withLock { actual } }
        var stageCounts: [Int] { lock.withLock { [issued, useful, ready, covered, missBlocks] } }

        private func capacity(_ physical: Int) -> Int {
            guard stageMode != nil, physical >= 64 else { return physical }
            return physical - spareRows
        }

        private func install(_ policy: NemoPartialRoutes.Policy, bank: ExpertBank) {
            let rows = capacity(bank.capacity)
            directory = NemoPartialRoutes(policy, capacity: rows)
            staging = rows < bank.capacity ? NemoExpertStaging(bank: bank, width: spareRows) : nil
        }

        func forecast(_ guess: MLXArray) {
            guard let mode = stageMode, mode.predicts else { return }
            let start = decodeProfile?.now() ?? 0
            let raw = guess.asArray(UInt32.self)
            decodeProfile?.finish(.forecastRead, since: start)
            let submit = decodeProfile?.now() ?? 0
            let ids = mode.candidates(raw, k: guess.dim(-1), width: spareRows)
            lock.withLock {
                guard let staging, let directory else { return }
                let candidates =
                    mode.targetsSet
                    ? mode.missing(ids, directory: directory, width: staging.width) : ids
                issued += staging.start(candidates, directory: directory, parts: tensors)
                decodeProfile?.finish(.dispatch, since: submit)
            }
        }

        func replay() {
            lock.withLock {
                guard stageMode == .oracle || stageMode == .legacy else { return }
                defer { cursor += 1 }
                guard let staging, let directory, forecasts.indices.contains(cursor) else { return }
                let ids = forecasts[cursor]
                guard ids.allSatisfy({ (0 ..< 512).contains($0) }) else { return }
                let submit = decodeProfile?.now() ?? 0
                issued += staging.start(ids, directory: directory, parts: tensors)
                decodeProfile?.finish(.dispatch, since: submit)
            }
        }
        private var complete = false
        private var fullDecodeBytes = 0
        private var gpuRoutes = 0
        var gpuDecodeRoutes: Int { lock.withLock { gpuRoutes } }
        private var direct: DirectBank?
        private var directEnabled = false
        private var directCalls = 0
        private var directReads = 0
        private var savedBytes = 0
        var activeRecords: Int {
            lock.withLock {
                direct?.slots.count ?? directory?.filled ?? flashSlots?.count ?? bank?.slots.count
                    ?? 0
            }
        }
        var directStats: (Int, Int, Int, Int) {
            lock.withLock { (directCalls, directReads, direct?.slots.count ?? 0, savedBytes) }
        }
        private var readers = [MLXArray]()
        private var previous: MLXArray?

        private func finishReaders() {
            if !readers.isEmpty {
                eval(readers)
                readers.removeAll(keepingCapacity: true)
            }
            if let previous { eval(previous) }
            previous = nil
        }
        private var stale = false
        private var trace: [[Int]]?
        var calibrationRoutes: [[Int]] { lock.withLock { trace ?? [] } }
        private var requests = 0
        private var misses = 0
        private var prefillBytes = 0

        init(
            tensors: [Tensor], format: Format = .mxfp4, budget: Int, layerCount: Int,
            prefetch: Bool, limit: Float,
            pressure: Pressure, pack: Bool = false, store: URL? = nil, build: Bool = false,
            prepared: NemoExpertFile? = nil, calibrate: Bool = false, layerID: Int = 0,
            flashCache: NemoFlashCache? = nil, allowFullBank: Bool = false,
            partialPolicy: NemoPartialRoutes.Policy? = nil, flashMode: NemoFlashSlots.Mode? = nil
        ) {
            self.layerID = layerID
            self.flashMode =
                !allowFullBank && !pack && prepared == nil && !calibrate
                    && format == .mxfp4 && flashCache?.policy == .frequencyMLX
                ? flashMode : nil
            self.partialPolicy =
                allowFullBank && !pack && prepared == nil && !calibrate
                ? partialPolicy : nil
            self.flashCache = flashCache
            heat = flashCache?.policy == .frequencyMLX ? ExpertHeat(expertCount: 512) : nil
            trace = calibrate ? [] : nil
            file = prepared ?? (pack ? NemoExpertFile(tensors, store: store, build: build) : nil)
            directEnabled =
                file != nil && tensors[0].shape == [512, 7168, 192]
                && (prepared != nil
                    || ProcessInfo.processInfo.environment["MLX_NEMO_DIRECT"] == "1")
            self.layerCount = layerCount
            self.pressure = pressure
            self.tensors = tensors
            self.format = format
            bytes = tensors.reduce(0) { $0 + $1.stride }
            self.budget = budget
            let total = bytes * tensors[0].shape[0]
            eligibleBytes =
                allowFullBank && !pack && prepared == nil && !calibrate
                ? total : nil
            self.earlyRouting = prefetch
            self.limit = limit
        }

        var stats: (Int, Int, Int) {
            lock.withLock { (requests, misses, direct?.storage.count ?? bank?.byteCount ?? 0) }
        }

        var staged: (prefill: Int, decode: Int) {
            lock.withLock {
                (prefillBytes, (misses + issued - useful) * bytes - savedBytes + fullDecodeBytes)
            }
        }

        // Bound temporary packed records even if prefill touches every expert.
        private static func copyRows(
            _ count: Int, packed: Bool, body: @Sendable (Int) -> Void
        ) {
            let workers = packed ? min(count, 8) : count
            DispatchQueue.concurrentPerform(iterations: workers) { start in
                for i in stride(from: start, to: count, by: workers) { body(i) }
            }
        }

        private static func copy(
            _ id: Int, to rows: [UnsafeMutableRawBufferPointer], parts: [Tensor],
            file: NemoExpertFile?
        ) {
            if let file, file.restore(id, into: rows) { return }
            for (t, row) in zip(parts, rows) {
                t.mapping.copy(
                    to: row.baseAddress!, offset: t.offset + id * t.stride, bytes: t.stride)
            }
        }

        /// Drop the decode storage. The caller evaluated `previous`.
        private func retire() {
            previous = nil
            complete = false
            stale = stale || bank != nil || direct != nil
            bank = nil
            staging = nil
            directory = nil
            flashSlots = nil
            direct = nil
        }

        /// MLX keeps dropped storage. It gets there shortly after the last output that
        /// read it is done, so return it one call later.
        private func clearStale() {
            guard stale else { return }
            Memory.clearCache()
            stale = false
        }

        private func makeBank(_ capacity: Int) -> ExpertBank {
            ExpertBank(
                capacity: capacity,
                planes: tensors.map { .init(shape: Array($0.shape.dropFirst()), dtype: $0.dtype) })
        }

        func prepareFullBank() {
            guard let eligibleBytes, budget >= eligibleBytes else { return }
            _ = fullWeights(prompt: true, routes: 0)
        }

        // A complete bank uses checkpoint order and is never overwritten. A lazy gather
        // retains the arrays if pressure retires the bank before the gather runs.
        private func fullWeights(prompt: Bool, routes: Int) -> [MLXArray]? {
            guard let fullBytes else { return nil }
            return lock.withLock {
                clearStale()
                guard pressure.adjust(fullBytes) == fullBytes else {
                    if complete { retire() }
                    return nil
                }
                if !complete {
                    let available = Memory.memoryLimit - Memory.activeMemory - Memory.cacheMemory
                    guard available >= (2 << 30) + 2 * fullBytes else { return nil }
                    finishReaders()
                    retire()
                    let parts = tensors
                    let count = parts[0].shape[0]
                    let loaded = makeBank(count)
                    _ = loaded.select(Array(0 ..< count), group: parts.count, workers: 8) {
                        id, _, rows in
                        Self.copy(id, to: rows, parts: parts, file: nil)
                    }
                    if prompt { prefillBytes += fullBytes } else { fullDecodeBytes += fullBytes }
                    guard pressure.adjust(fullBytes) == fullBytes else {
                        stale = true
                        return nil
                    }
                    bank = loaded
                    complete = true
                }
                if !prompt {
                    // Count routed positions, including duplicates, without reading the IDs.
                    requests += routes
                    gpuRoutes += routes
                }
                return bank?.weights
            }
        }

        func project(
            _ latent: MLXArray, indices: MLXArray, verifying: Bool = false,
            reusePrefill: Bool = false, beforeReadback: () -> Void = {}
        ) -> MLXArray {
            func run(_ input: MLXArray, _ weights: [MLXArray], _ routes: MLXArray) -> MLXArray {
                var x = expandedDimensions(input, axes: [-2, -3])
                var idx = routes
                let sorted = routes.size >= 16
                var inverse: MLXArray?
                if sorted { (x, idx, inverse) = gatherSort(x: x, indices: routes) }
                // A compact prefill bank can cross MLX's four-routes-per-expert
                // matrix threshold. Match the resident bank's reduction order.
                let sortedHint =
                    sorted
                    && (eligibleBytes == nil || format != .affine3
                        || routes.size / 4 >= tensors[0].shape[0]
                        || routes.size / 4 < weights[0].dim(0))
                func matmul(_ y: MLXArray, _ start: Int) -> MLXArray {
                    MLX.gatherQuantizedMM(
                        y, weights[start], scales: weights[start + 1],
                        biases: format == .affine3 ? weights[start + 2] : nil,
                        rhsIndices: idx, transpose: true, groupSize: format.groupSize,
                        bits: format.bits, mode: format.mode, sortedIndices: sortedHint)
                }
                x = matmul(squaredReLU(matmul(x, 0), limit: limit), weights.count / 2)
                if let inverse { x = scatterUnsort(x: x, invOrder: inverse, shape: routes.shape) }
                return x.squeezed(axis: -2)
            }
            // Stage the current union outside the decode bank.
            // Feeding an entire file mapping to Metal can fault unused pages in.
            func transient(_ ids: [Int], retaining: Bool = false) -> MLXArray {
                let unique = Set(ids).sorted()
                var offsets = Array(repeating: Int32(0), count: 512)
                for (slot, id) in unique.enumerated() { offsets[id] = Int32(slot) }
                let routes = MLXArray(ids.map { offsets[$0] }).asType(indices.dtype).reshaped(
                    indices.shape)
                let storage = Bank(
                    unique.count, bytes: bytes, temporary: flashCache?.policy.owned == true)
                let parts = tensors
                let file = self.file
                // The caller holds the layer lock during prompt reuse. Both the
                // projection and the prompt copy are read-only on the existing bank.
                let resident = retaining ? unique.map { flashSlots?[$0] ?? -1 } : []
                nonisolated(unsafe) let source =
                    retaining
                    ? bank?.weights.map {
                        UnsafeRawPointer(mlx_array_data_uint8($0.ctx)!)
                    } : nil
                Self.copyRows(unique.count, packed: file != nil) { row in
                    let dst = storage.row(row, of: parts)
                    if let source, resident[row] >= 0 {
                        for (i, buffer) in dst.enumerated() {
                            buffer.baseAddress!.copyMemory(
                                from: source[i] + resident[row] * buffer.count,
                                byteCount: buffer.count)
                        }
                    } else {
                        Self.copy(unique[row], to: dst, parts: parts, file: file)
                    }
                }
                if retaining {
                    reusedRows += resident.count { $0 >= 0 }
                    // Through 32 GiB the Flash allocator guarantees equal shares.
                    // Leave larger adaptive splits open until all layers report.
                    let capacity = min(512, pressure.adjust(budget) / bytes)
                    let free = Memory.memoryLimit - Memory.activeMemory - Memory.cacheMemory
                    if bank == nil, capacity > 0, budget <= (32 << 30) / layerCount,
                        free >= (2 << 30) + 2 * capacity * bytes
                    {
                        let fresh = makeBank(capacity)
                        let slots = NemoFlashSlots(capacity: capacity)
                        let recent = NemoFlashSlots.tail(ids, capacity: capacity)
                        let copies = slots.select(recent, heat: nil).copies
                        let locations = offsets
                        fresh.fill(copies, group: parts.count, workers: 8) { id, _, dst in
                            let src = storage.row(Int(locations[id]), of: parts)
                            for (a, b) in zip(src, dst) {
                                b.baseAddress!.copyMemory(from: a.baseAddress!, byteCount: b.count)
                            }
                        }
                        seedRows += copies.count
                        if pressure.adjust(budget) / bytes >= capacity {
                            bank = fresh
                            flashSlots = slots
                        } else {
                            stale = true
                        }
                    }
                }
                let output = run(latent, storage.views(parts), routes)
                eval(output)
                return output
            }
            let prompt = latent.dim(1) != 1 && !verifying
            if let weights = fullWeights(prompt: prompt, routes: indices.size) {
                return run(latent, weights, indices)
            }
            let profile = prompt ? nil : decodeProfile
            var readNanos: UInt64 = 0
            func planned(_ bank: ExpertBank, _ directory: NemoPartialRoutes, ids: [Int]) -> MLXArray
            {
                if !prompt && stageMode == .trace { actual.append(ids) }
                let selectionStart = profile?.now() ?? 0
                let plan = directory.select(ids, prompt: prompt)
                profile?.finish(.select, since: selectionStart)
                var copies = plan.copies
                var physical = plan.rows
                if !plan.copies.isEmpty {
                    let drainStart = profile?.now() ?? 0
                    finishReaders()
                    profile?.finish(.drain, since: drainStart)
                    if !prompt { missBlocks += 1 }
                }
                if let staging {
                    let resolveStart = profile?.now() ?? 0
                    let result = staging.resolve(plan)
                    profile?.finish(.resolve, since: resolveStart)
                    copies = result.copies
                    physical = result.rows
                    useful += result.useful
                    ready += result.ready
                    if !prompt && !plan.copies.isEmpty && copies.isEmpty { covered += 1 }
                }
                if let profile {
                    let event: NemoDecodeProfile.Event =
                        plan.copies.isEmpty
                        ? .routeHit : (copies.isEmpty ? .routeStaged : .routeDemand)
                    profile.record(event, elapsed: readNanos)
                }
                if !copies.isEmpty {
                    let fillStart = profile?.now() ?? 0
                    let parts = tensors
                    bank.fill(copies, group: parts.count) { id, _, rows in
                        Self.copy(id, to: rows, parts: parts, file: nil)
                    }
                    profile?.finish(.fill, since: fillStart)
                } else if readers.count >= 8 {
                    let drainStart = profile?.now() ?? 0
                    finishReaders()
                    profile?.finish(.drain, since: drainStart)
                }
                if prompt {
                    prefillBytes += plan.copies.count * bytes
                } else {
                    requests += plan.distinct
                    misses += plan.copies.count
                }
                let rows = MLXArray(physical).asType(indices.dtype).reshaped(indices.shape)
                let output = run(latent, bank.weights, rows)
                readers.append(output)
                return output
            }
            beforeReadback()
            // Nano's router already submitted UInt32 indices. A cast here would
            // dispatch another GPU operation before each partial layer can proceed.
            let readStart = profile?.now() ?? 0
            let ids =
                indices.dtype == .uint32
                ? indices.asArray(UInt32.self).map(Int.init)
                : indices.asArray(Int32.self).map(Int.init)
            if let profile { readNanos = profile.now() - readStart }
            if let partialPolicy, !prompt, indices.size <= 32,
                let output = lock.withLock({ () -> MLXArray? in
                    clearStale()
                    let capacity = min(512, pressure.adjust(grant()) / bytes)
                    guard self.capacity(capacity) >= indices.size, !complete else { return nil }
                    if bank?.capacity != capacity || directory == nil {
                        let free = Memory.memoryLimit - Memory.activeMemory - Memory.cacheMemory
                        guard free >= (2 << 30) + 2 * capacity * bytes else { return nil }
                        finishReaders()
                        retire()
                        bank = makeBank(capacity)
                        install(partialPolicy, bank: bank!)
                    }
                    return planned(bank!, directory!, ids: ids)
                })
            {
                return output
            }
            let distinct = Set(ids).count
            func grant() -> Int {
                fullBytes ?? flashCache?.grant(layerID) ?? self.budget
            }
            if prompt {
                lock.withLock {
                    flashCache?.observe(
                        layerID, ids: ids, rows: latent.dim(0), file: directEnabled ? file : nil)
                }
                // A first sample can qualify this layer for a complete bank.
                if let eligibleBytes, budget < eligibleBytes,
                    let weights = fullWeights(prompt: true, routes: indices.size)
                {
                    return run(latent, weights, indices)
                }
            }
            if let mode = flashMode {
                if prompt && mode.seed {
                    return lock.withLock {
                        clearStale()
                        if let bank, bank.byteCount > pressure.adjust(budget) {
                            finishReaders()
                            retire()
                        }
                        prefillBytes += distinct * bytes
                        return transient(ids, retaining: true)
                    }
                }
                if !prompt,
                    let result = lock.withLock({ () -> MLXArray? in
                        clearStale()
                        let capacity = min(512, pressure.adjust(grant()) / bytes)
                        guard capacity >= distinct else { return nil }
                        if bank?.capacity != capacity || flashSlots == nil {
                            let free = Memory.memoryLimit - Memory.activeMemory - Memory.cacheMemory
                            guard free >= (2 << 30) + 2 * capacity * bytes else { return nil }
                            finishReaders()
                            retire()
                            bank = makeBank(capacity)
                            flashSlots = NemoFlashSlots(capacity: capacity)
                        }
                        guard let bank, let flashSlots else { return nil }
                        if (!verifying && latent.dim(1) == 1) || (verifying && mode == .verifyHeat)
                        {
                            heat?.record(ids)
                        }
                        let plan = flashSlots.select(ids, heat: heat)
                        if !plan.copies.isEmpty {
                            finishReaders()
                            let parts = tensors
                            // Stage up and down independently, without unbounded I/O.
                            let group = mode.splitReads ? parts.count / 2 : parts.count
                            bank.fill(
                                plan.copies, group: group, workers: mode.splitReads ? 8 : .max
                            ) {
                                id, start, rows in
                                for (j, dst) in rows.enumerated() {
                                    let t = parts[start + j]
                                    t.mapping.copy(
                                        to: dst.baseAddress!,
                                        offset: t.offset + id * t.stride, bytes: t.stride)
                                }
                            }
                        } else {
                            hitBlocks += 1
                            if readers.count >= 8 { finishReaders() }
                        }
                        flashBlocks += 1
                        misses += plan.copies.count
                        requests += plan.distinct
                        let mapped = MLXArray(plan.rows).asType(indices.dtype).reshaped(
                            indices.shape)
                        let out = run(latent, bank.weights, mapped)
                        readers.append(out)
                        return out
                    })
                {
                    return result
                }
            }
            // MLX can switch to a matrix kernel at four routes per expert. A larger
            // bank changes that ratio, so retain compact staging at this cutoff.
            if prompt && (!reusePrefill || distinct <= ids.count / 4) {
                lock.withLock {
                    clearStale()
                    prefillBytes += distinct * bytes
                    // Release over-budget decode storage before staging the prompt.
                    let held = direct?.storage.count ?? bank?.byteCount ?? 0
                    if held > 0 && held > pressure.adjust(grant()) {
                        finishReaders()
                        retire()
                    }
                }
                return transient(ids)
            }
            return lock.withLock {
                clearStale()
                finishReaders()
                // The fallback may split a large verification window. Its slot
                // metadata is independent, so never let it overwrite a live fast bank.
                if flashSlots != nil { retire() }
                // A verification block may include rejected drafts.
                if !verifying && latent.dim(1) == 1 { heat?.record(ids) }
                if let count = trace?.count, count < 512, latent.dim(1) == 1 { trace?.append(ids) }
                let available = max(
                    0, Memory.memoryLimit - Memory.activeMemory - Memory.cacheMemory)
                // The shared split caps the sum across layers. Leave room for
                // the old and new allocations during a resize.
                let budget = grant()
                let headroom =
                    max(0, available - (2 << 30)) / (flashCache == nil ? 2 * layerCount : 2)
                if directEnabled, let file, latent.dim(1) == 1, latent.dim(2) == 1536,
                    Device.defaultDevice().deviceType == .gpu,
                    latent.dtype == .bfloat16 || latent.dtype == .float16
                {
                    // Verification can leave a dense bank. Retire its views before
                    // switching back to the compact cache on the next decode call.
                    if bank != nil { retire() }
                    let bytesAvailable = min(
                        pressure.adjust(budget), (direct?.storage.count ?? 0) + headroom)
                    // Match the byte allocation of the dense control, including rounding.
                    let targetBytes = min(512, bytesAvailable / bytes) * bytes
                    if direct?.storage.count != targetBytes {
                        retire()
                        if targetBytes >= bytes {
                            direct = DirectBank(
                                bytes: targetBytes, file: file, dense: bytes,
                                owned: flashCache?.policy.owned == true)
                        }
                    }
                    if let direct,
                        let selection = direct.slots.select(ids, sizes: direct.sizes, heat: heat)
                    {
                        let copies = selection.copies
                        let parts = tensors
                        Self.copyRows(copies.count, packed: true) { index in
                            let (id, offset) = copies[index]
                            var dst = direct.storage.address + offset
                            if direct.widths[id] > 0 {
                                if !file.readDirect(id, into: dst) { direct.markInvalid() }
                            } else {
                                for part in parts {
                                    part.mapping.copy(
                                        to: dst, offset: part.offset + id * part.stride,
                                        bytes: part.stride)
                                    dst += part.stride
                                }
                            }
                        }
                        if direct.isValid {
                            requests += distinct
                            misses += copies.count
                            directCalls += 1
                            for (id, _) in copies {
                                if let n = file.recordSize(id) {
                                    directReads += 1
                                    savedBytes += bytes - (n - 1792)
                                }
                            }
                            let out = direct.project(
                                latent, ids: ids, offsets: selection.offsets, limit: limit)
                            previous = out
                            return out
                        }
                        directEnabled = false
                    }
                    direct = nil
                    requests += distinct
                    misses += distinct
                    return transient(ids)
                }
                if direct != nil { retire() }
                let target = min(
                    512, min(pressure.adjust(budget), (bank?.byteCount ?? 0) + headroom) / bytes)
                // An oversized prompt must leave the active decode rows intact.
                if prompt && capacity(target) < distinct {
                    if let bank, bank.capacity > target { retire() }
                    prefillBytes += distinct * bytes
                    return transient(ids)
                }
                let steps = latent.dim(1)
                let perStep = indices.size / steps
                let splitBlock = verifying && capacity(target) < distinct && target >= perStep
                guard capacity(target) >= distinct || splitBlock else {
                    // A verification block can exceed the bank even when one step fits.
                    if verifying, let bank, target >= bank.capacity {
                        requests += distinct
                        misses += distinct
                        return transient(ids)
                    }
                    retire()
                    requests += distinct
                    misses += distinct
                    return transient(ids)
                }
                if bank?.capacity != target {
                    retire()
                    bank = makeBank(target)
                }
                if let partialPolicy, !splitBlock, capacity(target) >= distinct {
                    if directory == nil {
                        install(partialPolicy, bank: bank!)
                    }
                    return planned(bank!, directory!, ids: ids)
                }
                // Oversize blocks use the ordinary split path. Its slot metadata
                // is independent, so discard the directory before any writes.
                if directory != nil {
                    retire()
                    bank = makeBank(target)
                }
                func cached(_ input: MLXArray, ids: [Int], count: Int) -> MLXArray {
                    let bank = bank!
                    let parts = tensors
                    let file = self.file
                    let selection = bank.select(
                        ids, heat: heat, group: parts.count, workers: file == nil ? .max : 8
                    ) { id, _, rows in
                        Self.copy(id, to: rows, parts: parts, file: file)
                    }
                    if prompt {
                        prefillBytes += selection.loaded * bytes
                    } else {
                        requests += count
                        misses += selection.loaded
                    }
                    let routes = MLXArray(selection.rows.map(Int32.init)).asType(indices.dtype)
                        .reshaped(input.dim(0), input.dim(1), indices.dim(-1))
                    let out = run(input, bank.weights, routes)
                    previous = out
                    return out
                }
                guard splitBlock else { return cached(latent, ids: ids, count: distinct) }

                // An entire draft can exceed the bank. Keep consecutive positions together
                // and reuse slots across groups without another GPU route readback.
                let width = target / perStep
                let k = indices.dim(-1)
                var outputs = [MLXArray]()
                for start in stride(from: 0, to: steps, by: width) {
                    if start > 0, let previous { eval(previous) }
                    let end = min(steps, start + width)
                    var group = [Int]()
                    for row in 0 ..< latent.dim(0) {
                        let offset = row * steps
                        group.append(
                            contentsOf: ids[((offset + start) * k) ..< ((offset + end) * k)])
                    }
                    outputs.append(
                        cached(
                            latent[0..., start ..< end, 0...], ids: group, count: Set(group).count))
                }
                return concatenated(outputs, axis: 1)
            }
        }
    }

    let layers: [Int: Layer]
    let root: String

    enum Format {
        case mxfp4, affine3

        var bits: Int { self == .mxfp4 ? 4 : 3 }
        var groupSize: Int { self == .mxfp4 ? 32 : 64 }
        var mode: QuantizationMode { self == .mxfp4 ? .mxfp4 : .affine }

        func fields(input: Int) -> [(String, Int, DType)] {
            let words = input * bits / 32
            let groups = input / groupSize
            switch self {
            case .mxfp4:
                return [("weight", words, .uint32), ("scales", groups, .uint8)]
            case .affine3:
                return [
                    ("weight", words, .uint32), ("scales", groups, .bfloat16),
                    ("biases", groups, .bfloat16),
                ]
            }
        }
    }

    struct Layout {
        let width: Int
        let latent: Int
        let layerCount: Int

        init(width: Int, latent: Int, layerCount: Int) throws {
            switch (width, latent, layerCount) {
            case (4096, 768, 28), (7168, 1536, 36): break
            default: throw invalid("expected Nano or Flash expert dimensions")
            }
            self.width = width
            self.latent = latent
            self.layerCount = layerCount
        }

        // All layers share the same cache row size. Resolve both projections
        // of every routed block, since the checkpoint can override its defaults.
        func format(
            prefixes: [String], quantization: BaseConfiguration.PerLayerQuantization?
        ) throws -> Format {
            let supported: [Format] = width == 4096 ? [.mxfp4, .affine3] : [.mxfp4]
            for format in supported {
                if prefixes.allSatisfy({ prefix in
                    projections.allSatisfy { name, _, _ in
                        let q = quantization?.quantization(layer: "\(prefix).\(name)")
                        return q?.mode == format.mode && q?.groupSize == format.groupSize
                            && q?.bits == format.bits
                    }
                }) {
                    return format
                }
            }
            throw invalid("unsupported or mixed expert quantization")
        }

        var projections: [(String, Int, Int)] {
            [("w1", latent, width), ("w2", width, latent)]
        }
    }

    init(
        directory: URL, args: NemoChonkConfiguration, budget: Int, prefetch: Bool,
        quantization: BaseConfiguration.PerLayerQuantization?, wrapped: Bool,
        packLayers: Set<Int> = [], adaptive: NemoFlashPacking? = nil,
        flashCachePolicy: NemoFlashCachePolicy? = nil
    ) throws {
        let root = wrapped ? "language_model.model.layers" : "model.layers"
        self.root = root
        guard args.moe.numExperts == 512, args.moe.numExpertsPerTok == 10, budget >= 0
        else { throw Self.invalid("unsupported routing or cache size") }
        let blocks = args.blocks
        let routed = blocks.indices.filter { blocks[$0].last == "E" }
        let layout = try Layout(
            width: args.moe.expertHiddenDim, latent: args.moe.expertLatentDim,
            layerCount: routed.count)
        let prefixes = routed.map { "\(root).\($0).mlp.switch_mlp" }
        let format = try layout.format(prefixes: prefixes, quantization: quantization)
        guard format == .mxfp4 || (packLayers.isEmpty && adaptive == nil) else {
            throw Self.invalid("packing requires MXFP4 experts")
        }
        let raw = try Data(
            contentsOf: directory.appendingPathComponent("model.safetensors.index.json"))
        struct Index: Decodable { let weight_map: [String: String] }
        let index = try JSONDecoder().decode(Index.self, from: raw).weight_map
        let pressure = Pressure()
        var mapped = [String: Mapping]()
        var layers = [Int: Layer]()
        var parts = [Int: [Tensor]]()
        for (i, path) in zip(routed, prefixes) {
            var tensors = [Tensor]()
            for (part, input, output) in layout.projections {
                let prefix = "\(path).\(part)"
                for (suffix, columns, dtype) in format.fields(input: input) {
                    let key = prefix + "." + suffix
                    guard let name = index[key], !name.contains("/"), name.hasSuffix(".safetensors")
                    else { throw Self.invalid(key) }
                    if mapped[name] == nil {
                        mapped[name] = try Mapping(
                            directory.appendingPathComponent(name), direct: true)
                    }
                    tensors.append(
                        try Tensor(mapped[name]!, key, [512, output, columns], dtype))
                }
            }
            parts[i] = tensors
        }
        guard adaptive == nil || packLayers.isEmpty else {
            throw Self.invalid("Cannot combine adaptive and manual layers")
        }
        let ready = try adaptive?.open(parts, cacheBytes: budget) ?? [:]
        guard let first = parts.values.first else { throw Self.invalid("missing expert layers") }
        // The four fully resident layers and the partial bank policy were
        // evaluated together on Nano oQ3e with a 16 GiB expert grant.
        let partialPolicy: NemoPartialRoutes.Policy? =
            layout.width == 4096 && format == .affine3 && adaptive == nil
                && packLayers.isEmpty && flashCachePolicy == .frequencyMLX && budget == 16 << 30
            ? (ProcessInfo.processInfo.environment["PICO_NANO_POLICY"] == "cpuHeat"
                ? .cpuHeat : .cpuLRU) : nil
        let flashCache = flashCachePolicy.map {
            NemoFlashCache(
                policy: $0, count: layout.layerCount, budget: budget,
                stride: first.reduce(0) { $0 + $1.stride }, nano: layout.width == 4096,
                completeLayers: partialPolicy == nil ? 0 : 4)
        }
        let env = ProcessInfo.processInfo.environment
        let flashMode = NemoFlashSlots.Mode.resolve(
            env["PICO_FLASH_POLICY"], width: layout.width,
            packing: adaptive != nil || !packLayers.isEmpty)
        for (i, tensors) in parts {
            let store = env["MLX_NEMO_PACK_DIR"].map {
                URL(fileURLWithPath: $0).appendingPathComponent("flash-\(i).npk")
            }
            layers[i] = Layer(
                tensors: tensors, format: format, budget: budget / layout.layerCount,
                layerCount: layout.layerCount,
                prefetch: prefetch,
                limit: args.squaredReluTanhClampScale, pressure: pressure,
                pack: layout.width == 7168 && packLayers.contains(i), store: store,
                build: env["MLX_NEMO_PACK_BUILD"] == "1", prepared: ready[i],
                calibrate: adaptive?.calibrate == true, layerID: i, flashCache: flashCache,
                allowFullBank: layout.width == 4096,
                partialPolicy: partialPolicy, flashMode: flashMode
            )
        }
        self.layers = layers
    }
}

extension NemoExpertPages {
    // Variable-sized records occupy page-aligned spans of one MLX-visible arena.
    // Only the layer lock may change membership, after the last output has completed.
    struct Spans {
        let capacity: Int
        private var free: [Range<Int>]
        private var active = [Int: Range<Int>]()
        private var lru = [Int]()
        var count: Int { active.count }
        init(_ capacity: Int) {
            self.capacity = capacity
            free = [0 ..< capacity]
        }

        private mutating func release(_ span: Range<Int>) {
            var start = span.lowerBound
            var end = span.upperBound
            var i = free.firstIndex { $0.lowerBound > start } ?? free.count
            if i > 0 && free[i - 1].upperBound == start {
                i -= 1
                start = free.remove(at: i).lowerBound
            }
            if i < free.count && free[i].lowerBound == end {
                end = free.remove(at: i).upperBound
            }
            free.insert(start ..< end, at: i)
        }

        private mutating func reserve(_ length: Int, keeping: Set<Int>, preferred: Set<Int>?)
            -> Range<Int>?
        {
            while true {
                var best: Int?
                for i in free.indices where free[i].count >= length {
                    if let best, free[i].count >= free[best].count { continue }
                    best = i
                    if free[i].count == length { break }
                }
                if let best {
                    let span = free[best]
                    let end = span.lowerBound + length
                    if end == span.upperBound {
                        free.remove(at: best)
                    } else {
                        free[best] = end ..< span.upperBound
                    }
                    return span.lowerBound ..< end
                }
                guard let idx = ExpertHeat.victim(lru, needed: keeping, preferred: preferred) else {
                    return nil
                }
                release(active.removeValue(forKey: lru.remove(at: idx))!)
            }
        }

        mutating func select(_ ids: [Int], sizes: [Int], heat: ExpertHeat? = nil) -> (
            offsets: [Int], copies: [(Int, Int)]
        )? {
            let needed = Set(ids)
            guard needed.reduce(0, { $0 + sizes[$1] }) <= capacity else { return nil }
            for _ in 0 ..< 2 {
                var copies = [(Int, Int)]()
                for id in ids {
                    if active[id] != nil {
                        lru.removeAll { $0 == id }
                    } else {
                        let preferred = heat?.protectedIDs(capacity: capacity, sizes: sizes)
                        guard let span = reserve(sizes[id], keeping: needed, preferred: preferred)
                        else { break }
                        active[id] = span
                        copies.append((id, span.lowerBound))
                    }
                    lru.append(id)
                }
                if needed.allSatisfy({ active[$0] != nil }) {
                    return (ids.map { active[$0]!.lowerBound }, copies)
                }
                // Fragmentation can split the remaining space around pinned records.
                self = Spans(capacity)
            }
            return nil
        }
    }

    final class DirectBank: @unchecked Sendable {
        let storage: Bank
        let view: MLXArray
        let sizes: [Int]
        let widths: [Int]
        private let lock = NSLock()
        private var valid = true
        var isValid: Bool { lock.withLock { valid } }
        func markInvalid() { lock.withLock { valid = false } }
        var slots: Spans
        init(bytes: Int, file: NemoExpertFile, dense: Int, owned: Bool = false) {
            let page = Int(getpagesize())
            let buffer = Bank(bytes / page, bytes: page, owned: owned)
            storage = buffer
            slots = Spans(buffer.count)
            // A full Flash bank can exceed 4 GiB. Represent its length and
            // descriptor offsets in words, keeping MLX element counts in Int32.
            view =
                buffer.owner
                ?? MLXArray(
                    rawPointer: buffer.address, [buffer.capacity, page / 4], dtype: .uint32
                ) {
                    withExtendedLifetime(buffer) {}
                }
            sizes = Self.sizes(file: file, dense: dense)
            widths = (0 ..< 512).map { file.liveCount($0) }
        }

        static func sizes(file: NemoExpertFile, dense: Int) -> [Int] {
            let page = Int(getpagesize())
            return (0 ..< 512).map { id in
                let n = file.recordSize(id) ?? dense
                return (n + page - 1) / page * page
            }
        }

        static func wordOffset(_ bytes: Int) -> UInt32 {
            precondition(bytes.isMultiple(of: 4))
            return UInt32(bytes / 4)
        }

        func project(_ input: MLXArray, ids: [Int], offsets: [Int], limit: Float) -> MLXArray {
            let k = ids.count / input.dim(0)
            var descriptors = [UInt32]()
            for (id, offset) in zip(ids, offsets) {
                descriptors.append(Self.wordOffset(offset))
                descriptors.append(UInt32(widths[id]))
            }
            let plan = MLXArray(descriptors)
            let up = directUp(
                [input, view, plan], template: [("T", input.dtype), ("K", k)],
                grid: (32, 1792, ids.count), threadGroup: (32, 2, 1),
                outputShapes: [[ids.count, 7168]], outputDTypes: [input.dtype])[0]
            return directDown(
                [squaredReLU(up, limit: limit), view, plan], template: [("T", input.dtype)],
                grid: (32, 384, ids.count), threadGroup: (32, 2, 1),
                outputShapes: [[input.dim(0), 1, k, 1536]], outputDTypes: [input.dtype])[0]
        }
    }
}

// Benchmark-only Flash projections. Each SIMD lane reduces the same 16 input
// positions as MLX's fast MXFP4 gather, including the original scale groups.
private let directHeader = """
    inline float nf4(uint v) {
        const float a = float(as_type<half>(ushort((v & 7u) << 9)) * half(16384));
        return v & 8u ? -a : a;
    }
    inline float nscale(uchar x) {
        return as_type<float>(x == 0 ? 0x400000u : (uint(x) << 23));
    }
    inline float nfull(const device uchar *w, const thread float *x) {
        float r = 0;
        for (int j=0; j<16; j+=4) {
            uint v = uint(w[j/2]) | (uint(w[j/2+1]) << 8);
            r += x[j] * nf4(v) + x[j+1] * nf4(v >> 4)
                + x[j+2] * nf4(v >> 8) + x[j+3] * nf4(v >> 12);
        }
        return r;
    }
    """

private let directUp = MLXFast.metalKernel(
    name: "nemo_direct_flash_up", inputNames: ["src", "arena", "plan"], outputNames: ["dst"],
    source: """
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y * 4;
        const uint e = thread_position_in_grid.z;
        const uint n = plan[2*e+1];
        const uint count = n ? n : 7168;
        const device uchar *base = (const device uchar *)(arena + plan[2*e]);
        const device uchar *w = base + (n ? 1792 + n * 768 : 0);
        const device uchar *s = w + count * 768;
        float sums[4] = {0};
        if (row < count) {
            for (uint block=0; block<1536; block+=512) {
                const uint k = block + lane*16;
                float x[16];
                for (uint j=0; j<16; ++j) x[j] = float(src[(e/K)*1536+k+j]);
                for (uint r=0; r<4; ++r) {
                    uint i = min(row+r, count-1);
                    sums[r] += nscale(s[i*48+k/32]) * nfull(w+i*768+k/2, x);
                }
            }
        }
        for (uint r=0; r<4; ++r) {
            float a = simd_sum(sums[r]);
            if (lane == 0) dst[e*7168+row+r] = T(row+r<count ? a : 0.0f);
        }
        """, header: directHeader)

private let directDown = MLXFast.metalKernel(
    name: "nemo_direct_flash_down", inputNames: ["src", "arena", "plan"], outputNames: ["dst"],
    source: """
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y * 4;
        const uint e = thread_position_in_grid.z;
        const uint n = plan[2*e+1];
        const device uchar *base = (const device uchar *)(arena + plan[2*e]);
        const device uchar *w = base + (n ? 1792u : 7168u * 816u);
        const device uchar *s = w + (n ? n * 1584u : 7168u * 768u);
        float sums[4] = {0};
        for (uint k=lane*16; k<7168; k+=512) {
            if (n) {
                uint info = ((const device uint*)base)[k/16];
                uint mask = info >> 16;
                uint start = info & 65535u;
                float x[16];
                uint rel[16];
                for (uint j=0; j<16; ++j) {
                    uint bit = 1u<<j;
                    uint idx = min(n-1,start+popcount(mask & (bit - 1u)));
                    rel[j] = idx;
                    x[j] = (bit & mask) ? float(src[e*7168+idx]) : 0.f;
                }
                for (uint pair=0; pair<2; ++pair) {
                    const device uchar *p = w + (row/2+pair)*n;
                    float2 a(0);
                    for (uint j=0; j<16; j+=4) {
                        uint b0=p[rel[j]], b1=p[rel[j+1]], b2=p[rel[j+2]], b3=p[rel[j+3]];
                        a.x += x[j]*nf4(b0)+x[j+1]*nf4(b1)+x[j+2]*nf4(b2)+x[j+3]*nf4(b3);
                        a.y += x[j]*nf4(b0>>4)+x[j+1]*nf4(b1>>4)+x[j+2]*nf4(b2>>4)+x[j+3]*nf4(b3>>4);
                    }
                    uint si = (row+2*pair)*224+k/32;
                    sums[2*pair] += nscale(s[si]) * a.x;
                    sums[2*pair+1] += nscale(s[si+224]) * a.y;
                }
            } else {
                float x[16];
                for (uint j=0; j<16; ++j) x[j]=float(src[e*7168+k+j]);
                for (uint r=0; r<4; ++r) {
                    sums[r] += nscale(s[(row+r)*224+k/32]) * nfull(w+(row+r)*3584+k/2,x);
                }
            }
        }
        for (uint r=0; r<4; ++r) {
            float a = simd_sum(sums[r]);
            if (lane == 0) dst[e*1536+row+r] = T(a);
        }
        """, header: directHeader)
