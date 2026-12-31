import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

struct NemoExpertPagesTests {
    private func expertFixture(
        url: URL, rows: Int, packing: Bool, format: NemoExpertPages.Format = .mxfp4
    ) throws
        -> ([NemoExpertPages.Tensor], [String], MLXArray, MLXArray)
    {
        var arrays = [String: MLXArray]()
        var keys = [String]()
        for i in 0 ..< 2 {
            let matrix = MLXRandom.normal([12, 256, 256], key: MLXRandom.key(UInt64(i))) / 32
            // Retain one dense expert to exercise mixed file and shard reads.
            let sparse =
                i == 1 && packing
                ? concatenated(
                    [
                        concatenated(
                            [matrix[..<11, 0..., ..<128], MLXArray.zeros([11, 256, 128])], axis: 2),
                        matrix[11...],
                    ], axis: 0)
                : matrix
            let (w, scales, biases) = quantized(
                sparse.asType(.bfloat16), groupSize: format.groupSize, bits: format.bits,
                mode: format.mode)
            arrays["w\(i)"] = w
            arrays["s\(i)"] = scales
            keys += ["w\(i)", "s\(i)"]
            if let biases {
                arrays["b\(i)"] = biases
                keys.append("b\(i)")
            }
        }
        try save(arrays: arrays, url: url)
        let file = try NemoExpertPages.Mapping(url)
        let tensors = try keys.map { key in
            let array = try #require(arrays[key])
            return try NemoExpertPages.Tensor(file, key, array.shape, array.dtype)
        }
        // Groups of two positions touch 0...7 then 4...11. The last position
        // reuses four slots and must survive the preceding bank overwrite.
        let k = 4 / rows
        var ids = [Int32]()
        for row in 0 ..< rows {
            for start in [0, 4, 4, 8, 8] {
                for i in 0 ..< k { ids.append(Int32(start + row * k + i)) }
            }
        }
        let routes = MLXArray(ids).asType(.uint32).reshaped(rows, 5, k)
        let x = MLXRandom.normal([rows, 5, 256], key: MLXRandom.key(51)).asType(.bfloat16)
        return (tensors, keys, x, routes)
    }

    @Test(arguments: [NemoExpertPages.Format.mxfp4, .affine3], [1, 2])
    func completeNanoBankKeepsRoutesOnDevice(format: NemoExpertPages.Format, rows: Int) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(
            url: url, rows: rows, packing: false, format: format)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        let pressure = NemoExpertPages.Pressure()
        func layer(_ capacity: Int) -> NemoExpertPages.Layer {
            NemoExpertPages.Layer(
                tensors: tensors, format: format, budget: capacity * bytes, layerCount: 1,
                prefetch: true, limit: 16, pressure: pressure, allowFullBank: true)
        }
        let expected = layer(0).project(x, indices: routes)
        let partial = layer(11)
        partial.prepareFullBank()
        #expect(partial.stats.2 == 0)
        let full = layer(12)
        full.prepareFullBank()
        #expect(full.stats.2 == 12 * bytes)
        #expect(full.gpuDecodeRoutes == 0)
        var reads = 0
        let prompt = full.project(x, indices: routes) { reads += 1 }
        let verified = full.project(x, indices: routes, verifying: true) { reads += 1 }
        let tail = x[0..., 4..., 0...]
        let ids = routes[0..., 4..., 0...]
        let pending = full.project(tail, indices: ids) { reads += 1 }
        #expect(reads == 0)
        #expect(!full.prefetch)
        #expect(full.activeRecords == 12)
        #expect(full.stats.2 == 12 * bytes)
        #expect(full.stats.1 == 0)
        #expect(full.gpuDecodeRoutes == routes.size + ids.size)
        #expect(full.staged.prefill == 12 * bytes)
        #expect(full.staged.decode == 0)

        // Retire the bank while three lazy outputs still reference it.
        pressure.update(.warning)
        #expect(full.prefetch)
        let reduced = full.project(tail, indices: ids) { reads += 1 }
        #expect(reads == 1)
        #expect(full.stats.2 == 6 * bytes)
        pressure.update(.critical)
        let uncached = full.project(x, indices: routes, reusePrefill: true) { reads += 1 }
        #expect(reads == 2)
        #expect(full.stats.2 == 0)
        pressure.update(.normal)
        let restored = full.project(tail, indices: ids) { reads += 1 }
        #expect(reads == 2)
        #expect(full.activeRecords == 12)
        #expect(full.staged.decode == 16 * bytes)
        for value in [prompt, verified, uncached] {
            #expect(arrayEqual(value, expected).item(Bool.self))
        }
        for value in [pending, reduced, restored] {
            #expect(arrayEqual(value, expected[0..., 4..., 0...]).item(Bool.self))
        }
    }

    @Test(arguments: [1, 2])
    func promptExpertsSurviveIntoDecode(rows: Int) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(url: url, rows: rows, packing: false)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        func makeLayer(_ slots: Int) -> NemoExpertPages.Layer {
            NemoExpertPages.Layer(
                tensors: tensors, budget: slots * bytes, layerCount: 1, prefetch: true, limit: 16,
                pressure: NemoExpertPages.Pressure(), pack: false)
        }
        let expected = makeLayer(0).project(x, indices: routes)
        let cached = makeLayer(12)
        for _ in 0 ..< 2 {
            let prompt = cached.project(x, indices: routes, reusePrefill: true)
            #expect(arrayEqual(prompt, expected).item(Bool.self))
            #expect(cached.staged.prefill == 12 * bytes)
            #expect(cached.stats.0 == 0)
        }
        let tail = cached.project(x[0..., 4..., 0...], indices: routes[0..., 4..., 0...])
        #expect(arrayEqual(tail, expected[0..., 4..., 0...]).item(Bool.self))
        #expect(cached.stats.0 == 4)
        #expect(cached.staged.decode == 0)

        // Neither oversized prompts nor high route density should evict a live decode row.
        let small = makeLayer(4)
        let last = x[0..., 4..., 0...]
        let ids = routes[0..., 4..., 0...]
        let first = small.project(last, indices: ids)
        let oversized = small.project(x, indices: routes, reusePrefill: true)
        #expect(arrayEqual(oversized, expected).item(Bool.self))
        let repeated = concatenated(Array(repeating: ids, count: 5), axis: 1)
        let dense = small.project(x, indices: repeated, reusePrefill: true)
        let compact = makeLayer(0).project(x, indices: repeated)
        #expect(arrayEqual(dense, compact).item(Bool.self))
        #expect(small.staged.prefill == 16 * bytes)
        #expect(arrayEqual(first, small.project(last, indices: ids)).item(Bool.self))
        #expect(small.stats.1 == 4)
    }

    @Test(arguments: [NemoPartialRoutes.Policy.cpuLRU, .cpuHeat])
    func nanoPartialBank(policy: NemoPartialRoutes.Policy) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(
            url: url, rows: 1, packing: false, format: .affine3)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        let pressure = NemoExpertPages.Pressure()
        func make(_ capacity: Int) -> NemoExpertPages.Layer {
            NemoExpertPages.Layer(
                tensors: tensors, format: .affine3, budget: capacity * bytes,
                layerCount: 1, prefetch: true, limit: 16, pressure: pressure,
                allowFullBank: true, partialPolicy: policy)
        }
        let layer = make(8)
        let expected = make(0).project(x, indices: routes)
        let prompt = layer.project(
            x[0..., ..<2, 0...], indices: routes[0..., ..<2, 0...], reusePrefill: true)
        let hit = layer.project(x[0..., 1 ..< 2, 0...], indices: routes[0..., 1 ..< 2, 0...])
        #expect(layer.stats.1 == 0)
        let verify = layer.project(
            x[0..., 2 ..< 4, 0...], indices: routes[0..., 2 ..< 4, 0...], verifying: true)
        #expect(layer.stats.1 == 4)
        #expect(layer.gpuDecodeRoutes == 0)
        pressure.update(.warning)
        let last = layer.project(x[0..., 4..., 0...], indices: routes[0..., 4..., 0...])
        #expect(layer.stats.2 == 4 * bytes)
        let result = concatenated([prompt, verify, last], axis: 1)
        #expect(MLX.arrayEqual(hit, expected[0..., 1 ..< 2, 0...]).item(Bool.self))
        #expect(MLX.arrayEqual(result, expected).item(Bool.self))
    }

    @Test func partialNanoPrefillMatchesResidentReduction() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(
            url: url, rows: 1, packing: false, format: .affine3)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        func layer(_ count: Int) -> NemoExpertPages.Layer {
            NemoExpertPages.Layer(
                tensors: tensors, format: .affine3, budget: bytes * count, layerCount: 1,
                prefetch: true, limit: 16, pressure: NemoExpertPages.Pressure(),
                allowFullBank: true, partialPolicy: .cpuLRU)
        }
        let repeated = concatenated(Array(repeating: routes[0..., ..<1, 0...], count: 5), axis: 1)
        let resident = layer(12).project(x, indices: repeated, reusePrefill: true)
        let compact = layer(8).project(x, indices: repeated, reusePrefill: true)
        #expect(arrayEqual(resident, compact).item(Bool.self))
    }

    @Test(arguments: [0, 159, 160, 222, 445, 511, 512])
    func nanoCompleteLayersRespectPartialBudget(equal: Int) {
        for requested in 0 ... 29 {
            let cache = NemoFlashCache(
                policy: .frequencyMLX, count: 28, budget: equal * 28, stride: 1, nano: true,
                completeLayers: requested)
            let grants = (0 ..< 28).map { cache.grant($0) }
            #expect(grants.reduce(0, +) == 28 * equal)
            #expect(grants.allSatisfy { (min(equal, 160) ... 512).contains($0) })
            if equal == 222 && requested == 4 {
                #expect(grants.filter { $0 == 512 }.count == 4)
            }
        }
    }

    @Test func nanoEvictionReservesHitsAndCountsDuplicateRoutesOnce() {
        for policy in [NemoPartialRoutes.Policy.cpuLRU, .cpuHeat] {
            let directory = NemoPartialRoutes(policy, capacity: 3)
            for _ in 0 ..< 3 { _ = directory.select([0, 0], prompt: false) }
            _ = directory.select([1, 2], prompt: false)
            let result = directory.select([3, 3, 2], prompt: false)
            #expect(result.distinct == 2)
            #expect(result.copies.map(\.id) == [3])
            #expect(result.rows == (policy == .cpuLRU ? [0, 0, 2] : [1, 1, 2]))
        }
    }

    @Test func decodeProfileSeparatesHostIntervals() {
        let profile = NemoDecodeProfile()
        #expect(profile.snapshot.isEmpty)
        profile.record(.routeHit, elapsed: 32)
        profile.record(.routeHit, elapsed: 21)
        profile.record(.routeStaged, elapsed: 14)
        profile.record(.routeDemand, elapsed: 2)
        #expect(profile.snapshot["routeHit"] == [2, 53])
        #expect(profile.snapshot["routeStaged"] == [1, 14])
        #expect(profile.snapshot["routeDemand"] == [1, 2])
        #expect(profile.snapshot["verify"] == nil)
        #expect(NemoDecodeProfile().snapshot.isEmpty)
    }

    @Test func forecastCoversDistinctMissesAcrossAllVerificationRows() {
        let cache = NemoPartialRoutes(.cpuLRU, capacity: 12)
        _ = cache.select([2, 3, 4], prompt: true)
        let mode = NemoExpertStaging.Mode.cover
        let ranks = mode.candidates([2, 5, 8, 3, 3, 8, 6, 7], k: 4)
        #expect(mode.missing(ranks, directory: cache, width: 4) == [5, 8, 6, 7])
        #expect(mode.missing(ranks, directory: cache, width: 3) == [5, 8, 6])
        let fit = NemoExpertStaging.Mode.fit
        #expect(fit.missing(ranks, directory: cache, width: 3).isEmpty)
        #expect(fit.missing(ranks, directory: cache, width: 4) == [5, 8, 6, 7])
        #expect(fit.missing([-1, 512, 2, 3, 4], directory: cache, width: 4).isEmpty)
        #expect(cache.filled == 3)
        let expanded = NemoExpertStaging.Mode.expand
        let both = expanded.candidates(Array(UInt32(0) ..< 32), k: 16)
        #expect(both.suffix(4) == [14, 30, 15, 31])
        #expect(mode.candidates(Array(UInt32(0) ..< 20), k: 10).suffix(2) == [9, 19])
    }

    @Test func forecastsBalanceRanksAcrossMTPRows() {
        let ids: [UInt32] = [9, 2, 1, 6, 5, 1, 8, 6, 0, 3]
        let ranked = NemoExpertStaging.Mode.ranked
        #expect(ranked.candidates(ids, k: 5) == [9, 1, 2, 8, 1, 6, 6, 0])
        #expect(
            NemoExpertStaging.Mode.selective.candidates(ids, k: 5) == ranked.candidates(ids, k: 5))
        #expect(NemoExpertStaging.Mode.updated.candidates(ids, k: 5).suffix(2) == [5, 3])
        #expect(NemoExpertStaging.Mode.live.candidates(ids, k: 5) == ids.map(Int.init))
        #expect(ranked.candidates(ids, k: 3).isEmpty)
        #expect(ranked.candidates([8, 7], k: 2) == [8, 7])
        #expect(NemoExpertStaging.Mode.oracle.candidates(ids, k: 5).isEmpty)
    }

    @Test func residentBoundaryReplaysOnlyDuringDecodeOrVerification() {
        for mode in [NemoExpertStaging.Mode.reserve, .trace, .legacy, .oracle] {
            for partial in [true, false] {
                let enabled = mode == .oracle || (mode == .legacy && partial)
                #expect(
                    mode.shouldReplay(
                        sourcePartial: partial, destinationPartial: true, decoding: true) == enabled
                )
                #expect(
                    !mode.shouldReplay(
                        sourcePartial: partial, destinationPartial: false, decoding: true))
                #expect(
                    !mode.shouldReplay(
                        sourcePartial: partial, destinationPartial: true, decoding: false))
            }
        }
    }

    @Test func selectiveStagingReservesInsideTheBank() throws {
        let wide = NemoExpertStaging.Layout.wide
        #expect(wide.width(layer: 8) == 12)
        #expect(wide.width(layer: 9) == 10)
        #expect(wide.width(layer: 10) == 4)
        #expect(NemoExpertStaging.Layout.focused.width(layer: 10) == 0)
        let routes = Array(UInt32(0) ..< 20)
        let mode = NemoExpertStaging.Mode.balanced
        #expect(mode.candidates(routes, k: 10, width: 12).count == 16)
        #expect(mode.candidates(routes, k: 10, width: 4).count == 8)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (parts, _, _, _) = try expertFixture(
            url: url, rows: 1, packing: false, format: .affine3)
        let bank = ExpertBank(
            capacity: 24,
            planes: parts.map {
                .init(shape: Array($0.shape.dropFirst()), dtype: $0.dtype)
            })
        for width in [10, 12] {
            let stage = NemoExpertStaging(bank: bank, width: width)
            let directory = NemoPartialRoutes(.cpuLRU, capacity: bank.capacity - width)
            let guesses = [-1, 12, 0] + Array(0 ..< 12)
            #expect(stage.start(guesses, directory: directory, parts: parts) == width)
            let plan = stage.resolve(directory.select(Array(0 ..< 12), prompt: false))
            #expect(plan.useful == width)
            #expect(plan.copies.count == 12 - width)
            #expect(Set(plan.rows).count == 12)
            #expect(plan.rows.prefix(width).map(Int.init) == Array((24 - width) ..< 24))
            #expect(stage.start(guesses, directory: directory, parts: parts) == 0)
        }
    }

    @Test func speculativeRowsExchangeOnlyOnDemand() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (parts, _, _, _) = try expertFixture(
            url: url, rows: 1, packing: false, format: .affine3)
        let bank = ExpertBank(
            capacity: 8,
            planes: parts.map {
                .init(shape: Array($0.shape.dropFirst()), dtype: $0.dtype)
            })
        let stage = NemoExpertStaging(bank: bank)
        let directory = NemoPartialRoutes(.cpuLRU, capacity: 4)
        let issued = stage.start([0, 1, 2, 2, 3, 4], directory: directory, parts: parts)
        #expect(issued == 4)
        #expect(directory.filled == 0)
        let first = stage.resolve(directory.select([0, 3, 3, 1], prompt: false))
        #expect(first.rows == [4, 7, 7, 5])
        #expect(first.copies.isEmpty)
        #expect(first.useful == 3)
        #expect(!directory.contains(2))
        let issuedAgain = stage.start([1, 0, 3, 5, 6], directory: directory, parts: parts)
        #expect(issuedAgain == 2)
        let second = stage.resolve(directory.select([0, 5, 6, 8], prompt: false))
        #expect(second.rows == [4, 0, 2, 5])
        #expect(second.copies.map(\.id) == [8])
        #expect(second.copies.map(\.row) == [5])
        #expect(second.useful == 2)
        for (i, tensor) in parts.enumerated() {
            let restored = bank.weights[i][0].asData(access: .copy).data
            let source = Data(
                bytes: tensor.mapping.address + tensor.offset + 5 * tensor.stride,
                count: tensor.stride)
            #expect(restored == source)
        }
    }

    @Test func nanoFirstPromptKeepsItsBank() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(url: url, rows: 1, packing: false)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        let cache = NemoFlashCache(
            policy: .frequencyMLX, count: 2, budget: 400 * bytes, stride: bytes, nano: true)
        let layer = NemoExpertPages.Layer(
            tensors: tensors, budget: 200 * bytes, layerCount: 2, prefetch: true, limit: 16,
            pressure: NemoExpertPages.Pressure(), layerID: 0, flashCache: cache)
        let prompt = layer.project(x, indices: routes, reusePrefill: true)
        #expect(layer.stats.2 == 200 * bytes)
        cache.observe(1, ids: [1], file: nil)
        let tail = layer.project(
            x[0..., 4..., 0...], indices: routes[0..., 4..., 0...], reusePrefill: true)
        #expect(layer.stats.2 == 200 * bytes)
        #expect(layer.staged.decode == 0)
        #expect(arrayEqual(tail, prompt[0..., 4..., 0...]).item(Bool.self))
    }

    @Test(arguments: [1, 2], [false, true])
    func verificationLargerThanBank(rows: Int, packing: Bool) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, keys, x, routes) = try expertFixture(url: url, rows: rows, packing: packing)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        func makeLayer(_ slots: Int, pack: Bool = false) -> NemoExpertPages.Layer {
            NemoExpertPages.Layer(
                tensors: tensors, budget: slots * bytes, layerCount: 1, prefetch: true, limit: 16,
                pressure: NemoExpertPages.Pressure(), pack: pack,
                flashCache: slots == 0
                    ? nil
                    : NemoFlashCache(
                        policy: .frequencyMLX, count: 1, budget: slots * bytes, stride: bytes))
        }
        let layer = makeLayer(8, pack: packing)
        let expected = makeLayer(0).project(x, indices: routes, verifying: true)
        let actual = layer.project(x, indices: routes, verifying: true)
        #expect(arrayEqual(actual, expected).item(Bool.self))
        #expect(layer.stats.0 == 20)
        #expect(layer.stats.1 == 12)
        #expect(layer.staged.decode == 12 * bytes)
        let last = layer.project(x[0..., 4..., 0...], indices: routes[0..., 4..., 0...])
        #expect(arrayEqual(last, expected[0..., 4..., 0...]).item(Bool.self))
        #expect(layer.stats.1 == 12)
        if packing {
            let file = try #require(layer.file)
            #expect(file.stats.records == 11)
            #expect(file.stats.restored == 11)
            #expect(file.stats.bytes < file.denseBytes)
            #expect(file.stats.readBytes == file.payloadBytes)
            let prefill = layer.project(x, indices: routes)
            #expect(arrayEqual(prefill, expected).item(Bool.self))
            #expect(file.stats.restored == 22)
            let path = url.appendingPathExtension("npk")
            defer { try? FileManager.default.removeItem(at: path) }
            #expect(NemoExpertFile(tensors, store: path) == nil)
            let built = try #require(NemoExpertFile(tensors, store: path, build: true))
            #expect(built.stats.records == 11)
            let original = try Data(contentsOf: path)
            #expect(NemoExpertFile(tensors, store: path, maxFileBytes: original.count) != nil)
            #expect(NemoExpertFile(tensors, store: path, maxFileBytes: original.count - 1) == nil)
            // Both a payload overflow and a trailer overflow preserve the previous file.
            for cap in [1, original.count - 1] {
                #expect(NemoExpertFile(tensors, store: path, build: true, maxFileBytes: cap) == nil)
                #expect(try Data(contentsOf: path) == original)
            }
            func reopen() -> NemoExpertPages.Layer {
                NemoExpertPages.Layer(
                    tensors: tensors, budget: 8 * bytes, layerCount: 1,
                    prefetch: true, limit: 16, pressure: NemoExpertPages.Pressure(), pack: true,
                    store: path)
            }
            let reopened = reopen()
            #expect(
                arrayEqual(reopened.project(x, indices: routes, verifying: true), expected).item(
                    Bool.self))
            #expect(reopened.file?.stats.restored == 11)
            // A new inode with identical offsets cannot use these records.
            let copy = url.appendingPathExtension("clone")
            defer { try? FileManager.default.removeItem(at: copy) }
            try FileManager.default.copyItem(at: url, to: copy)
            let clone = try NemoExpertPages.Mapping(copy)
            let changed = try zip(tensors, keys).map { tensor, key in
                try NemoExpertPages.Tensor(clone, key, tensor.shape, tensor.dtype)
            }
            #expect(NemoExpertFile(changed, store: path) == nil)
            var data = try Data(contentsOf: path)
            data[0] ^= 1
            try data.write(to: path, options: .atomic)
            let corrupt = reopen()
            #expect(
                arrayEqual(corrupt.project(x, indices: routes, verifying: true), expected).item(
                    Bool.self))
            #expect(corrupt.file?.stats.restored == 10)
            data.removeLast()
            try data.write(to: path, options: .atomic)
            let truncated = reopen()
            #expect(truncated.file == nil)
            #expect(
                arrayEqual(truncated.project(x, indices: routes, verifying: true), expected).item(
                    Bool.self))
            #expect(layer.stats.1 == 12)
        } else {
            #expect(layer.file == nil)
        }
    }

    @Test func compactRanksRetainOriginalGroups() throws {
        let live: [UInt16] = [0, 2, 15, 16, 47, 7167]
        let layout = try #require(
            NemoPackedExpert.checked(
                width: 7168, latent: 1536, indices: live.withUnsafeBytes { Data($0) }))
        var ranks = [UInt32](repeating: .max, count: 448)
        ranks.withUnsafeMutableBytes { layout.writeRanks($0.baseAddress!) }
        #expect(ranks[0] == 0x8005_0000)
        #expect(ranks[1] == 0x0001_0003)
        #expect(ranks[2] == 0x8000_0004)
        #expect(ranks[3] == 5)
        #expect(ranks[447] == 0x8000_0005)
    }

    @Test func compactSpansProtectResidentRows() throws {
        var slots = NemoExpertPages.Spans(12)
        let sizes = [3, 5, 4, 5, 6, 9]
        let firstSelection = slots.select([0, 1, 2], sizes: sizes)
        let first = try #require(firstSelection)
        #expect(first.offsets == [0, 3, 8])
        let secondSelection = slots.select([3, 0, 2, 3], sizes: sizes)
        let second = try #require(secondSelection)
        #expect(second.offsets == [3, 0, 8, 3])
        #expect(second.copies.map { $0.0 } == [3])
        #expect(slots.select([4, 5], sizes: sizes) == nil)
        #expect(slots.select([2, 0, 3], sizes: sizes)?.copies.isEmpty == true)
    }

    @Test func compactSpanReuseAndFragmentation() throws {
        var slots = NemoExpertPages.Spans(251)
        let sizes = (0 ..< 41).map { 1 + ($0 * 7) % 29 }
        var arena = [Int](repeating: -1, count: 251)
        var state: UInt32 = 1905
        for step in 0 ..< 1024 {
            let ids = (0 ..< (step % 7 + 1)).map { _ in
                state = state &* 1_664_525 &+ 1_013_904_223
                return Int((state >> 10) % 41)
            }
            let selectedSelection = slots.select(ids, sizes: sizes)
            let selected = try #require(selectedSelection)
            for (id, offset) in selected.copies {
                for i in 0 ..< sizes[id] { arena[offset + i] = id }
            }
            for (id, offset) in zip(ids, selected.offsets) {
                #expect(arena[offset ..< (offset + sizes[id])].allSatisfy { $0 == id })
            }
        }
    }

    @Test func protectEntireBatch() {
        var cache = ExpertSlots(3)
        #expect(cache.select([1, 2, 3]).rows == [0, 1, 2])
        let batch = cache.select([4, 1, 4, 3])
        #expect(batch.rows == [1, 0, 1, 2])
        #expect(batch.copies.count == 1)
        #expect(batch.copies[0].0 == 4)
        #expect(cache.select([1, 3, 4]).copies.isEmpty)
    }

    @Test(arguments: [false, true])
    func copyFromShard(direct: Bool) throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        var data = withUnsafeBytes(of: UInt64(2).littleEndian) { Data($0) }
        data.append(Data("{}".utf8))
        data.append(contentsOf: [5, 6, 7, 8, 9])
        try data.write(to: url)
        let shard = try NemoExpertPages.Mapping(url, direct: direct)
        var output = [UInt8](repeating: 0, count: 5)
        output.withUnsafeMutableBytes { buffer in
            shard.copy(to: buffer.baseAddress! + 1, offset: shard.start + 2, bytes: 3)
        }
        #expect(output == [0, 7, 8, 9, 0])
    }

    @Test func invalidBounds() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let metadata = Data(#"{"w":{"dtype":"U8","shape":[1,2,3],"data_offsets":[0,6]}}"#.utf8)
        var data = withUnsafeBytes(of: UInt64(metadata.count).littleEndian) { Data($0) }
        data.append(metadata)
        try data.write(to: url)
        let shard = try NemoExpertPages.Mapping(url)
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Tensor(shard, "w", [1, 2, 3], .uint8)
        }
    }
}

extension NemoExpertPagesTests {
    @Test func nanoAffineLayout() throws {
        let nano = try NemoExpertPages.Layout(width: 4096, latent: 768, layerCount: 28)
        let flash = try NemoExpertPages.Layout(width: 7168, latent: 1536, layerCount: 36)
        let prefixes = [3, 4].map { "language_model.model.layers.\($0).mlp.switch_mlp" }
        var q = BaseConfiguration.PerLayerQuantization(
            quantization: .init(groupSize: 64, bits: 3), perLayerQuantization: [:])
        let format = try nano.format(prefixes: prefixes, quantization: q)
        #expect(format == .affine3)
        #expect(format.fields(input: 768).map { $0.1 } == [72, 12, 12])
        #expect(format.fields(input: 4096).map { $0.1 } == [384, 64, 64])
        #expect(throws: ModelFactoryError.self) {
            try flash.format(prefixes: prefixes, quantization: q)
        }
        let path = prefixes[1] + ".w2"
        for override in [
            BaseConfiguration.Quantization(groupSize: 32, bits: 4, mode: .mxfp4),
            .init(groupSize: 32, bits: 3), .init(groupSize: 64, bits: 4),
        ] {
            q.perLayerQuantization[path] = .quantize(override)
            #expect(throws: ModelFactoryError.self) {
                try nano.format(prefixes: prefixes, quantization: q)
            }
        }
    }

    @Test(arguments: [1, 2])
    func nanoAffineExpertsMatchResident(rows: Int) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(
            url: url, rows: rows, packing: false, format: .affine3)
        let resident = try loadArrays(url: url)
        func project(_ x: MLXArray, _ i: Int) -> MLXArray {
            gatherQuantizedMM(
                x, resident["w\(i)"]!, scales: resident["s\(i)"]!, biases: resident["b\(i)"]!,
                rhsIndices: routes, transpose: true, groupSize: 64, bits: 3)
        }
        let hidden = project(expandedDimensions(x, axes: [-2, -3]), 0)
        let expected = project(squaredReLU(hidden, limit: 16), 1).squeezed(axis: -2)
        eval(expected)

        let bytes = 256 * 256 * 2 * 7 / 16
        let layer = NemoExpertPages.Layer(
            tensors: tensors, format: .affine3, budget: bytes * 8, layerCount: 1,
            prefetch: true, limit: 16, pressure: NemoExpertPages.Pressure())
        #expect(layer.bytes == bytes)
        #expect(arrayEqual(layer.project(x, indices: routes), expected).item(Bool.self))
        // Verification splits into several groups and overwrites some resident rows.
        let verified = layer.project(x, indices: routes, verifying: true)
        #expect(arrayEqual(verified, expected).item(Bool.self))
        #expect(layer.stats.2 == bytes * 8)
        let tail = layer.project(x[0..., 4..., 0...], indices: routes[0..., 4..., 0...])
        #expect(arrayEqual(tail, expected[0..., 4..., 0...]).item(Bool.self))
        #expect(layer.staged.decode == bytes * 12)
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Tensor(tensors[2].mapping, "b0", [12, 256, 4], .uint8)
        }
    }

    @Test func supportedDimensions() throws {
        let nano = try NemoExpertPages.Layout(width: 4096, latent: 768, layerCount: 28)
        let flash = try NemoExpertPages.Layout(width: 7168, latent: 1536, layerCount: 36)
        #expect(nano.projections.first?.1 == 768)
        #expect(flash.projections.last?.1 == 7168)
        #expect(flash.projections.last?.2 == 1536)
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Layout(width: 4096, latent: 768, layerCount: 36)
        }
        #expect(throws: ModelFactoryError.self) {
            try NemoExpertPages.Layout(width: 7168, latent: 768, layerCount: 36)
        }
    }

    // Optional full-size comparison with a single local Flash oQ4e shard.
    @Test(
        .enabled(if: ProcessInfo.processInfo.environment["NEMO_FLASH_LAYER"] != nil),
        arguments: [false, true])
    func realFlashLayer(adaptive: Bool) throws {
        let path = try #require(ProcessInfo.processInfo.environment["NEMO_FLASH_LAYER"])
        let url = URL(fileURLWithPath: path)
        let layout = try NemoExpertPages.Layout(width: 7168, latent: 1536, layerCount: 36)
        let file = try NemoExpertPages.Mapping(url, direct: true)
        let prefix = "language_model.model.layers.7.mlp.switch_mlp."
        var tensors = [NemoExpertPages.Tensor]()
        for (part, input, output) in layout.projections {
            let name = prefix + part
            tensors.append(try .init(file, name + ".weight", [512, output, input / 8], .uint32))
            tensors.append(try .init(file, name + ".scales", [512, output, input / 32], .uint8))
        }
        let resident = try loadArrays(url: url)
        let budget = 256 << 20
        let cache =
            adaptive
            ? NemoFlashCache(
                policy: .frequencyMLX, count: 1, budget: budget,
                stride: tensors.reduce(0) { $0 + $1.stride })
            : nil
        let layer = NemoExpertPages.Layer(
            tensors: tensors, budget: budget, layerCount: layout.layerCount, prefetch: true,
            limit: 16, pressure: NemoExpertPages.Pressure(), flashCache: cache)
        func check(_ ids: [Int32], rows: Int) {
            let routes = MLXArray(ids).reshaped(rows, -1, 10).asType(.uint32)
            let x = (MLXArray(0 ..< (ids.count / 10 * layout.latent)).asType(.float32) * 0.01)
            let latent = sin(x).asType(.bfloat16).reshaped(rows, -1, layout.latent)
            func mm(_ value: MLXArray, _ part: String) -> MLXArray {
                gatherQuantizedMM(
                    value, resident[prefix + part + ".weight"]!,
                    scales: resident[prefix + part + ".scales"]!, rhsIndices: routes,
                    transpose: true, groupSize: 32, bits: 4, mode: .mxfp4)
            }
            let hidden = mm(expandedDimensions(latent, axes: [-2, -3]), "w1")
            let expected = mm(squaredReLU(hidden, limit: 16), "w2").squeezed(axis: -2)
            eval(expected)
            let actual = layer.project(latent, indices: routes)
            #expect(actual.shape == expected.shape)
            #expect(allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self))
        }
        let first = Array(Int32(0) ..< 10)
        check(first, rows: 1)
        check(first + Array(Int32(502) ..< 512), rows: 2)
        // Touch all 512 experts without evicting the two decode rows.
        check(Array(Int32(0) ..< 512) + Array(Int32(0) ..< 8), rows: 1)
        check(first, rows: 1)
        #expect(layer.stats.0 == 40)
        #expect(layer.stats.1 == 20)
        #expect(layer.staged.prefill == 512 * layer.bytes)
        #expect(layer.staged.decode == 20 * layer.bytes)
    }
}

extension NemoExpertPagesTests {
    @Test(arguments: [[0], [63], [0, 3, 8, 15, 16, 17, 30, 31, 32, 63], Array(1 ..< 64)])
    func packedChannels(live: [Int]) throws {
        let width = 64
        let latent = 32
        let sizes = [1024, 64, 1024, 64]
        let source = sizes.map {
            UnsafeMutableRawBufferPointer.allocate(byteCount: $0, alignment: 8)
        }
        let output = sizes.map {
            UnsafeMutableRawBufferPointer.allocate(byteCount: $0, alignment: 8)
        }
        defer { for buffer in source + output { buffer.deallocate() } }
        for buffer in source + output { buffer.initializeMemory(as: UInt8.self, repeating: 0x88) }
        for i in 0 ..< source[0].count { source[0][i] = UInt8(i % 251) }
        for i in 0 ..< width {
            source[1][i] = UInt8(i + 40)
            source[3][i] = UInt8(i + 90)
        }
        let parts = source.map { UnsafeRawBufferPointer($0) }
        #expect(NemoPackedExpert.encode(parts, width: width, latent: latent) == nil)
        for row in 0 ..< latent {
            for i in live {
                let position = row * width / 2 + i / 2
                let shift = (i % 2) * 4
                let value = UInt8((i + row) % 15 + 1)
                source[2][position] = (source[2][position] & ~(15 << shift)) | (value << shift)
            }
        }
        let (layout, payload) = try #require(
            NemoPackedExpert.encode(parts, width: width, latent: latent))
        #expect(payload.count == live.count * 33 + 64)
        try payload.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            #expect(
                !layout.restore(UnsafeRawBufferPointer(rebasing: bytes.dropLast()), into: output))
            try #require(layout.restore(bytes, into: output))
        }
        #expect(Array(source[3]) == Array(output[3]))
        for i in 0 ..< width {
            let present = live.contains(i)
            #expect(output[1][i] == (present ? source[1][i] : 127))
            let range = i * 16 ..< (i + 1) * 16
            let expected = present ? Array(source[0][range]) : [UInt8](repeating: 0, count: 16)
            #expect(Array(output[0][range]) == expected)
            for row in 0 ..< latent {
                let position = row * width / 2 + i / 2
                let shift = (i % 2) * 4
                let actual = output[2][position] >> shift & 15
                let original = source[2][position] >> shift & 15
                #expect(actual == (present ? original : 0))
            }
        }
        source[1][0] = 255
        #expect(NemoPackedExpert.encode(parts, width: width, latent: latent) == nil)
        #expect(NemoPackedExpert.encode(parts, width: 32, latent: latent) == nil)
    }
}

extension NemoExpertPagesTests {
    @Test func rejectUnsafeColumns() {
        for bytes in [Data(), Data([0]), Data([1, 0, 1, 0]), Data([32, 0]), Data([5, 0, 1, 0])] {
            #expect(NemoPackedExpert.checked(width: 32, latent: 32, indices: bytes) == nil)
        }
    }
}

extension NemoExpertPagesTests {
    @Test func diskBudgetOptimizesWholeLayers() {
        typealias Packing = NemoFlashPacking
        func choice(_ layer: Int, _ cost: Int, _ saved: Int) -> Packing.Candidate {
            .init(layer: layer, costMiB: cost, saved: saved, dense: 100, packable: 1)
        }
        let options = [choice(9, 4, 40), choice(3, 3, 27), choice(7, 3, 27), choice(2, 1, 9)]
        #expect(Packing.select(options, budgetMiB: 0).isEmpty)
        #expect(Packing.select(options, budgetMiB: 2).isEmpty)
        #expect(Packing.select(options, budgetMiB: 3).map(\.layer) == [3])
        #expect(Packing.select(options, budgetMiB: 4).map(\.layer) == [9])
        #expect(Packing.select(options.reversed(), budgetMiB: 6).map(\.layer) == [3, 7])
        #expect(Packing.select(options, budgetMiB: Int.max).map(\.layer) == [3, 7, 9])
        #expect(
            Packing.select([choice(3, 4, 40), choice(7, 3, 40)], budgetMiB: 4).map(\.layer) == [7])
    }

    @Test func replayAccountsForReuseAndDenseOutliers() {
        let dense = 1 << 20
        func score(_ ids: [Int], slots: Int = 1) -> NemoFlashPacking.Candidate {
            NemoFlashPacking.replay(
                layer: 0, sizes: [dense / 4, dense / 4, 0], indexBytes: 512,
                routes: ids.map { [$0] }, cacheBytes: slots * dense, dense: dense, page: 16384)
        }
        let hot = score([0, 1, 0, 1])
        #expect(hot.costMiB == 1)
        #expect(hot.dense == 4 * dense)
        #expect(hot.saved == 4 * dense - dense / 2)
        #expect(score([0, 1, 0, 1], slots: 2).saved == 2 * dense - dense / 2)
        #expect(!score([2, 2, 2, 2]).eligible)
        #expect(!score([0], slots: 0).eligible)
    }

    @Test func adaptivePackingOnlyPrunesManagedFiles() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let cache = dir.appendingPathComponent("nemo-flash-v1")
        defer { try? FileManager.default.removeItem(at: dir) }
        let parts = Dictionary(
            uniqueKeysWithValues: (0 ..< 36).map { ($0, [NemoExpertPages.Tensor]()) })
        func config(_ budget: Int, build: Bool = true) throws -> NemoFlashPacking {
            try NemoFlashPacking(directory: dir, budgetMiB: budget, calibrate: false, build: build)
        }
        #expect(throws: (any Error).self) { try config(-1) }
        #expect(throws: (any Error).self) { try config(.max) }
        #expect(try config(3, build: false).open(parts, cacheBytes: 1).isEmpty)
        #expect(!FileManager.default.fileExists(atPath: dir.path))
        #expect(throws: (any Error).self) { try config(3).open(parts, cacheBytes: 1) }
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        let file = cache.appendingPathComponent("layer-2.npk")
        try Data([123]).write(to: file)
        #expect(throws: (any Error).self) { try config(0).open(parts, cacheBytes: 1) }
        #expect(try Data(contentsOf: file) == Data([123]))
        try FileManager.default.removeItem(at: file)
        #expect(try config(0).open(parts, cacheBytes: 1).isEmpty)
        let part = cache.appendingPathComponent(UUID().uuidString + ".part")
        try Data([123]).write(to: part)
        try Data([123]).write(to: file)
        #expect(try config(0, build: false).open(parts, cacheBytes: 1).isEmpty)
        #expect(FileManager.default.fileExists(atPath: file.path))
        #expect(try config(0).open(parts, cacheBytes: 1).isEmpty)
        #expect(!FileManager.default.fileExists(atPath: file.path))
        #expect(!FileManager.default.fileExists(atPath: part.path))
    }
}

extension NemoExpertPagesTests {
    @Test func denseFlashDefaultsToCombinedAndRespectsOverrides() {
        typealias Mode = NemoFlashSlots.Mode
        let mode = Mode.resolve(nil, width: 7168, packing: false)
        #expect(mode == .combined)
        #expect(mode?.splitReads == true)
        #expect(mode?.seed == true)
        for policy in [Mode.cpu, .parallel, .retain, .combined, .verifyHeat] {
            #expect(Mode.resolve(policy.rawValue, width: 7168, packing: false) == policy)
        }
        for value in ["legacy", "", "unknown"] {
            #expect(Mode.resolve(value, width: 7168, packing: false) == nil)
        }
        for value in [nil, "combined"] {
            #expect(Mode.resolve(value, width: 4096, packing: false) == nil)
            #expect(Mode.resolve(value, width: 7168, packing: true) == nil)
        }
    }

    @Test func flashDenseDirectoryMatchesExistingEviction() {
        let heat = ExpertHeat(expertCount: 512)
        var reference = ExpertSlots(40)
        let fast = NemoFlashSlots(capacity: 40)
        for step in 0 ..< 256 {
            var ids = (0 ..< 20).map { ($0 * 23 + step * 41) % 512 }
            ids[0] = 511
            ids[9] = 17
            ids[19] = 511
            heat.record(ids)
            let old = reference.select(ids, heat: heat)
            let new = fast.select(ids, heat: heat)
            #expect(old.rows == new.rows.map(Int.init))
            #expect(old.copies.map(\.id) == new.copies.map(\.id))
            #expect(old.copies.map(\.row) == new.copies.map(\.row))
            #expect(new.distinct == Set(ids).count)
            #expect(fast.count == reference.count)
        }
        #expect(NemoFlashSlots.tail([2, 1, 2, 3, 1, 4], capacity: 3) == [3, 1, 4])
    }

    @Test(arguments: [NemoFlashSlots.Mode.cpu, .parallel, .retain, .combined, .verifyHeat])
    func flashPromptReuseDoesNotOverwriteLazyReaders(mode: NemoFlashSlots.Mode) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(url: url, rows: 1, packing: false)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        let pressure = NemoExpertPages.Pressure()
        let flash = NemoFlashCache(
            policy: .frequencyMLX, count: 1, budget: 8 * bytes, stride: bytes)
        let layer = NemoExpertPages.Layer(
            tensors: tensors, budget: 8 * bytes, layerCount: 1, prefetch: true, limit: 16,
            pressure: pressure, flashCache: flash, flashMode: mode)
        let stock = NemoExpertPages.Layer(
            tensors: tensors, budget: 0, layerCount: 1, prefetch: true, limit: 16,
            pressure: NemoExpertPages.Pressure())
        let expected = stock.project(x, indices: routes)
        let first = layer.project(x, indices: routes)
        #expect(arrayEqual(first, expected).item(Bool.self))
        #expect(layer.activeRecords == (mode.seed ? 8 : 0))
        let tail = x[0..., 4..., 0...]
        let ids = routes[0..., 4..., 0...]
        let held = (0 ..< 10).map { _ in layer.project(tail, indices: ids) }
        #expect(layer.stats.1 == (mode.seed ? 0 : 4))
        let prompt = layer.project(x, indices: routes)
        #expect(arrayEqual(prompt, expected).item(Bool.self))
        #expect(layer.flashStats[1] == (mode.seed ? 8 : 0))
        let verified = layer.project(
            x[0..., ..<2, 0...], indices: routes[0..., ..<2, 0...], verifying: true)
        #expect(arrayEqual(verified, expected[0..., ..<2, 0...]).item(Bool.self))
        for output in held {
            #expect(arrayEqual(output, expected[0..., 4..., 0...]).item(Bool.self))
        }
        pressure.update(.warning)
        let split = layer.project(x, indices: routes, verifying: true)
        #expect(arrayEqual(split, expected).item(Bool.self))
        #expect(layer.stats.2 <= 4 * bytes)
        pressure.update(.critical)
        eval(layer.project(tail, indices: ids))
        #expect(layer.stats.2 == 0)
        pressure.update(.normal)
        let restored = layer.project(tail, indices: ids)
        #expect(arrayEqual(restored, expected[0..., 4..., 0...]).item(Bool.self))
        #expect(layer.stats.2 == 8 * bytes)
    }

    @Test func flashProtectionIsSoftAndNeverEvictsARoutedExpert() {
        let preference = ExpertHeat(expertCount: 512)
        for _ in 0 ..< 32 { preference.record([0, 1]) }
        var dense = ExpertSlots(4)
        var spans = NemoExpertPages.Spans(64)
        let sizes = Array(repeating: 16, count: 6)
        _ = dense.select([0, 1, 2, 3])
        _ = spans.select([0, 1, 2, 3], sizes: sizes)
        let next = [4, 2, 2]
        #expect(dense.select(next, heat: preference).rows == [3, 2, 2])
        #expect(spans.select(next, sizes: sizes, heat: preference)?.offsets == [48, 32, 32])
        #expect(dense.select([5, 4, 2, 1], heat: preference).rows == [0, 3, 2, 1])
        #expect(
            spans.select([5, 4, 2, 1], sizes: sizes, heat: preference)?.offsets == [0, 48, 32, 16])
    }

    @Test(arguments: [2_752_512, 3_342_336])
    func nanoAllocatesSurplusAfterFirstPrefill(stride: Int) {
        let count = 28
        let cache = NemoFlashCache(
            policy: .frequencyMLX, count: count, budget: 32 << 30, stride: stride, nano: true)
        let hot = Array(0 ..< 320)
        let cold = Array(repeating: 1, count: 320)
        cache.observe(0, ids: hot, file: nil)
        let initial = cache.grant(0)
        #expect(initial == 512 * stride)
        for i in 1 ..< count { cache.observe(i, ids: cold, file: nil) }
        let grants = (0 ..< count).map { cache.grant($0) / stride }
        #expect(grants[0] > grants[1])
        #expect(grants[0] * stride == initial)
        #expect(grants.allSatisfy { (160 ... 512).contains($0) })
        #expect(grants.reduce(0, +) == cache.equalRows * count)
        cache.observe(0, ids: cold, file: nil)
        #expect(cache.grant(0) == grants[0] * stride)
        let small = NemoFlashCache(
            policy: .frequencyMLX, count: 2, budget: 200 * stride, stride: stride, nano: true)
        small.observe(0, ids: hot, file: nil)
        small.observe(1, ids: cold, file: nil)
        #expect(small.grant(0) == 100 * stride && small.grant(1) == 100 * stride)
    }

    @Test func nanoOnlineSplitPreservesEveryBudget() {
        for equal in 0 ... 512 {
            let cache = NemoFlashCache(
                policy: .frequencyMLX, count: 28, budget: equal * 28, stride: 1, nano: true)
            var spent = 0
            for layer in 0 ..< 28 {
                if layer % 3 != 0 {
                    cache.observe(layer, ids: Array(0 ..< (layer % 2 == 0 ? 320 : 80)), file: nil)
                }
                let grant = cache.grant(layer)
                #expect((min(160, equal) ... 512).contains(grant))
                #expect(cache.settledGrant(layer) == grant)
                spent += grant
            }
            #expect(spent == equal * 28)
        }
    }

    @Test func adaptiveFlashRecyclesSurplusAndKeepsFloor() {
        typealias Demand = NemoFlashCache.Demand
        let samples = [
            3: Demand(workingRows: 10, maximumRows: 10),
            5: Demand(workingRows: 6, maximumRows: 40),
            7: Demand(workingRows: 1, maximumRows: 40),
        ]
        let grant = NemoFlashCache.allocate(samples, equal: 9, floor: 5)
        #expect(grant == [3: 10, 5: 12, 7: 5])
        #expect(NemoFlashCache.allocate(samples, equal: 0, floor: 5).values.allSatisfy { $0 == 0 })
        #expect(NemoFlashCache.allocate(samples, equal: 3, floor: 5).values.allSatisfy { $0 == 3 })
        #expect(NemoFlashCache.allocate(samples, equal: 40, floor: 5) == [3: 10, 5: 40, 7: 40])
    }

    @Test func adaptiveFlashFreezesAtFirstDecode() {
        // Two layers with 64 MiB units reserve a floor of 256 rows apiece.
        let unit = 64 << 20
        let cache = NemoFlashCache(policy: .adaptive, count: 2, budget: 40 << 30, stride: unit)
        cache.observe(3, ids: Array(0 ..< 320), file: nil)
        cache.observe(3, ids: [1, 1, 1], file: nil)
        cache.observe(6, ids: Array(repeating: 1, count: 320), file: nil)
        #expect(cache.grant(3) == 384 * unit)
        #expect(cache.grant(6) == 256 * unit)
        cache.observe(6, ids: Array(0 ..< 320), file: nil)
        #expect(cache.grant(6) == 256 * unit)
        for policy in [NemoFlashCachePolicy.adaptive, .equal] {
            let cold = NemoFlashCache(policy: policy, count: 2, budget: 40 << 30, stride: unit)
            cold.observe(3, ids: Array(0 ..< 320), file: nil)
            #expect(cold.grant(3) == 320 * unit)
            cold.observe(6, ids: [2], file: nil)
            #expect(cold.grant(6) == 320 * unit)
        }
    }

    @Test func adaptiveFlashSamplesMultiplePrompts() {
        let unit = 128 << 20
        let cache = NemoFlashCache(policy: .adaptiveMLX, count: 2, budget: 40 << 30, stride: unit)
        let hot = Array(0 ..< 320)
        let cold = Array(repeating: 1, count: 320)
        cache.observe(1, ids: cold + hot, rows: 2, file: nil)
        cache.observe(2, ids: cold + cold, rows: 2, file: nil)
        #expect(cache.grant(1) == 192 * unit)
        #expect(cache.grant(2) == 128 * unit)
    }

    #if canImport(Darwin)
    @Test(arguments: [false, true])
    func flashReleasesAndRebuildsBanksUnderPressure(reuse: Bool) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, x, routes) = try expertFixture(url: url, rows: 1, packing: false)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        let pressure = NemoExpertPages.Pressure()
        let cache = NemoFlashCache(policy: .adaptiveMLX, count: 1, budget: 8 * bytes, stride: bytes)
        let layer = NemoExpertPages.Layer(
            tensors: tensors, budget: 8 * bytes, layerCount: 1, prefetch: false, limit: 16,
            pressure: pressure, flashCache: cache)
        func decode() -> MLXArray {
            layer.project(x[0..., 0 ..< 1, 0...], indices: routes[0..., 0 ..< 1, 0...])
        }
        let first = decode()
        #expect(layer.stats.2 == 8 * bytes)
        pressure.update(.warning)
        let reduced = decode()
        #expect(layer.stats.2 == 4 * bytes)
        pressure.update(.critical)
        eval(layer.project(x, indices: routes, reusePrefill: reuse))
        #expect(layer.stats.2 == 0)
        let uncached = decode()
        #expect(layer.stats.2 == 0)
        pressure.update(.normal)
        let recovered = decode()
        #expect(layer.stats.2 == 8 * bytes)
        for value in [reduced, uncached, recovered] {
            #expect(arrayEqual(value, first).item(Bool.self))
        }
    }
    #endif

    @Test func flashTransientViewsRetainStorageThroughEvaluation() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let (tensors, _, _, _) = try expertFixture(url: url, rows: 1, packing: false)
        let bytes = tensors.reduce(0) { $0 + $1.stride }
        weak var held: NemoExpertPages.Bank?
        func view() -> MLXArray {
            let storage = NemoExpertPages.Bank(2, bytes: bytes, temporary: true)
            held = storage
            storage.address.storeBytes(
                of: UInt32(1021), toByteOffset: tensors[0].stride, as: UInt32.self)
            return storage.views(tensors)[0]
        }
        do {
            let weights = view()
            #expect(held != nil)
            #expect(weights[1, 0, 0].item(UInt32.self) == 1021)
        }
        // MLX releases memory it does not own just after it signals that the GPU is done.
        for _ in 0 ..< 100 where held != nil { Thread.sleep(forTimeInterval: 0.01) }
        #expect(held == nil)
    }

    @Test func flashOwnedBankRemainsVisibleAfterRefill() throws {
        let bank = NemoExpertPages.Bank(2, bytes: 16384, owned: true)
        let owner = try #require(bank.owner)
        let second = owner[4096 ..< 8192]
        bank.address.storeBytes(of: UInt32(35), toByteOffset: 16384, as: UInt32.self)
        #expect(second[0].item(UInt32.self) == 35)
        bank.address.storeBytes(of: UInt32(67), toByteOffset: 16384, as: UInt32.self)
        #expect(second[0].item(UInt32.self) == 67)
        #expect(owner[0].item(UInt32.self) == 0)
    }

    @Test func flashBankDescriptorsAddressLastRecord() {
        let stride = 7168 * 1536 * 17 / 16
        for offset in [0, 2 << 30, (4 << 30) + 16384, 511 * stride] {
            let word = NemoExpertPages.DirectBank.wordOffset(offset)
            #expect(Int(word) * 4 == offset)
            #expect(Int(word) < Int(Int32.max))
        }
    }
}
