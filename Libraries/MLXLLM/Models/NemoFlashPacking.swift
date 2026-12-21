// Copyright © 2026 PicoMLX
import Foundation

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Separate preparation from inference. The package benchmark opts in explicitly.
package struct NemoFlashPacking: Sendable {
    package let directory: URL
    package let budgetMiB: Int
    package let calibrate: Bool
    package let build: Bool

    package init(directory: URL, budgetMiB: Int, calibrate: Bool, build: Bool) throws {
        guard budgetMiB >= 0, budgetMiB <= Int.max >> 20, !(calibrate && build) else {
            throw NemoExpertPages.invalid("invalid Flash packing budget or phase")
        }
        self.directory = directory
        self.budgetMiB = budgetMiB
        self.calibrate = calibrate
        self.build = build
    }

    struct Candidate: Codable, Equatable {
        let layer: Int
        let costMiB: Int
        let saved: Int
        let dense: Int
        let packable: Int

        // A very sparse file still sends every routed expert through the direct
        // kernels. Do not switch a layer for a marginal reduction in staging.
        var eligible: Bool { costMiB > 0 && saved > 0 && saved >= (dense + 9) / 10 }
    }

    struct Profile: Codable {
        let version: Int
        let cacheBytes: Int
        let sources: [Int: [String]]
        let layers: [Candidate]
    }

    // Each layer is indivisible. Solve the 0/1 problem at MiB granularity,
    // preferring the smaller plan on ties. Never allocate from an unchecked cap.
    static func select(_ candidates: [Candidate], budgetMiB: Int) -> [Candidate] {
        let choices = candidates.filter(\.eligible).sorted { $0.layer < $1.layer }
        guard budgetMiB > 0, !choices.isEmpty else { return [] }
        let limit = min(budgetMiB, choices.reduce(0) { $0 + $1.costMiB })
        var best = Array(repeating: (benefit: 0, bits: UInt64(0)), count: limit + 1)
        for (index, c) in choices.enumerated() where c.costMiB <= limit {
            for size in stride(from: limit, through: c.costMiB, by: -1) {
                let prev = best[size - c.costMiB]
                let score = prev.benefit + c.saved
                if score > best[size].benefit {
                    best[size] = (score, prev.bits | (1 << index))
                }
            }
        }
        let mask = best.first(where: { $0.benefit == best[limit].benefit })!.bits
        return choices.enumerated().compactMap { i, c in mask & (1 << i) != 0 ? c : nil }
    }

    static func replay(
        layer: Int, sizes: [Int], indexBytes: Int, routes: [[Int]], cacheBytes: Int, dense: Int,
        page: Int
    ) -> Candidate {
        let capacity = min(512, cacheBytes / dense)
        let compactCapacity = min(cacheBytes, Int(Int32.max)) / dense * dense
        let spans = sizes.map { n in
            let bytes = n == 0 ? dense : n + 1792
            return (bytes + page - 1) / page * page
        }
        var original = NemoExpertPages.Slots(capacity)
        var compact = NemoExpertPages.Spans(compactCapacity)
        var before = 0
        var after = 0
        for ids in routes {
            guard Set(ids).count <= capacity else { continue }
            before += original.select(ids).copies.count * dense
            if let selection = compact.select(ids, sizes: spans) {
                for (id, _) in selection.copies { after += sizes[id] == 0 ? dense : sizes[id] }
            } else {
                after += Set(ids).count * dense
                compact = NemoExpertPages.Spans(compactCapacity)
            }
        }
        let payloads = sizes.filter { $0 > 0 }
        // Payload, UInt16 column indices, plus a conservative allowance for
        // the binary plist records and trailer. The writer enforces this cap.
        let total = payloads.reduce(indexBytes, +)
        let cost = payloads.isEmpty ? 0 : (total + (128 << 10) + (1 << 20) - 1) >> 20
        return Candidate(
            layer: layer, costMiB: cost, saved: before - after, dense: before,
            packable: payloads.count)
    }

    static func source(_ tensors: [NemoExpertPages.Tensor]) -> [String] {
        tensors.map { "\($0.mapping.sourceID)-\($0.offset)-\($0.stride)" }
    }

    private var profileURL: URL { directory.appendingPathComponent("flash-profile-v1.json") }
    private var cache: URL { directory.appendingPathComponent("nemo-flash-v1", isDirectory: true) }

    func save(_ pages: NemoExpertPages, cacheBytes: Int) throws {
        var candidates = [Candidate]()
        let keys = pages.layers.keys.sorted()
        for key in keys {
            try Task.checkCancellation()
            let layer = pages.layers[key]!
            let routes = layer.calibrationRoutes
            guard !routes.isEmpty else {
                throw NemoExpertPages.invalid("Flash calibration needs decode steps")
            }
            let tensors = layer.tensors
            var indexBytes = 0
            let sizes = (0 ..< 512).map { id -> Int in
                let src = tensors.map { t in
                    UnsafeRawBufferPointer(
                        start: t.mapping.address + t.offset + id * t.stride, count: t.stride)
                }
                guard let layout = NemoPackedExpert.inspect(src, width: 7168, latent: 1536),
                    layout.byteCount <= layer.bytes * 9 / 10
                else { return 0 }
                indexBytes += layout.liveCount * MemoryLayout<UInt16>.stride
                return layout.byteCount
            }
            let item = Self.replay(
                layer: key, sizes: sizes, indexBytes: indexBytes, routes: routes,
                cacheBytes: cacheBytes / 36,
                dense: layer.bytes, page: Int(getpagesize()))
            candidates.append(item)
            print("profile", key, item.costMiB, item.saved, item.dense, item.packable)
        }
        let profile = Profile(
            version: 1, cacheBytes: cacheBytes,
            sources: pages.layers.mapValues { Self.source($0.tensors) }, layers: candidates)
        try JSONEncoder().encode(profile).write(to: profileURL, options: .atomic)
    }

    private func validProfile(_ parts: [Int: [NemoExpertPages.Tensor]], cacheBytes: Int) -> Profile?
    {
        var info = stat()
        guard lstat(profileURL.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
            info.st_size < (1 << 20), let data = try? Data(contentsOf: profileURL),
            let profile = try? JSONDecoder().decode(Profile.self, from: data),
            profile.version == 1, profile.cacheBytes == cacheBytes,
            profile.layers.count == 36, Set(profile.layers.map(\.layer)) == Set(parts.keys),
            profile.sources == parts.mapValues(Self.source),
            profile.layers.allSatisfy({
                (0 ... 6144).contains($0.costMiB) && (0 ... 512).contains($0.packable)
                    && $0.dense >= 0 && $0.dense < (1 << 48) && $0.saved <= $0.dense
            })
        else { return nil }
        return profile
    }

    func open(_ parts: [Int: [NemoExpertPages.Tensor]], cacheBytes: Int) throws -> [Int:
        NemoExpertFile]
    {
        guard parts.count == 36 else {
            throw NemoExpertPages.invalid("Adaptive packing requires Flash")
        }
        if calibrate || build {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
        }
        if calibrate || (budgetMiB == 0 && !build) { return [:] }
        let selected: [Candidate]
        if budgetMiB == 0 {
            selected = []
        } else if let profile = validProfile(parts, cacheBytes: cacheBytes) {
            selected = Self.select(profile.layers, budgetMiB: budgetMiB)
        } else {
            if build {
                throw NemoExpertPages.invalid(
                    "Calibrate Flash with this checkpoint and expert cache size before building")
            }
            return [:]
        }
        print(
            "selected", selected.map(\.layer), "charge_mib", selected.reduce(0) { $0 + $1.costMiB })
        if build {
            try FileManager.default.createDirectory(
                at: cache, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
            )
        }
        let fd = openDirectory()
        guard fd >= 0 else {
            if build { throw NemoExpertPages.invalid("Cannot open managed packing directory") }
            return [:]
        }
        let lease = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { withExtendedLifetime(lease) {} }
        guard flock(fd, (build ? LOCK_EX : LOCK_SH) | LOCK_NB) == 0 else {
            if build { throw NemoExpertPages.invalid("Busy Flash packing directory") }
            return [:]
        }

        func path(_ id: Int) -> URL { cache.appendingPathComponent("layer-\(id).npk") }
        if build { try checkNamespace(layers: Set(parts.keys)) }
        var ready = [Int: NemoExpertFile]()
        for c in selected {
            if let file = NemoExpertFile(
                parts[c.layer]!, store: path(c.layer), maxFileBytes: c.costMiB << 20, lease: lease)
            {
                ready[c.layer] = file
            }
        }
        guard build else { return ready }
        // Only explicit preparation can prune a previous selection. Manual
        // flash-*.npk files live outside this private namespace.
        for id in parts.keys where ready[id] == nil {
            let url = path(id)
            var info = stat()
            if lstat(url.path, &info) == 0 {
                guard (info.st_mode & S_IFMT) == S_IFREG, unlink(url.path) == 0 else {
                    throw NemoExpertPages.invalid("Cannot replace a managed Flash file")
                }
            } else if errno != ENOENT {
                throw NemoExpertPages.invalid("Cannot inspect a managed Flash file")
            }
        }
        for c in selected where ready[c.layer] == nil {
            try Task.checkCancellation()
            guard
                let file = NemoExpertFile(
                    parts[c.layer]!, store: path(c.layer), build: true,
                    maxFileBytes: c.costMiB << 20, lease: lease)
            else {
                throw NemoExpertPages.invalid(
                    "Could not build Flash layer \(c.layer) within its reservation")
            }
            ready[c.layer] = file
        }
        return ready
    }

    // Only adopt an empty directory. Never prune arbitrary files where a user
    // happened to choose the same path. A killed writer may leave a UUID.part.
    private func checkNamespace(layers: Set<Int>) throws {
        let marker = cache.appendingPathComponent(".flash-v1")
        let magic = Data("PicoMLX Flash packing v1".utf8)
        let names = try FileManager.default.contentsOfDirectory(atPath: cache.path)
        if names.isEmpty {
            try magic.write(to: marker, options: .withoutOverwriting)
            return
        }
        var info = stat()
        guard lstat(marker.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
            info.st_size == magic.count, try Data(contentsOf: marker) == magic
        else { throw NemoExpertPages.invalid("Flash cache directory is not managed") }
        let allowed = Set(layers.map { "layer-\($0).npk" } + [marker.lastPathComponent])
        var leftovers = [URL]()
        for name in names where !allowed.contains(name) {
            let url = cache.appendingPathComponent(name)
            guard url.pathExtension == "part",
                UUID(uuidString: url.deletingPathExtension().lastPathComponent) != nil,
                lstat(url.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG
            else { throw NemoExpertPages.invalid("Unexpected file in Flash cache directory") }
            leftovers.append(url)
        }
        for url in leftovers { try FileManager.default.removeItem(at: url) }
    }

    private func openDirectory() -> Int32 {
        #if canImport(Darwin)
        Darwin.open(cache.path, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)
        #else
        Glibc.open(cache.path, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)
        #endif
    }
}
