// Copyright © 2026 PicoMLX. All rights reserved.

#if MLX_LM_BUFFER_BENCHMARK && canImport(Metal)
import Foundation
import MLX
import Synchronization

/// Per-process experiment settings. Read once, and log only phases that actually run.
enum CommandBufferBenchmark {
    enum Phase: String, Sendable {
        case solo, batch, verify

        static func decode(rows: Int) -> Phase? {
            guard rows > 0 else { return nil }
            return rows == 1 ? .solo : .batch
        }
    }

    enum Policy: Equatable, Sendable {
        case platform
        case limits(Int32, Int32)

        static func parse(_ operations: Substring, _ megabytes: Substring) -> Policy? {
            if operations == "default", megabytes == "default" { return .platform }
            guard let ops = Int32(operations), let mb = Int32(megabytes), ops > 0, mb > 0
            else { return nil }
            return .limits(ops, mb)
        }

        var label: String {
            switch self {
            case .platform: "default:default"
            case .limits(let operations, let megabytes): "\(operations):\(megabytes)"
            }
        }

        func apply<T>(_ work: () -> T) -> T {
            guard case .limits(let operations, let megabytes) = self else { return work() }
            // The binding runs its nonescaping block exactly once on this thread.
            var result: T?
            GPU.withCommandBufferLimits(operations: operations, megabytes: megabytes) {
                result = work()
            }
            return result!
        }
    }

    /// Reject the entire setting on error so a mistyped arm cannot partially apply.
    static func parse(_ value: String) -> [Phase: Policy]? {
        var result = [Phase: Policy]()
        for entry in value.split(separator: ",", omittingEmptySubsequences: false) {
            let fields = entry.split(separator: ":", omittingEmptySubsequences: false)
            guard fields.count == 3, let phase = Phase(rawValue: String(fields[0])),
                result[phase] == nil, let policy = Policy.parse(fields[1], fields[2])
            else { return nil }
            result[phase] = policy
        }
        return result
    }

    /// A new row count selects a band on the next submission, independently per iterator.
    struct RowSchedule: Sendable {
        private final class Band: Sendable {
            let minimum: Int
            let policy: Policy
            private let announced = Atomic<Bool>(false)

            init(minimum: Int, policy: Policy) {
                self.minimum = minimum
                self.policy = policy
            }

            func activate(log: (String) -> Void) -> Policy {
                if !announced.load(ordering: .relaxed),
                    !announced.exchange(true, ordering: .relaxed)
                {
                    log("MLX_LM_BENCH_BUFFER_ROWS applied \(minimum):\(policy.label)")
                }
                return policy
            }
        }

        private let bands: [Band]

        init?(_ value: String) {
            var parsed = [Band]()
            for entry in value.split(separator: ",", omittingEmptySubsequences: false) {
                let fields = entry.split(separator: ":", omittingEmptySubsequences: false)
                guard fields.count == 3, let minimum = Int(fields[0]),
                    minimum > (parsed.last?.minimum ?? 0),
                    let policy = Policy.parse(fields[1], fields[2])
                else { return nil }
                parsed.append(Band(minimum: minimum, policy: policy))
            }
            guard !parsed.isEmpty else { return nil }
            bands = parsed
        }

        func resolve(rows: Int, explicit: Policy?, log: (String) -> Void) -> Policy? {
            guard rows > 0 else { return nil }
            if let explicit { return explicit }
            return bands.last { $0.minimum <= rows }?.activate(log: log)
        }
    }

    private static let rowSchedule: RowSchedule? = {
        let key = "MLX_LM_BENCH_BUFFER_ROWS"
        guard let value = ProcessInfo.processInfo.environment[key] else { return nil }
        guard let schedule = RowSchedule(value) else {
            FileHandle.standardError.write(Data("\(key) invalid, ignored\n".utf8))
            return nil
        }
        return schedule
    }()

    private static let settings: [Phase: Policy] = {
        guard let value = ProcessInfo.processInfo.environment["MLX_LM_BENCH_BUFFERS"] else {
            return [:]
        }
        guard let parsed = parse(value) else {
            FileHandle.standardError.write(Data("MLX_LM_BENCH_BUFFERS invalid, ignored\n".utf8))
            return [:]
        }
        return parsed
    }()

    private static func activate(_ phase: Phase) -> Policy? {
        guard let policy = settings[phase] else { return nil }
        let message = "MLX_LM_BENCH_BUFFERS applied \(phase.rawValue):\(policy.label)\n"
        FileHandle.standardError.write(Data(message.utf8))
        return policy
    }

    private static let solo = activate(.solo)
    private static let batch = activate(.batch)
    private static let verify = activate(.verify)

    static func decodePolicy(rows: Int) -> Policy? {
        guard let phase = Phase.decode(rows: rows), Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let explicit = phase == .solo ? solo : batch
        guard let rowSchedule else { return explicit }
        return rowSchedule.resolve(rows: rows, explicit: explicit) { message in
            FileHandle.standardError.write(Data((message + "\n").utf8))
        }
    }

    static func verification<T>(_ work: () -> T) -> T {
        guard Device.defaultDevice().deviceType == .gpu, let verify else { return work() }
        return verify.apply(work)
    }
}

/// Only the pooled host path reaches this hook. Never change the type of signed routes.
enum Qwen4RouteReadback {
    private static let native: Bool = {
        let key = "MLX_LM_BENCH_ROUTE_IDS"
        guard let value = ProcessInfo.processInfo.environment[key] else { return false }
        guard value == "int32" || value == "native" else {
            FileHandle.standardError.write(Data("\(key) invalid, ignored\n".utf8))
            return false
        }
        FileHandle.standardError.write(Data("\(key) applied \(value) on uint32\n".utf8))
        return value == "native"
    }()

    static func decode(_ indices: MLXArray) -> [Int] {
        // Avoid logging an activation when no unsigned router actually ran.
        read(indices, useNative: indices.dtype == .uint32 && native)
    }

    static func read(_ indices: MLXArray, useNative: Bool) -> [Int] {
        if useNative && indices.dtype == .uint32 {
            return indices.asArray(UInt32.self).map { Int($0) }
        }
        return indices.asArray(Int32.self).map { Int($0) }
    }
}
#endif
