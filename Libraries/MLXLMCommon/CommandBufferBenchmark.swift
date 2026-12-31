// Copyright © 2026 PicoMLX. All rights reserved.

#if MLX_LM_BUFFER_BENCHMARK && canImport(Metal)
import Foundation
import MLX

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
                result[phase] == nil
            else { return nil }
            if fields[1] == "default", fields[2] == "default" {
                result[phase] = .platform
            } else {
                guard let ops = Int32(fields[1]), let mb = Int32(fields[2]), ops > 0, mb > 0
                else { return nil }
                result[phase] = .limits(ops, mb)
            }
        }
        return result
    }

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
        return phase == .solo ? solo : batch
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
