// Copyright © 2026 PicoMLX. All rights reserved.

#if MLX_LM_NATIVE_ID_READBACK
import MLX

/// Read common 32-bit ID tensors without adding an MLX cast before the host read.
/// The original per-call destination type determines the fallback for other dtypes.
package enum HostIDReadback {
    package static func integers(_ ids: MLXArray) -> [Int] {
        switch ids.dtype {
        case .uint32: ids.asArray(UInt32.self).map { Int($0) }
        case .int32: ids.asArray(Int32.self).map { Int($0) }
        default: ids.asArray(Int.self)
        }
    }

    static func routeIndices(_ ids: MLXArray) -> [Int] {
        if ids.dtype == .uint32 {
            return ids.asArray(UInt32.self).map { Int(Int32(bitPattern: $0)) }
        }
        return ids.asArray(Int32.self).map { Int($0) }
    }

    package static func signed32(_ ids: MLXArray) -> [Int32] {
        if ids.dtype == .uint32 {
            return ids.asArray(UInt32.self).map { Int32(bitPattern: $0) }
        }
        return ids.asArray(Int32.self)
    }
}
#endif
