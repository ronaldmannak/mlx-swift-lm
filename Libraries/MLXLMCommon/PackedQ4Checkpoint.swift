// Copyright © 2026 Apple Inc.

import MLX

extension ModelCheckpoint {
    /// Convert Meta's packed quantization-aware-trained weights to MLX's affine layout.
    ///
    /// The stored codes are used as they are. Requantizing the trained weights on a smaller grid
    /// would round them a second time. A module `name` is stored in one of three forms:
    /// - `weight_packed`, `weight_scale`, `weight_offset`: 4-bit, `(q + offset) * scale`
    /// - `weight_packed`, `weight_scale`, `weight_min`: 4-bit, `q * scale + min`
    /// - `weight` (`int8`), `weight_scale`: 8-bit, `q * scale`
    ///
    /// Scales and biases keep the type that the scales are stored in. Call this after the names
    /// match the model's. Other tensors and settings are unchanged.
    package func convertingPackedQ4() -> ModelCheckpoint {
        var result = self
        for (key, scale) in weights where key.hasSuffix(".weight_scale") {
            let name = String(key.dropLast(".weight_scale".count))
            var scales = scale.asType(.float32)
            let codes: MLXArray
            var biases: MLXArray
            let bits: Int
            if let packed = weights[name + ".weight_packed"] {
                bits = 4
                codes = packed
                if let offset = weights[name + ".weight_offset"] {
                    biases = scales * offset.asType(.float32)
                } else if let minimum = weights[name + ".weight_min"] {
                    biases = minimum
                } else {
                    continue
                }
            } else if let signed = weights[name + ".weight"], signed.dtype == .int8 {
                bits = 8
                // MLX codes are unsigned.
                codes = signed.view(dtype: .uint8) ^ MLXArray(UInt8(0x80))
                biases = scales * -128
            } else {
                continue
            }
            var groupSize = codes.dim(-1) * 8 / bits / scales.dim(-1)
            // MLX has no kernels for wider groups. Repeating a group's scale changes no weight.
            if groupSize > 128 {
                let count = groupSize / 128
                scales = repeated(scales, count: count, axis: -1)
                biases = repeated(biases, count: count, axis: -1)
                groupSize = 128
            }
            for suffix in ["weight_packed", "weight_scale", "weight_offset", "weight_min"] {
                result.weights[name + "." + suffix] = nil
            }
            let weight = codes.view(dtype: .uint32)
            result.views[ObjectIdentifier(weight)] = (weight, codes)
            result.weights[name + ".weight"] = weight
            result.weights[name + ".scales"] = scales.asType(scale.dtype)
            result.weights[name + ".biases"] = biases.asType(scale.dtype)
            var settings = result.perLayerQuantization ?? .init(perLayerQuantization: [:])
            settings.perLayerQuantization[name] = .quantize(.init(groupSize: groupSize, bits: bits))
            result.perLayerQuantization = settings
        }
        return result
    }
}
