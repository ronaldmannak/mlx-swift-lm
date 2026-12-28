import Foundation
import MLX
import MLXLMCommon

enum ExpertLayout {
    case mlp, blockSparse, afMoE
}

/// Discover groups from any expert, including when expert zero is missing.
/// Dense layers, absent optional components and pre-stacked tensors have no numbered keys.
@discardableResult
func stackExpertWeights(
    _ weights: inout [String: MLXArray], layers: Range<Int>, count: Int,
    layout: ExpertLayout = .mlp
) throws -> Bool {
    struct Group: Hashable {
        let layer: Int
        let projection: String
        let target: String
        let component: String
    }

    let block = layout == .blockSparse ? "block_sparse_moe" : "mlp"
    let destination = layout == .afMoE ? "experts" : "switch_mlp"
    let projections =
        layout == .blockSparse
        ? ["w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"]
        : ["gate_proj": "gate_proj", "down_proj": "down_proj", "up_proj": "up_proj"]

    var groups = Set<Group>()
    for key in weights.keys where key.contains(".experts.") {
        let parts = key.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 8, parts[0] == "model", parts[1] == "layers",
            let layer = Int(parts[2]), layers.contains(layer), parts[3] == block,
            parts[4] == "experts", let expert = Int(parts[5]),
            let target = projections[String(parts[6])],
            ["weight", "scales", "biases"].contains(parts[7])
        else { continue }
        guard expert >= 0, expert < count else {
            throw ModelFactoryError.invalidConfiguration("Unexpected expert tensor \(key)")
        }
        groups.insert(
            Group(
                layer: layer, projection: String(parts[6]), target: target,
                component: String(parts[7])))
    }

    for group in groups {
        let prefix = "model.layers.\(group.layer).\(block)"
        let suffix = "\(group.projection).\(group.component)"
        let output = "\(prefix).\(destination).\(group.target).\(group.component)"
        guard weights[output] == nil else {
            throw ModelFactoryError.invalidConfiguration("Duplicate expert tensor \(output)")
        }
        var tensors = [MLXArray]()
        for index in 0 ..< count {
            let key = "\(prefix).experts.\(index).\(suffix)"
            guard let tensor = weights.removeValue(forKey: key) else {
                throw ModelFactoryError.invalidConfiguration("Missing expert tensor \(key)")
            }
            if let first = tensors.first, tensor.shape != first.shape || tensor.dtype != first.dtype
            {
                throw ModelFactoryError.invalidConfiguration(
                    "Incompatible expert tensor \(key). Expected \(first.shape) \(first.dtype), got \(tensor.shape) \(tensor.dtype)"
                )
            }
            tensors.append(tensor)
        }
        weights[output] = stacked(tensors)
    }
    return !groups.isEmpty
}

/// Validate the 128 x 128 block grid before either loader reshapes the expert matrix.
func validateExpertFP8Scale(_ scale: MLXArray, weight: MLXArray?, weightKey: String) throws {
    guard let weight else {
        throw ModelFactoryError.invalidConfiguration("Missing expert tensor \(weightKey)")
    }
    guard weight.ndim == 2, scale.shape == weight.shape.map({ ($0 + 127) / 128 }) else {
        throw ModelFactoryError.invalidConfiguration(
            "Invalid FP8 expert scale \(weightKey)_scale_inv")
    }
}
