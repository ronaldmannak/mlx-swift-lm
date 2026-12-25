// Copyright © 2024 Apple Inc.

import MLX
import MLXLMCommon

public protocol VLMModel: LanguageModel, LoRAModel {
}

extension TensorParallelImageEncoder {
    func imagePrompt(_ input: LMInput) throws -> (MLXArray, LMInput.ProcessedImage) {
        guard input.audio == nil, input.video == nil else {
            throw VLMError.processing("Distributed vision supports images only")
        }
        guard let image = input.image, let frames = image.frames, !frames.isEmpty,
            frames.allSatisfy({ $0.t == 1 && $0.h > 0 && $0.w > 0 })
        else { throw VLMError.imageRequired }
        let text = input.text
        let tokens = text.tokens.ndim == 1 ? text.tokens.expandedDimensions(axis: 0) : text.tokens
        guard tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) > 0, text.masksNothing else {
            throw VLMError.processing("Distributed vision takes one unpadded prompt")
        }
        return (tokens, image)
    }
}

/// The bytes a vision tower works in for one pass over `patches`, in half precision: the inputs
/// and outputs of the MLP's two layers, its widest step, for each block that is in flight.
func visionPassBytes(patches: Int, hidden: Int, intermediate: Int, blocksInFlight: Int) -> Int {
    patches * 2 * (hidden + intermediate) * DType.bfloat16.size * blocksInFlight
}

// The iterator parity tests cover these models with text-only prompts and fresh caches.
extension Idefics3: BatchDecodableModel {}
extension Qwen2VL: BatchDecodableModel {}
extension Qwen25VL: BatchDecodableModel {}
extension Qwen4MoE: BatchDecodableModel {}

extension LMInput.Text {
    /// Whether the mask, if any, keeps every token: the all-ones mask a processor pairs with
    /// media. Reduced on the GPU, so only one scalar is read back.
    var masksNothing: Bool {
        guard let mask else { return true }
        return mask.size == tokens.size && (mask .== 1).all().item(Bool.self)
    }
}
