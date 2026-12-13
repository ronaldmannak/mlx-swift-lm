import Foundation
import MLX
import MLXLMCommon

/// Retrieval inputs for nvidia/Nemotron-3.5-Embed-1B-BF16.
public enum Nemotron35Input {
    /// Escape special tokens as in the retrieval chat template.
    public static func escape(_ text: String) -> String {
        text.replacingOccurrences(of: "[", with: "[\u{200C}")
            .replacingOccurrences(of: "<", with: "<\u{200C}")
    }

    public enum InputError: Error {
        case incompatibleModel, invalidFeatures, incompatibleTokenizer, inputTooLong
    }

    static func documentTokens(
        rows: Int, columns: Int, text: String?, tokenizer: any Tokenizer
    ) throws -> (ids: [Int], positions: [Int]) {
        guard tokenizer.convertTokenToId("[IMG]") == 10,
            tokenizer.convertTokenToId("[IMG_BREAK]") == 12,
            tokenizer.convertTokenToId("[IMG_END]") == 13
        else { throw InputError.incompatibleTokenizer }
        var ids = tokenizer.encode(text: "passage: ", addSpecialTokens: false)
        var positions = [Int]()
        for row in 0 ..< rows {
            positions.append(contentsOf: ids.count ..< (ids.count + columns))
            ids.append(contentsOf: repeatElement(10, count: columns))
            ids.append(row == rows - 1 ? 13 : 12)
        }
        if let text {
            ids += tokenizer.encode(text: " " + escape(text), addSpecialTokens: false)
        }
        guard ids.count <= 32_768 else { throw InputError.inputTooLong }
        return (ids, positions)
    }
}

extension EmbedderModelContext {
    /// Pool one image, optionally with text. Pass MLXVLM.Nemotron35Vision features
    /// from the same checkpoint. The output is a normalized 2048-dimensional vector.
    public func nemotron35Document(imageFeatures: MLXArray, text: String? = nil) throws -> MLXArray
    {
        guard let encoder = model as? NemotronEncoder, encoder.multimodal else {
            throw Nemotron35Input.InputError.incompatibleModel
        }
        guard imageFeatures.ndim == 3, (1 ... 40).contains(imageFeatures.dim(0)),
            (1 ... 40).contains(imageFeatures.dim(1)), imageFeatures.dim(2) == 2048
        else { throw Nemotron35Input.InputError.invalidFeatures }
        let (ids, positions) = try Nemotron35Input.documentTokens(
            rows: imageFeatures.dim(0), columns: imageFeatures.dim(1), text: text,
            tokenizer: tokenizer)
        let tokens = MLXArray(ids).expandedDimensions(axis: 0)
        let h = encoder.model.bidirectionalStates(
            tokens, mask: MLXArray.ones(like: tokens),
            imageFeatures: imageFeatures.reshaped(-1, 2048), imagePositions: positions)
        return h.asType(.float32).mean(axis: 1).l2Normalized()[0]
    }
}
