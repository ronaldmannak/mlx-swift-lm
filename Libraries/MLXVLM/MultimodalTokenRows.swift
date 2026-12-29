import MLX

/// Read one flag per prompt token and reuse its row index across embedding layers.
struct MultimodalTokenRows {
    let indices: MLXArray?

    init(mask: MLXArray) {
        let positions = mask.asArray(Bool.self).enumerated().compactMap { offset, selected in
            selected ? Int32(offset) : nil
        }
        self.init(positions: positions)
    }

    init(positions: [Int32]) {
        indices = positions.isEmpty ? nil : MLXArray(positions)
    }

    func replacing(
        _ embeddings: MLXArray, with features: MLXArray,
        mismatch: (_ promptTokens: Int, _ featureTokens: Int) -> Error
    ) throws -> MLXArray {
        let width = embeddings.dim(-1)
        let count = indices?.size ?? 0
        let featureTokens = features.shape.dropLast().reduce(1, *)
        guard count == featureTokens, features.dim(-1) == width else {
            throw mismatch(count, featureTokens)
        }
        guard let indices else { return embeddings }

        // Flatten batch and sequence in the same order as the token mask.
        let rows = embeddings.reshaped(-1, width)
        rows[indices] = features.reshaped(count, width).asType(embeddings.dtype)
        return rows.reshaped(embeddings.shape)
    }

    func adding(_ features: MLXArray, to embeddings: MLXArray) -> MLXArray {
        guard let indices else { return embeddings }
        let rows = embeddings.reshaped(-1, embeddings.dim(-1))
        rows[indices] = rows[indices] + features
        return rows.reshaped(embeddings.shape)
    }
}
