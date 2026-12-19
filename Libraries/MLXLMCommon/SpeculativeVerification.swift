import MLX

/// Scores needed by the speculative iterator for this round.
public enum SpeculativeVerificationMode: Equatable, Sendable {
    /// The target may return either exact argmax IDs or full logits.
    case greedy
    /// Sampling, logit processing or log probabilities require all logits.
    case logits
}

/// Predictions for every input position, including the bonus position.
public enum SpeculativeVerificationResult {
    /// Raw logits shaped [batch, width, vocabulary] and the regular forward state.
    case logits(LMOutput)
    /// Integer IDs shaped [batch, width]. Only valid in greedy mode.
    case greedyTokens(MLXArray, state: LMOutput.State?)

    var state: LMOutput.State? {
        switch self {
        case .logits(let output): output.state
        case .greedyTokens(_, let state): state
        }
    }
}

/// Optional target-side block verification shared by draft-model and MTP decoding.
public protocol SpeculativeVerificationModel: LanguageModel {
    /// Score the current token followed by the proposals, with causal masking.
    /// Each position predicts the following token. Preserve the regular forward's
    /// cache writes and state, including any requested MTP features. The iterator
    /// owns acceptance, cache commit and rollback.
    ///
    /// Return nil before changing any cache or state to use the regular forward.
    func verifyBlock(
        _ input: LMInput.Text, cache: [KVCache], state: LMOutput.State?,
        mode: SpeculativeVerificationMode
    ) -> SpeculativeVerificationResult?
}

extension LanguageModel {
    func speculativeVerification(
        _ input: LMInput.Text, draftCount: Int, cache: [KVCache], state: LMOutput.State?,
        sampler: any LogitSampler, processor: (any LogitProcessor)?, logProbabilityTopK: Int?
    ) -> SpeculativeVerificationResult {
        // The first draft-model round can still contain an unprocessed prompt prefix.
        guard input.tokens.dim(-1) == draftCount + 1,
            let target = self as? any SpeculativeVerificationModel
        else {
            return .logits(self(input, cache: cache, state: state))
        }
        let mode: SpeculativeVerificationMode =
            sampler is ArgMaxSampler && processor == nil && logProbabilityTopK == nil
            ? .greedy : .logits
        guard let result = target.verifyBlock(input, cache: cache, state: state, mode: mode) else {
            return .logits(self(input, cache: cache, state: state))
        }

        // Replaying an invalid result would write the same cache positions twice.
        switch result {
        case .logits(let output):
            precondition(
                output.logits.ndim == 3
                    && output.logits.shape.dropLast().elementsEqual(input.tokens.shape),
                "Verification requires logits for every input position")
        case .greedyTokens(let ids, _):
            precondition(mode == .greedy, "This verification round requires full logits")
            precondition(
                ids.shape == input.tokens.shape && ids.dtype.isInteger,
                "Verification requires one integer token ID per input position")
            // Match ArgMaxSampler and avoid narrowing proposal IDs during comparison.
            return .greedyTokens(ids.asType(.uint32), state: result.state)
        }
        return result
    }
}
