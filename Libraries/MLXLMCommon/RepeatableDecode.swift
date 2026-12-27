// Copyright © 2026 PicoMLX. All rights reserved.

/// Marks model passes for requests whose text must not depend on the drafts or the other
/// requests that share a pass. A model may then pick kernels that are slower, but round each
/// token the same way in every pass.
package enum RepeatableDecode {
    @TaskLocal package static var isOn = false
}

/// A sampler that can always pick the same tokens from the same logits.
protocol RepeatableSampler: LogitSampler {
    var isRepeatable: Bool { get }
}

extension LogitSampler {
    /// Whether the sampler is greedy or seeded.
    var repeatsTokens: Bool { (self as? any RepeatableSampler)?.isRepeatable ?? false }
}

extension ArgMaxSampler: RepeatableSampler {
    var isRepeatable: Bool { true }
}

extension TopPSampler: RepeatableSampler {
    var isRepeatable: Bool { isSeeded || filters.topK == 1 }
}

extension CategoricalSampler: RepeatableSampler {
    var isRepeatable: Bool { isSeeded }
}
