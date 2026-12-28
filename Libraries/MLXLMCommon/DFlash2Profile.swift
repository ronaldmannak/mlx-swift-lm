import MLX
import Synchronization

/// Diagnostic totals for one ordered greedy Ripple or Noema iterator.
/// Setting the observer forces synchronous evaluation at stage boundaries.
/// Compare stage costs within a profile. Measure throughput with the observer unset.
@_spi(Pico) public struct DFlash2Profile: Sendable {
    /// Captured at construction and called once on first finalization, even for zero rounds.
    @TaskLocal public static var onUpdate: (@Sendable (DFlash2Profile) -> Void)?

    /// Opt in at construction. Works with or without synchronized profiling.
    @TaskLocal public static var pairedRows = false
    final class ProjectionCounter: Sendable {
        let count = Mutex(0)
    }
    @TaskLocal static var projectionCounter: ProjectionCounter?
    /// Shared Q4 projections built while verifying. Cached traces count at construction only.
    public fileprivate(set) var pairedProjectionCount = 0

    /// Includes any round verified in advance of a cancellation.
    public fileprivate(set) var roundCount = 0
    public fileprivate(set) var verifiedRows = 0
    /// Drained rounds that committed a prefix, including the anchor.
    public fileprivate(set) var cacheCommitCount = 0
    /// Finalization had to rewind undrained drafts.
    public fileprivate(set) var rollbackCount = 0
    /// Context, attention and draft hidden states. Custom drafters without hooks charge all work here.
    public fileprivate(set) var draftBodySeconds = 0.0
    /// Vocabulary projection, scaling, softcapping and suppression.
    public fileprivate(set) var draftHeadSeconds = 0.0
    /// Draft candidate selection or v1 argmax.
    public fileprivate(set) var selectionSeconds = 0.0
    /// Target rows, including scratch advances between rows, and acceptance.
    public fileprivate(set) var verificationSeconds = 0.0
    /// Committing recurrent state and cache offsets, resolving context and any final rewind.
    public fileprivate(set) var cacheSeconds = 0.0
}

/// Owned by the iterator. Never attach a timer or observer to a shared model.
package final class DFlash2Profiler {
    private var totals = DFlash2Profile()
    private var observer: (@Sendable (DFlash2Profile) -> Void)?
    private var start = ContinuousClock.Instant.now
    private var projected = false

    init(observer: @escaping @Sendable (DFlash2Profile) -> Void) {
        self.observer = observer
    }

    func begin() { start = .now }

    private func elapsed() -> Double {
        let now = ContinuousClock.Instant.now
        let parts = start.duration(to: now).components
        start = now
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    package func bodyReady(_ hidden: MLXArray) {
        eval(hidden)
        totals.draftBodySeconds += elapsed()
    }

    package func headReady(_ logits: MLXArray) {
        eval(logits)
        totals.draftHeadSeconds += elapsed()
        projected = true
    }

    func proposalReady(_ tokens: MLXArray) {
        eval(tokens)
        if projected {
            totals.selectionSeconds += elapsed()
        } else {
            totals.draftBodySeconds += elapsed()
        }
        projected = false
    }

    func countProjections(_ verify: () -> DFlash2VerifyResult) -> DFlash2VerifyResult {
        let counter = DFlash2Profile.ProjectionCounter()
        let result = DFlash2Profile.$projectionCounter.withValue(counter) { verify() }
        totals.pairedProjectionCount += counter.count.withLock { $0 }
        return result
    }

    func verified(_ result: DFlash2VerifyResult) {
        // An ordered winner read already waited for every row. Do not force
        // concatenation of vocabulary logits that the iterator would skip.
        if result.orderedAcceptance == nil { eval(result.logits) }
        totals.verificationSeconds += elapsed()
        totals.roundCount += 1
        totals.verifiedRows += result.orderedAcceptance?.verifiedRows ?? result.logits.dim(1)
    }

    func accepted() { totals.verificationSeconds += elapsed() }

    func replayed(_ caches: [MambaCache]) {
        if !caches.isEmpty { eval(caches.flatMap { $0.innerState() }) }
        totals.cacheSeconds += elapsed()
    }

    func committed() {
        totals.cacheSeconds += elapsed()
        totals.cacheCommitCount += 1
    }

    func rolledBack(_ caches: [MambaCache]) {
        replayed(caches)
        totals.rollbackCount += 1
    }

    func finish() {
        observer?(totals)
        observer = nil
    }
}
