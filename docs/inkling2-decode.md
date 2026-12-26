# Inkling 2 Mini ordinary decode

Set `parameters.useModelDecodeCommandBuffers = true` before creating a
`TokenIterator` with the resident text model in inference mode. The flag is off
by default. It uses the same 400-operation Metal submission policy as resident
Qwen4. The size threshold is a commit trigger and does not reserve memory.

The policy skips streamed and sharded layers, routing observation, other
geometries and the experimental last-loop cache. It leaves prompt processing,
speculative scheduling and the process environment unchanged.

For a paired check, use identical rendered IDs and fresh caches. Alternate the
flag after warmup and compare every generated token. Measure wall time after
the first token through final GPU synchronization. Test ordered DSpark
separately, since acceptance can make it faster on extraction.

## Verified edit proposals

Set `parameters.usePromptLookup = true` on a fresh, greedy, single text
request with the bundled DSpark drafter. Use block size 4 and a rewind
window of at least 4. The flag is off by default. Set
`model.orderedVerification = true` on the idle model to select the ordered
verification path. `MLX_INKLING2_DECODE_ORDER=1` selects it for every model
in the process.

A six-token suffix match with at least two available source tokens can skip
the drafter. The target checks every proposed token and supplies the
correction. DSpark still receives the committed hidden states. The index
holds the prompt and generated IDs per request and grows linearly in
sequence length. Sampled requests keep their original proposal path.

Inspect `promptLookupRounds` and `promptLookupAccepted` on the iterator.
These count proposal rounds and accepted copied tokens. Fewer calls to
the assistant can coexist with more target calls. Measure time through
the final GPU synchronization on the actual workload.
