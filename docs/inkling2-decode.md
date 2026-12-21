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
