# Hy4 Flash

`MLXLLM` registers `hy_v4_flash` for Tencent's Hy4-flash and Hy4.1-flash. It loads
the original releases, so no converted copy is needed:

- [Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4): 4-bit routed
  experts, FP8 attention projections. The FP8 weights are expanded to BF16 when loading.
- The BF16 releases use the same tensor names and need far more memory.

Only text is supported. The vision encoder in the files is skipped.

Keep the complete checkpoint directory, including `model.safetensors.index.json`, and do
not change the files while the model is in use. The four Engram tables (127 GB) stay on
disk, and each token reads its rows from them. They are not part of `model.parameters()`,
so saving just the parameters omits part of the model.

The INT4 release uses about 94 GB of memory, and a prompt of 32,653 tokens peaks at 100 GB.
On a Mac with 128 GB, generate with a `WiredMemoryTicket`: without one, macOS can compress or
evict weights between tokens, which makes generation many times slower.

The KV cache cannot be bounded or compressed, because the sparse layers choose from every
past key and read the cached arrays directly. `newCache` throws when the parameters ask for a
maximum size or for KV quantization.

## Drafter

The Hy4.1 releases contain DFly2.1, a drafter that proposes up to seven tokens at a time.
Load it from the same directory and pass it to `MTPSpeculativeTokenIterator`:

```swift
let drafter = try HyV4FlashDFlyDraftModel.loadBundled(from: directory)
```

It reads keys that the model already cached, so it has no cache of its own and can start in
the middle of a chat. It adds about 1.6 GB. The older DFly2 drafter of Hy4-flash is not
supported.

Greedy and seeded requests check drafts with the arithmetic of one-token decode, so the text
is meant to be the same with and without the drafter. This makes drafting slower than an
approximate check would be. Requests that sample without a seed use the approximate check.

Drafting works for one request at a time. Requests that run together in a batch round a little
differently from a request that runs alone, so their greedy text can differ from it.

The decoder is a port of [oMLX's](https://github.com/jundot/omlx/tree/main/omlx/patches/hy_v4),
and the drafter of [its DFly2.1 pull request](https://github.com/jundot/omlx/pull/7000). The
tests compare with their logits.
