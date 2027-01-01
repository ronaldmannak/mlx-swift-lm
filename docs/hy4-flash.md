# Hy4 Flash

`MLXLLM` registers `hy_v4_flash` for Tencent's Hy4-flash and Hy4.1-flash. It loads
the original releases, so no converted copy is needed:

- [Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4): 4-bit routed
  experts, FP8 attention projections. The FP8 weights are expanded to BF16 when loading.
- The BF16 releases use the same tensor names and need far more memory.

The normal text loader skips the vision encoder. Media input is opt-in.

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

## Images and video on Hy4.1 Flash

Import `MLXVLM` and attach the vision tower to the context returned by
`LLMModelFactory` before putting that context into a container.

```swift
try context.enableHyV4FlashVision(directory: directory)
```

Use the same directory that provided the text weights. It must include Tencent's
`processor_config.json`, chat template, tokenizer and original `vit.*` weights.
The vision tower adds about 890 MiB of BF16 weights. Each video frame runs
through the tower separately. The processor accepts images and video in the same
prompt and rejects audio. It limits each clip to 60,000 visual tokens.

On one Mac, queue prepared inputs with `BatchTokenIterator.insert(inputs:)`.
Each request projects its own frames and prefills in chunks. Ready rows decode
together even when their image grids and clip lengths differ. The media context
adds a cache for three-axis positions and compressed key groups. Start a fresh
cache when changing contexts. DFly still requires the default text context.

This path is experimental. The processor and decoder follow
[Tencent’s Transformers implementation](https://github.com/huggingface/transformers/pull/50903).
Full-checkpoint output quality still needs verification.

## Streaming INT4 experts

On macOS the text factory can read only the selected experts from a local Tencent
Hy4.1 Flash INT4 checkpoint. Validate and reserve memory before loading the model.

```swift
let plan = try HyV4FlashExpertPlan.prepare(in: directory, cacheBytes: 4 << 30)
var configuration = ModelConfiguration(directory: directory)
configuration.hyV4FlashExpertPlan = plan
```

Subtract `plan.offloadedBytes` from the resident weight estimate and add
`plan.bufferBytes`. The first value includes the biases that MLX derives from
the INT4 scales. It excludes Engram. The second covers a prompt buffer for one
routed layer and the supplied decode cache budget, which can range from zero
to 32 GiB. Keep a separate allowance for KV caches and activations.

A cache too small to hold one token's experts per layer uses the prompt buffer
for decoding as well. Streaming can be much slower than resident inference.
Leave DFly disabled. Keep the files unchanged. If a read fails, discard
the output and reload the model on every rank.

For two ranks, set `configuration.tensorParallelGroup` and pass the group's
`rank` and `size` as `rank:` and `worldSize:` to `prepare`. Subtract the
plan's offload from the **local** resident share. The reader slices the same
channels as resident sharding, so the other rank can use a different grant
or keep its share resident. Each Mac needs the full checkpoint. Down
projections read blocks of complete rows and keep only local columns.
Pipeline parallelism is unsupported.

## Tensor parallelism

For text inference, set `ResolvedModelConfiguration.tensorParallelGroup` on each rank.
Every rank needs the complete checkpoint, including the Engram tables. The group splits
the intermediate channels of every routed expert. Each layer sums its partial results
before the latent up projection. Attention, routing, shared experts and KV caches stay
whole. DFly requires an unsharded target.

The number of ranks must divide the expert width and leave whole quantization groups
on each rank. The Hy4.1 INT4 release has 1,536 channels in 12 groups of 128, so it can
split across 2, 3, 4, 6 or 12 ranks. A rank that fails to read Engram rows sets
`generationFailure`. Check all ranks before accepting output.

`HyV4FlashTests.shardedExpertLogits` compares prefill and decode against an unsharded
model. For a two-process check run that test on both ranks with `MLX_TEST_HY4_RING=1`,
the same `MLX_HOSTFILE`, and `MLX_RANK` set to 0 and 1 respectively.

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
