# DeepSeek V4.1 Flash

`MLXLLM` registers `deepseek_v41` and `deepseek_v41_text` with the same decoder.
It accepts a flat configuration or the original nested `text_config`.
The loader supports [MLX Community 2-bit](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-MLX-2bit) and [mlx-community/DeepSeek-V4.1-Flash-MLX-4bit](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-MLX-4bit).
The 2-bit release uses affine projections. The 4-bit release uses 4-bit routed
experts and includes 8-bit attention and shared expert projections. The loader
checks the packed dimensions of each projection.

The same factories load the MLX Community Flash-1214 oMLX v1 checkpoints.
The oQ2e, oQ2.5e, [oQ2.7e](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ2.7e-mtp)
and oQ3e builds use affine weights with mixed bit widths. The oQ4e and
[oQ4e-ngram](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp)
builds use MXFP4 experts and MXFP8 projections. Both support the same text,
image, continuous batching and tensor parallel paths. The decoder follows the
[activation rounding in oMLX](https://github.com/jundot/omlx/tree/d1fe085c/omlx/patches/deepseek_v41).
The `-mtp` suffix means the files include draft weights. Loading the target
skips those weights.

Use the complete local checkpoint, including `tokenizer.json`,
`model.safetensors.index.json` and all indexed shards. Keep `engram_token_map.json`
when present. For these oMLX exports, the loader can reconstruct it offline
from the tokenizer and verify the resulting map against the reference digest.
It reads affine Engram rows on demand, or MXFP8 rows for oQ4e-ngram.
Keep these files unchanged while the model is loaded. Each rank maps the Engram
tables and reads the selected rows on demand. The tables are external to
`model.parameters()`, so saving just the parameters omits part of the model.

```swift
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

func loadFlash(
    at directory: URL, downloader: any Downloader, tokenizerLoader: any TokenizerLoader,
    group: MLXDistributed.Group? = nil
) async throws -> ModelContainer {
    var configuration = ModelConfiguration(directory: directory)
    configuration.tensorParallelGroup = group
    return try await LLMModelFactory.shared.loadContainer(
        from: downloader, using: tokenizerLoader, configuration: configuration)
}
```

## Experimental oQ2e expert streaming

For single-device text inference with the 1214 oQ2e checkpoint, construct the
model before loading its weights. The regular factory continues to use resident
experts. This example assigns 16 GiB to the most used packed experts.

```swift
let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
let args = try JSONDecoder().decode(DeepseekV41Configuration.self, from: data)
let model = try DeepseekV41Model(
    args, streamingExpertsAt: directory, expertCacheBytes: 16 * 1024 * 1024 * 1024)
try await loadWeights(modelDirectory: directory, model: model)
```

The streamed path overlaps the next group's weight reads with the current
GPU work. Long Engram lookups also gather disjoint blocks of rows in parallel.

For faster processing of long prompts, add `batchedPrefill: true` to the
streaming initializer. This option defaults to `false`. Starting at 128 tokens
in a single prompt chunk, it groups attention heads and output projections,
mixes residual streams in batches and uses sorted quantized expert kernels.
Allow additional memory for scores, outputs and active experts.

On Apple silicon, batched prefill uses Metal for BF16 blocks of 32 values.
For the 1214 layout, the kernels gather sparse 512-wide keys into BF16 tiles
of up to 256 MiB. Both attention products use BF16, with float32 scaling,
masking, attention sinks and precise softmax. A thread mixes the four residual
streams for one hidden coordinate. Separate kernels combine SwiGLU, router
weighting and FP8 rounding, then sum six experts in the original route order.
CPU inference and unsupported layouts keep the corresponding MLX operations.

Changing the matrix shapes can change rounding and the greedy continuation.
Keep the default when comparing token IDs to the original streamed decoder.
The option is independent of DSpark. Decode and short verification blocks
continue to use the original kernels.

Only the released group-64 affine 2-bit layout with BF16 scales and biases
is supported. The loader validates the index and maps the relevant shards.
Keep the files unchanged throughout inference. The mapped tables and routed
experts are external to the module parameters. Do not export or train this model.

The cache limit covers retained packed expert tensors across layers. Allow
additional memory for the base model, active routes, temporary projections,
MLX allocator, filesystem pages and KV cache. Zero disables retention. The
implementation reads router IDs back to the CPU and deduplicates each group.
Layers share two staging banks of up to eight experts each (168.75 MiB total
for 1214). While MLX copies one bank, positional reads fill the other with
known routes. The original mapping remains available as a fallback. Batched
prefill groups up to 64 distinct experts, or 32 on the original path. On
Apple platforms, batched mode disables file read-ahead and lets the OS cache
requested pages. The OS can reclaim these pages under pressure. Performance
depends on the available file cache and SSD throughput. Sample `model.streamedExpertLookups` before and after a request to
measure hits and misses after grouping. These counters measure the expert cache
independently of the operating system's file cache.

Each layer keeps its cached experts in fixed MLX slots, shared by all rows.
A miss replaces the least recently used expert outside a protected group of
the most used ones, with older use counting less.
Long batched prefill scans reuse cached experts without filling the slots
with the last expert IDs visited. On Apple platforms, a memory warning halves
the slots at once and keeps the most used experts. Critical pressure drops
the cache. Returning to normal restores the ceiling and later requests fill
it on demand. Pending GPU work can keep replaced slots alive.

### Experimental shared expert pages on macOS

Pass `mapExpertPages: true` with `prefill: .fast` to try read-only file-backed
Metal inputs. The default copies experts into MLX slots. The experiment advises
the kernel about routed ranges, wraps aligned page windows as bytes and
assembles a dense batch before interpreting the packed weights. It still
copies the selected bytes into the batch. Keep files intact through all
pending GPU work.

The expert budget bounds retained views by logical tensor size. The system
manages page residency. MLX allocation counters include externally backed
windows, so compare process footprint, system pressure and throughput too.
This mode does not change model admission or the stream limit.

## Tool calls and reasoning

For chat without tools, the text processor honors a supplied tokenizer template.
The native renderer handles images, DSML calls, replayed results and explicit
reasoning controls. Pass tools as `UserInput.tools`. The generated DSML frame
can hold several typed calls. Keep the full namespace on tool names when
dispatching and replaying results. A malformed frame produces no executable
calls. Tool results with images must already be in call order.

Plain chat defaults to thinking off. Pass `additionalContext` to `UserInput`
with `"enable_thinking": true` or `"thinking_mode": "thinking"` to open
a reasoning turn. The default effort is 75. Set `reasoning_effort` to an
integer from 1 through 100 or to `low`, `high` or `max`. The renderer drops
earlier turns’ reasoning unless `preserve_thinking` is true or
`drop_thinking` is false. Calls inside reasoning stay out of tool dispatch.

This loader targets MLX checkpoints. Raw DeepSeek FP4/FP8, JANG and GGUF
are outside its scope.

## Image prompts

For images, import `MLXVLM` and use `VLMModelFactory.shared` on the same
checkpoint. The processor uses the geometry in `config.json` when no standalone
processor file is present. Supply images on their own chat turns, for example
`UserInput(prompt: "Describe this page", images: [.url(pageURL)])`.
Each image contributes a start row, downsampled patches in reading order,
a separator after every row, and an end row. Image positions use their own
expert routing bias and break Engram history. The encoder runs once per image
even when prefill chunks split a span.

The vision tower follows [Nativ's Swift implementation](https://github.com/Neywa-Labs/nativ-sdk-swift/blob/5fe52afa21f5c12d3fcd5bcb7c930ebdf0a53a1f/Sources/NativSDK/Models/DeepSeekV41Vision.swift).
Small numerical fixtures cover the tower, padding and projection. Both MLX
Community layouts have been checked against tensor headers. Full-size generation
and Core Image pixel parity with Pillow remain unverified.

## Serving

Use `BatchTokenIterator` for continuous batching. Submit prepared image prompts
with `insert(input:)` or `insert(inputs:)` so their pixels stay associated with
the right row. A queued image prompt encodes its images once, then processes
one decoder chunk per scheduled step while active requests keep generating.
Only reuse a cached prefix at a boundary outside an image span.
 Rows own their token histories,
sliding windows, partial compression groups and index keys. Attention runs
together for adjacent rows at the same position. Rows at different positions
run attention separately and share the rest of the batched decoder. A bounded
KV cache is incompatible with the historical compressed keys. The cache cannot
rewind or serialize to disk.

For tensor parallelism, pass the same initialized MLX group to the factory
on each rank. Feed identical token batches on all ranks, including admission
and removal order. Each rank keeps whole output groups, their query heads,
and a slice of every routed and shared expert. The indexers and compressed
KV sources stay replicated. Head count, output groups, expert widths and
quantization groups must divide cleanly across ranks.

For distributed images, load the VLM factory on the host and the LLM factory
on peers with the same checkpoint and group. Call `encodeImages` once on the
host. Broadcast its projected feature rows in the embedding dtype and the
prompt tokens. Each rank derives the placeholder indices from the tokens.
DeepSeek uses ordinary cache positions, so `positions` is nil. For each
prefill range pass `input.slice(range)` and the matching tokens to
`imageLogits` on every rank. Continue decoding with the normal text path.
Only the host needs memory for the vision tower and its working set.

The following estimates use the published MLX Community 4-bit tensor headers.
They cover resident text weights only. Each rank also maps roughly 114 GiB of
Engram data. Allow additional memory for the active mapped pages, temporary
weight assembly, activations and caches.

| Ranks | Text weights per rank |
| ---: | ---: |
| 1 | 326.4 GiB |
| 2 | 165.0 GiB |
| 4 | 84.3 GiB |

Eight ranks would split a 64-value quantization group in the 2,304-wide
expert down projections. The loader rejects that layout.

## DSpark speculative decoding

Use the [standalone MLX Community drafter](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-DSpark-drafter)
with a matching text target. The regular decoder skips embedded `mtp.*` tensors.
Call `await DeepseekV41DSparkRegistration.register()` before loading the drafter
with `MTPDrafterModelFactory.shared`. Use temperature zero and a block size of
six for one anchor and up to five proposals. The target verifies each block.
Rejection or early termination restores the accepted prefix, including Engram
history and partially compressed attention groups.

For a streamed 1214 oQ2e target, load the bundled drafter from the same directory
after loading the target. The component loader reads only `language_model.mtp.*`
and uses the checkpoint's MX quantization descriptors. The target continues to
own the embeddings and vocabulary projection. Budget about 7.5 GiB more for
the draft weights in addition to the target, cache and temporary buffers.

```swift
let draft = try DeepseekV41DSparkDraftModel.loadBundled(for: model)
var iterator = try MTPSpeculativeTokenIterator(
    input: input, mainModel: model, drafter: draft,
    parameters: GenerateParameters(maxTokens: 64, temperature: 0), blockSize: 6)
while let token = iterator.next() {
    if token == 1 { break }  // 1214 end of sentence
    print(token)
}
iterator.synchronizeGeneration()
```

Check `iterator.proposedCount`, `iterator.acceptedCount` and
`iterator.passthroughReason` when benchmarking. Grouped oQ2e verification can
change the greedy token. Streamed targets verify each greedy proposal at the
ordinary one-token width, keeping a single rollback point for the block.
This can cost throughput. Keep this experimental path to single-request
greedy text. Use ordinary decoding for images, batches and distributed generation.

Set `MLX_TEST_DEEPSEEK_DSPARK` to an installed 1214 oQ2e directory to run
`DeepseekV41DSparkTests/testInstalledStreamedDSparkMatchesEveryGreedyToken`
on macOS. The test reserves an 8 GiB expert cache and compares 64 greedy
tokens with and without the bundled draft. It requires real draft proposals
and acceptances. To replay a particular prompt, set `PICO_DEEPSEEK_PROMPT_IDS`
to a JSON file of integer token IDs.

## Verification

The `DeepseekV41` tests use small models to exercise cache boundaries,
staggered admission, Engram reads, expert routing, and prompt formatting.
Run `sh Tests/ShardedDecodeParity/run.sh /path/to/ShardedDecodeParity` after
building the package in Xcode. The runner compares two local MLX ring ranks
against a whole model, including mixed affine 4/8-bit and oMLX MXFP4/8 checkpoints.
Different matrix shapes can change floating-point rounding and sparse top-k
selection.

The two-rank test passed on Metal. A separate four-rank fixture with four
output groups and an expert width of 128 passed on CPU. Four processes sharing
a single GPU hit a Metal command buffer timeout. Full-checkpoint inference and
multi-host performance still need validation.

The implementation follows [MLX-LM's text decoder](https://github.com/ml-explore/mlx-lm/tree/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/models/deepseek_v41),
[MLX-VLM's Engram implementation](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/deepseek_v41/engram.py),
and [DeepSeek's prompt encoding](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/encoding/encoding.py).
