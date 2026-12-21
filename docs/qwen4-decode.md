# Resident Qwen4 decoding on Apple silicon

Both options are off by default. The examples use a single text request on a
Qwen4-35B-A3B-oQ4e-mtp checkpoint. Import Foundation, MLX, MLXLLM and
MLXLMCommon. Supply the checkpoint directory as a URL and the rendered
prompt as an `LMInput` named `input`. Use the same prefill settings in comparisons.

```swift
let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
let target = Qwen4ExpModel(config)
try loadWeights(
    modelDirectory: directory, model: target,
    perLayerQuantization: base.perLayerQuantization, qwen4NGramPolicy: .resident)
target.train(false)
var params = GenerateParameters(maxTokens: 512, temperature: 0)
params.prefill = PrefillParameters(stepSize: 512, chunking: .balanced)
```

## Ordinary decode

```swift
params.useModelDecodeCommandBuffers = true
var ordinary = try TokenIterator(input: input, model: target, parameters: params)
```

On the supported resident, unsharded model, MLX submits ordinary decode work
with a 400-operation threshold and a high size threshold (1,048,576 MiB).
This changes when Metal commits work without reserving that amount of memory.
Only the submission runs inside the scope. Prefill, speculative verification,
other threads and unsupported models retain their normal limits.

## Greedy edits

For edits with long spans already in the input, use the following iterator
instead of the ordinary one. Create the predictor once for the loaded target.
The example checkpoint stores zero-centered norms and has an affine Q6 output
head with group size 64 and BF16 scales. The copying initializer throws on
unsupported targets.

```swift
let head = try Qwen4MTPHead(config, deltaNorms: true, copyingFrom: target)
try loadWeights(
    modelDirectory: directory, model: head,
    perLayerQuantization: base.perLayerQuantization)
head.train(false)
params.kvCache = KVCacheConfiguration(rewind: try .init(maxTokens: 16))
var edits = try MTPSpeculativeTokenIterator(
    input: input, mainModel: target, drafter: head, parameters: params, blockSize: 16)
```

Consume the chosen iterator with `next()` and apply the checkpoint's stop tokens.
Check `passthroughReason` and `speculativeDecodingTelemetry` when measuring.
Nonzero temperature selects ordinary generation for this drafter.

Width includes the anchor. A matching suffix of at least six tokens can propose
up to seven copied tokens. A fully accepted seven-token copy allows up to
fifteen on the next match. Otherwise the predictor can draft from a reduced
vocabulary. The target checks proposals with its full vocabulary in one forward
pass. Only the Gated DeltaNet recurrence splits after eight positions, carrying
the FP32 state across the boundary to preserve decode order. Partial commits
retain state for the accepted prefix.

## Measurements

In pre-integration Release measurements on a 128 GiB M5 Max, ordinary decode
gained 15.4% across four Swift and Python prompts (two paired runs each).
For a single 333-token Swift edit with 264 tokens of output, median decode
throughput over four runs was 106.8 tokens/s with tuned ordinary decode,
205.3 at width 8 and 231.1 at width 16. Rates exclude the first token and
include final GPU synchronization. This edit contained long unchanged spans.

After integration, a standalone Release client checked ordinary, tuned ordinary,
width 8 and width 16 against saved greedy references. Across an edit, verbatim
copy, Swift and Python, all 2,604 emitted IDs matched. Increasing width reduced
rounds on the edit (45 to 33) and copy (18 to 11). Swift and Python stayed at
63 and 58 rounds respectively. These are library runs. HTTP latency and
concurrent serving remain unmeasured.
