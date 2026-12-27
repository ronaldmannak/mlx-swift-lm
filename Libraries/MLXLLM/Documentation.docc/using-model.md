#  Using a Model

Using a model is easy:  load the weights, tokenize and evaluate.

There is a high level API described in <doc:evaluation> and this documentation
describes the lower level API if you need more control.

## Loading a Model

A model is typically loaded by using a `ModelFactory` and a `ModelConfiguration`:

```swift
// e.g. LLMModelFactory.shared
let modelFactory: ModelFactory

// e.g. LLMRegistry.llama3_8B_4bit
let modelConfiguration: ModelConfiguration

// e.g. #hubDownloader() from MLXHuggingFace
let downloader: any Downloader

// e.g. #huggingFaceTokenizerLoader() from MLXHuggingFace
let tokenizerLoader: any TokenizerLoader

let container = try await modelFactory.loadContainer(
    from: downloader,
    using: tokenizerLoader,
    configuration: modelConfiguration
)
```

The `container` provides an isolation context (an `actor`) to run inference in the model.

Predefined `ModelConfiguration` instances are provided as static variables
on the `ModelRegistry` types or they can be created:

```swift
let modelConfiguration = ModelConfiguration(id: "mlx-community/llama3_8B_4bit")
```

The flow inside the `ModelFactory` goes like this:

```swift
public class LLMModelFactory: ModelFactory {

    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContext {
        // modelDirectory and tokenizerDirectory are already resolved
        // load the base configuration
        // using the typeRegistry create a model (random weights)
        // load the weights, apply quantization as needed, update the model
            // calls model.sanitize() for weight preparation
        // load the tokenizer via tokenizerLoader.load(from: directory)
    }
}
```

Callers with specialized requirements can use these individual components to manually
load models, if needed.

### Inspecting LoRA Metadata

Use ``LLMModelFactory/loraMetadata(configurationData:)`` to discover the model's LoRA
layer count and default runtime module paths without loading checkpoint weights:

```swift
let configurationURL = modelDirectory.appending(component: "config.json")
let configurationData = try Data(contentsOf: configurationURL)

if let metadata = try await LLMModelFactory.shared.loraMetadata(
    configurationData: configurationData
) {
    print(metadata.layerCount)
    print(metadata.defaultKeys)
}
```

The returned `LoRAModelMetadata.defaultKeys` come from the registered model architecture,
not from safetensors names. This accounts for models that rename or reshape checkpoint weights
while loading.

### DeepSeek V4.1 Flash DSpark speculative decoding

For greedy text generation, pair a DeepSeek V4.1 Flash target with
[the standalone DSpark drafter](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-DSpark-drafter).
Load the target as an LLM and prepare its prompt normally. Register the drafter before loading it.

```swift
await DeepseekV41DSparkRegistration.register()
let draft = try await MTPDrafterModelFactory.shared.load(
    from: draftDirectory, using: tokenizerLoader)
let stream = try generate(
    input: input,
    parameters: GenerateParameters(maxTokens: 256, temperature: 0),
    context: target,
    mtpDrafter: draft.model,
    blockSize: 6)
```

A verification block contains one target token and up to five proposals. Each
draft stage keeps only the last 128 verified positions. The drafter uses
the target's token embeddings and output projection.

### LFM2.5 DSpark speculative decoding

Liquid AI's DSpark checkpoints are block drafters rather than standalone
language models. Load the target and its matching draft checkpoint, then use
the MTP generation overload:

```swift
let target = try await LLMModelFactory.shared.load(
    from: targetDirectory,
    using: tokenizerLoader
)
let draft = try await MTPDrafterModelFactory.shared.load(
    from: draftDirectory,
    using: tokenizerLoader
)
let input = try target.processor.prepare(input: UserInput(prompt: prompt))

let stream = try generate(
    input: input,
    parameters: GenerateParameters(maxTokens: 256, temperature: 0),
    context: target,
    mtpDrafter: draft.model,
    blockSize: 10
)
```

The released 1.2B-Instruct, 2.6B, and 8B-A1B drafters are available from
`MTPDrafterRegistry`. Each has a nine-token proposal block; the Swift
iterator's `blockSize` includes the verifier bonus token, hence `10` above.
Greedy verification keeps drafts that match the target token. With a seed,
the verifier compares proposals to the ordinary sampler's draws in order.
Unseeded sampling uses probability-ratio verification to preserve the target
distribution. Pair each draft with the target named in its model card; loading
or running incompatible architecture dimensions fails closed.

The fastest block depends on the text and on the Mac: predictable text such as
code or structured output keeps deep drafts, while free prose does not. Pass
`blockSizing: .adaptive` to choose each round's block from the measured round
times and acceptance, up to `blockSize`. The iterator then decodes without
drafts when drafting does not pay.

### Greedy DFlash for Qwen3.5

A single greedy `DFlash2SpeculativeTokenIterator` using Qwen3.5 and a v1
drafter verifies the proposed block one row at a time. This keeps attention
and recurrent updates at ordinary decode width, which can reduce throughput.
Sampled requests and continuous batches keep grouped verification.

To check a local installation, run
`DFlash2V1QwenParityIntegrationTests` with `MLX_TEST_QWEN35_DFLASH_V1=1`.
This requires the pinned Qwen3.5-4B BF16 target and v1 draft snapshots and
fails on any differing token across three prompts and four block sizes.

### Batched DFlash for Qwen3.5

The text backend can decode independent requests with a Qwen3.5 target and a
matching DFlash v1 drafter. Register the architecture before loading the
drafter. For Qwen3.5-4B, the trained checkpoint is
`z-lab/Qwen3.5-4B-DFlash`. The target and drafter stay resident for the life
of the batch.

```swift
await DFlash2Registration.register()
let target = try await LLMModelFactory.shared.load(from: targetDirectory, using: tokenizerLoader)
let draft = try await DFlash2DrafterModelFactory.shared.load(
    from: drafterDirectory, using: tokenizerLoader)
guard let drafter = draft.model as? any BatchedDFlashDrafterModel else {
    throw BatchedDFlashError.unsupportedDrafter
}
let batch = try BatchedDFlashTokenIterator(
    inputs: prompts, mainModel: target.model, drafter: drafter,
    parameters: GenerateParameters(maxTokens: 128, temperature: 0.8, topP: 0.9),
    blockSize: 4, eosTokenIds: eosTokenIds)
while let chunks = batch.next() {
    for chunk in chunks {
        deliver(chunk.tokens, to: chunk.id)
    }
}
batch.synchronize()
```

Use one executor to own a batch. Between calls to `next()`, admit new
requests with `insert(inputs:)` or cancel requests with `remove(_:)`.
Insertion prefills the new input synchronously. Request IDs stay stable when
another row leaves. Each request has its own random state and token limit.
One step may return several tokens per request.

Both DFlash iterators reject token log probabilities and processors that do
not opt into `supportsDraftReplay` before prefill. A processor copy may see
rejected tokens, so keep hook side effects isolated. Use ordinary decoding
for processors that must see only committed tokens.

To cache a conversation, call `snapshot(id:retainedTokens:)` with the exact
tokens retained by the caller, including the prompt. A stop partway through a
returned chunk can leave a shorter history, in which case the snapshot is
unavailable. Supply the returned prefix state alongside only the new suffix
on the next request. A snapshot belongs to the target and drafter that
created it. It contains both the target cache and projected drafter context.

## Evaluation Flow

- Load the Model
- UserInput
- LMInput
- generate()
    - NaiveStreamingDetokenizer
    - TokenIterator

## Evaluating a Model

Once a model is loaded you can evaluate a prompt or series of
messages. Minimally you need to prepare the user input:

```swift
let prompt = "Describe the image in English"
var input = UserInput(prompt: prompt, images: image.map { .url($0) })
input.processing.resize = .init(width: 256, height: 256)
```

This example shows adding some images and processing instructions -- if
model accepts text only then these parts can be omitted. The inference
calls are the same.

Assuming you are using a `ModelContainer` (an actor that holds
a `ModelContext`, which is the bundled set of types that implement a
model), the first step is to convert the `UserInput` into the
`LMInput` (LanguageModel Input):

```swift
let generateParameters: GenerateParameters
let input: UserInput

let result = try await modelContainer.perform { [input] context in
    let input = try context.processor.prepare(input: input)

```

Given that `input` we can call `generate()` to produce a stream
of tokens. In this example we use a `NaiveStreamingDetokenizer`
to assist in converting a stream of tokens into text and print it.
The stream is stopped after we hit a maximum number of tokens.
Call `finish()` on a manually managed detokenizer when generation ends to flush remaining text:

```
    var detokenizer = NaiveStreamingDetokenizer(tokenizer: context.tokenizer)
    defer {
        if let text = detokenizer.finish() {
            print(text, terminator: "")
            fflush(stdout)
        }
    }

    return try MLXLMCommon.generate(
        input: input, parameters: generateParameters, context: context
    ) { tokens in

        if let last = tokens.last {
            detokenizer.append(token: last)
        }

        if let new = detokenizer.next() {
            print(new, terminator: "")
            fflush(stdout)
        }

        if tokens.count >= maxTokens {
            return .stop
        } else {
            return .more
        }
    }
}
```

### Wired Memory (Optional)

Use the policy-based API to coordinate a single global wired limit across tasks.
`WiredMemoryManager` and `WiredMemoryTicket` are provided by MLX, while
MLXLMCommon adds LLM-oriented policies (like `WiredFixedPolicy` or capped sum).
Policy-only admission is enabled by default on unsupported backends so the same
ticket logic applies on CPU (no OS limit changes are attempted).

```swift
let policy = WiredSumPolicy()
let ticket = policy.ticket(size: estimatedBytes)

let stream = try MLXLMCommon.generate(
    input: input,
    parameters: generateParameters,
    context: context,
    wiredMemoryTicket: ticket
)
```

Policies are pure and compute a single limit for all active tickets. Built-in
policies include `WiredSumPolicy`, `WiredMaxPolicy`, and `WiredFixedPolicy`.
Use `WiredMemoryTicket.withWiredLimit` for cancellation-safe start/end pairing.

Policies can also gate concurrency by implementing `canAdmit`. When admission is
denied, `start()` suspends until capacity is available. For debugging, the
`WiredMemoryManager.events()` stream emits changes in DEBUG builds and is a no-op
in release builds.

If you want to account for long-lived model weights without keeping the wired
limit elevated while idle, create tickets with `kind: .reservation` so they
participate in admission and limit calculation only when active tickets exist.
