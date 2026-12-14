# Qwen4 shared-prefix benchmark

This is a Swift implementation of the two-segment attention cache described in [MLX-Serve PR 1692](https://github.com/ddalcu/mlx-serve/pull/1692). See the [cache](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/sdk/kv/cache.zig) and [Metal decode kernel](https://github.com/ddalcu/mlx-serve/blob/20c93352b763986b8a0401b96743b9f99750e2ba/src/kernels/attention/qsa_decode_parts.metal). The Swift version gathers selected rows from a single shared prefix and a batch of private tails, then uses the existing MLX scaled dot product attention operation. The QSA indexer scores both segments before a single top-k selection. Each continuation has private recurrent state and finishes its own partial pooling block.

## Using the cache

Capture an unbatched Qwen4 text cache after the last prompt token and before generating the reply. Pass one fresh reader per request and only feed the uncached suffix.

```swift
if let prefix = Qwen4SharedPrefix(cache: cache, tokenCount: promptIDs.count) {
    for suffix in suffixes {
        iterator.insert(prompt: suffix, cache: prefix.makeCache())
    }
}
```

The caller must verify the entire token prefix, model and weights, and authorize access to that history. Keep the checkpoint and readers on the model executor. Do not rewind recurrent state to reuse a shorter match. An explicit cache export can materialize contiguous K/V. The decode path reads the split buffers directly.

Request the prompt snapshot for that row. `BatchTokenIterator.shareQwen4PromptCaches` now defaults to true. Set it to false to disable automatic promotion. The snapshot's `qwen4Prefix` is optional. Promotion requires a supported full-precision text checkpoint with at least 4,096 tokens on tensor-ops hardware or 12,288 elsewhere. Compressed KV caches and prompts with image positions are ineligible. Mixed batches use separate row reads when the prefixes differ.

In the companion PicoCore checkout, the default service configuration keeps up to one eligible shared prompt in memory. Explicit `.inMemory()` caches also allow sharing. Pass `.disabled` for no retention. The cache requires matching model registration, user and conversation scope. A successful fixed-limit cold request can publish a checkpoint when budget permits. Readers need at least one more token and pay for their own suffix, output and recurrent state. Cold requests arriving together prefill independently.

## Measurement

Measured on an Apple M5 Max with 128 GB unified memory running macOS 27.2.1 and Xcode 27.2. The fork base was `f5e2f592` with mlx-swift `7687713c`. The local Qwen4-35B-A3B-4bit checkpoint uses 4-bit affine weights with group size 64 and resident n-gram tables. Its config SHA-256 is `437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db`.

Both paths use the same release executable, model, prompt checkpoint and greedy sampler. Stock uses ordinary cache copies. Shared gives each request a reader of the same immutable checkpoint. Both include the common QSA indexer changes. The benchmark uses the iterator’s attention-dependency evaluation policy, a 256 MiB MLX allocator cache limit, a deterministic synthetic prefix in 512-token chunks, distinct 20–24 token suffixes and 48 output tokens per request. It inserts all requests together and allows the Swift iterator to admit them progressively. The measured interval covers reader creation, admission, suffix prefill, generation, removal and final synchronization. It excludes loading weights, preparing the common prefix and constructing the shared checkpoint. Some tests ran during initial prefix preparation, outside the measured interval. There is no HTTP service, multi-token prediction or request-level stop token.

Each comparison gets one warm-up pair followed by three alternating-order pairs in one process. Shared-only measurements use one warm-up followed by three runs. Throughput is the median of total output tokens divided by wall time for each round. Time to first token is the median across requests and measured rounds, including queueing from batch start. Memory is the maximum MLX allocator peak over measured rounds in GiB, including weights and the prepared checkpoint. The benchmark retains both checkpoint representations for the A/B comparison. These figures exclude other process and system memory.

Values run from stock to shared. [Raw rounds and token digests](qwen4-shared-prefix-results.json) include the warm-ups.

| Prefix | Requests | Tokens/s | Speedup | Median first token (ms) | Peak MLX (GiB) | Tokens compared |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,097 | 8 | 183.7 → 193.6 | 1.05× | 293 → 292 | 30.83 → 30.04 | 384 |
| 32,768 | 1 | 89.5 → 90.0 | 1.01× | 57 → 50 | 30.97 → 30.26 | 48 |
| 32,768 | 8 | 106.4 → 174.0 | 1.64× | 585 → 333 | 36.98 → 30.73 | 384 |
| 131,072 | 8 | 43.7 → 141.3 | 3.23× | 1,876 → 515 | 58.35 → 33.41 | 384 |
| 131,072 | 16 | 27.0 → 158.1 | 5.85× | 4,273 → 949 | 84.04 → 33.94 | 768 |
| 262,144 | 32 | 101.6 | — | 2,896 | 38.34 | — |

The 4,097-token run deliberately breaks alignment with the four-token QSA pooling blocks. The first 32K eight-request trial before batching the private tails regressed to 50.0 tokens/s, which prompted the batched gather. The table uses the optimized path. An earlier run of the ordinary 32K eight-request path before integrating split attention produced the same digest.

At 128K with 16 requests, system swap usage increased by about 1.7 GiB during the initial stock run. The lower throughput reflects the combined cost of batching, copying and memory pressure on this Mac. A larger memory budget or different admission schedule can change the ratio substantially.

The 256K × 32 run measures shared capacity and repeatability only. The ordinary path would need 160 GiB just for the repeated BF16 prefix keys and values across 10 attention layers, 2 key/value heads and 256 elements per head. This exceeds the machine's 128 GB before adding weights, indexer, recurrent state or temporary buffers. All four shared runs produced the same digest for 1,536 tokens. Stock parity was not measured at that size.

In paired runs the harness compares every token ID for every row to the first stock run, including warm-ups and repeats. The SHA-256 digest covers the ordered array of token ID arrays. These checks establish greedy parity only for the measured workloads. They do not measure downstream task accuracy or guarantee identical sampling for every input.

The [original benchmark](https://github.com/ddalcu/mlx-serve/pull/1692) used a different checkpoint, corpus, scheduler and four independent boots. Its headline one-million-token result included multi-token prediction and summed individual decode rates. Compare wall-clock throughput separately. The [follow-up experiments](qwen4-serving.md) cover larger contexts, grouped prefill, the draft head and the additional GPU paths. See the [parity follow-up](qwen4-parity.md) for the current implementation and results.

## Reproduce

Run from this fork on an Apple silicon Mac with a local Qwen4 checkpoint and the Metal toolchain. Set `MODEL` to the checkpoint directory. The larger stock comparisons require substantial headroom.

```sh
BUILD="$(mktemp -d)"
xcodebuild build -scheme Qwen4PrefixBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$BUILD" \
  -skipPackagePluginValidation -skipMacroValidation
cd "$BUILD/Build/Products/Release"
./Qwen4PrefixBench "$MODEL" 4097 8 48 3
./Qwen4PrefixBench "$MODEL" 32768 1 48 3
./Qwen4PrefixBench "$MODEL" 32768 8 48 3
./Qwen4PrefixBench "$MODEL" 131072 8 48 3
./Qwen4PrefixBench "$MODEL" 131072 16 48 3
./Qwen4PrefixBench "$MODEL" 262144 32 48 3 shared
```

The positional arguments are the model directory, prefix length, request count, output tokens per request and measured rounds. The optional final argument is `both`, `stock` or `shared`. Single-mode runs check repeatability within that mode only.
