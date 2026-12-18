# Qwen 4 single-stream expert benchmark

Use a local Qwen 4 MLX checkpoint with supported file-backed n-grams and a JSON array of synthetic input token IDs. Run on a Mac that fits all routed experts for the controls. This executable selects the text backbone and uses one greedy row with no MTP, vision, shared prefix or stop-token list. The batch iterator runs until the requested output count. Run each case in a new process.

```sh
xcodebuild build -scheme Qwen4ExpertBench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$BUILD" \
  -skipPackagePluginValidation
bench="$BUILD/Build/Products/Release/Qwen4ExpertBench"
"$bench" "$MODEL" resident 512 256 prompt.json
"$bench" "$MODEL" eager 512 256 prompt.json
"$bench" "$MODEL" sync 512 256 prompt.json
"$bench" "$MODEL" trace 512 256 prompt.json > trace.json
python3 tools/qwen4_expert_replay/replay.py trace.json
```

Use the same token file for all variants. Repeat with a 4096 step ceiling. Keep model and tokenizer revisions fixed and compare output hashes before timing. Different prefill boundaries can change rounding and greedy tokens. A new process can reuse the system page cache. Record storage, thermal and pressure conditions separately.

- `resident` uses the normal compiled expert path.
- `eager` bypasses the two decode traces containing the router, leaving the route IDs on device. Other kernels may still use compilation.
- `sync` additionally copies each layer's selected IDs to the host. Compare against eager to isolate that cost.
- `trace` records the IDs for replay. Tracing allocates memory and affects throughput. Keep these files local. Use only synthetic inputs, since routing can reveal information about a prompt.

Loading starts at model construction after config and n-gram preflight. Time to first token starts at insertion. Decode counts subsequent outputs through synchronization. The reported peak is MLX allocation across the process. It does not measure physical page residency.

Replay groups observed forwards by physical layer. It reports the number of distinct layer/expert pairs per prompt chunk, including the last prompt position when it runs separately. For decode it starts an empty LRU per layer and counts hits before updating that layer. All prompt forwards bypass retention. The iterator may evaluate one extra forward ahead of emitted output. Use the recorded forward count as the denominator. A view hit can still fault, and a miss can be served by the filesystem cache.

For 4-bit affine group size 64 with 40 layers of 256 experts at width 2048 and intermediate size 512, each expert uses 1.6875 MiB including scales and biases. Multiply a chunk's unique count by this size to estimate bytes touched once per selected expert. The default slot counts model approximately 0, 1, 2, 4, 5, 6, 7 and 8 GiB. Use `--slots` for other layouts. Check the replay with `python3 -B -m unittest discover -s tools/qwen4_expert_replay`.
