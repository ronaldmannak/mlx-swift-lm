# Direct Flash expert benchmarking

The Flash oQ4e benchmark can cache MXFP4 experts and read their packed rows directly in two Metal projections. Normal streaming has an empty layer selection. This experiment does not change model downloads or enable a new default.

Build NanoExpertBench in Release. Set MODEL to the local Flash oQ4e checkpoint and PROMPTS to a JSON array of token ID arrays. Use a private scratch directory for the derived weights. The following commands use a 32 GiB expert-cache budget, greedy decoding, early routing and no drafting. Set MLX_NEMO_WIRED_MIB to 61440 only on a host with adequate memory for that reservation.

```sh
export MLX_NEMO_PACK_DIR="$(mktemp -d)"
export MLX_NEMO_PACK_FLASH=3,4,5,7,8,9,11,12,13,15,16,17
MLX_NEMO_PACK_BUILD=1 NanoExpertBench "$MODEL" "$PROMPTS" 128 1 early 32768 0
MLX_NEMO_PACK_FLASH= NanoExpertBench "$MODEL" "$PROMPTS" 128 1 early 32768 0
NanoExpertBench "$MODEL" "$PROMPTS" 128 1 early 32768 0
MLX_NEMO_DIRECT=1 NanoExpertBench "$MODEL" "$PROMPTS" 128 1 early 32768 0
```

Measure setup separately. The second invocation runs the dense control. The third restores records into the dense bank. The last invocation keeps them packed during single-position decode. Prefill still uses transient dense buffers. Missing or stale files fall back to the checkpoint. Files include checksums and source file identity. Use a trusted directory dedicated to this checkpoint and keep the original weights. Delete the derived files when finished.

The per-layer rows report layer ID, requests, misses, allocated bytes, resident expert count, direct calls, direct packed reads and payload bytes saved on those reads. Compare complete greedy token IDs, verify direct calls, and alternate the order of fresh processes on an idle machine. OS page cache state can affect load and first-token results.

## Local results

Apple M5 Max, 128 GiB, MLX Community NemoChonk Flash 422B A24B Preview oQ4e MTP revision aa3b8397, 60 GiB process memory ticket. Two runs per arm with order reversed.

| Workload | Dense | CPU restore | Direct Metal |
|---|---:|---:|---:|
| 31 input, 128 output, tok/s | 8.61 | 8.65 | 9.22 |
| 35 input, 408 output through EOS, tok/s | 9.13 | — | 10.01 |
| Story including load, seconds | 49.60 | — | 45.67 |
| Story cache misses | 24,971 | — | 22,180 |

All recorded tokens matched. The allocation remained 31.77 GiB. These twelve files added 32.01 GiB on disk. The experiment covers two prompts.
