# VerifiedEditBench

Times whole coding-agent turns on one model, with and without copying from the prompt:

- `rewrite`: return a whole file with two changes
- `scattered`: return a whole file with changes in many places
- `tool-edit`: call an edit tool after reading a file, from a captured OpenCode request
- `not-an-edit`: write new code

Every mode decodes the same prompt greedily. The report keeps the token IDs, the load time and
memory of the target and of its predictor, the peak memory, and the time to the first and the
last token. "copied" counts the accepted tokens that came from the prompt; the table warns when a
rewrite copied none. Each turn starts from an unprocessed prompt, so "after first" is what a warm prompt
would leave.

| Family | Modes |
| --- | --- |
| `qwen4` | `ordinary`, `copy` (no predictor), `predictor` when a draft directory is given |
| `inkling2` | `ordinary`, `ordinary-ordered` (the setting an edit needs), `predictor` |
| `nano` | `ordinary`, `fixed-2` (PicoCore's default), `predictor` |
| `flash` | `ordinary`, `drafting` (off by default while experts stream), `predictor` |
| `glimmer` | `ordinary`, `drafting` (PicoCore's default), `predictor` |

Build in Release, then run every model with one command:

```sh
xcodebuild build -scheme VerifiedEditBench -configuration Release \
    -destination 'platform=macOS' -skipPackagePluginValidation
run.sh BENCH PYTHON REWRITE.txt OPENCODE.json OUT_DIR REPEATS FAMILY=MODEL[=DRAFT] ...
```

`flash` streams its experts from disk with a 48 GiB cache, so it needs a 128 GB Mac.

A model that bundles its predictor takes the same directory twice. `PYTHON` needs `transformers`.
