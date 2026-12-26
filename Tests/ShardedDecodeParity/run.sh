#!/bin/sh
# PicoMLX fork only. Runs two ranks of ShardedDecodeParity over MLX's ring backend on this
# Mac and checks Qwen 3.5 and batched DeepSeek V4.1 in float and 4-bit. DeepSeek
# also loads a synthetic checkpoint with 4-bit routed experts and 8-bit projections,
# plus an oMLX 1214 checkpoint with stacked MXFP4 experts and MXFP8 linears.
# The image case sends encoded features from a vision host to a text-only member. Muse-Glimmer
# sends an image and a clip. LFM3 checks gated attention, recurrent state and mixed 4/8-bit weights.
# Ripple loads float, 4-bit and 8-bit checkpoints and decodes unequal prompt lengths.
# Each rank must decode like the whole model and hold half the gate projection rows.
#
# Pass a local Muse-Glimmer 1.5 or Qwen4-35B-A3B-4bit checkpoint to exercise the factory's sharded loader
# with an image and a clip.
# Usage: sh Tests/ShardedDecodeParity/run.sh <path to the built ShardedDecodeParity> [checkpoint]
set -eu

runner="$1"
checkpoint="${2:-}"
work="$(mktemp -d)"
export MLX_TEST_CHECKPOINT_DIR="$work"
export LLVM_PROFILE_FILE="${LLVM_PROFILE_FILE:-$work/%p.profraw}"
first=""
second=""
cleanup() {
    for pid in "$first" "$second"; do
        if [ -n "$pid" ]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

if [ -n "$checkpoint" ]; then
    mode=--qwen4-checkpoint
    if grep -Eq '"model_type"[[:space:]]*:[[:space:]]*"muse_glimmer"' "$checkpoint/config.json"; then
        mode=--muse-checkpoint
    fi
    (unset MLX_RANK; "$runner" "$mode" "$checkpoint") > "$work/solo.json"
fi

ports="$(python3 -I -c 'import socket
s = [socket.socket() for _ in range(2)]
for x in s: x.bind(("127.0.0.1", 0))
print(" ".join(str(x.getsockname()[1]) for x in s))')"
set -- $ports
printf '[["127.0.0.1:%s"], ["127.0.0.1:%s"]]' "$1" "$2" > "$work/hosts.json"

set --
if [ -n "$checkpoint" ]; then set -- "$mode" "$checkpoint"; fi
MLX_RANK=0 MLX_HOSTFILE="$work/hosts.json" "$runner" "$@" > "$work/rank0.json" &
first=$!
MLX_RANK=1 MLX_HOSTFILE="$work/hosts.json" "$runner" "$@" > "$work/rank1.json" &
second=$!
wait "$first"
first=""
wait "$second"
second=""

if [ -n "$checkpoint" ]; then
    python3 -I - "$work/solo.json" "$work/rank0.json" "$work/rank1.json" <<'PYQWEN'
import json, sys

solo, *ranks = [json.load(open(path)) for path in sys.argv[1:]]
muse = "gateRows" in solo
width = "gateRows" if muse else "expertWidth"
def difference(a, b):
    assert len(a) == len(b) > 0, (len(a), len(b))
    return max(abs(x - y) for x, y in zip(a, b))

logits, swapped = solo.pop("mediaLogits"), solo.pop("swappedLogits")
# How far the logits move when the clip's two frames change places.
solo["swappedDifference"] = difference(swapped, logits)
solo["largestLogit"] = max(map(abs, logits))
for rank in ranks:
    rank["mediaDifference"] = difference(rank.pop("mediaLogits"), logits)
print(json.dumps({"solo": solo, "ranks": ranks}, indent=2))
assert solo["size"] == 1 and len(solo["mediaTokens"]) == 8, solo
assert muse or (len(solo["tokens"]) > 1 and solo["endedOnEOS"]), solo
for i, rank in enumerate(ranks):
    assert (rank["rank"], rank["size"]) == (i, 2), rank
    assert rank[width] * 2 == solo[width], (rank, solo)
    assert rank["parameterBytes"] < solo["parameterBytes"], (rank, solo)
    assert muse or (rank["tokens"] == solo["tokens"] and rank["endedOnEOS"]), (rank, solo)
    assert rank["mediaTokens"] == solo["mediaTokens"], (rank, solo)
    # Split sums round differently, but by less than mixed-up frames would change.
    assert rank["mediaDifference"] < solo["swappedDifference"] / 2, (rank, solo)
PYQWEN
    exit 0
fi

python3 -I - "$work/rank0.json" "$work/rank1.json" <<'PY'
import json, sys

reports = [json.load(open(path)) for path in sys.argv[1:]]
expected_rows = {"dense": 64, "moe": 32, "deepseek_v41": 32, "muse_glimmer": 32, "nano": 32, "lfm3": 128, "ricursive": 128}
failures = []
for report in reports:
    assert report["size"] == 2, report
    for precision in ("float", "4-bit", "8-bit"):
        assert len(report[f"ricursive, {precision}"]["tokens"]) == 18, report
    for precision in ("float", "mixed 4/8-bit"):
        assert len(report[f"lfm3, {precision}"]["tokens"]) == 9, report
    for precision, rows in [("float", 48), ("4-bit", 64 if report["rank"] == 0 else 32)]:
        cascade = report[f"cascade, {precision}"]
        assert len(cascade["tokens"]) == 9 and cascade["gateRows"] == rows, report
    for precision in ('float', '4-bit'):
        assert len(report[f'muse_glimmer, {precision}']['tokens']) == 9, report
    for precision in ("float", "4-bit", "mixed 4/8-bit", "oMLX MXFP4/8"):
        assert len(report[f"deepseek_v41, {precision}"]["tokens"]) == 18, report
    assert len(report["deepseek_v41, image"]["tokens"]) == 2, report
    for precision in ("float", "4-bit"):
        assert len(report[f"noema, {precision}"]["tokens"]) == 18, report
    for key, result in report.items():
        if key in ("rank", "size"):
            continue
        label = f"rank {report['rank']}, {key}"
        # Float32 matmuls may run as TF32, so split sums can differ by about 1e-3.
        if result["relativeDifference"] > 5e-3:
            failures.append(f"{label}: sharded logits differ by {result['relativeDifference']}")
        if result["tokens"] != result["wholeTokens"]:
            failures.append(f"{label}: sharded tokens differ from the whole model's")
        architecture = key.split(",")[0]
        if architecture == "cascade":
            continue
        if result["gateRows"] != (64 if architecture == "noema" else expected_rows[architecture]):
            failures.append(f"{label}: holds {result['gateRows']} gate rows")
for key in reports[0]:
    if key not in ("rank", "size") and reports[0][key]["tokens"] != reports[1][key]["tokens"]:
        failures.append(f"{key}: ranks decoded different tokens")
print(json.dumps(reports, indent=1, sort_keys=True))
if failures:
    print("\n".join(failures))
    sys.exit(1)
print("Sharded decode matches the whole model on both ranks.")
PY
