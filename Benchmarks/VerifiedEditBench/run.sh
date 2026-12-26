#!/bin/bash
# Runs VerifiedEditBench for each model in turn and prints each model's table when it ends.
# The log has the system load (1, 5 and 15 minutes) before each run.
#
# run.sh BENCH PYTHON REWRITE.txt OPENCODE.json OUT_DIR REPEATS FAMILY=MODEL[=DRAFT] ...
#
# Set QUIET to a file that must not exist: the script stops before the next model when it does.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bench=$1 python=$2 rewrite=$3 opencode=$4 out=$5 repeats=$6
shift 6
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1

summarize() {
"$python" - "$1" <<'PY'
import json, statistics, sys
for path in sys.argv[1:]:
    r = json.load(open(path))
    print(f"\n{path.split('/')[-1]}: target {r['targetSeconds']:.1f} s {r['targetBytes']/2**30:.2f} GiB, "
          f"draft {r['draftSeconds']:.2f} s {r['draftBytes']/2**30:.2f} GiB")
    print("turn         mode              prompt  reply  total s  after first  peak GiB  accepted  copied  tokens")
    keys = list(dict.fromkeys((x["turn"], x["mode"]) for x in r["runs"]))
    for turn, mode in sorted(keys, key=lambda k: [x[0] for x in keys].index(k[0])):
        runs = [x for x in r["runs"] if (x["turn"], x["mode"]) == (turn, mode)]
        base = next(x for x in r["runs"] if (x["turn"], x["mode"]) == (turn, "ordinary"))["ids"]
        def mid(f):
            return statistics.median(f(x) for x in runs)
        note = "same"
        for x in runs:
            if x["ids"] != base:
                at = next((i for i, (a, b) in enumerate(zip(x["ids"], base)) if a != b),
                          min(len(x["ids"]), len(base)))
                note = f"DIFFERS at {at}"
        x = runs[0]
        print(f"{turn:<12} {mode:<17} {x['promptTokens']:>6} {len(x['ids']):>6} "
              f"{mid(lambda x: x['totalSeconds']):>8.2f} "
              f"{mid(lambda x: x['totalSeconds'] - x['firstTokenSeconds']):>12.2f} "
              f"{max(x['peakBytes'] for x in runs)/2**30:>9.2f} {x['accepted']:>4}/{x['proposed']:<4} {x['copied']:>6}  {note}")
        if turn == "rewrite" and mode in ("copy", "predictor") and not x["copied"]:
            print("  WARNING: nothing was copied, so this row says nothing about edits")
PY
}

index=0
for entry in "$@"; do
  if [ -n "${QUIET:-}" ] && [ -e "$QUIET" ]; then echo "Stopped: $QUIET exists"; exit 3; fi
  IFS='=' read -r family model draft <<<"$entry"
  index=$((index + 1))
  name="$index-$family"
  "$python" "$here/prompts.py" "$model" "$rewrite" "$opencode" "$out/$name-prompts.json"
  rm -f "$out/$name.json"
  status=0
  # The bench prints a line as each run ends, just before it starts the next one.
  {
    echo "busiest processes before loading:"
    ps -Aceo pcpu,comm -r | sed -n '2,6p'
    "$bench" "$family" "$model" "${draft:--}" "$out/$name-prompts.json" "$repeats" \
      "$out/$name.json" 2>&1 | while IFS= read -r line; do
        printf '%s\n  load before next: %s\n' "$line" "$(sysctl -n vm.loadavg)"
      done
  } | tee "$out/$name.log" || status=$?
  if [ -e "$out/$name.json" ]; then summarize "$out/$name.json" | tee "$out/$name.txt"; fi
  if [ "$status" -ne 0 ]; then echo "Stopped: $name failed ($status)"; exit "$status"; fi
done
