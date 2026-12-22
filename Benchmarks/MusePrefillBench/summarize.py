"""Validate complete paired sweeps before comparing first-token times."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def check_chunks(row, n, count):
    if row["inputs"] != n or len(row["ids"]) != count:
        raise ValueError("Mismatched token counts")
    cap = row["step"]
    chunks = (n - 1 + cap - 1) // cap
    width = (n - 1 + chunks - 1) // chunks
    expected = [min(width, n - 1 - start) for start in range(0, n - 1, width)]
    if row["chunks"] != expected:
        raise ValueError("Unexpected chunk lengths")
    if row["firstTokenSeconds"] <= 0 or row["decodeSeconds"] <= 0:
        raise ValueError("Nonpositive timing")


def summarize(rows, runs):
    groups = defaultdict(dict)
    for row in rows:
        # The first sweep recorded its unset baseline as zero.
        if row["step"] == 0:
            row["step"] = 512
        mode = (row["step"], row.get("nativeWindow", False))
        key = row["repetition"], mode
        group = groups[row["prompt"]]
        if key in group:
            raise ValueError(f"Duplicate {key} for {row['prompt']}")
        group[key] = row
    if not groups:
        raise ValueError("No records")

    for prompt, group in groups.items():
        window = any(native for _, (_, native) in group)
        modes = ([(2048, False), (2048, True), (4096, False), (4096, True)]
                 if window else [(cap, False) for cap in (512, 1024, 2048, 4096)])
        if runs < 1 or set(group) != {(r, m) for r in range(runs + 1) for m in modes}:
            raise ValueError(f"Incomplete sweep for {prompt}")
        first = group[0, modes[0]]
        n, count = first["inputs"], len(first["ids"])
        for row in group.values():
            check_chunks(row, n, count)
            if row.get("nativeWindow") and n - 1 > 2048 and not row.get("windowCalls"):
                raise ValueError("Missing native window calls")
        for r in range(runs + 1):
            if sorted(group[r, m]["position"] for m in modes) != [0, 1, 2, 3]:
                raise ValueError("Incomplete order")
        print(f"\n{prompt}  inputs={n}  outputs={count}  repeats={runs}")
        print("cap   path     chunks  TTFT ms   min..max ms      delta   in/s   out/s  "
              "peak GiB  matched  first mismatch")
        for mode in modes:
            step, native = mode
            reference = (step if window else 512, False)
            timed = [group[r, mode] for r in range(1, runs + 1)]
            times = [row["firstTokenSeconds"] for row in timed]
            elapsed = median(times)
            baseline = median(group[r, reference]["firstTokenSeconds"] for r in range(1, runs + 1))
            delta = 100 * (elapsed / baseline - 1)
            decode = median((count - 1) / row["decodeSeconds"] for row in timed)
            peak = max(row["peakBytes"] for row in timed) / 2**30
            ids = group[0, reference]["ids"]
            differences = [i for row in timed for i, pair in enumerate(zip(ids, row["ids"]))
                           if pair[0] != pair[1]]
            matched = sum(row["ids"] == ids for row in timed)
            path = "window" if native else "stock"
            print(f"{step:>4}  {path:7} {len(timed[0]['chunks']):6} {1000*elapsed:9.1f} "
                  f"{min(times)*1000:7.1f}..{max(times)*1000:7.1f} {delta:+6.2f}% "
                  f"{n/elapsed:7.1f} {decode:7.2f} {peak:9.3f}  "
                  f"{matched:3}/{runs}    {min(differences, default='-')}")
        print("Thermal states", sorted({v for row in group.values()
                                         for v in (row["thermalBefore"], row["thermalAfter"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repeats", type=int)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    records = (json.loads(line) for path in args.files for line in path.read_text().splitlines())
    summarize(records, args.repeats)
