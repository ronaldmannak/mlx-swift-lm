"""Check the staggered schedule and summarize ordinary vs interleaved prefill."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import median

READERS = {"q4": "Qwen3.5-4B-4bit", "q9": "Qwen3.5-9B-4bit", "q27": "Qwen3.6-27B-4bit"}
MODES = ["ordinary", "resumable"]
GIB = 1 << 30


def stages():
    groups = [(q, n) for n in (8192, 32768) for q in READERS]
    for r in (1, 2):
        for i, (q, n) in enumerate(groups):
            for mode in MODES if (i + r) % 2 else MODES[::-1]:
                yield f"{q}-{n}-{mode}-{r}"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def percentile(xs, p):
    return sorted(xs)[math.ceil(p * len(xs)) - 1]


def interruptions(rows):
    # Include both boundary tokens. Ordinary admission returns one long gap,
    # while interleaving returns a series of shorter ones for that same peer.
    records = []
    for i, joining in enumerate(rows[1:], 1):
        start, first = joining["submitMS"], joining["tokenMS"][0]
        for peer in rows[0 if i < 4 else 1 : i]:
            times = peer["tokenMS"]
            before = [t for t in times if t < start]
            during = [t for t in times if start <= t <= first]
            check(
                before and during and during[-1] == first, "Peer missing at admission"
            )
            sequence = [before[-1]] + during
            gaps = [b - a for a, b in zip(sequence, sequence[1:])]
            records.append(
                dict(
                    arriving=i,
                    peer=peer["id"],
                    tokens_before_join=len(during) - 1,
                    worst_ms=max(gaps),
                    first_ms=first - start,
                )
            )
    return records


def validate(trace, name):
    q, n, mode, rep = name.split("-")
    length = int(n)
    check(
        trace["model"] == READERS[q]
        and trace["context"] == length
        and trace["interleaved"] is (mode == "resumable"),
        "Wrong reader, prompt length or mode",
    )
    check(
        trace["step"] == 512 and trace["limitBytes"] == 8 * GIB,
        "Unexpected step or cache cap",
    )
    rows, windows, wall = trace["rows"], trace["windows"], trace["wallMS"]
    budgets = (
        [352, 512, 512, 512, 192] if length == 32768 else [192, 352, 352, 352, 160]
    )
    check([r["id"] for r in rows] == list(range(5)), "Wrong reader IDs")
    check(len({r["inputHash"] for r in rows}) == 5, "Repeated input")
    expected = (
        list(range(512, length - 1, 512)) + [length - 1, length]
        if mode == "resumable"
        else []
    )
    for i, row in enumerate(rows):
        times = row["tokenMS"]
        check(
            len(times) == budgets[i] and row["progress"] == expected,
            "Wrong budget or progress",
        )
        check(
            all(
                re.fullmatch("[0-9a-f]{64}", row[k])
                for k in ("inputHash", "outputHash")
            ),
            "Bad hash",
        )
        check(
            0 <= row["submitMS"] < times[0] < times[-1] <= wall < math.inf
            and all(a < b for a, b in zip(times, times[1:])),
            "Invalid event clock",
        )
        if 0 < i < 4:
            prev = rows[i - 1]["tokenMS"]
            check(prev[7] <= row["submitMS"] < prev[8], "Wrong stagger")
    check(
        rows[0]["tokenMS"][-1] <= rows[4]["submitMS"] < rows[4]["tokenMS"][0],
        "Replacement must follow the first completion",
    )
    check(
        [w["ids"] for w in windows] == [[0, 1, 2, 3], [1, 2, 3, 4]],
        "Wrong decode groups",
    )
    for w in windows:
        lo, hi = w["startMS"], w["endMS"]
        check(0 < lo < hi <= wall, "Invalid window")
        for i in w["ids"]:
            check(
                sum(lo < t <= hi for t in rows[i]["tokenMS"]) == 64,
                "Invalid decode window",
            )
    points = [trace["warm"], *(w["memory"] for w in windows), trace["done"]]
    for m in points:
        check(
            0 < m["physical"] <= m["peakPhysical"]
            and 0 < m["active"] <= m["peakActive"]
            and m["cached"] >= 0,
            "Invalid memory reading",
        )
    check(
        all(a["peakPhysical"] <= b["peakPhysical"] for a, b in zip(points, points[1:])),
        "Peak footprint decreased",
    )
    events = interruptions(rows)
    check(
        all(r["tokens_before_join"] == len(expected) for r in events),
        "Peers did not advance at each chunk boundary",
    )
    gaps = [b - a for r in rows for a, b in zip(r["tokenMS"], r["tokenMS"][1:])]
    decode = sum(w["endMS"] - w["startMS"] for w in windows)
    return dict(
        stage=name,
        reader=q,
        context=length,
        mode=mode,
        repeat=int(rep),
        max_gap_ms=max(gaps),
        p95_gap_ms=percentile(gaps, 0.95),
        refill_gap_ms=max(r["worst_ms"] for r in events if r["arriving"] == 4),
        admission_peak_ms=median(r["worst_ms"] for r in events),
        refill_ttft_ms=events[-1]["first_ms"],
        initial_ttft_ms=rows[0]["tokenMS"][0] - rows[0]["submitMS"],
        wall_s=wall / 1000,
        output_tps=sum(budgets) * 1000 / wall,
        decode_tps=512000 / decode,
        peak_gib=trace["done"]["peakPhysical"] / GIB,
        peak_mlx_gib=trace["done"]["peakActive"] / GIB,
        final_gib=trace["done"]["physical"] / GIB,
        cached_gib=trace["done"]["cached"] / GIB,
    ), events


def write(path, items):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def score(root):
    reports, admissions, groups = [], [], {}
    for stage in stages():
        trace = json.loads((root / (stage + ".json")).read_bytes())
        report, events = validate(trace, stage)
        reports.append(report)
        admissions.extend(dict(stage=stage, **r) for r in events)
        groups.setdefault((report["reader"], report["context"]), []).append(
            (report, trace["rows"])
        )
    pairs = []
    for (q, n), runs in groups.items():
        ref = next(
            rows for r, rows in runs if r["mode"] == "ordinary" and r["repeat"] == 1
        )
        for r, rows in runs:
            check(
                [x["inputHash"] for x in rows] == [x["inputHash"] for x in ref],
                "Input changed",
            )
            r["changed_vs_first_control"] = sum(
                a["outputHash"] != b["outputHash"] for a, b in zip(rows, ref)
            )
        p = dict(reader=q, context=n)
        for key in (
            "max_gap_ms",
            "refill_gap_ms",
            "admission_peak_ms",
            "p95_gap_ms",
            "initial_ttft_ms",
            "refill_ttft_ms",
            "wall_s",
            "output_tps",
            "decode_tps",
            "peak_gib",
            "peak_mlx_gib",
        ):
            a, b = [
                median(r[key] for r, _ in runs if r["mode"] == mode) for mode in MODES
            ]
            p["ordinary_" + key], p["resumable_" + key] = a, b
            p[key + "_change_pct"] = 100 * (b / a - 1)
        pairs.append(p)
    write(root / "stages.csv", reports)
    write(root / "interruptions.csv", admissions)
    write(root / "comparison.csv", pairs)
    print(
        f"Validated {len(reports)} runs, {5*len(reports)} readers and {len(admissions)} peer arrivals"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--stages", action="store_true")
    args = parser.parse_args()
    if args.stages:
        print(*stages(), sep="\n")
    elif args.root:
        score(args.root)
    else:
        parser.error("Specify a results directory or --stages")
