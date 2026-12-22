"""Validate long-context schedules, compare greedy responses and grade exact JSON answers."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from long_run import STEPS, plan
from score import audit


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate key")
    return dict(items)


def grade(expected, text, complete):
    try:
        response = json.loads(text, object_pairs_hook=unique) if complete else None
    except ValueError:
        response = None
    valid = isinstance(response, dict)
    fields = {key: valid and key in response and type(response[key]) is type(value)
              and response[key] == value for key, value in expected.items()}
    exact = valid and response.keys() == expected.keys() and all(fields.values())
    return dict(parsed=valid, correct=exact, fields=fields)


def validate(row, spec):
    item, cap, rep, _ = spec
    audit(row, *spec[:2], cap == 2048, *spec[2:])
    assert row["inputHash"] == item["sha256"]
    assert row["windowCalls"] == (39 * (item["length"] // 2048 - 1) if cap == 2048 else 0)
    assert row["idleBytes"] < row["firstTokenPeakBytes"] <= row["peakBytes"]
    assert row["maxSampledFootprint"] > 0
    if rep == 0:
        assert row["generated"] == 32
    else:
        assert row["ended"] or row["generated"] == 1024
        if row["ended"]:
            assert row["answerStart"] is not None, ("Missing public header", row["prompt"])
        assert not {200007, 200022, 200023}.intersection(row["ids"]), "Check final frame"
        if row["ids"]:
            assert row["firstTokenSeconds"] <= row["firstAnswerSeconds"] <= (
                row["firstTokenSeconds"] + row["decodeSeconds"])


def summarize(rows, entries, tokenizer):
    specs = list(plan(entries))
    assert len(rows) == len(specs) == 63
    groups, answers = {}, []
    for row, spec in zip(rows, specs):
        validate(row, spec)
        item, step, rep, pos = spec
        group = groups.setdefault(row["inputs"], {})
        group[rep, step] = row
        if rep:
            text = tokenizer.decode(row["ids"], skip_special_tokens=False)
            score = grade(item["expected"], text, row["ended"])
            row["grade"] = score
            answers.append(dict(prompt=item["name"], step=step, expected=item["expected"],
                                answer=text, complete=row["ended"], **score))

    table = []
    for n, group in groups.items():
        for cap in STEPS:
            trial = [group[r, cap] for r in range(1, 7)]
            stock = [group[r, 512] for r in range(1, 7)]
            secondary = [group[r, 1024] for r in range(1, 7)]
            assert sorted(r["position"] for r in trial) == [0, 0, 1, 1, 2, 2]
            times = [r["firstTokenSeconds"] for r in trial]
            visible = [r["firstAnswerSeconds"] for r in trial if r["ids"]]
            elapsed = median(times)
            stats = dict(inputs=n, step=cap, native=cap == 2048, repeats=len(trial),
                         firstSeconds=elapsed, minSeconds=min(times), maxSeconds=max(times),
                         inputTokensPerSecond=n/elapsed, firstAnswerSeconds=median(visible) if visible else None,
                         answerCount=len(visible), complete=sum(r["ended"] for r in trial),
                         peakGiB=max(r["peakBytes"] for r in trial)/2**30,
                         prefillPeakGiB=max(r["firstTokenPeakBytes"] for r in trial)/2**30,
                         medianPrefillPeakGiB=median(r["firstTokenPeakBytes"] for r in trial)/2**30,
                         incrementalGiB=max(r["peakBytes"]-r["idleBytes"] for r in trial)/2**30,
                         sampledProcessGiB=max(r["maxSampledFootprint"] for r in trial)/2**30,
                         correct=sum(r["grade"]["correct"] for r in trial),
                         correctFields=sum(sum(r["grade"]["fields"].values()) for r in trial),
                         fullMatches=sum(a["outputHash"] == b["outputHash"] for a,b in zip(trial, stock)),
                         publicMatches=sum(a["ids"] == b["ids"] and a["ended"] and b["ended"]
                                           for a,b in zip(trial, stock)),
                         warmupMatches=group[0,cap]["outputHash"] == group[0,512]["outputHash"])
            for other, baseline in [(512, stock), (1024, secondary)]:
                ref = [r["firstTokenSeconds"] for r in baseline]
                stats[f"savedPercentVs{other}"] = 100*(1 - elapsed/median(ref))
                stats[f"winsVs{other}"] = sum(a < b for a,b in zip(times, ref))
            table.append(stats)
    return table, answers


def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "manifest", "runs"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    rows = list(map(json.loads, (args.runs / "accepted.jsonl").read_text().splitlines()))
    summary, answers = summarize(rows, json.loads(args.manifest.read_text()), tok)
    (args.runs / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")
    with (args.runs / "summary.csv").open("w") as out:
        writer = csv.DictWriter(out, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row["inputs"], row["step"], f'{row["firstSeconds"]:.3f}s',
              f'{row["peakGiB"]:.3f} GiB', row["correct"], "of 6",
              row["correctFields"], "of 24 fields")


if __name__ == "__main__":
    main()
