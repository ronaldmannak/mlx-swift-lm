"""Validate and compare matched ordinary, fast-15 and exact-7 live generation traces."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from report import checked, first_answer, write_csv

WIDTH = {"ordinary": 0, "fast": 15, "exact": 7}
COUNTS = ("rounds", "proposed", "accepted", "rejected", "tails")


def ratio(a, b):
    return a / b if b else None


def med(group, key):
    values = [r[key] for r in group if r[key] is not None]
    return median(values) if values else None


def check_run(job, mode, run):
    ids, times, total = run["ids"], run["arrivals"], run["totalMS"]
    where = f'{job["name"]} {mode}'
    eos = job["eos"]
    checked(0 < len(ids) <= job["limit"] and eos not in ids[:-1]
            and (len(ids) == job["limit"] or ids[-1] == eos), f"Bad stop in {where}")
    checked(len(times) == len(ids) and math.isfinite(total) and total > 0
            and all(0 <= a <= b <= total for a, b in zip(times, times[1:] + [total])),
            f"Invalid arrivals in {where}")
    checked(all(type(run[k]) is int and run[k] >= 0 for k in COUNTS), f"Bad counts in {where}")
    rounds, proposed, accepted, rejected, tails = (run[k] for k in COUNTS)
    if mode == "ordinary":
        checked(not any(run[k] for k in COUNTS), "Unexpected ordinary draft counts")
        return
    width = WIDTH[mode]
    emitted = len(ids) - 1 - tails
    discarded = rounds + proposed - emitted
    # An accepted EOS ends the last block without a target bonus token.
    no_bonus = rounds + accepted - emitted
    checked(rounds <= proposed <= width * rounds and accepted <= proposed
            and rejected <= rounds and rejected <= discarded <= rejected * width
            and (no_bonus == 0 or (no_bonus == 1 and ids[-1] == eos and accepted and not tails)),
            f"Invalid round accounting in {where}")


def rows(sample, tokenizer):
    job, modes, order = sample["job"], sample["modes"], sample["order"]
    checked(sorted(order) == sorted(WIDTH) == sorted(modes), "Incomplete mode comparison")
    base = modes["ordinary"]
    reference = base["ids"]
    for mode in order:
        run = modes[mode]
        check_run(job, mode, run)
        ids, times, total = run["ids"], run["arrivals"], run["totalMS"]
        index = next((i for i, (x, y) in enumerate(zip(reference, ids)) if x != y), None)
        if index is None and len(ids) != len(reference):
            index = min(len(ids), len(reference))
        checked(mode != "exact" or index is None,
                f'Exact output changed for {job["name"]} in trial {sample["trial"]} at {index}')

        def context(tokens):
            if index is not None:
                return tokenizer.decode(tokens[max(0, index-8):index+9], skip_special_tokens=False)

        answer = first_answer(job, ids, tokenizer)
        elapsed = total - times[0]
        yield dict(trial=sample["trial"], name=job["name"], mode=mode, width=WIDTH[mode],
                   position=order.index(mode)+1, prompt=len(job["prompt"]), output=len(ids),
                   stop="eos" if ids[-1] == job["eos"] else "limit",
                   total_ms=total, first_ms=times[0], last_ms=times[-1], decode_ms=elapsed,
                   delta_ms=times[0]-base["arrivals"][0],
                   answer_ms=times[answer] if answer is not None else None,
                   speed=base["totalMS"]/total, vs_exact=modes["exact"]["totalMS"]/total,
                   end_to_end_tps=1000*len(ids)/total, decode_tps=ratio(1000*(len(ids)-1), elapsed),
                   peak_bytes=run["peakBytes"], **{k: run[k] for k in COUNTS},
                   per_round=ratio(len(ids)-1-run["tails"], run["rounds"]),
                   acceptance=ratio(run["accepted"], run["proposed"]),
                   first_mismatch=index, ordinary_context=context(reference), mode_context=context(ids))


def collect(samples, tokenizer):
    data, controls, seen = [], {}, set()
    for sample in samples:
        name, trial = sample["job"]["name"], sample["trial"]
        checked((name, trial) not in seen, f"Duplicate {name} trial {trial}")
        seen.add((name, trial))
        data.extend(rows(sample, tokenizer))
        control = (sample["job"], sample["modes"]["ordinary"]["ids"])
        checked(controls.setdefault(name, control) == control, f"Control changed for {name}")
    checked(seen and len(seen) == len(controls)*len({t for _, t in seen}), "Incomplete sweep")
    return data


def summarize(data):
    by_prompt, by_trial = defaultdict(list), defaultdict(list)
    for row in data:
        by_prompt[row["name"], row["mode"]].append(row)
        by_trial[row["trial"], row["mode"]].append(row)
    workloads, trials = [], []
    metrics = ("total_ms", "output", "first_ms", "delta_ms", "answer_ms", "last_ms", "decode_ms",
               "speed", "vs_exact", "end_to_end_tps", "decode_tps", *COUNTS, "per_round", "acceptance")
    for (name, mode), group in sorted(by_prompt.items()):
        workloads.append(dict(name=name, mode=mode, width=WIDTH[mode], trials=len(group),
                              prompt=group[0]["prompt"], **{k: med(group, k) for k in metrics},
                              visible=sum(r["answer_ms"] is not None for r in group),
                              eos=sum(r["stop"] == "eos" for r in group),
                              peak_bytes=max(r["peak_bytes"] for r in group),
                              first_mismatches=sorted({r["first_mismatch"] for r in group
                                                       if r["first_mismatch"] is not None})))

    def elapsed(t, mode):
        return sum(r["total_ms"] for r in by_trial[t, mode])

    for (t, mode), group in sorted(by_trial.items()):
        totals = {k: sum(r[k] for r in group) for k in ("output", "decode_ms", *COUNTS)}
        total = elapsed(t, mode)
        decoded = totals["output"] - len(group)
        trials.append(dict(trial=t, mode=mode, **totals, total_ms=total,
                           speed=elapsed(t, "ordinary")/total, vs_exact=elapsed(t, "exact")/total,
                           end_to_end_tps=1000*totals["output"]/total,
                           decode_tps=ratio(1000*decoded, totals["decode_ms"]),
                           per_round=ratio(decoded-totals["tails"], totals["rounds"]),
                           acceptance=ratio(totals["accepted"], totals["proposed"]),
                           changed=sum(r["first_mismatch"] is not None for r in group)))

    summary = dict(trials=len(trials)//len(WIDTH), prompts=len(workloads)//len(WIDTH), modes={})
    for mode in WIDTH:
        runs = [r for r in trials if r["mode"] == mode]
        jobs = [r for r in workloads if r["mode"] == mode]
        summary["modes"][mode] = dict(
            width=WIDTH[mode], aggregate_speed=med(runs, "speed"),
            trial_speeds=[r["speed"] for r in runs],
            **{k: med(jobs, k) for k in ("speed", "first_ms", "delta_ms")},
            **{k: med(runs, k) for k in ("total_ms", "output", "end_to_end_tps", "decode_tps",
                                        "acceptance", "per_round", *COUNTS)},
            peak_bytes=max(r["peak_bytes"] for r in jobs),
            changed_runs=sum(r["changed"] for r in runs))
        if mode == "fast":
            summary["fast_vs_exact"] = dict(
                aggregate_speed=med(runs, "vs_exact"), speed=med(jobs, "vs_exact"),
                trial_speeds=[r["vs_exact"] for r in runs])
    return workloads, trials, summary


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.target / "tokenizer.json"))
    samples = (json.loads(line) for path in args.traces for line in path.read_text().splitlines())
    data = collect(samples, tokenizer)
    workloads, trials, summary = summarize(data)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "live-samples.csv", data)
    write_csv(args.output / "live-workloads.csv", workloads)
    write_csv(args.output / "live-trials.csv", trials)
    (args.output / "live-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for mode, result in [*summary["modes"].items(), ("fast vs exact", summary["fast_vs_exact"])]:
        print(f'{mode:14} total {result["aggregate_speed"]:.3f}x   median prompt {result["speed"]:.3f}x')


if __name__ == "__main__":
    main()
