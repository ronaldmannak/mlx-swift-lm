"""Validate greedy replay traces and write paired, equal-workload estimates."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def first_answer(job, ids, tokenizer):
    thinking = job["thinking"]
    start = 0
    opening = tokenizer.token_to_id("<think>")
    for i, token in enumerate(ids):
        if token == job["eos"]:
            break
        if token == opening or token == job["thinkEnd"]:
            thinking = token == opening
            start = i + 1
        elif not thinking and tokenizer.decode(ids[start:i+1], skip_special_tokens=False).strip():
            return i
    return None


def evaluate(ids, limit, width, rounds):
    index = 0
    hist = Counter()
    bad = []
    draft = verify = tail = 0
    emitted = attempted = tails = 0
    for r in rounds:
        proposed = r["proposed"]
        k = min(width, limit - index - 2)
        checked(index == r["anchor"] and index + 1 < len(ids), "Overlapping or extra round")
        checked(len(proposed) == k and len(r["verified"]) == k+1, "Wrong block width")
        match = 0
        for guess, actual in zip(proposed, ids[index+1:]):
            if guess != actual:
                break
            match += 1
        count = min(match+1, len(ids)-index-1)
        checked(match == r["accepted"] and count == r["emitted"], "Incorrect acceptance")
        for j in range(count):
            if r["verified"][j] != ids[index+1+j]:
                bad.append(index+1+j)
        if k:
            draft += r["draftMS"]
            verify += r["verifyMS"]
            emitted += count
            attempted += k
            hist[match] += 1
        else:
            checked(r["draftMS"] == 0, "Draft on ordinary tail")
            tail += r["verifyMS"]
            tails += 1
        index += count
    checked(index == len(ids)-1, "Missing output")
    return dict(rounds=sum(hist.values()), emitted=emitted, attempted=attempted, tails=tails,
                accepted=sum(k*v for k, v in hist.items()), histogram=dict(sorted(hist.items())),
                draft_ms=draft, verify_ms=verify, tail_ms=tail, mismatches=bad)


def rows(sample, tokenizer):
    job, c, rep = sample["job"], sample["control"], sample["replay"]
    ids = c["ids"]
    answer = first_answer(job, ids, tokenizer)
    checked(0 < len(ids) <= job["limit"] and job["eos"] not in ids[:-1] and
            (len(ids) == job["limit"] or ids[-1] == job["eos"]), "Bad stop")
    checked(len(c["arrivals"]) == len(rep["serial"]) == len(ids) == len(rep["allMatches"])+1,
            "Trace lengths disagree")
    checked(set(rep["rounds"]) == {"1", "3", "7", "15"}, "Missing width")
    serial = [i for i, (a, b) in enumerate(zip(ids, rep["serial"])) if a != b]
    step = (c["totalMS"]-c["arrivals"][0])/(len(ids)-1) if len(ids)>1 else None
    for width, rounds in rep["rounds"].items():
        metrics = evaluate(ids, job["limit"], int(width), rounds)
        block = metrics["draft_ms"] + metrics["verify_ms"]
        n = metrics["rounds"]
        cost = rep["firstMS"] + block + metrics["tail_ms"]
        yield dict(verification=sample.get("verification", "native"), bits=sample["bits"], width=int(width), name=job["name"], trial=sample["trial"],
                   prompt=len(job["prompt"]), output=len(ids), eos=ids[-1] == job["eos"],
                   ordinary_ms=c["totalMS"], first_ms=c["arrivals"][0],
                   last_ms=c["arrivals"][-1], last_speed=c["arrivals"][-1]/cost,
                   answer_ms=None if answer is None else c["arrivals"][answer],
                   decode_ms=c["totalMS"]-c["arrivals"][0], step_ms=step,
                   capture_ms=rep["firstMS"], delta_ms=rep["firstMS"]-c["arrivals"][0],
                   projected_ms=cost, speed=c["totalMS"]/cost, budget_ms=c["totalMS"]/1.30-cost,
                   per_round=metrics["emitted"]/n if n else None,
                   break_even=block/n/step if n else None,
                   serial_mismatches=serial, all_matches=dict(sorted(Counter(rep["allMatches"]).items())),
                   draft_bytes=sample["draftBytes"], target_bytes=sample["targetBytes"],
                   draft_download_bytes=677604368, load_peak=sample["loadPeakBytes"],
                   standalone_peak=sample["standalonePeakBytes"], control_peak=c["peakBytes"], replay_peak=rep["peakBytes"],
                   thermal=sample["thermal"], **metrics)


def summarize(data):
    modes = {r.get("verification", "native") for r in data}
    checked(len(modes) == 1, "Keep each verifier in a separate report")
    groups = defaultdict(lambda: defaultdict(list))
    for r in data:
        groups[r["bits"], r["width"]][r["name"]].append(r)
    for (bits, width), by_name in sorted(groups.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        trials = {tuple(sorted(r["trial"] for r in group)) for group in by_name.values()}
        checked(len(trials) == 1, "Unbalanced trials")
        repeats = next(iter(trials))
        checked(len(set(repeats)) == len(repeats), "Duplicate trial")
        values = [r for group in by_name.values() for r in group]
        def med(key):
            if any(r[key] is None for r in values):
                return None
            return median(median(r[key] for r in group) for group in by_name.values())
        def total(key):
            return sum(r[key] for r in values)
        by_trial = [median(r["speed"] for r in values if r["trial"] == t) for t in repeats]
        ratios = [sum(r["ordinary_ms"] for r in values if r["trial"] == t) /
                  sum(r["projected_ms"] for r in values if r["trial"] == t) for t in repeats]
        count = total("rounds")
        yield dict(verification=next(iter(modes)), aggregate_speed=median(ratios),
                   bits=bits, width=width, trials=len(repeats), prompts=len(by_name),
                   speed=med("speed"), last_speed=med("last_speed"),
                   min_trial=min(by_trial), max_trial=max(by_trial),
                   budget_ms=med("budget_ms"), delta_ms=med("delta_ms"),
                   emitted=total("emitted")/count if count else None,
                   accepted=total("accepted")/total("attempted") if count else None,
                   draft_ms=total("draft_ms")/count if count else None,
                   verify_ms=total("verify_ms")/count if count else None,
                   break_even=med("break_even") if all(r["rounds"] for r in values) else None,
                   mismatches=sum(len(r["mismatches"]) for r in values),
                   serial_mismatches=sum(len(r["serial_mismatches"]) for r in values),
                   distinct_bad_ids=len({(r["name"], i) for r in values for i in r["mismatches"]}),
                   peak_bytes=max(r["replay_peak"] for r in values), draft_bytes=values[0]["draft_bytes"])


def workloads(data):
    groups = defaultdict(list)
    for r in data:
        groups[r["bits"], r["width"], r["name"]].append(r)
    for (bits, width, name), group in sorted(groups.items(), key=lambda kv: (-kv[0][0], *kv[0][1:])):
        def med(key):
            return None if any(r[key] is None for r in group) else median(r[key] for r in group)
        first = group[0]
        keys = ("ordinary_ms", "first_ms", "answer_ms", "decode_ms", "step_ms", "last_ms", "last_speed",
                "capture_ms", "delta_ms", "draft_ms", "verify_ms", "tail_ms", "projected_ms",
                "speed", "budget_ms", "per_round", "break_even", "rounds", "emitted",
                "attempted", "accepted", "tails")
        yield dict(verification=first["verification"], bits=bits, width=width, name=name, prompt=first["prompt"], output=first["output"],
                   eos=first["eos"], trials=len(group), **{k: med(k) for k in keys},
                   changed_positions=sorted({i for r in group for i in r["mismatches"]}),
                   serial_changes=sorted({i for r in group for i in r["serial_mismatches"]}),
                   standalone_peak=max(r["standalone_peak"] for r in group),
                   replay_peak=max(r["replay_peak"] for r in group),
                   load_peak=max(r["load_peak"] for r in group), draft_bytes=first["draft_bytes"],
                   draft_download_bytes=first["draft_download_bytes"])


def write_csv(path, data):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        for r in data:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k,v in r.items()})


def check_audit(records):
    """A matching argmax alone can hide drift that accumulates across rounds."""
    checked(len(records) > 0, "Empty verification audit")
    for row in records:
        if row["mode"] in ("grouped", "singleQuery"):
            checked(len(row["layerMax"]) == 24 and all(v == 0 for v in row["layerMax"])
                    and row["hiddenMax"] == row["logitsMax"] == row["changedIDs"] == 0,
                    f'Drift at {row["name"]} offset {row["offset"]}, width {row["width"]}')
    checked(any(r["mode"] == "grouped" and "index" not in r for r in records),
            "Missing consecutive-block comparisons")


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--check-audit", type=Path)
    args = parser.parse_args()
    if args.check_audit:
        check_audit([json.loads(line) for line in args.check_audit.read_text().splitlines()])
    tokenizer = Tokenizer.from_file(str(args.target / "tokenizer.json"))
    data, controls = [], {}
    for path in args.traces:
        for line in path.read_text().splitlines():
            sample = json.loads(line)
            recorded = (sample["job"], sample["control"]["ids"])
            key = sample["job"]["name"]
            checked(controls.setdefault(key, recorded) == recorded, f"Control changed for {key}")
            data.extend(rows(sample, tokenizer))
    summary = list(summarize(data))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "samples.csv", data)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "workloads.csv", list(workloads(data)))
    for r in summary:
        print("{bits:2d} {width:2d}  {speed:.3f}x  {budget_ms:+.2f} ms  {distinct_bad_ids} mismatches".format(**r))


if __name__ == "__main__":
    main()
