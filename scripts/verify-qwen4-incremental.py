"""Verify Qwen4PrefixBench sequential conversation logs and summarize paired trials."""

import argparse
import hashlib
import json
import math
import re
import statistics
import struct
from pathlib import Path


MODES = ("root", "incremental")
TIMINGS = ("prefill_s", "first_s", "elapsed_s")
PREFIXES = (32768, 131072, 524288, 1000000)


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def block(turn, reply):
    start = reply + [248046, 198, 248045, 846, 198]
    end = [3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068, 248069]
    content = [(i * 1877 + turn * 512 + 317) % 100000 for i in range(512 - len(start + end))]
    return start + content + end


def parse(lines):
    records = []
    markers = []
    for line in lines:
        if line.startswith("QWEN4_CACHE_NAX "):
            markers.append(tuple(map(int, line.split()[1:])))
        elif line.startswith("Projected "):
            # A separate untimed pass precedes the pair.
            markers = []
        elif line.startswith("{"):
            records.append((json.loads(line), markers))
            markers = []
        elif "Benchmark failed:" in line or line.startswith("Usage: Qwen4PrefixBench"):
            raise ValueError(line.strip())
    if markers:
        raise ValueError("unfinished NAX trial")
    return records


def check(records, prefix, rounds, nax=False):
    if rounds < 1 or len(records) != (rounds * 16 + 2) * 2:
        raise ValueError(f"{prefix} expected {rounds} complete rounds plus two warmup pairs")
    reference = {}
    it = iter(records)
    nax = nax or any(markers for _, markers in records)
    for run in range(-1, rounds):
        history = []
        reply = []
        for turn in range(1, 3 if run == -1 else 17):
            history.extend(block(turn, reply))
            order = MODES[::-1] if run >= 0 and (turn + run) % 2 == 0 else MODES
            pair = []
            actual = []
            expected = []
            for mode in order:
                case = f"{prefix} round {run}, turn {turn}, {mode}"
                row, markers = next(it)
                actual.extend(markers)
                tail = history if mode == "root" else history[-1024:]
                count = len(tail)
                hit = prefix + len(history) - count
                capture = prefix + len(history) - 512 if mode == "incremental" and turn > 1 else 0
                ends = [512] if count == 512 else list(range(512, count, 512)) + [count - 1, count]
                metadata = dict(prefix=prefix, round=run, turn=turn, mode=mode, suffix=len(history),
                                cached=hit, prefilled=count, captured=capture, progress=ends,
                                input_sha256=digest(tail), suffix_sha256=digest(history),
                                logit_dtype="bfloat16", logit_rows=49, vocabulary=248320,
                                identical_ids=True, identical_logits=True)
                for key, value in metadata.items():
                    if type(row[key]) is not type(value) or row[key] != value:
                        raise ValueError(f"{case} {key} expected {value}, got {row[key]}")
                if (len(row["ids"]) != 48 or any(type(t) is not int or not 0 <= t < 248320 for t in row["ids"])
                        or not re.fullmatch(r"[0-9a-f]{64}", row["logits_sha256"])):
                    raise ValueError(f"{case} invalid outputs")
                if not (0 < row["prefill_s"] <= row["first_s"] < row["elapsed_s"] < math.inf
                        and 0 < row["active_bytes"] <= row["peak_bytes"] < math.inf):
                    raise ValueError(f"{case} invalid timing or memory")
                fingerprint = (row["ids"], row["logits_sha256"])
                if fingerprint != reference.setdefault(turn, fingerprint):
                    raise ValueError(f"{case} token or sampler digest drift")
                pair.append(row)
                start = 0
                for end in ends:
                    if end - start >= 32:
                        expected.extend([(prefix // 4, (hit - prefix + end) // 4, end - start)] * 10)
                    start = end
            # Markers precede both JSON rows. The physical split can lag the logical hit.
            if nax and actual != expected:
                raise ValueError(f"{case} incorrect NAX dispatches for the pair")
            reply = pair[0]["ids"]


def summarize(records, prefix, rounds):
    rows = [r for r, _ in records if r["round"] >= 0]
    result = dict(prefix=prefix, rounds=rounds, pairs=len(rows) // 2,
                  nax_calls=sum(len(m) for r, m in records if r["round"] >= 0),
                  ids_compared=len(rows) // 2 * 48, sampler_rows_compared=len(rows) // 2 * 49,
                  logits_compared=len(rows) // 2 * 49 * 248320)

    def aggregate(group):
        return dict(**{k: sum(r[k] for r in group) for k in (*TIMINGS, "cached", "prefilled")},
                    peak_bytes=max(r["peak_bytes"] for r in group),
                    peak_extra_bytes=max(r["peak_bytes"] - r["active_bytes"] for r in group))

    def median(group):
        return {key: statistics.median(r[key] for r in group) for key in group[0]}

    for mode in MODES:
        trials = [r for r in rows if r["mode"] == mode]
        totals = [aggregate([r for r in trials if r["round"] == i]) for i in range(rounds)]
        turns = [median([aggregate([r]) for r in trials if r["turn"] == t]) for t in range(1, 17)]
        result[mode] = dict(totals=totals, median=median(totals), per_turn=turns)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, help="one log or a directory with <prefix>.log per context")
    cli.add_argument("--rounds", type=int, required=True, help="number of measured conversations per mode")
    cli.add_argument("--nax", action="store_true", help="require split NAX markers in both modes")
    cli.add_argument("--compare", type=Path, help="require identical inputs, output IDs and logit digests")
    cli.add_argument("--project", action="store_true", help="require full-vocabulary input checks")
    cli.add_argument("--json", type=Path, help="write verified observations, timings and summaries")
    args = cli.parse_args()
    logs = ([(n, args.path / f"{n}.log") for n in PREFIXES] if args.path.is_dir()
            else [(None, args.path)])
    reference = {}
    if args.compare:
        for sample in json.loads(args.compare.read_text()):
            reference[sample["summary"]["prefix"]] = sample["outputs"]
    saved = []
    for prefix, path in logs:
        lines = path.read_text().splitlines()
        records = parse(lines)
        if not records:
            raise ValueError(f"no observations in {path}")
        prefix = prefix or records[0][0]["prefix"]
        check(records, prefix, args.rounds, args.nax)
        out = summarize(records, prefix, args.rounds)
        if args.project:
            projected = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("Projected ")]
            expected = [(t, (512 if t == 1 else 1024) * 248320) for t in range(1, 17)]
            if projected != expected:
                raise ValueError(f"{path} incomplete input projection")
            out["input_logits_compared"] = sum(n for _, n in projected)
        outputs = [{k: r[k] for k in ("turn", "suffix_sha256", "ids", "logits_sha256")}
                   for r, _ in records if r["round"] == 0 and r["mode"] == "root"]
        if args.compare and outputs != reference.get(prefix):
            raise ValueError(f"{path} different input, tokens or logits from saved run")
        print(f"{prefix}: {out['pairs']} pairs, {out['ids_compared']} IDs, "
              f"{out['sampler_rows_compared']} rows, {out['logits_compared']} logits matched")
        for name, a, b in (("16 turns", *(out[m]["median"] for m in MODES)),
                           ("turn 16", *(out[m]["per_turn"][-1] for m in MODES))):
            print(f"  {name}: {a['prefilled']:.0f} -> {b['prefilled']:.0f} prefilled, "
                  f"{a['cached']:.0f} -> {b['cached']:.0f} cached")
            for key in TIMINGS:
                print(f"    {key}: {a[key]:.4f} -> {b[key]:.4f} ({a[key] / b[key]:.2f}x)")
            print(f"    peak GiB: {a['peak_bytes']/2**30:.3f} -> {b['peak_bytes']/2**30:.3f}")
        saved.append(dict(summary=out, outputs=outputs))
    if args.json:
        args.json.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
