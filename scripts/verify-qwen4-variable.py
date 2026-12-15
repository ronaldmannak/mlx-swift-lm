"""Verify variable-length Qwen4PrefixBench conversations and summarize paired trials."""

import argparse
import hashlib
import json
import math
import re
import statistics
import struct
from pathlib import Path


ADDITIONS = "112,144,128,384,192,320,256,512,128,384,256,768,448,576,896,128"
MODES = ("root", "incremental")
TIMINGS = ("prefill_s", "first_s", "elapsed_s")
PREFIXES = (32768, 131072, 524288, 1000000)
VOCABULARY = 248320


def additions(value):
    sizes = [int(n) for n in value.split(",")]
    if len(sizes) != 16 or any(not 67 <= n <= 8192 for n in sizes):
        raise argparse.ArgumentTypeError("expected 16 additions of 67 to 8192 tokens")
    return sizes


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def block(turn, reply, size):
    start = reply + [248046, 198, 248045, 846, 198]
    end = [3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068, 248069]
    content = [(i * 1877 + turn * 512 + 317) % 100000 for i in range(size - len(start + end))]
    return start + content + end


def schedule(sizes):
    # Widths describe the complete suffix after the original root. A resumed
    # request must keep these boundaries even when its remainder fits in one step.
    saved = {}
    total = 0
    for size in sizes:
        total += size
        if total <= 512:
            width = total
            ends = [total]
            boundary = total if total > 256 else 0
        else:
            chunks = (total - 1 + 511) // 512
            width = (total - 1 + chunks - 1) // chunks
            ends = list(range(width, total - 1, width)) + [total - 1, total]
            boundary = (total - 1) // width * width
        hit = saved.get(width, 0)
        capture = 0
        if boundary > hit:
            capture = boundary
            saved.pop(width, None)
            saved[width] = boundary
            if len(saved) > 4:
                del saved[next(iter(saved))]
        yield width, ends, hit, capture


def parse(lines):
    records = []
    projected = []
    for line in lines:
        if line.startswith("Projected "):
            projected.append((len(records), *map(int, line.split()[1:])))
        elif line.startswith("{"):
            records.append(json.loads(line))
        elif "Benchmark failed:" in line or line.startswith("Usage: Qwen4PrefixBench"):
            raise ValueError(line.strip())
    return records, projected


def check(records, prefix, rounds, sizes, projected, project):
    if rounds < 1 or len(records) != (rounds * 16 + 2) * 2:
        raise ValueError(f"{prefix} expected {rounds} complete rounds plus two warmup pairs")
    if type(prefix) is not int or prefix <= 0 or prefix + sum(sizes) + 48 > 1048576:
        raise ValueError(f"invalid context length for prefix {prefix}")
    reference = {}
    projections = []
    it = iter(records)
    for run in range(-1, rounds):
        history = []
        reply = []
        for turn, (width, ends, hit, capture) in enumerate(schedule(sizes), 1):
            if run == -1 and turn > 2:
                break
            size = sizes[turn - 1]
            history.extend(block(turn, reply, size))
            if run == 0:
                projections.append((4 + 2 * (turn - 1), turn, (len(history) - hit) * VOCABULARY))
            order = MODES[::-1] if run >= 0 and (turn + run) % 2 == 0 else MODES
            for mode in order:
                row = next(it)
                case = f"{prefix} round {run}, turn {turn}, {mode}"
                skip = hit if mode == "incremental" else 0
                tail = history[skip:]
                progress = [end - skip for end in ends if end > skip]
                captured = prefix + capture if mode == "incremental" and capture else 0
                metadata = dict(prefix=prefix, round=run, turn=turn, mode=mode, suffix=len(history),
                                addition=size, width=width, cached=prefix + skip, prefilled=len(tail),
                                captured=captured, progress=progress, input_sha256=digest(tail),
                                suffix_sha256=digest(history), logit_dtype="bfloat16", logit_rows=49,
                                vocabulary=VOCABULARY, identical_ids=True, identical_logits=True)
                for key, value in metadata.items():
                    if type(row.get(key)) is not type(value) or row[key] != value:
                        raise ValueError(f"{case} {key} expected {value}, got {row.get(key)}")
                if (any(type(n) is not int for n in row["progress"])
                        or not isinstance(row["ids"], list) or len(row["ids"]) != 48
                        or any(type(t) is not int or not 0 <= t < VOCABULARY for t in row["ids"])
                        or not re.fullmatch(r"[0-9a-f]{64}", row["logits_sha256"])):
                    raise ValueError(f"{case} invalid outputs")
                if not (0 < row["prefill_s"] <= row["first_s"] < row["elapsed_s"] < math.inf
                        and 0 < row["active_bytes"] <= row["peak_bytes"] < math.inf):
                    raise ValueError(f"{case} invalid timing or memory")
                fingerprint = (row["ids"], row["logits_sha256"])
                if fingerprint != reference.setdefault(turn, fingerprint):
                    raise ValueError(f"{case} token or sampler digest drift")
            reply = reference[turn][0]
    if (project or projected) and projections != projected:
        raise ValueError(f"{prefix} incomplete or misplaced input projection")


def summarize(records, prefix, rounds, sizes, projected):
    rows = [r for r in records if r["round"] >= 0]
    pairs = len(rows) // 2
    result = dict(prefix=prefix, rounds=rounds, additions=sizes, pairs=pairs,
                  ids_compared=pairs * 48, sampler_rows_compared=pairs * 49,
                  logits_compared=pairs * 49 * VOCABULARY)
    if projected:
        result["input_logits_compared"] = sum(count for _, _, count in projected)
        result["input_positions_compared"] = result["input_logits_compared"] // VOCABULARY

    def aggregate(group):
        return dict(**{k: sum(r[k] for r in group) for k in (*TIMINGS, "cached", "prefilled")},
                    peak_bytes=max(r["peak_bytes"] for r in group),
                    peak_extra_bytes=max(r["peak_bytes"] - r["active_bytes"] for r in group))

    def median(group):
        return {key: statistics.median(r[key] for r in group) for key in group[0]}

    for mode in MODES:
        trials = [r for r in rows if r["mode"] == mode]
        totals = [aggregate([r for r in trials if r["round"] == i]) for i in range(rounds)]
        turns = []
        for turn in range(1, 17):
            group = [r for r in trials if r["turn"] == turn]
            stats = median([aggregate([r]) for r in group])
            stats.update({k: group[0][k] for k in ("turn", "addition", "suffix", "width", "captured", "progress")})
            turns.append(stats)
        result[mode] = dict(totals=totals, median=median(totals), per_turn=turns)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, help="one log or a directory with <prefix>.log per context")
    cli.add_argument("--rounds", type=int, default=1, help="number of measured conversations per mode")
    cli.add_argument("--additions", type=additions, default=ADDITIONS, help="16 comma-separated token counts")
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
        records, projected = parse(path.read_text().splitlines())
        if not records:
            raise ValueError(f"no observations in {path}")
        prefix = prefix or records[0]["prefix"]
        check(records, prefix, args.rounds, args.additions, projected, args.project)
        out = summarize(records, prefix, args.rounds, args.additions, projected)
        outputs = [{k: r[k] for k in ("turn", "suffix_sha256", "ids", "logits_sha256")}
                   for r in records if r["round"] == 0 and r["mode"] == "root"]
        if args.compare and outputs != reference.get(prefix):
            raise ValueError(f"{path} different input, tokens or logits from saved run")
        print(f"{prefix}: {out['pairs']} pairs, {out['ids_compared']} IDs, "
              f"{out['sampler_rows_compared']} rows, {out['logits_compared']} logits matched")
        if projected:
            print(f"  {out['input_positions_compared']} input positions, {out['input_logits_compared']} logits matched")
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
