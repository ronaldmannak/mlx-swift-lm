"""Run isolated Qwen4ExpertBench trials serially. Without --run, only print the plan."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

BUFFER = "MLX_LM_BENCH_BUFFERS"
ROUTES = "MLX_LM_BENCH_ROUTE_IDS"
# Explicit thresholds for Max and Ultra. Keep an unmodified MLX control as well.
LIMITS = {"default": "default:default", "control": "50:50", "ops": "400:50",
          "size": "50:1048576", "both": "400:1048576"}


def arms(phase):
    return ["int32", "native"] if phase == "routes" else list(LIMITS)


def plan(phase, rounds):
    order = arms(phase)
    for i in range(rounds):
        if i and i % 2 == 0:
            order = order[1:] + order[:1]
        for arm in order if i % 2 == 0 else reversed(order):
            yield i, arm


def settings(phase, arm, head):
    env = {"QWEN4_BENCH_REPEATS": "2", "QWEN4_BENCH_NGRAM": "file",
           "QWEN4_BENCH_MLX_CACHE_MIB": "512"}
    if phase == "routes":
        env.update(QWEN4_BENCH_LOOKUP="cpu", QWEN4_BENCH_EXPERT_CACHE_MIB="8640")
        env[ROUTES] = arm
        return env, f"{ROUTES} applied {arm} on uint32"
    if phase == "verify":
        env.update(QWEN4_BENCH_MTP_HEAD=str(head), QWEN4_BENCH_DRAFT="2",
                   QWEN4_BENCH_CHAT="fixed", QWEN4_BENCH_FIXED_DRAFT="1")
    env[BUFFER] = f"{phase}:{LIMITS[arm]}"
    return env, f"{BUFFER} applied {env[BUFFER]}"


def check(records, phase, count):
    """Return exact parity keys for both requests, and timing for the warmed request."""
    if not isinstance(records, list) or len(records) != 2:
        raise ValueError("Expected a warm-up and a measured request")
    keys = []
    for i, r in enumerate(records):
        ids, times = r["tokenIDs"], r["times"]
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if (r["requestIndex"] != i or len(ids) != count or r["output"] != count
                or digest != r["tokenSHA256"] or r["step"] != 512 or r["ngram"] != "file"
                or r["mode"] != ("adaptive" if phase == "routes" else "resident")):
            raise ValueError("Unexpected run configuration or invalid token record")
        if (len(times) != count or not all(math.isfinite(t) and t >= 0 for t in times)
                or times != sorted(times) or not all(math.isfinite(r[k]) and r[k] > 0
                for k in ("decodeSeconds", "requestSeconds", "ttft", "decodeTPS"))
                or not math.isclose(r["decodeTPS"] * r["decodeSeconds"], count - 1)):
            raise ValueError("Invalid timings")
        if phase == "verify":
            if (r["depth"] != 2 or not r["fixedDraft"] or r["chat"] != "fixed"
                    or r["stoppedEarly"] or not r["rounds"]
                    or any(w != 2 or not 0 <= a <= w for _, w, a in r["rounds"])
                    or r["proposed"] != 2 * len(r["rounds"])
                    or r["accepted"] != sum(row[2] for row in r["rounds"])):
                raise ValueError("Expected fixed two-draft verification")
        elif r["depth"] or r["rounds"]:
            raise ValueError("Unexpected speculative decoding")
        stats = {}
        if phase == "routes":
            end, start = r["expertCache"], r["startStats"]
            if (r["lookup"] != "cpu" or end["slotsPerLayer"] != 128 or end["trims"]
                    or end["decodeHostReadbacks"] <= start["decodeHostReadbacks"]):
                raise ValueError("Expected 128 slots with CPU readbacks and no pressure trims")
            stats = {k: end[k] - start[k] for k in ("requests", "hits", "decodeHostReadbacks")}
        keys.append((digest, r["rounds"], stats, r["input"]))
    measured = records[1]
    intervals = sorted(b - a for a, b in zip(measured["times"], measured["times"][1:]))
    sample = {k: measured[k] for k in ("tokenSHA256", "decodeTPS", "requestSeconds", "ttft",
                                       "accepted", "proposed", "readBytes", "peakMLXBytes")}
    sample["p95ms"] = 1000 * intervals[math.ceil(.95 * len(intervals)) - 1]
    sample.update(keys[1][2])
    return keys, sample


def run(args):
    trials = list(plan(args.phase, args.rounds))
    print(f"{len(trials)} serial processes, one warm-up and one timed request each", flush=True)
    if not args.run:
        for n, arm in trials:
            print(n, arm, settings(args.phase, arm, args.head)[1])
        return
    if not (args.bench and args.model and args.prompt and args.out):
        raise ValueError("Supply --bench, --model, --prompt and a new --out directory")
    if (args.phase == "verify") != bool(args.head):
        raise ValueError("Supply --head only for verify")
    if not (args.bench.is_file() and args.prompt.is_file() and (args.model / "config.json").is_file()
            and (not args.head or (args.head / "config.json").is_file())):
        raise ValueError("Missing executable, prompt or checkpoint")
    if any(k.startswith(("QWEN4_BENCH_", "MLX_LM_BENCH_")) or k in
           ("MLX_MAX_MB_PER_BUFFER", "MLX_MAX_OPS_PER_BUFFER") for k in os.environ):
        raise ValueError("Unset inherited benchmark controls and Metal buffer overrides")
    chip = platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if args.phase != "routes" and not ("Max" in chip or "Ultra" in chip):
            raise ValueError("The 50/50 sweep targets Max and Ultra only")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    mode = "adaptive" if args.phase == "routes" else "resident"
    cmd = [str(args.bench.resolve()), str(args.model), mode, "512", str(args.tokens), str(args.prompt)]
    meta = dict(phase=args.phase, rounds=args.rounds, tokens=args.tokens, system=platform.platform(), chip=chip,
                tf32=os.environ.get("MLX_ENABLE_TF32"), command=cmd[2:5])
    for k, path in (("bench", args.bench), ("prompt", args.prompt),
                    ("config", args.model / "config.json"),
                    ("headConfig", args.head / "config.json" if args.head else None)):
        if path:
            meta[k] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out / "plan.json").write_text(json.dumps(meta, indent=2))
    oracle = None
    rates = {}
    with (args.out / "samples.jsonl").open("x") as stream:
        for n, arm in trials:
            env, marker = settings(args.phase, arm, args.head)
            print(f"Round {n + 1} {arm}", flush=True)
            result = subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, text=True)
            (args.out / f"{n}-{arm}.log").write_text(result.stderr)
            result.check_returncode()
            markers = [line for line in result.stderr.splitlines() if line.startswith("MLX_LM_BENCH_")]
            if markers != [marker]:
                raise ValueError(f"Expected exactly one activation of {marker}. Check build flags and path")
            keys, row = check(json.loads(result.stdout), args.phase, args.tokens)
            if oracle is None:
                oracle = keys
            if keys != oracle:
                raise ValueError(f"Token, verification or cache mismatch on {arm} in round {n + 1}")
            rates[n, arm] = row["decodeTPS"]
            print(json.dumps(dict(row, arm=arm, round=n), allow_nan=False), file=stream, flush=True)
    summary = {}
    for arm in arms(args.phase):
        ref = "int32" if args.phase == "routes" else ("default" if arm in ("control", "default") else "control")
        gains = [100 * (rates[n, arm] / rates[n, ref] - 1) for n in range(args.rounds)]
        summary[arm] = dict(reference=ref, medianPairedPct=median(gains),
                            wins=sum(g > 0 for g in gains), rounds=len(gains))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["routes", "solo", "verify"])
    for name in ("bench", "model", "prompt", "head", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--run", action="store_true")
    opts = parser.parse_args()
    if not 1 <= opts.rounds <= 16 or not 16 <= opts.tokens <= 4096:
        parser.error("Expected 1–16 rounds, 16–4096 tokens")
    try:
        run(opts)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
