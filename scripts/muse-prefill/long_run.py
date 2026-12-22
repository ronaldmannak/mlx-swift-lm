"""Paired single-stream timing, memory and answer-quality runs on an idle Apple GPU."""
import argparse
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import time

import idle


STEPS = (512, 1024, 2048)
# All permutations. Each setting appears twice in each position at each length.
ORDERS = tuple(itertools.permutations(STEPS))


class Usage(ctypes.Structure):
    """rusage_info_v0 from the macOS SDK, sys/resource.h."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (key, ctypes.c_uint64) for key in ("user", "system", "idle", "interrupt", "pageins",
                                         "wired", "resident", "physical", "start", "exit")
    ]


def footprint(pid):
    info = Usage()
    proc = ctypes.CDLL(None, use_errno=True).proc_pid_rusage
    proc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(Usage)]
    proc.restype = ctypes.c_int
    if proc(pid, 0, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    if not info.physical:
        raise ValueError("No physical memory reading")
    return info.physical


def plan(manifest):
    for i, length in enumerate(sorted({m["length"] for m in manifest})):
        entries = [m for m in manifest if m["length"] == length]
        assert len(entries) == 7 and entries[0]["kind"] == "warmup"
        for rep, item in enumerate(entries):
            order = ORDERS[(rep - 1 + 2 * i) % len(ORDERS)] if rep else STEPS
            for pos, step in enumerate(order):
                yield item, step, rep, pos


def record(out, worker, item, ids, step, rep, pos, index, total):
    request = dict(prompt=item["name"], tokens=ids, step=step, nativeWindow=step == 2048,
                   repetition=rep, position=pos, count=1024 if rep else 32, scores=False,
                   stopAtEOS=bool(rep))
    while True:
        memory = []
        row, clean = idle.run(worker, request, lambda pid: memory.append(footprint(pid)))
        assert len(memory) == row["monitor"]["samples"]
        row["maxSampledFootprint"] = max(memory)
        row["inputHash"] = item["sha256"]
        row["outputHash"] = hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest()
        if rep:
            idle.public_answer(row, "chat")
        else:
            row["generated"] = len(row.pop("ids"))
        print(time.ctime(), f"{index}/{total}", item["name"], step,
              "accepted" if clean else "retry", "first", round(row["firstTokenSeconds"], 3),
              "tokens", row["generated"], "peakGiB", round(row["peakBytes"]/2**30, 3),
              "otherMs", round(row["monitor"]["other"] * 1000, 2), flush=True)
        if clean:
            idle.emit(out / "accepted.jsonl", row)
            return
        idle.emit(out / "rejected.jsonl", row)
        idle.wait_for_idle(out)


def main():
    parser = argparse.ArgumentParser()
    for key in ("binary", "model", "inputs", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    entries = json.loads((args.inputs / "manifest.json").read_text())
    jobs = list(plan(entries))
    env = dict(os.environ, LLVM_PROFILE_FILE=str(out / "%p.profraw"))
    env.pop("MUSE_PREFILL_SCORES", None)
    idle.wait_for_idle(out)
    with subprocess.Popen([args.binary, "--worker", args.model], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, env=env) as worker:
        if worker.stdout.readline().strip() != "ready":
            raise RuntimeError("Failed to load Muse")
        print("After load, worker physical footprint", footprint(worker.pid), "bytes", flush=True)
        idle.wait_for_idle(out)
        for index, (item, step, rep, pos) in enumerate(jobs, 1):
            data = (args.inputs / item["name"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
            ids = json.loads(data)
            assert len(ids) == item["length"]
            record(out, worker, item, ids, step, rep, pos, index, len(jobs))
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("Worker exited abnormally")
    print(time.ctime(), "Complete", flush=True)


if __name__ == "__main__":
    main()
