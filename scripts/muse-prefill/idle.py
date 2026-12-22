"""Wait for idle Apple GPU counters and measure non-worker time during each request."""
import argparse
import hashlib
import json
import os
import re
import select
import subprocess
import time
from pathlib import Path


def registry(name):
    return subprocess.check_output(
        ["ioreg", "-r", "-c", name, "-l", "-w", "0"], text=True)


def utilization():
    values = re.findall(r'"Device Utilization %"=(\d+)', registry("IOAccelerator"))
    if not values:
        raise RuntimeError("No device utilization counter")
    return max(map(int, values))


def snapshot():
    clients = {}
    for block in registry("AGXDeviceUserClient").split("+-o AGXDeviceUserClient")[1:]:
        creator = re.search(r'"IOUserClientCreator" = "pid (\d+),', block)
        key = re.search(r' id (0x[0-9a-f]+),', block)
        if creator and key:
            clients[int(creator[1]), key[1]] = sum(
                map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', block)))
    if not clients or not sum(clients.values()):
        raise RuntimeError("Missing GPU-time counters")
    return time.monotonic(), clients


def delta(before, after, worker=None):
    dt = after[0] - before[0]
    own = other = 0
    for key, value in after[1].items():
        used = max(0, value - before[1].get(key, 0))
        if key[0] == worker:
            own += used
        else:
            other += used
    return dt, own / 1e9, other / 1e9


def emit(path, row):
    with path.open("a") as out:
        print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)


def wait_for_idle(out):
    print(time.ctime(), "Waiting for 10 s of low GPU use", flush=True)
    old = snapshot()
    seconds = 0
    last = 0
    while seconds < 10:
        time.sleep(1)
        util = utilization()
        new = snapshot()
        duration, _, other = delta(old, new)
        seconds = seconds + duration if util <= 5 and other <= 0.01 * duration and duration <= 2 else 0
        emit(out / "gate.jsonl", dict(time=time.time(), device=util, other=other,
                                      duration=duration, consecutive=seconds))
        if new[0] - last > 60:
            print(time.ctime(), f"GPU {util}%, other {other/duration:.1%}", flush=True)
            last = new[0]
        old = new
    print(time.ctime(), "Idle confirmed", flush=True)


def run(worker, request, on_sample=None):
    before = snapshot()
    previous = before
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    samples = []
    while True:
        ready = select.select([worker.stdout], [], [], 0.48)[0]
        if ready:
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError(f"Worker stopped ({worker.poll()})")
        if on_sample is not None:
            on_sample(worker.pid)
        sample = snapshot()
        samples.append(delta(previous, sample, worker.pid))
        previous = sample
        if ready:
            break
    row = json.loads(line)
    if row["prompt"] != request["prompt"] or row["inputs"] != len(request["tokens"]):
        raise RuntimeError("Worker returned a different prompt")
    elapsed, ours, other = map(sum, zip(*samples))
    if ours <= 0:
        raise RuntimeError("No GPU time attributed to this worker")
    # Charge the full interval straddling the first token to prefill.
    first = row.get("firstTokenSeconds", elapsed)
    until = competing = 0
    for span, _, foreign in samples:
        until += span
        competing += foreign
        if until >= first:
            break
    clean = (other <= 0.01 * elapsed and competing <= 0.01 * first
             and max(v for _, _, v in samples) <= 0.010
             and max(dt for dt, _, _ in samples) < 1.5
             and max(row["thermalBefore"], row["thermalAfter"]) <= 1)
    row["monitor"] = dict(seconds=elapsed, own=ours, other=other, prefillOther=competing,
                          maxOther=max(v for _, _, v in samples),
                          maxInterval=max(dt for dt, _, _ in samples), samples=len(samples))
    return row, clean


def plan(entries):
    for mode in ("sizes", "window", "scores"):
        for item in entries:
            if item["kind"] != "sizes":
                continue
            if mode == "window" and item["length"] < 4097:
                continue
            if mode == "scores" and item["length"] != 3001:
                continue
            window = mode == "window"
            steps = [2048, 4096, 2048, 4096] if window else [512, 1024, 2048, 4096]
            for rep in range(2 if mode == "scores" else 5):
                order = [(j + rep - 1) % 4 for j in [0, 1, 3, 2]] if rep else list(range(4))
                for pos, index in enumerate(order):
                    yield mode, item, steps[index], window and index >= 2, rep, pos
    for mode in ("direct", "continuation", "chat"):
        for i, item in enumerate(x for x in entries if x["kind"] == mode):
            if mode == "continuation":
                yield mode, item, 512, False, 1, 0
                continue
            order = [512, 1024] if (i + i // 6) % 2 == 0 else [1024, 512]
            for pos, step in enumerate(order):
                yield mode, item, step, False, 1, pos


def public_answer(row, mode):
    ids = row.pop("ids")
    row["generated"] = len(ids)
    row["ended"] = ids[-1] in (200001, 200008)
    if mode == "chat":
        header = [328, 76976, 200023]
        starts = [i + 3 for i in range(len(ids) - 2) if ids[i:i+3] == header]
        row["answerStart"] = starts[-1] if starts else None
        ids = ids[starts[-1]:] if starts else []
    row["ids"] = ids[:-1] if row["ended"] else ids


def main():
    parser = argparse.ArgumentParser()
    for arg in ("binary", "model", "inputs", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    entries = json.loads((args.inputs / "manifest.json").read_text())
    jobs = list(plan(entries))
    env = dict(os.environ, LLVM_PROFILE_FILE=str(out / "%p.profraw"))
    env.pop("MUSE_PREFILL_SCORES", None)
    wait_for_idle(out)
    with subprocess.Popen([args.binary, "--worker", args.model], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, env=env) as worker:
        if worker.stdout.readline().strip() != "ready":
            raise RuntimeError("Failed to load model")
        wait_for_idle(out)
        for number, (mode, item, step, native, rep, pos) in enumerate(jobs, 1):
            data = (args.inputs / item["name"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
            request = dict(prompt=item["name"], tokens=json.loads(data), step=step,
                           nativeWindow=native, repetition=rep, position=pos,
                           count={"scores": 21, "chat": 768, "direct": 48}.get(mode, 32),
                           scores=mode == "scores", stopAtEOS=mode in ("direct", "chat"),
                           target=item.get("target"))
            while True:
                row, clean = run(worker, request)
                if request["stopAtEOS"]:
                    public_answer(row, mode)
                print(time.ctime(), f"{number}/{len(jobs)}", mode, item["name"], step, rep, pos,
                      "accepted" if clean else "retry", round(row["monitor"]["other"], 5),
                      round(row.get("firstTokenSeconds", 0), 3), row.get("generated", ""), flush=True)
                if clean:
                    emit(out / (mode + ".jsonl"), row)
                    break
                emit(out / "rejected.jsonl", dict(mode=mode, number=number, row=row))
                wait_for_idle(out)
        worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Worker failed to shut down")
    print(time.ctime(), "Complete", flush=True)


if __name__ == "__main__":
    main()
