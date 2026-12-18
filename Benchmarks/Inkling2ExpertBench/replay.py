"""Replay Inkling 2 Mini expert requests. Reports logical demand and optional read timings."""

import argparse
import collections
import contextlib
import json
import time
from pathlib import Path


def expert_spans(directory, layers, experts):
    """Use the packed checkpoint spans, including both projections' scales and biases."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for filename in set(index.values()):
        path = directory / filename
        if path.name != filename or not path.name.endswith(".safetensors"):
            raise ValueError("expected a local shard name")
        file_size = path.stat().st_size
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("invalid safetensors header size")
            header = json.loads(f.read(size))
            for name, entry in header.items():
                if ".mlp.experts." in name and index.get(name) == filename:
                    tensors[name] = (path, size + 8, file_size, entry)
    spans = []
    for layer in range(layers):
        row = []
        for projection in ("w13", "w2"):
            for field in ("weight", "scales", "biases"):
                name = f"model.layers.{layer}.mlp.experts.{projection}.{field}"
                path, base, limit, entry = tensors.pop(name)
                lo, hi = entry["data_offsets"]
                if (entry["shape"][0] != experts or not 0 <= lo < hi <= limit - base
                        or (hi - lo) % experts):
                    raise ValueError(f"invalid expert span for {name}")
                row.append((path, base + lo, (hi - lo) // experts))
        spans.append(row)
    if tensors:
        raise ValueError("unexpected expert layout")
    return spans


def split(trace):
    """Recover forward boundaries, including any final one-token prefill."""
    visits, k = trace["visits"], trace["topK"]
    records = trace["routes"]
    if (not visits or len(records) % len(visits) or k <= 0 or trace["output"] < 2
            or any(not 0 <= i < trace["layers"] for i in visits)
            or len(set(visits)) == len(visits)):
        raise ValueError("incomplete layer visits")
    prefill, decode = [], []
    remaining = trace["input"]
    for offset in range(0, len(records), len(visits)):
        step = records[offset:offset + len(visits)]
        width, partial = divmod(len(step[0]["ids"]), k)
        if partial or not width or width > (remaining or 1):
            raise ValueError("invalid forward width")
        for layer, row in zip(visits, step):
            if row["layer"] != layer or len(row["ids"]) != width * k:
                raise ValueError("unexpected layer or route count")
            if any(i < 0 or i >= trace["experts"] for i in row["ids"]):
                raise ValueError("invalid expert ID")
        if remaining:
            prefill.append((width, step))
            remaining -= width
        else:
            decode.append(step)
    if remaining or len(decode) < trace["output"] - 1:
        raise ValueError("incomplete generation")
    # A pipelined iterator may have already started another sample.
    return prefill, decode[:trace["output"] - 1]


class LRU:
    def __init__(self, budget):
        self.budget = budget
        self.used = 0
        self.cache = collections.OrderedDict()

    def read(self, key, size):
        if key in self.cache:
            self.cache.move_to_end(key)
            return 0
        if size <= self.budget:
            while self.used + size > self.budget:
                self.used -= self.cache.popitem(last=False)[1]
            self.cache[key] = size
            self.used += size
        return size


def analyze(trace, sizes, budgets):
    prefill, decode = split(trace)
    counts = collections.Counter(trace["visits"])
    core = {layer for layer, n in counts.items() if n > 1}
    pinned = sum(sizes[i] for i in core) * trace["experts"]
    # Prompt chunks bypass decode storage. Group each visit by expert once.
    prompt = outer_prompt = 0
    for _, chunk in prefill:
        for row in chunk:
            layer = row["layer"]
            cost = sizes[layer] * len(set(row["ids"]))
            prompt += cost
            if layer not in core:
                outer_prompt += cost

    repeat = [0, 0]
    reads = []
    for step in decode:
        previous = {}
        for row in step:
            layer = row["layer"]
            ids = row["ids"]
            if layer in previous:
                repeat[0] += len(previous[layer].intersection(ids))
                repeat[1] += len(ids)
            previous[layer] = set(ids)
            reads.extend((layer, i) for i in ids)
    total = sum(sizes[layer] for layer, _ in reads)
    result = {
        "prefillWidths": [width for width, _ in prefill],
        "prefillBytes": prompt, "prefillOuterBytes": outer_prompt,
        "coreBytes": pinned, "decodeSteps": len(decode),
        "bytesPerToken": total / len(decode),
        "adjacentPassOverlap": repeat[0] / repeat[1],
        "policies": [],
    }
    for budget in budgets:
        for policy in ("lru", "weighted", "residentCore"):
            if policy == "residentCore" and pinned > budget:
                continue
            # The repeated half of the network receives 3/4 of a weighted budget.
            if policy == "weighted":
                outer = LRU(budget // 4)
                inner = LRU(budget - outer.budget)
            else:
                inner = outer = LRU(budget - (pinned if policy == "residentCore" else 0))
            missed = 0
            for key in reads:
                layer = key[0]
                if layer in core and policy == "residentCore":
                    continue
                missed += (inner if layer in core else outer).read(key, sizes[layer])
            result["policies"].append({
                "budgetBytes": budget, "policy": policy,
                "byteHitRate": 1 - missed / total,
                "missBytesPerToken": missed / len(decode),
            })
    return result


def measure_reads(trace, spans, sizes, budget):
    """Serial reads into scratch storage. Cache hits skip reads; no weight data is retained."""
    prefill, decode = split(trace)
    lru = LRU(budget)
    paths = {path for row in spans for path, _, _ in row}
    scratch = memoryview(bytearray(max(sizes)))
    with contextlib.ExitStack() as stack:
        files = {p: stack.enter_context(p.open("rb", buffering=0)) for p in paths}

        def read(layer, expert):
            pos = 0
            for path, start, size in spans[layer]:
                f = files[path]
                f.seek(start + expert * size)
                if f.readinto(scratch[pos:pos + size]) != size:
                    raise IOError(f"short read at {path}")
                pos += size
            return pos

        start = time.perf_counter()
        prompt = sum(read(row["layer"], i) for _, chunk in prefill for row in chunk
                     for i in sorted(set(row["ids"])))
        middle = time.perf_counter()
        missed = 0
        for step in decode:
            for row in step:
                layer = row["layer"]
                for i in row["ids"]:
                    if lru.read((layer, i), sizes[layer]):
                        missed += read(layer, i)
        end = time.perf_counter()
    return {
        "lruBudgetBytes": budget, "prefillBytes": prompt, "decodeBytes": missed,
        "prefillSeconds": middle - start, "secondsPerDecodeStep": (end - middle) / len(decode),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--read-gib", type=int, choices=range(9),
                        help="also time serial file reads using this simulated LRU size in GiB")
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text())
    spans = expert_spans(args.directory, trace["layers"], trace["experts"])
    sizes = [sum(size for _, _, size in row) for row in spans]
    result = analyze(trace, sizes, [i << 30 for i in (1, 2, 3, 4, 5, 6, 8)])
    if args.read_gib is not None:
        result["readReplay"] = measure_reads(trace, spans, sizes, args.read_gib << 30)
    print(json.dumps(result, indent=2))
