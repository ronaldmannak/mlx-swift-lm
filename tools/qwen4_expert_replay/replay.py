"""Replay Qwen4ExpertBench traces. No tokenizer or MLX dependency."""

import argparse
import json
from collections import OrderedDict


def replay(trace, capacities):
    """Count each selected expert once per layer per forward. Prefill bypasses LRU."""
    if trace["mode"] != "trace":
        raise ValueError("expected trace mode")
    layers, top_k, experts = (trace[k] for k in ("layers", "topK", "experts"))
    events = trace["routes"]
    if min(layers, top_k, experts, trace["input"]) < 1 or len(events) % layers:
        raise ValueError("invalid geometry or truncated forward")
    if not capacities or any(c < 0 for c in capacities):
        raise ValueError("expected nonnegative capacities")
    caches = {c: [OrderedDict() for _ in range(layers)] for c in capacities}
    hits = dict.fromkeys(caches, 0)
    prefill = []
    decoded = lookups = 0
    remaining = trace["input"]
    for start in range(0, len(events), layers):
        chunk = events[start : start + layers]
        size, tail = divmod(len(chunk[0]["ids"]), top_k)
        if tail or not size or (remaining and size > remaining) or (not remaining and size != 1):
            raise ValueError("invalid route count")
        coverage = 0
        for layer, event in enumerate(chunk):
            ids = event["ids"]
            if event["layer"] != layer or len(ids) != size * top_k:
                raise ValueError("missing layer or inconsistent chunk")
            if min(ids) < 0 or max(ids) >= experts:
                raise ValueError("expert out of range")
            if remaining:
                coverage += len(set(ids))
                continue
            # Resolve all hits before inserting misses, matching the reader's batch lookup.
            lookups += len(ids)
            for capacity, per_layer in caches.items():
                cache = per_layer[layer]
                hits[capacity] += sum(key in cache for key in ids)
                for key in ids:
                    cache[key] = None
                    cache.move_to_end(key)
                    if len(cache) > capacity:
                        cache.popitem(last=False)
        if remaining:
            prefill.append({"tokens": size, "uniqueLayerExperts": coverage})
            remaining -= size
        else:
            decoded += 1
    if remaining or not decoded or decoded < trace["output"] - 1:
        raise ValueError("incomplete prompt or missing decode")
    return {
        "prefill": prefill,
        "decodeForwards": decoded,
        "lookups": lookups,
        "hitsBySlotsPerLayer": hits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--slots", nargs="+", type=int, default=[0, 15, 30, 60, 75, 91, 106, 121])
    args = parser.parse_args()
    with open(args.trace) as source:
        print(json.dumps(replay(json.load(source), args.slots), indent=2))
