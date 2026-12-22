"""Validate accepted trials and compare answer quality at 512 and 1,024."""
import argparse
import collections
import json
import math
from pathlib import Path
import statistics

from tokenizers import Tokenizer

from idle import plan


def correct(item, text):
    answer = item["answer"]
    if item["family"] != "json":
        return text.strip() == answer

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return dict(pairs)

    try:
        actual = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return False
    return actual == json.loads(answer) and type(actual["units"]) is int


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(row, item, step, native, repetition, pos):
    assert (row["prompt"], row["inputs"]) == (item["name"], item["length"])
    assert max(row["thermalBefore"], row["thermalAfter"]) <= 1
    gpu = row["monitor"]
    assert gpu["seconds"] > 0 and gpu["own"] > 0
    assert gpu["other"] <= .01 * gpu["seconds"] and gpu["maxOther"] <= .01
    assert gpu["prefillOther"] <= .01 * row.get("firstTokenSeconds", gpu["seconds"])
    assert gpu["maxInterval"] < 1.5 and gpu["samples"] > 0
    if item["kind"] == "continuation":
        for k in ("stock", "candidate", "stockTop", "candidateTop", "kl"):
            assert len(row[k]) == len(item["target"]) == 64
            assert all(math.isfinite(x) for x in row[k])
        assert min(row["kl"]) >= -1e-4
        return
    assert (row["step"], row["nativeWindow"], row["repetition"], row["position"]) == (
        step, native, repetition, pos)
    assert (row["windowCalls"] > 0) == native
    remaining = item["length"] - 1
    width = math.ceil(remaining / math.ceil(remaining / step))
    assert row["chunks"] == [min(width, remaining - i) for i in range(0, remaining, width)]


def answers(pairs, tokenizer, kind):
    table = []
    for item, pair in pairs:
        row = dict(name=item["name"], family=item["family"], length=item["length"],
                   factStart=item["factStart"], expected=item["answer"])
        for cap in (512, 1024):
            result = pair[cap]
            assert result["ended"] or result["generated"] == (48 if kind == "direct" else 768)
            if kind == "chat" and result["ended"]:
                assert result["answerStart"] is not None, ("Check answer frame", item["name"], cap)
            assert not {200007, 200022, 200023}.intersection(result["ids"]), ("Check frame", item["name"])
            valid = result["ended"] and (kind == "direct" or result["answerStart"] is not None)
            text = tokenizer.decode(result["ids"], skip_special_tokens=False)
            row[str(cap)] = dict(answer=text, correct=valid and correct(item, text),
                                 completed=valid, tokens=result["generated"])
        row["identical"] = (pair[512]["ids"] == pair[1024]["ids"]
                            and all(row[str(c)]["completed"] for c in pair))
        table.append(row)

    def counts(rows):
        a, b = [sum(x[c]["correct"] for x in rows) for c in ("512", "1024")]
        won = sum(x["1024"]["correct"] and not x["512"]["correct"] for x in rows)
        return dict(n=len(rows), stock=a, candidate=b, improved=won, regressed=won+a-b,
                    identical=sum(x["identical"] for x in rows),
                    incomplete=[sum(not x[c]["completed"] for x in rows) for c in ("512", "1024")])

    summary = dict(all=counts(table))
    for field in ("family", "length"):
        for key in sorted({r[field] for r in table}):
            summary[str(key)] = counts([r for r in table if r[field] == key])
    return summary, table


def likelihood(rows):
    def column(key):
        return [v for row, item in rows for v in (item if key == "target" else row)[key]]

    stock, candidate = [-statistics.mean(column(k)) for k in ("stock", "candidate")]
    a, b, target = [column(k) for k in ("stockTop", "candidateTop", "target")]
    delta = [statistics.mean(r["stock"]) - statistics.mean(r["candidate"]) for r, _ in rows]
    return dict(passages=len(rows), tokens=len(target), nll=[stock, candidate],
                deltaNLL=candidate-stock, perplexity=[math.exp(stock), math.exp(candidate)],
                relativePerplexity=math.expm1(candidate-stock),
                meanKL=statistics.mean(column("kl")), maxKL=max(column("kl")),
                differentTop=sum(x != y for x, y in zip(a, b)),
                hits=[sum(x == y for x, y in zip(z, target)) for z in (a, b)],
                lowerLoss=sum(x < 0 for x in delta), minDelta=min(delta), maxDelta=max(delta))


def main():
    parser = argparse.ArgumentParser()
    for arg in ("model", "manifest", "trials"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    entries = json.loads(args.manifest.read_text())
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    planned = collections.defaultdict(list)
    for mode, *spec in plan(entries):
        planned[mode].append(spec)
    results = {}
    summary = {}
    for mode, specs in planned.items():
        rows = read(args.trials / (mode + ".jsonl"))
        assert len(rows) == len(specs), (mode, len(rows), len(specs))
        for row, spec in zip(rows, specs):
            audit(row, *spec)
        results[mode] = rows
        print(mode, len(rows), "accepted, max other GPU",
              f'{max(r["monitor"]["other"] / r["monitor"]["seconds"] for r in rows):.3%}')
        if mode in ("direct", "chat"):
            pairs = [(specs[i][0], {r["step"]: r for r in rows[i:i+2]})
                     for i in range(0, len(rows), 2)]
            summary[mode], details = answers(pairs, tokenizer, mode)
            (args.trials / (mode + "-answers.json")).write_text(json.dumps(details, indent=2) + "\n")
            print(mode, summary[mode]["all"])
        if mode == "continuation":
            cases = [(row, spec[0]) for row, spec in zip(rows, specs)]
            summary[mode] = {"all": likelihood(cases)}
            for family in ("docs", "swift"):
                summary[mode][family] = likelihood([c for c in cases if c[1]["family"] == family])
            print(mode, summary[mode]["all"])
    for row in results.get("scores", []):
        matches = [x for x in results["sizes"] if x["prompt"] == row["prompt"]
                   and x["step"] == row["step"]]
        assert len(row["ids"]) == 21 and all(x["ids"][:21] == row["ids"] for x in matches)
        scores = row["finalLogProbabilities"]
        assert scores[str(row["ids"][-1])] == max(scores.values())
    (args.trials / "quality.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
