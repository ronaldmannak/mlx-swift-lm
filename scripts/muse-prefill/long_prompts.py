"""Exact-length Glimmer chats. Run from the root of the benchmark checkout."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

LENGTHS = (16384, 32768, 65536)
POSITIONS = (0.04, 0.33, 0.64, 0.95)


def tasks():
    # Answer keys are fixed across lengths. The fact positions span the entire prompt.
    yield "lookup", [
        "Parcel HX-918, batch blue: collection word fern. Batch red: collection word wren.",
        "Parcel HX-981, batch blue: collection word teal. Batch red: collection word moss.",
        "Parcel HK-918, batch red: collection word mint. Batch blue: collection word plum.",
        "Parcel HX-919, batch blue: collection word flax. Batch red: collection word rose.",
    ], (
        "Find the collection words for these parcel and batch combinations. "
        "Return the lowercase words using keys a for HX-918 blue, b for HX-981 red, "
        "c for HK-918 blue, d for HX-919 red."
    ), dict(a="fern", b="moss", c="plum", d="rose")

    yield "routing", [
        "Harbor dispatch. Locker CEDAR belongs to Quinn. Locker MAPLE belongs to Mira.",
        "Harbor dispatch. Route SEVEN uses pier Finch. Route ELEVEN uses pier Kite.",
        "Harbor dispatch. Pier Kite has permit 482. Pier Finch has permit 428.",
        "Harbor dispatch. Permit 428 opens locker MAPLE. Permit 482 opens locker CEDAR.",
    ], (
        "Follow the Harbor dispatch chain for route SEVEN from pier to permit to locker to owner. "
        "Return keys pier (string), permit (integer), locker (string), owner (string). Preserve case."
    ), dict(pier="Finch", permit=428, locker="MAPLE", owner="Mira")

    yield "ledger", [
        "Elm ledger. Opening stock: 17 blue crates and 21 amber crates.",
        "Elm ledger. Delivery: 4 cases of blue crates, 6 crates per case. Also 19 amber crates.",
        "Elm ledger. Shipments: 13 blue crates and 16 amber crates left the warehouse.",
        "Elm ledger. Customer returns added to stock: 8 amber crates and 5 blue crates.",
    ], (
        "For Elm ledger blue crates only, calculate opening stock, delivered crates, shipped crates "
        "and closing stock after all deliveries, shipments and returns. Use positive integer counts "
        "with keys opening, delivered, shipped, closing. There were no other changes."
    ), dict(opening=17, delivered=24, shipped=13, closing=33)

    yield "revision", [
        "Oriel policy v7, APPROVED. Room Pearl, limit 19, code Iris.",
        "Oriel policy v11, DRAFT. Room Cedar, limit 52, code Finch.",
        "Oriel policy v9, APPROVED. Room Bay, limit 34, code Flint.",
        "Oriel policy v8, APPROVED. Room Fern, limit 38, code Mint.",
    ], (
        "Use only the highest numbered APPROVED Oriel policy. Return its version (integer without "
        "v), room (string), limit (integer), code (string) under those four lowercase keys. Preserve case."
    ), dict(version=9, room="Bay", limit=34, code="Flint")

    yield "python", [
        "Orchid module, Python 3. def scale(x): return 3 * x - 2",
        "Orchid module inputs, production: xs = [4, 7, 2, 6]. Test: xs = [8, 5, 1, 3].",
        "Orchid module, Python 3. def select(xs): return xs[1::2]",
        "Orchid module, production run: ys = [scale(v) for v in select(xs)]",
    ], (
        "Evaluate the Orchid Python production run. Return four integers under keys first for ys[0], "
        "last for ys[-1], total for sum(ys) and count for len(ys). Ignore the test inputs."
    ), dict(first=19, last=16, total=35, count=2)

    yield "missing", [
        "Expedition Selene. Station North reported wind speed 27, humidity 55 percent.",
        "Expedition Selene. Station South reported humidity 69 percent and rainfall 8 mm.",
        "Expedition Solstice. Station North reported rainfall 14 mm and humidity 40 percent.",
        "Expedition Selene. Station North reported temperature 18 degrees. No other readings in this entry.",
    ], (
        "Extract the four readings for Expedition Selene, Station North only. Use keys wind, humidity, "
        "temperature, rainfall. Return integer values without units. Use JSON null for any missing "
        "reading. Do not infer missing values from other stations or expeditions."
    ), dict(wind=27, humidity=55, temperature=18, rainfall=None)


def distractor(i):
    a, b, c = (i * 97 + 59) % 991, (i * 43 + 101) % 997, (i * 89 + 17) % 983
    return (
        f"Log {i:04d}. Parcel LJ-{a:03d}, batch red. Station S{b:03d} cleared checkpoint {c}.",
        f"Log {i:04d}. East freight pier {a} uses permit T{b}, locker F{c}.",
        f"Log {i:04d}. Pine warehouse shipped {b} cases. Depot R{a} recorded {c} returns.",
        f"Log {i:04d}. Quartz policy v{a}, APPROVED. Room Q{b}, limit {c}.",
        f"Log {i:04d}. Juniper module, test vector [{a}, {b}, {c}] was archived.",
        f"Log {i:04d}. Expedition Rowan, Station West. Gauge {a} read {b} at checkpoint {c}.",
    )[i % 6] + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    chat = json.loads(Path("Benchmarks/MuseVerificationBench/prompt.json").read_text())
    start = chat.index(tok.token_to_id("<|eot|>"))
    header = chat[:chat.index(tok.token_to_id("<|message|>"), start) + 1]
    suffix = chat[chat.index(tok.token_to_id("<|eot|>"), start + 1):]
    assert suffix == encode("<|eot|><|start|>assistant")
    assert encode(" to=user<|message|>") == [328, 76976, 200023]
    assert encode("\n") == [198]
    config = json.loads((args.model / "config.json").read_text())["text_config"]
    assert max(LENGTHS) + 1024 <= config["max_position_embeddings"]
    assert config["sliding_window"] == 2048 and config["layer_types"].count("sliding_attention") == 39
    sources = [Path("Libraries/MLXLMCommon", file).read_text()
               for file in ("KVCache.swift", "Evaluate.swift", "LanguageModel.swift")]
    source = encode("\n".join(sources))
    notes = [encode(distractor(i)) for i in range(4000)]
    manifest = []

    def save(kind, tokens, **kwargs):
        name = f"{length}-{kind}.json"
        assert len(tokens) == length and all(0 <= t < config["vocab_size"] for t in tokens)
        data = (json.dumps(tokens) + "\n").encode()
        (out / name).write_bytes(data)
        manifest.append(dict(name=name, length=length, kind=kind,
                             sha256=hashlib.sha256(data).hexdigest(), **kwargs))

    for length in LENGTHS:
        head = header + encode("Read this Swift source excerpt.\n\n```swift\n")
        end = encode("\n```\nExplain the cache implementation. Cite the relevant methods.") + suffix
        save("warmup", head + source[:length - len(head) - len(end)] + end)
        for kind, facts, question, expected in tasks():
            ids = header + encode("Read the archive and answer the question at the end.\n\n")
            tail = encode("\n" + question + " Return only a JSON object with the requested keys. "
                          "Do not use Markdown.\n") + suffix
            cursor = 0
            offsets = []
            for fraction, fact in zip(POSITIONS, facts):
                target = round(fraction * length)
                while len(ids) + len(notes[cursor]) <= target:
                    ids.extend(notes[cursor])
                    cursor += 1
                offsets.append(len(ids))
                ids.extend(encode(fact + "\n"))
            while len(ids) + len(notes[cursor]) + len(tail) <= length:
                ids.extend(notes[cursor])
                cursor += 1
            # Use whole distractors and spend the final few IDs on whitespace.
            ids.extend(encode("\n") * (length - len(ids) - len(tail)))
            ids.extend(tail)
            decoded = tok.decode(ids, skip_special_tokens=False)
            assert all(decoded.count(fact) == 1 for fact in facts)
            assert all(abs(pos/length - f) < 0.003 for pos, f in zip(offsets, POSITIONS))
            save(kind, ids, factOffsets=offsets, expected=expected, question=question)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(len(manifest), "rendered inputs")


if __name__ == "__main__":
    main()
