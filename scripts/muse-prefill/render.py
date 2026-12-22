"""Prepare a fixed manifest from the checkout and local Muse tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from quality_cases import FAMILIES, LENGTHS, make_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    output = args.inputs
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    chat = json.loads((root / "Benchmarks/MuseVerificationBench/prompt.json").read_text())
    (output / "prompt.json").write_text(json.dumps(chat) + "\n")
    eos = tokenizer.token_to_id("<|eot|>")
    head = chat[:chat.index(tokenizer.token_to_id("<|message|>"), chat.index(eos)) + 1]
    tail = chat[chat.index(eos, chat.index(eos) + 1):]
    assert tail == encode("<|eot|><|start|>assistant")
    answer_header = encode(" to=user<|message|>")
    assert answer_header == [328, 76976, 200023]
    manifest = []

    def save(name, tokens, **fields):
        assert len(tokens) == fields["length"]
        data = (json.dumps(tokens) + "\n").encode()
        (output / name).write_bytes(data)
        manifest.append(dict(name=name, sha256=hashlib.sha256(data).hexdigest(), **fields))

    for n, name in [(163, "prompt.json")] + [(n, f"swift-{n}.json") for n in (3001, 4097, 8193)]:
        save(name, json.loads((output / name).read_text()), kind="sizes", length=n)

    # Every distractor is a complete record, independent of the scored facts.
    records = [encode(f"Meter {i:03d} read {(i * 53 + 173) % 997:03d} at station {(i * 7) % 97:02d}.\n")
               for i in range(900)]
    width = len(records[0])
    assert all(len(row) == width for row in records)
    for i, length in enumerate(LENGTHS):
        for j, family in enumerate(FAMILIES):
            case = make_case(family, i, length)
            intro = head + encode("Read the notes and answer the question at the end.\n\n")
            fact = encode("\n" + case["prefix"] + "\n\n")
            question = encode("\n" + case["suffix"]) + tail
            budget = length - len(intro + fact + question + answer_header)
            lines, extra = divmod(budget, width)
            split = round(lines * case["position"])
            start = 37 * j
            assert lines > 0 and start + lines <= len(records)
            left = sum(records[start:start + split], [])
            right = sum(records[start + split:start + lines], [])
            for mode in ("chat", "direct"):
                padding = extra + (len(answer_header) if mode == "chat" else 0)
                ids = intro + left + fact + right + encode("\n") * padding + question
                if mode == "direct":
                    ids += answer_header
                assert tokenizer.decode(ids, skip_special_tokens=False).endswith(
                    "<|start|>assistant" + (" to=user<|message|>" if mode == "direct" else ""))
                save(f"{mode}-{family}-{length}.json", ids, kind=mode, family=family,
                     length=length, factStart=len(intro + left), answer=case["answer"])

    # The next 64 tokens are withheld from prefill. Score the identical continuation.
    sources = {
        "swift": ["KVCache.swift", "LanguageModel.swift", "Evaluate.swift"],
        "docs": ["README.md", "docs/qwen4-serving.md", "docs/qwen4-throughput.md"],
    }
    for kind, files in sources.items():
        for j, file in enumerate(files):
            path = root / "Libraries/MLXLMCommon" / file if kind == "swift" else root / file
            source = encode(path.read_text())
            for i, length in enumerate((621, 1025, 2049, 3001, 4097, 6145, 8193)):
                if len(source) < length + 64:
                    continue
                offset = min(131 * j + 47 * i, len(source) - (length - 1) - 64)
                cut = offset + length - 1
                save(f"continuation-{kind}-{j}-{length}.json", [chat[0]] + source[offset:cut],
                     kind="continuation", family=kind, length=length,
                     source=str(path.relative_to(root)), offset=offset, target=source[cut:cut + 64])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(len(manifest), "inputs")


if __name__ == "__main__":
    main()
