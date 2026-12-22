"""Render fixed Muse text prompts from the sibling fixture and the pinned Swift sources."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))


def encode(text):
    return tokenizer.encode(text, add_special_tokens=False).ids


chat = json.loads((root / "Benchmarks/MuseVerificationBench/prompt.json").read_text())
# Keep the system message, user header and assistant cue from the rendered chat.
begin = chat.index(tokenizer.token_to_id("<|eot|>"))
end = chat.index(tokenizer.token_to_id("<|eot|>"), begin + 1)
prefix = chat[: chat.index(tokenizer.token_to_id("<|message|>"), begin) + 1]
suffix = chat[end:]
source = encode((root / "Libraries/MLXLMCommon/KVCache.swift").read_text())
header = prefix + encode("Read this Swift source excerpt.\n\n```swift\n")
tail = encode("\n```\nExplain how the cache manages memory. Cite the relevant methods.") + suffix
for length in (3001, 4097, 8193):
    n = length - len(header) - len(tail)
    assert 0 < n <= len(source)
    ids = header + source[:n] + tail
    path = args.output / f"swift-{length}.json"
    path.write_text(json.dumps(ids) + "\n")
    print(path.name, len(ids), hashlib.sha256(path.read_bytes()).hexdigest())
