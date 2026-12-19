"""Write the fixed oQ3e benchmark prompts using tokenizers 0.23.3."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


def fixtures():
    yield (
        "code", "Review the following Python functions for correctness.",
        "".join(f"def f{i}(x):\n    return (x * {i+1} + {i%31}) % 101\n" for i in range(1800)),
        "Explain how the modulus affects output and propose tests for five functions.",
    )
    yield (
        "story", "Use these notes to tell a fairy tale.",
        "".join(f"On day {i}, a young shepherd found a brass key under the oak tree and heard "
                f"bells ring {i%5+1} times.\n" for i in range(1800)),
        "Write a story of at least 500 words about the mystery.",
    )
    yield (
        "extract", "Extract the store inventory into a list.",
        "".join(f"Product {i} shelf {i%15} price {i%89+2} dollars stock {i%47} units.\n"
                for i in range(1800)),
        "Return a JSON array of product id, shelf and price for the first 24 products.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.directory / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    for name, instruction, body, question in fixtures():
        prefix = encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                        "<|message_user|><|content_text|>" + instruction + "\n")
        suffix = encode("\n" + question + "<|end_message|>")
        data = encode(body)
        for count in (512, 4096, 16384):
            prompt = prefix + data[:count-len(prefix)-len(suffix)] + suffix
            if len(prompt) != count:
                raise ValueError(f"insufficient {name} tokens")
            (args.output / f"{name}{count}.json").write_text(json.dumps(prompt))
