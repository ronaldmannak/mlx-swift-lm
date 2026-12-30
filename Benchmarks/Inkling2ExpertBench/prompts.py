"""Write the fixed oQ3e benchmark prompts using tokenizers 0.23.3."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


MULTI_USER_TASKS = (
    "Explain how a rainbow forms to a child who has just seen one in a waterfall. "
    "Include an experiment to try on a sunny day.",
    "Write a Python generator that merges sorted iterators using a heap. Explain its "
    "space and time complexity with an example.",
    "Plan a car-free weekend in Kyoto around temples, parks, local food and one easy "
    "morning hike. Organize the list by neighborhood.",
    "Tell a story about a lighthouse keeper who receives a letter from a submarine. "
    "Include a broken clock, a red scarf, and a secret signal.",
    "Give a vegetarian supper recipe using chickpeas, lentils, carrots and yogurt. "
    "Make it for four people. Include amounts, variations and a shopping list.",
    "Compare the French imperfect with the simple past in a first-person story. Give "
    "examples in both French and English and discuss different word choices.",
    "Propose a classroom exercise on conditional probability involving colored "
    "marbles, replacement, and two draws. Include a worked answer using fractions.",
    "Design a small Swift actor that queues thumbnail requests and deduplicates work. "
    "Discuss cancellation and how to keep memory use low.",
    "Explain the phases of the Moon for a stargazing club. Draw a simple text diagram "
    "and describe the orientation at different times of day.",
    "Translate a formal request for a repair appointment into Japanese, then describe "
    "when to use each polite phrase in the letter.",
    "Compare Dijkstra's algorithm to breadth-first search on a weighted graph. Work "
    "through a small example and include pseudocode.",
    "Create a packing checklist for a two-day forest survey. Include recording "
    "measurements, identifying birds and handling rain.",
)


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

    prefix = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>")
    prompts = [encode(prefix + question + "<|end_message|>") for question in MULTI_USER_TASKS]
    for name, rows, limits in (
        ("burst", prompts[:8], [96] * 8),
        ("queue", prompts[4:] + prompts[:4], [56, 96, 48, 72, 64, 40, 88, 64, 48, 80, 64, 56]),
    ):
        workload = {"prompts": rows, "limits": limits}
        (args.output / f"{name}.json").write_text(json.dumps(workload))
