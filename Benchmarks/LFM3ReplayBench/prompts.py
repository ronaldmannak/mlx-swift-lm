"""Render fixed local LFM3 benchmark messages. No Python inference."""
import argparse
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def user(text):
    return {"role": "user", "content": text}


def workloads(held_out):
    tool = {"type": "function", "function": {
        "name": "weather", "description": "Get the daily weather in a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "date": {"type": "string"}},
            "required": ["city", "date"]}}}
    if held_out:
        return [
            ("held-recipe", 192, False, [user("Write a recipe for four servings of mushroom risotto.")], []),
            ("held-code", 192, True, [user("Write a Swift function to merge two sorted arrays. Include tests.")], []),
            ("held-tool", 80, False, [user("Check the weather for Lima on March 18, 2028.")], [tool]),
        ]
    history = "\n".join(f"Day {i}: visit gallery {i} at {9+i%7} am and return by train."
                        for i in range(1, 33))
    return [
        ("extract", 64, False, [user("Only output JSON with fields city, date, guests. "
                                   "Reserve a table in Paris for three on July 4, 2028.")], []),
        ("prose", 128, False, [user("Describe how a redwood forest recovers after a fire. "
                                    "Write three detailed paragraphs.")], []),
        ("code", 160, False, [user("Implement an LRU cache in Python without OrderedDict. "
                                   "Include examples of use.")], []),
        ("math", 160, True, [user("A train travels 180 miles at 60 mph and returns at 45 mph. "
                                  "Derive the round-trip average speed and explain the formula.")], []),
        ("chat", 96, False, [user("Plan a daily gallery itinerary."),
                            {"role": "assistant", "content": history},
                            user("List the first five visits as a table with day, gallery, time and transport.")], []),
        ("tool", 64, False, [user("Use the weather tool for Kyoto on 2028-05-15.")], [tool]),
    ]


def render(directory, held_out):
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    ids = {s: tok.token_to_id(s) for s in ("<|pad|>", "<|im_end|>", "</think>")}
    if ids["<|pad|>"] != 124893 or ids["<|im_end|>"] != 124900 or ids["</think>"] is None:
        raise ValueError("Unexpected LFM3 special tokens")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                      extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    template = (directory / "chat_template.jinja").read_text()
    # Generation tags mark training spans. The two empty branches retain whitespace trimming.
    template = template.replace("{%- generation -%}", "{%- if true -%}").replace(
        "{%- endgeneration -%}", "{%- endif -%}")
    chat = env.from_string(template)
    rows = []
    for name, limit, thinking, messages, tools in workloads(held_out):
        text = chat.render(messages=messages, tools=tools, bos_token="<|startoftext|>",
                           enable_thinking=thinking, add_generation_prompt=True)
        prompt = tok.encode(text, add_special_tokens=False).ids
        if not (text.endswith("<think>" if thinking else "<think></think>") and prompt[0] == 124894):
            raise ValueError("Unexpected template")
        rows.append(dict(name=name, prompt=prompt, limit=limit, thinking=thinking,
                         eos=ids["<|im_end|>"], thinkEnd=ids["</think>"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    print(json.dumps(render(args.target, args.held_out)))
