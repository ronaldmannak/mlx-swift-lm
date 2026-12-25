#!/usr/bin/env python3
"""Writes the turns VerifiedEditBench times, as token IDs for one model.

prompts.py MODEL REWRITE.txt OPENCODE.json OUT.json

REWRITE.txt asks for a whole file back. OPENCODE.json is a list of chat requests; its first
one must end with the file the model is about to edit through a tool. Needs transformers.
"""
import json
import pathlib
import sys

from jinja2.exceptions import TemplateError
from transformers import AutoTokenizer

model, rewrite, opencode, out = sys.argv[1:]
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
source = pathlib.Path(__file__).parents[2] / "Libraries/MLXLMCommon/Models/Qwen4Verification.swift"

SCATTERED = (
    "Update this Swift file. Rename the property `before` to `initial` everywhere, change the "
    "accepted range `2 ... 16` to `2 ... 8`, and add a `// MARK: -` comment with the type's name "
    "above every class and extension. Keep everything else intact. Return the entire updated file "
    "as plain Swift, without markdown or explanation.\n\n"
)
WRITE = (
    "Write a Swift actor that limits how many requests per minute each API key may make, with a "
    "sliding window, and Swift Testing tests for it. Return only the code."
)


def user(text):
    return {"messages": [{"role": "user", "content": text}]}


def ids(request):
    messages = request["messages"]
    for message in messages:
        # Templates read a call's arguments as an object; the API sends them as text.
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
        message["content"] = message.get("content") or ""
    # As little reasoning as the template allows: each names its levels differently.
    for effort in ("none", "off", "low"):
        try:
            text = tokenizer.apply_chat_template(
                messages, tools=request.get("tools"), add_generation_prompt=True, tokenize=False,
                enable_thinking=False, reasoning_effort=effort)
            return tokenizer.encode(text, add_special_tokens=False)
        except TemplateError:
            continue
    raise SystemExit("The chat template refused every reasoning effort")


stop = {tokenizer.eos_token_id}
for name in ("config.json", "generation_config.json"):
    path = pathlib.Path(model) / name
    if path.exists():
        value = json.loads(path.read_text()).get("eos_token_id")
        stop.update(value if isinstance(value, list) else [value])
stop.discard(None)

turns = [
    ("rewrite", user(pathlib.Path(rewrite).read_text()), 1024),
    ("scattered", user(SCATTERED + source.read_text()), 2048),
    ("tool-edit", json.loads(pathlib.Path(opencode).read_text())[0], 512),
    ("not-an-edit", user(WRITE), 768),
]
result = [
    {"name": name, "tokens": ids(request), "maxTokens": limit, "stop": sorted(stop)}
    for name, request, limit in turns
]
pathlib.Path(out).write_text(json.dumps(result))
print(model.rstrip("/").split("/")[-1], [(t["name"], len(t["tokens"])) for t in result], sorted(stop))
