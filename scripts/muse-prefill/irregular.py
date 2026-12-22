"""Exploratory length check after observing a difference at 3,001 input IDs."""
import hashlib
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer


def main():
    model, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=False)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    # Frozen sample of 20 lengths drawn without replacement with seed 1221.
    lengths = [1442, 2915, 2308, 1640, 2512, 3395, 3145, 3304, 2320, 2584,
               3451, 2184, 2101, 2800, 3298, 1387, 2334, 2079, 3404, 2735]
    paths = ["Libraries/MLXLMCommon/KVCache.swift", "docs/qwen4-throughput.md",
             "Libraries/MLXLMCommon/Evaluate.swift", "docs/qwen4-serving.md"]
    corpus = [tokenizer.encode(Path(f).read_text(), add_special_tokens=False).ids for f in paths]
    manifest = []
    for i, n in enumerate(lengths):
        j = i % len(paths)
        source = corpus[j]
        offset = (len(source) - n - 64) * (1 + i // len(paths)) // 6
        assert offset >= 0
        cut = offset + n - 1
        tokens = [200000] + source[offset:cut]
        target = source[cut:cut+64]
        assert len(tokens) == n and len(target) == 64
        name = f"sample-{n}.json"
        data = (json.dumps(tokens) + "\n").encode()
        (out / name).write_bytes(data)
        manifest.append(dict(name=name, sha256=hashlib.sha256(data).hexdigest(),
                             kind="continuation", length=n, family="swift" if j % 2 == 0 else "docs",
                             source=paths[j], offset=offset, target=target))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
