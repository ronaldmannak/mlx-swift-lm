"""Build a local Flash benchmark variant while sharing MXFP4 expert shards.

Usage: python tools/nemochonk-flash-quantize.py BASE MISTRAL OUTPUT --bits 4
BASE is the mlx-community Flash oQ4e-mtp snapshot. MISTRAL contains the
original BF16 consolidated safetensors. Install mlx and numpy first.
The new directory has symlinks into BASE. Keep both directories in place.
"""

import argparse
import json
import math
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np


def mapping(layer_pattern, key):
    if key == "language_model.model.embed_tokens":
        return ["tok_embeddings.weight"]
    if key == "language_model.lm_head":
        return ["output.weight"]
    _, component, _, number, family, name = key.split(".", 5)
    if component == "mtp":
        if number != "0":
            raise ValueError(f"Unsupported predictor {number}")
        prefix = "mtp_layers.0."
    else:
        attention = [i for i, ch in enumerate(layer_pattern) if ch in "*M"][int(number)]
        # Dense FFNs use a separate sublayer. Shortcut MoEs live on attention.
        dense = family == "mlp" and name in ("w1", "w2")
        if dense and layer_pattern[attention + 1] != "-":
            raise ValueError(f"Expected a dense sublayer for {key}")
        index = attention + int(dense)
        prefix = f"layers.{index}."
    if family == "mlp":
        if name in ("w1", "w2"):
            name = "ffn.ffn." + name
        return [prefix + name + ".weight"]
    parts = {
        "o_proj": ["wo"],
        "qkv_proj": ["wq", "wk", "wv"],
        "wqkv_gate": ["wq", "wk", "wv", "wo_gate"],
        "indexer.wq_b": ["indexer.wq_b"],
    }
    return [prefix + "attention." + field + ".weight" for field in parts[name]]


def header(file):
    with file.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid header")
        return size + 8, json.loads(stream.read(size))


def dense_weights(source):
    seen = set()
    for path in sorted(source.glob("consolidated-*.safetensors")):
        start, fields = header(path)
        size = path.stat().st_size
        for key, field in fields.items():
            if key == "__metadata__" or ".experts." in key or field["dtype"] != "BF16":
                continue
            if not key.endswith(".weight") or len(field["shape"]) != 2:
                continue
            lo, hi = field["data_offsets"]
            shape = tuple(field["shape"])
            if key in seen or min(shape) <= 0:
                raise ValueError(f"Duplicate or empty tensor {key}")
            seen.add(key)
            if lo < 0 or hi - lo != 2 * math.prod(shape) or start + hi > size:
                raise ValueError(f"Invalid offsets for {key}")
            yield key, np.memmap(path, dtype="<u2", mode="r", offset=start + lo, shape=shape)


def build(base, native, output, bits):
    if bits not in (4, 6):
        raise ValueError("Expected 4 or 6 bits")
    base = base.resolve()
    config = json.loads((base / "config.json").read_text())
    pattern = config["text_config"]["hybrid_layer_pattern"]
    quant = config["quantization"]
    index = json.loads((base / "model.safetensors.index.json").read_text())
    groups = {}
    targets = {}
    for key, file in index["weight_map"].items():
        if not file.endswith(".safetensors") or Path(file).name != file:
            raise ValueError(f"Invalid shard name {file}")
        groups.setdefault(file, set()).add(key)
        if not key.startswith("language_model.") or not key.endswith(".scales"):
            continue
        name = key[:-7]
        if ".switch_mlp." in name:
            if quant[name]["mode"] != "mxfp4":
                raise ValueError(f"Expected MXFP4 experts at {name}")
            continue
        if quant[name] != dict(bits=8, group_size=64, mode="affine"):
            raise ValueError(f"Expected affine 8-bit projection at {name}")
        names = mapping(pattern, name)
        for k in names:
            if k not in native or native[k].dtype != np.uint16:
                raise ValueError(f"Missing original BF16 tensor {k}")
        targets[name] = names
    # The preview has 52 attention blocks, 36 MoEs and one predictor.
    if len(targets) != 277:
        raise ValueError(f"Unexpected Flash layout with {len(targets)} projections")

    output.mkdir()
    total = 0
    for file, keys in sorted(groups.items()):
        path = base / file
        _, fields = header(path)
        if keys != set(fields) - {"__metadata__"}:
            raise ValueError(f"Index mismatch in {file}")
        if all(".switch_mlp." in k for k in keys):
            (output / file).symlink_to(path)
            total += sum(fields[k]["data_offsets"][1] - fields[k]["data_offsets"][0] for k in keys)
            continue

        tensors = mx.load(str(path))
        for key in sorted(keys):
            if not key.endswith(".scales") or key[:-7] not in targets:
                continue
            name = key[:-7]
            original = [mx.array(native[k]).view(mx.bfloat16) for k in targets[name]]
            matrix = mx.concatenate(original, axis=0) if len(original) > 1 else original[0]
            rows, groups_per_row = tensors[key].shape
            if matrix.shape != (rows, groups_per_row * 64):
                raise ValueError(f"Shape mismatch for {name}")
            spec = dict(group_size=64, bits=bits, mode="affine")
            packed, scales, biases = mx.quantize(matrix, **spec)
            mx.eval(packed, scales, biases)
            tensors[name + ".weight"] = packed
            tensors[key] = scales
            tensors[name + ".biases"] = biases
            quant[name] = spec
            del matrix, original
        total += sum(x.nbytes for x in tensors.values())
        mx.save_safetensors(str(output / file), tensors, metadata={"format": "mlx"})
        print(f"Q{bits} wrote {file}", flush=True)
        del tensors
        mx.clear_cache()

    for file in (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "chat_template.jinja", "processor_config.json", "preprocessor_config.json",
    ):
        if (base / file).is_file():
            (output / file).symlink_to(base / file)
    index["metadata"]["total_size"] = total
    config["quantization_config"] = quant
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (output / "config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("mistral", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, choices=[4, 6], required=True)
    args = parser.parse_args()
    build(args.base, dict(dense_weights(args.mistral)), args.output, args.bits)
