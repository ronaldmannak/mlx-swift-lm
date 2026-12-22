#!/usr/bin/env python3
"""Regenerate the tiny LFM3 DFlash2 fixture offline with Python 3.14.

Install torch==2.16.0 transformers==5.22.1 safetensors==0.8.0 numpy==2.5.5.
Supply dflash/model.py from https://github.com/z-lab/dflash at REVISION:
    HF_HUB_OFFLINE=1 python -I tools/lfm3-dflash2-reference.py /path/to/model.py

The upstream PyTorch forward and selector run unmodified on CPU. Keep all five
full-attention layers, taps, block width and top K, but shrink channel counts,
group size, rank and vocabulary. No model downloads or trained weights.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

REVISION = "1a3834c3bcadca24a3b996ef102ec8dd957514a0"
SHA256 = "a001a79f20a93bd911d79dacccb747e39971409926986e0372b54b3fab5e5bfd"
DESTINATION = Path(__file__).resolve().parents[1] / (
    "Tests/MLXLMTests/Resources/lfm3-dflash2-reference.safetensors"
)
# Avoid near ties in both top-K membership and greedy choices on TF32 devices.
SEED = 69
ROWS, OFFSET = 5, 251
HEAD_DIM = 4


def reference(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Expected z-lab/dflash {REVISION} dflash/model.py")
    spec = importlib.util.spec_from_file_location("dflash_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def liquid_weight(name, tensor):
    # Upstream uses split-half RoPE. Export equivalent Liquid adjacent pairs
    # by changing the Q/K output basis, including each per-head norm.
    if name.endswith(("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight")):
        pairs = tensor.reshape(-1, 2, HEAD_DIM // 2, *tensor.shape[1:])
        tensor = pairs.transpose(1, 2).reshape_as(tensor)
    for old, new in (
        ("q_norm.", "q_layernorm."), ("k_norm.", "k_layernorm."),
        ("o_proj.", "out_proj."), ("mlp.gate_proj.", "mlp.w1."),
        ("mlp.down_proj.", "mlp.w2."), ("mlp.up_proj.", "mlp.w3."),
        ("_codebook.weight", "_codebook"),
    ):
        name = name.replace(old, new)
    return f"weights.{name}", tensor


@torch.no_grad()
def generate(model, seed):
    config = model.Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=1, head_dim=HEAD_DIM,
        rms_norm_eps=1e-5, layer_types=["full_attention"] * 5,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )
    config.num_target_layers = 24
    config.is_causal = False
    config.dflash_config = dict(
        block_size=16, conv_kernel_size=2, conv_group_size=4, selector_rank=8,
        selector_top_k=16, mask_token_id=31, target_layer_ids=[2, 6, 10, 18, 22],
    )
    draft = model.DFlash2DraftModel(config).eval()
    tensors = {}
    torch.manual_seed(seed)
    for name, weight in sorted(draft.named_parameters()):
        if "norm.weight" in name:
            weight.normal_(1, 0.08)
        elif "base_kernel" in name:
            weight.normal_(0, 0.10)
            weight[:, 0].add_(0.8)
        elif "codebook" in name:
            weight.normal_(0, 0.6)
        elif "hidden_projection" in name:
            weight.normal_(0, 0.22)
        else:
            weight.normal_(0, 0.09)
        key, value = liquid_weight(name, weight)
        tensors[key] = value

    class RecordContext:
        def update(self, keys, values, index):
            k = keys[:, :, :ROWS]
            pairs = k.unflatten(-1, (2, HEAD_DIM // 2))
            tensors[f"layer{index}.keys"] = pairs.transpose(-2, -1).flatten(-2)
            tensors[f"layer{index}.values"] = values[:, :, :ROWS]
            return keys, values

    for i, layer in enumerate(draft.layers):
        def record(module, args, output, index=i):
            tensors[f"layer{index}.output"] = output
        layer.register_forward_hook(record)

    target = tensors["target_hidden"] = torch.randn(1, ROWS, 5 * config.hidden_size)
    embedding = tensors["embedding"] = torch.randn(config.vocab_size, config.hidden_size) * 0.22
    block = tensors["block"] = torch.tensor([[3] + [31] * 15], dtype=torch.int32)
    hidden = draft(
        position_ids=torch.arange(OFFSET, OFFSET + ROWS + draft.block_size)[None],
        target_hidden=target,
        noise_embedding=torch.nn.functional.embedding(block, embedding),
        past_key_values=RecordContext(),
    )[:, 1:]
    logits = tensors["logits"] = draft.compute_logits(hidden, lambda x: x @ embedding.T)
    tensors["hidden"] = hidden
    selector = draft.candidate_selector
    path, _, _ = selector.select(hidden, logits, block[:, 0], temperature=0)
    tensors["proposal"] = path.int()

    # Evaluate each conditional distribution with its greedy predecessor fixed.
    # A sampled walk would depend on the RNG. Discard the sampled IDs.
    anchors = torch.cat([block[:, :1], path[:, :-1]], dim=1).flatten()
    _, ids, probabilities = selector.select(
        hidden.transpose(0, 1), logits.transpose(0, 1), anchors, temperature=1
    )
    by_id = torch.zeros_like(logits[0]).scatter_(1, ids[:, 0], probabilities[:, 0])
    tensors["probabilities"] = by_id
    return {k: v.contiguous().clone() for k, v in tensors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tensors = generate(reference(args.model), SEED)
    assert not torch.equal(tensors["proposal"], tensors["logits"].argmax(-1))
    assert torch.equal(tensors["proposal"][0], tensors["probabilities"].argmax(-1))
    provenance = dict(source=REVISION, sha256=SHA256, seed=SEED, dtype="float32", offset=OFFSET)
    save_file(tensors, args.output, metadata={"provenance": json.dumps(provenance, sort_keys=True)})


if __name__ == "__main__":
    main()
