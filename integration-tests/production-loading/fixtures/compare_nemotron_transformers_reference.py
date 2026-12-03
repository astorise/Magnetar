"""Compare a synthetic mixed graph fixture with pinned Transformers PyTorch.

Usage: python compare_nemotron_transformers_reference.py MODELING.py

The source is hash-checked and its actual layer definitions are executed with
lightweight integration decorators removed. The cache below implements the
ordinary, non-recording CPU cache interface for this tiny test only. No real
checkpoint or upstream Python package installation is required.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


MODEL_HASH = "e469efaf59df2a3a3d2b373fac5fb09cc3e9298a523c793bf650c54bedb05894"
ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "magnetar-runtime/fixtures/nemotron-hybrid-reference.json"


class Cache:
    """The subset of Transformers' dynamic cache used by the four test blocks."""

    def __init__(self):
        self.conv = None
        self.recurrent = None
        self.key = None
        self.value = None
        self.count = 0

    def get_conv_state(self, layer_idx, state_idx=0):
        assert (layer_idx, state_idx) == (0, 0)
        return self.conv

    def update_conv_state(self, value, layer_idx, state_idx=0, conv_kernel_size=None):
        assert (layer_idx, state_idx, conv_kernel_size) == (0, 0, 3)
        self.count += value.shape[-1]
        if self.conv is None:
            full = F.pad(value, (max(0, conv_kernel_size - value.shape[-1]), 0))
        else:
            full = torch.cat((self.conv, value), dim=-1)
        self.conv = full[..., -conv_kernel_size:].clone()
        return full

    def get_recurrent_state(self, layer_idx, state_idx=0):
        assert (layer_idx, state_idx) == (0, 0)
        return self.recurrent

    def update_recurrent_state(self, value, layer_idx, state_idx=0):
        assert (layer_idx, state_idx) == (0, 0)
        self.recurrent = value.clone()
        return self.recurrent

    def get_recurrent_states_to_keep(self, layer_idx):
        assert layer_idx == 0
        return 0

    def is_recording_past(self, layer_idx):
        assert layer_idx == 0
        return False

    def increase_count(self, layer_idx, state_idx):
        assert (layer_idx, state_idx) == (0, 0)
        self.count += 1

    def update(self, key, value, layer_idx, **kwargs):
        assert layer_idx == 1
        self.key = key if self.key is None else torch.cat((self.key, key), dim=-2)
        self.value = value if self.value is None else torch.cat((self.value, value), dim=-2)
        return self.key, self.value


def load_reference(path):
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != MODEL_HASH:
        raise ValueError(f"unexpected Transformers model source SHA-256: {digest}")
    names = {
        "NemotronHRMSNormGated", "causal_conv1d_update", "causal_conv1d_fn",
        "causal_conv1d_forward", "apply_mask_to_padding_states", "pad_tensor_by_size",
        "reshape_into_chunks", "segment_sum", "mamba2_selective_state_update",
        "mamba2_chunk_scan", "mamba2_scan_forward", "mamba2_split_conv1d_scan_combined",
        "NemotronHMamba2Mixer", "NemotronHRMSNorm", "NemotronHMLP", "NemotronHExperts",
        "NemotronHMoE", "NemotronHTopkRouter", "repeat_kv", "eager_attention_forward",
        "NemotronHAttention", "NemotronHBlock",
    }
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("missing or changed upstream definitions")
    for node in nodes:
        for item in ast.walk(node):
            if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                item.decorator_list = []
    scope = {
        "torch": torch, "nn": nn, "F": F,
        "ACT2FN": {"silu": F.silu, "relu2": lambda x: F.relu(x).square()},
        "GradientCheckpointingLayer": nn.Module,
        "init": SimpleNamespace(copy_=lambda dst, src: dst.copy_(src),
                                ones_=lambda value: value.fill_(1)),
        "ALL_ATTENTION_FUNCTIONS": SimpleNamespace(get_interface=lambda _name, default: default),
    }
    module = ast.Module(body=ast.parse("from __future__ import annotations").body + nodes,
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    scope["MIXER_TYPES"] = {
        "linear_attention": scope["NemotronHMamba2Mixer"],
        "full_attention": scope["NemotronHAttention"],
        "mlp": scope["NemotronHMLP"],
        "moe": scope["NemotronHMoE"],
    }
    return scope


def reference_tensor(value):
    return torch.tensor(value["data"], dtype=torch.float32).reshape(value["shape"])


def close(actual, expected, label):
    expected = reference_tensor(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: shape {actual.shape} != {expected.shape}")
    if not torch.allclose(actual, expected, atol=4e-6, rtol=2e-6):
        raise AssertionError(f"{label}: max error {(actual - expected).abs().max().item()}")


def make_model(scope, fixture):
    layers = ["linear_attention", "full_attention", "mlp", "moe"]
    config = SimpleNamespace(
        hidden_size=5, intermediate_size=3, num_attention_heads=1, num_key_value_heads=1,
        head_dim=5, attention_dropout=0.0, _attn_implementation="eager",
        mamba_num_heads=4, mamba_head_dim=2, ssm_state_size=3, n_groups=2,
        conv_kernel=3, chunk_size=4, use_conv_bias=True, use_bias=False,
        mamba_hidden_act="silu", layer_norm_epsilon=1e-5,
        time_step_limit=(0.0, float("inf")), use_mamba_kernels=True,
        mlp_bias=False, mlp_hidden_act="relu2", n_routed_experts=4, num_local_experts=4,
        moe_intermediate_size=3, moe_shared_expert_intermediate_size=6,
        moe_latent_size=None, num_experts_per_tok=2, routed_scaling_factor=2.5,
        n_group=1, topk_group=1, norm_topk_prob=True,
        layers_block_type=layers, layer_types=layers,
    )
    weights = {name: reference_tensor(value) for name, value in fixture["weights"].items()}
    blocks = [scope["NemotronHBlock"](config, i).eval() for i in range(len(layers))]
    final_norm = scope["NemotronHRMSNorm"](5, eps=1e-5).eval()

    def copy(dst, name, transform=lambda value: value):
        value = transform(weights[name])
        if dst.shape != value.shape:
            raise ValueError(f"{name}: shape {value.shape} != {dst.shape}")
        dst.copy_(value)

    for i, block in enumerate(blocks):
        copy(block.norm.weight, f"layers.{i}.norm")
    mamba = blocks[0].mixer
    for attr, name in [("in_proj", "in_proj"), ("out_proj", "out_proj")]:
        copy(getattr(mamba, attr).weight, f"layers.0.mamba2.{name}", torch.t)
    copy(mamba.conv1d.weight, "layers.0.mamba2.conv", lambda x: x.unsqueeze(1))
    copy(mamba.conv1d.bias, "layers.0.mamba2.conv_bias")
    for attr, name in [("dt_bias", "dt_bias"), ("A_log", "a_log"), ("D", "d")]:
        copy(getattr(mamba, attr), f"layers.0.mamba2.{name}")
    copy(mamba.norm.weight, "layers.0.mamba2.norm")
    attention = blocks[1].mixer
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        copy(getattr(attention, name).weight, f"layers.1.attention.{name}", torch.t)
    dense = blocks[2].mixer
    copy(dense.up_proj.weight, "layers.2.mlp.in", torch.t)
    copy(dense.down_proj.weight, "layers.2.mlp.out", torch.t)
    moe = blocks[3].mixer
    copy(moe.gate.weight, "layers.3.moe.router", torch.t)
    copy(moe.gate.e_score_correction_bias, "layers.3.moe.selection_bias")
    copy(moe.experts.up_proj, "layers.3.moe.experts_in",
         lambda x: torch.stack([part.T for part in x.split(3, dim=1)]))
    copy(moe.experts.down_proj, "layers.3.moe.experts_out",
         lambda x: torch.stack([part.T for part in x.split(5, dim=1)]))
    copy(moe.shared_experts.up_proj.weight, "layers.3.moe.shared.in", torch.t)
    copy(moe.shared_experts.down_proj.weight, "layers.3.moe.shared.out", torch.t)
    copy(final_norm.weight, "final_norm")
    return blocks, final_norm, weights


def run(blocks, final_norm, weights, ids, cache):
    previous = cache.count
    length = len(ids)
    query = torch.arange(previous, previous + length)[:, None]
    keys = torch.arange(previous + length)[None, :]
    mask = torch.zeros((1, 1, length, previous + length))
    mask.masked_fill_(keys > query, float("-inf"))
    hidden = F.embedding(torch.tensor([ids]), weights["token_embedding"])
    for block in blocks:
        hidden = block(hidden, cache=cache,
                       attention_mask=mask if block.block_type == "full_attention" else None,
                       use_cache=True)
    return F.linear(final_norm(hidden), weights["lm_head"].T)


def check_state(cache, expected, label):
    for name, actual in (("conv", cache.conv.unsqueeze(0)),
                         ("ssm", cache.recurrent.unsqueeze(0)),
                         ("keys", cache.key), ("values", cache.value)):
        close(actual, expected[name], f"{label} {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_source", type=Path)
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    scope = load_reference(args.model_source)
    with torch.no_grad():
        blocks, norm, weights = make_model(scope, fixture)
        ids = fixture["ids"]
        cache = Cache()
        close(run(blocks, norm, weights, ids[:4], cache), fixture["prefix"], "prefix")
        check_state(cache, fixture["prefix_state"], "prefix")
        for position, expected in enumerate(fixture["steps"], start=4):
            close(run(blocks, norm, weights, ids[position:position + 1], cache),
                  expected["logits"], f"step {position}")
            check_state(cache, expected, f"step {position}")
        full_cache = Cache()
        close(run(blocks, norm, weights, ids, full_cache), fixture["full"], "full")
        check_state(full_cache, fixture["steps"][-1], "full")
        chunk_cache = Cache()
        chunks = [run(blocks, norm, weights, ids[a:b], chunk_cache)
                  for a, b in ((0, 3), (3, 5), (5, len(ids)))]
        close(torch.cat(chunks, dim=1), fixture["full"], "chunk continuation")
        check_state(chunk_cache, fixture["steps"][-1], "chunk continuation")
        reset_cache = Cache()
        close(run(blocks, norm, weights, ids[:4], reset_cache), fixture["prefix"], "fresh session")
        check_state(reset_cache, fixture["prefix_state"], "fresh session")
    print("Transformers blocks agree with the synthetic fixture for full prefill, cached steps, chunks and a fresh session.")


if __name__ == "__main__":
    main()
