"""Generate a tiny mixed Olala reference from the pinned upstream PyTorch code.

Usage: python generate_olala_hybrid_reference.py MODELING.py OUTPUT.json
The weights are synthetic. The upstream block, mixers, expert and geodesic
methods are executed with a small cache adapter. Rebuild the tiny synthetic
checkpoint with --write-checkpoint MODELING.py before updating its oracle.
"""

from __future__ import annotations

import ast
import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "magnetar-runtime/fixtures/olala-tiny.safetensors"
SOURCE_HASH = "357c01b34490ee8650a42a8acdd38bc186bd35863edbbeb4e2bf0746e9b31bcf"


class Cache:
    def __init__(self):
        self.mamba3_angle_states = [None, None]
        self.mamba3_ssm_states = [None, None]
        self.mamba3_k_states = [None, None]
        self.mamba3_v_states = [None, None]
        self.past_length = [0, 0]
        self.raw_key = self.raw_value = self.key = self.value = None

    def get_last_kv(self, layer):
        assert layer == 1
        return self.raw_key, self.raw_value

    def set_last_kv(self, layer, key, value):
        assert layer == 1
        self.raw_key, self.raw_value = key.clone(), value.clone()

    def update(self, key, value, layer):
        assert layer == 1
        self.key = key if self.key is None else torch.cat((self.key, key), dim=1)
        self.value = value if self.value is None else torch.cat((self.value, value), dim=1)
        return self.key, self.value


def block_and_geodesic(path):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_HASH:
        raise ValueError("unexpected Olala source digest")
    tree = ast.parse(source)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    geodesic = classes["OlalaGeodesicNorm"]
    block = classes["OlalaMonoBlock"]
    forward = next(node for node in block.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    forward.decorator_list = []
    module = ast.Module(body=ast.parse("from __future__ import annotations").body + [geodesic, forward],
                        type_ignores=[])
    scope = {"torch": torch, "nn": nn}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope["forward"], scope["OlalaGeodesicNorm"]


def tensor(value):
    value = value.detach().float().contiguous()
    return {"shape": list(value.shape), "data": value.reshape(-1).tolist()}


def make_moe(classes, hidden=4, routed=3, intermediate=4, shared=6, experts=4):
    model = classes["OlalaMoE"].__new__(classes["OlalaMoE"])
    nn.Module.__init__(model)
    model.config = SimpleNamespace(moe_num_active_experts=2, moe_routed_scaling_factor=2.45,
                                   moe_routed_input_dim=routed, moe_shared_expert_gate=False)
    model.moe_gate = nn.Linear(hidden, experts, bias=False)
    model.expert_bias = torch.tensor([0.15, -0.25, 0.35, -0.1])
    model.down_proj = nn.Linear(hidden, routed, bias=False)
    model.up_proj = nn.Linear(routed, hidden, bias=False)
    model.experts = classes["TorchMoEMLP"](routed, intermediate, experts, 2,
                                           activation=lambda x: F.relu(x).square())
    model.shared_experts = classes["OlalaMLP"].__new__(classes["OlalaMLP"])
    nn.Module.__init__(model.shared_experts)
    model.shared_experts.fc_1 = nn.Linear(hidden, shared, bias=False)
    model.shared_experts.fc_2 = nn.Linear(shared, hidden, bias=False)
    return model.eval()


def states(cache):
    return {
        "mamba.angle": tensor(cache.mamba3_angle_states[0].squeeze(0)),
        "mamba.ssm": tensor(cache.mamba3_ssm_states[0].squeeze(0)),
        "mamba.key": tensor(cache.mamba3_k_states[0].squeeze(0)),
        "mamba.input": tensor(cache.mamba3_v_states[0].squeeze(0)),
        "attention.raw-key": tensor(cache.raw_key.squeeze(0).squeeze(0)),
        "attention.raw-value": tensor(cache.raw_value.squeeze(0).squeeze(0)),
        "attention.keys": tensor(cache.key[:, -3:].squeeze(0)),
        "attention.values": tensor(cache.value[:, -3:].squeeze(0)),
    }


def main(source, destination):
    mamba_helpers = runpy.run_path(str(ROOT / "tools/fixtures/olala-mamba3-mixer/reference.py"))
    attention_helpers = runpy.run_path(str(ROOT / "tools/fixtures/olala-differential-attention/reference.py"))
    moe_helpers = runpy.run_path(str(ROOT / "tools/fixtures/olala-moe/reference.py"))
    mamba_class = mamba_helpers["upstream"](source)
    attention_class = attention_helpers["upstream"](source)["OlalaDifferentialTensorProductAttentionV2"]
    moe_classes = moe_helpers["upstream"](source)
    block_forward, geodesic_class = block_and_geodesic(source)
    config = SimpleNamespace(
        hidden_size=4, mamba_mimo_dim=2, mamba_d_state=4, mamba_headdim=2, mamba_ngroups=1,
        normalization_type="rmsnorm", norm_epsilon=1e-6, zero_centered_gamma=True,
        cosnet=False, mamba3_postgate_norm=False, complete_slw=False, slw_wsize=3,
        num_attention_heads=4, num_signal_heads_diff=3, head_dim=2, tpa_rank=2,
        qk_norm=True, softcap_attn=1.4, scalable_softmax=True, token_shift_attn=True,
        scalar_proj_as_hidden_matrix=False, rope_theta=0.0, rope_type="",
        use_completed_p=True, intra_doc_masking=False, xsa=False,
        mixer_gn=False, gate_before_norm=True, gate_type="elementwise", geodesic_update=True,
        skip_mixer_layers=[],
    )
    torch.manual_seed(20261202)
    mixer = mamba_class(config, layer_idx=0).float().eval()
    attention = attention_class(config, layer_idx=1).float().eval()
    moe = [make_moe(moe_classes), make_moe(moe_classes)]
    mixer_proj = [nn.Linear(8, 4, bias=False), nn.Linear(6, 4, bias=False)]
    gate_proj = nn.Linear(4, 6, bias=False)
    geodesic = [[geodesic_class(config, layer) for _ in range(2)] for layer in range(2)]
    embedding = nn.Embedding(11, 4)
    head = nn.Linear(4, 11, bias=False)
    with torch.no_grad():
        for model in [mixer, attention, *moe, *mixer_proj, gate_proj, embedding, head]:
            for parameter in model.parameters():
                parameter.copy_(torch.randn_like(parameter) * 0.2)
        for layer in range(2):
            for part in range(2):
                geodesic[layer][part].scale.fill_(0.8 + 0.1 * layer)
                geodesic[layer][part].bias.fill_(0.02 * (part + 1))

        blocks = []
        for layer, component in enumerate([mixer, attention]):
            block = SimpleNamespace(config=config, layer_idx=layer, lns=1.0, input_norm=nn.Identity(),
                                    postmixer_norm=nn.Identity(), mixer=component,
                                    mixer_proj=mixer_proj[layer], mlp=moe[layer],
                                    geodesic_mixer=geodesic[layer][0], geodesic_mlp=geodesic[layer][1],
                                    use_gate=(layer == 1), num_attention_heads=3, head_dim=2,
                                    gate_proj=gate_proj, gate_bias=1.15, gate_act=F.silu)
            blocks.append(block)
        ids = torch.tensor([[2, 7, 3, 10, 1, 9, 4]])

        def run(tokens, position, cache):
            hidden = F.normalize(embedding(tokens), dim=-1)
            positions = torch.arange(position, position + tokens.shape[1]).unsqueeze(0)
            for block in blocks:
                hidden = block_forward(block, hidden, position_ids=positions, cache_params=cache)
            return head(hidden).squeeze(0)

        # These must all be writable views of the upstream parameters. In
        # particular, view() fails instead of silently copying packed experts.
        p = dict(mixer.named_parameters())
        weights = {
            "token_embedding": embedding.weight, "lm_head": head.weight.T,
            "layers.0.mamba3.in_proj": p["in_proj.weight"].T,
            "layers.0.mamba3.in_proj_dyn": p["in_proj_dyn.weight"].T,
            "layers.0.mamba3.dt_bias": p["dt_bias"],
            "layers.0.mamba3.b_norm": p["B_norm.norm.weight"],
            "layers.0.mamba3.c_norm": p["C_norm.norm.weight"],
            "layers.0.mamba3.q_bias": p["C_bias"].transpose(0, 1),
            "layers.0.mamba3.k_bias": p["B_bias"].transpose(0, 1),
            "layers.0.mamba3.x_proj": p["in_proj_mimo_x"].transpose(0, 1),
            "layers.0.mamba3.z_proj": p["in_proj_mimo_z"].transpose(0, 1),
            "layers.0.mamba3.out_proj": p["out_proj_mimo"].transpose(0, 1),
            "layers.0.mamba3.skip": p["D"],
        }
        p = dict(attention.named_parameters())
        for logical, name in [("query", "c_q"), ("a_key", "W_A_k"), ("b_key", "W_B_k"),
                              ("a_value", "W_A_v"), ("b_value", "W_B_v"), ("shift_key", "shift_proj_k"),
                              ("shift_value", "shift_proj_v"), ("lambda", "lambda_proj")]:
            weights[f"layers.1.attention.{logical}"] = p[name + ".weight"].T
        weights["layers.1.attention.q_norm"] = p["q_norm.norm.weight"]
        weights["layers.1.attention.k_norm"] = p["k_norm.norm.weight"]
        weights["layers.1.attention.softmax_scaler"] = p["softmax_scaler"]
        weights["layers.1.attention.gate_proj"] = gate_proj.weight.T
        for layer in range(2):
            prefix_name = f"layers.{layer}."
            weights[prefix_name + "mixer_proj"] = mixer_proj[layer].weight.T
            for part, name in enumerate(("mixer", "mlp")):
                weights[prefix_name + f"geodesic_{name}.scale"] = geodesic[layer][part].scale.view(1)
                weights[prefix_name + f"geodesic_{name}.bias"] = geodesic[layer][part].bias.view(1)
            model = moe[layer]
            weights.update({
                prefix_name + "moe.router": model.moe_gate.weight.T,
                prefix_name + "moe.routed_down": model.down_proj.weight.T,
                prefix_name + "moe.experts_in": model.experts.experts.weight.permute(2, 0, 1).view(3, -1),
                prefix_name + "moe.experts_out": model.experts.output_experts.weight.permute(2, 0, 1).view(4, -1),
                prefix_name + "moe.selection_bias": model.expert_bias,
                prefix_name + "moe.routed_up": model.up_proj.weight.T,
                prefix_name + "moe.shared.in": model.shared_experts.fc_1.weight.T,
                prefix_name + "moe.shared.out": model.shared_experts.fc_2.weight.T,
            })

        if destination is None:
            save_file({name: value.contiguous() for name, value in weights.items()}, str(CHECKPOINT))
            print(CHECKPOINT)
            return
        checkpoint = load_file(str(CHECKPOINT), device="cpu")
        if checkpoint.keys() != weights.keys():
            raise ValueError("unexpected Olala checkpoint inventory")
        for name, target in weights.items():
            stored = checkpoint[name]
            if stored.dtype != torch.float32 or not torch.equal(stored, target):
                raise ValueError(f"checkpoint differs from seeded upstream weight: {name}")
            target.copy_(stored)

        full_cache = Cache()
        full = run(ids, 0, full_cache)
        full_state = states(full_cache)
        cache = Cache()
        prefix = run(ids[:, :3], 0, cache)
        prefix_state = states(cache)
        steps = []
        for index in range(3, ids.shape[1]):
            output = run(ids[:, index:index + 1], index, cache)
            steps.append({"logits": tensor(output), **states(cache)})
        joined = torch.cat([prefix] + [torch.tensor(step["logits"]["data"]).reshape(1, -1) for step in steps])
        if not torch.allclose(joined, full, atol=3e-5, rtol=2e-5):
            raise AssertionError(f"upstream prefill/decode disagree: {(joined - full).abs().max().item()}")

        fixture = {"ids": ids.reshape(-1).tolist(), "weights": {name: tensor(value) for name, value in weights.items()},
                   "full": tensor(full), "full_state": full_state, "prefix": tensor(prefix),
                   "prefix_state": prefix_state, "steps": steps}
    Path(destination).write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("expected MODELING.py OUTPUT.json")
    if sys.argv[1] == "--write-checkpoint":
        main(sys.argv[2], None)
    else:
        main(sys.argv[1], sys.argv[2])
