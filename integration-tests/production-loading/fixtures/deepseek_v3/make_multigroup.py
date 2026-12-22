"""A tiny random DeepSeek-V3 bundle whose router selects between expert
groups, with well-scaled weights, and its transformers reference logits.

The existing `tiny-top1`/`tiny-top2` fixtures (derived from the Kimi
fixtures) declare a single expert group, so they never exercise a choice
between groups. This one declares `n_group = 2` with `topk_group = 1`:
only the best-scoring group's experts are eligible, so a router that
ignored the groups would pick different experts. The generator checks that
sensitivity directly (the group-limited selection differs from a plain
top-k at least once) and refuses to write a fixture that would not catch
the difference.

Run with PyTorch and Transformers 5.23.0 (the native
`DeepseekV3ForCausalLM`, whose router is V3's sigmoid/noaux_tc group-
limited one). Usage: make_multigroup.py <out_dir>
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

VOCAB = 64
PROMPT = [4, 12, 7, 19]
STEPS = 6
TOP_K = 32


def config():
    rope = {"rope_type": "yarn", "rope_theta": 100.0, "factor": 4.0,
            "original_max_position_embeddings": 16, "beta_fast": 4.0, "beta_slow": 1.0,
            "mscale": 1.0, "mscale_all_dim": 1.0}
    return DeepseekV3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        n_shared_experts=1, n_routed_experts=8, num_experts_per_tok=2,
        first_k_dense_replace=1, n_group=2, topk_group=1,
        kv_lora_rank=12, q_lora_rank=8, qk_nope_head_dim=6, qk_rope_head_dim=4, v_head_dim=5,
        max_position_embeddings=256, tie_word_embeddings=False, rms_norm_eps=1e-6,
        norm_topk_prob=True, routed_scaling_factor=2.5,
        rope_parameters=rope, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        num_mtp_layers=0,
    )


def scaled_init(model, seed):
    g = torch.Generator().manual_seed(seed)
    normal = lambda shape, std: torch.randn(shape, generator=g) * std
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name == "model.embed_tokens.weight":
                p.copy_(normal(p.shape, 1.0))
            elif name == "model.norm.weight":
                p.copy_(3.0 + normal(p.shape, 0.3))
            elif p.ndim == 1:
                p.copy_(1.0 + normal(p.shape, 0.2))
            elif name.endswith("mlp.gate.weight"):
                # Decisive but not degenerate routing.
                p.copy_(normal(p.shape, 1.0))
            else:
                p.copy_(normal(p.shape, p.shape[-1] ** -0.5))
        # The selection-only bias, large enough to move experts across
        # groups. It is a buffer, not a parameter.
        router = model.model.layers[1].mlp.gate
        router.e_score_correction_bias.copy_(normal(router.e_score_correction_bias.shape, 0.5))


def group_limited_selection_differs(model):
    """Whether the group-limited top-2 differs from a plain top-2 at least
    once over the prompt's positions, so the fixture can catch a router
    that ignores the groups."""
    captured = {}

    def hook(module, args, output):
        captured["logits"] = output[0].detach().float().cpu().numpy()

    handle = model.model.layers[1].mlp.gate.register_forward_hook(hook)
    with torch.no_grad():
        model(input_ids=torch.tensor([PROMPT]), use_cache=False)
    handle.remove()
    logits = captured["logits"]
    bias = model.model.layers[1].mlp.gate.e_score_correction_bias.detach().float().cpu().numpy()
    scores = 1.0 / (1.0 + np.exp(-logits))
    choice = scores + bias[None, :]
    experts = choice.shape[1]
    groups = 2
    per_group = experts // groups
    for row in choice:
        grouped = row.reshape(groups, per_group)
        group_scores = np.sort(grouped, axis=1)[:, -2:].sum(axis=1)
        best_group = int(np.argmax(group_scores))
        masked = np.where(
            np.arange(experts) // per_group == best_group, row, -np.inf)
        limited = set(np.argsort(masked)[-2:])
        plain = set(np.argsort(row)[-2:])
        if limited != plain:
            return True
    return False


def main():
    out = sys.argv[1]
    model = None
    for seed in range(1, 50):
        torch.manual_seed(0)
        candidate = DeepseekV3ForCausalLM(config()).float().eval()
        scaled_init(candidate, seed)
        if group_limited_selection_differs(candidate):
            model = candidate
            print(f"seed {seed}: the group-limited selection differs from a plain top-2")
            break
    if model is None:
        raise SystemExit("no seed made the group selection matter; adjust the bias scale")
    model.save_pretrained(out, safe_serialization=True)
    # The native config does not declare the routing method; the loader
    # reads these two keys to select the sigmoid/noaux_tc group-limited
    # router the reference above actually ran.
    config_path = os.path.join(out, "config.json")
    with open(config_path) as f:
        config_json = json.load(f)
    assert config_json["model_type"] == "deepseek_v3"
    config_json["topk_method"] = "noaux_tc"
    config_json["scoring_func"] = "sigmoid"
    with open(config_path, "w") as f:
        json.dump(config_json, f, indent=2)
        f.write("\n")
    vocab = {f"t{i}": i for i in range(VOCAB)}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
        "decoder": None, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"},
    }
    with open(os.path.join(out, "tokenizer.json"), "w") as f:
        json.dump(tokenizer, f)
    with open(os.path.join(out, "tokenizer_config.json"), "w") as f:
        json.dump({}, f)
    generated, steps = [], []
    with torch.no_grad():
        for step in range(STEPS):
            logits = model(
                input_ids=torch.tensor([PROMPT + generated]), use_cache=False
            ).logits[0, -1].float().numpy()
            sampled = int(np.argmax(logits))
            order = sorted(range(len(logits)), key=lambda token: (-float(logits[token]), token))[:TOP_K]
            steps.append({
                "step": step, "sampled_token_id": sampled, "vocab_size": len(logits),
                "top": [{"token_id": token, "logit": float(logits[token])} for token in order],
                "full_digest": "sha256:" + hashlib.sha256(logits.astype("<f4").tobytes()).hexdigest(),
                "non_finite_count": int(np.count_nonzero(~np.isfinite(logits))),
            })
            generated.append(sampled)
            print(f"step {step}: token {sampled} logit {logits[sampled]:.4f}")
    reference = {
        "schema_version": "magnetar.inference-qualification.logit-reference/v1",
        "checkpoint": {"name": "tiny-deepseek-v3-multigroup", "revision": None,
                       "weights_digest": "sha256:" + hashlib.sha256(
                           open(os.path.join(out, "model.safetensors"), "rb").read()).hexdigest(),
                       "digest_verified": True},
        "provider": "transformers-5.23-deepseekv3", "dtype": "f32", "prompt_token_ids": PROMPT,
        "generated_token_ids": generated, "steps": steps,
    }
    with open(os.path.join(out, "reference.json"), "w") as f:
        json.dump(reference, f, indent=2)
        f.write("\n")
    print(out, generated)


if __name__ == "__main__":
    main()
