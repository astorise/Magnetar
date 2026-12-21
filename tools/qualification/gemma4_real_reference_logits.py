"""transformers reference logits for the real Gemma 4 E2B instruct checkpoint,
greedy, the whole sequence recomputed at every step (no KV cache), in
float32, written as a magnetar.inference-qualification.logit-reference/v1
document.

The bundle is the pinned `google/gemma-4-E2B-it` Hugging Face export
(`config.json` with a nested `text_config`, `model.language_model.*`
tensors, vision and audio towers left out). The script verifies the
downloaded weights and tokenizer against their pinned digests before
trusting them, runs the canonical `Gemma4ForCausalLM` and encodes the
prompt with the checkpoint's own `tokenizer.json`, without special tokens,
as Magnetar's tokenizer encodes it.

Usage: gemma4_real_reference_logits.py <bundle dir> <n_new> <out.json> <prompt text>
Requires torch, transformers (5.23.0 was used), tokenizers, safetensors, numpy.
"""
import hashlib
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

REPO = "google/gemma-4-E2B-it"
REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
WEIGHTS_SHA256 = "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550"
TOKENIZER_SHA256 = "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2"

SNAPSHOT_TOP_K = 32
PREFIX = "model.language_model."


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(step, logits, sampled):
    order = sorted(range(len(logits)), key=lambda t: (-float(logits[t]), t))[:SNAPSHOT_TOP_K]
    top2 = np.sort(logits)[-2:]
    return {"step": step, "sampled_token_id": sampled, "vocab_size": int(len(logits)),
            "top": [{"token_id": int(t), "logit": float(logits[t])} for t in order],
            "full_digest": "sha256:" + hashlib.sha256(logits.astype("<f4").tobytes()).hexdigest(),
            "non_finite_count": int(np.count_nonzero(~np.isfinite(logits)))}, float(top2[1] - top2[0])


def load_model(bundle):
    cfg = json.load(open(f"{bundle}/config.json"))
    text = dict(cfg.get("text_config", cfg))
    text.pop("dtype", None)
    text["model_type"] = "gemma4_text"
    # Memory-bounded loading: the BF16 weights are 10.2 GB and their f32
    # copies 20.5 GB, which together exceed the runner's host memory.
    # Construct directly in BF16, let the loaded tensors BECOME the
    # parameters (assign=True, no copy), then upcast one parameter at a
    # time so the total grows monotonically from 10.2 to 20.5 GB instead
    # of peaking at their sum.
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Gemma4ForCausalLM(Gemma4TextConfig(**text)).eval()
    finally:
        torch.set_default_dtype(previous_dtype)
    tensors = load_file(f"{bundle}/model.safetensors")
    state = {}
    for name, value in tensors.items():
        if not name.startswith(PREFIX):
            continue  # vision / audio towers are not part of the text decoder
        state["model." + name[len(PREFIX):]] = value
    # Tied output head: `lm_head.weight` is the embedding table.
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [m for m in missing if m != "lm_head.weight"]
    if missing or unexpected:
        raise SystemExit(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
    del tensors, state
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.data = parameter.data.float()
        for buffer in model.buffers():
            if buffer.is_floating_point():
                buffer.data = buffer.data.float()
    return model


def main():
    bundle, n_new, out_path, prompt_text = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    if sha256_file(f"{bundle}/model.safetensors") != WEIGHTS_SHA256:
        raise SystemExit("model.safetensors does not match the pinned digest")
    if sha256_file(f"{bundle}/tokenizer.json") != TOKENIZER_SHA256:
        raise SystemExit("tokenizer.json does not match the pinned digest")
    prompt = Tokenizer.from_file(f"{bundle}/tokenizer.json").encode(
        prompt_text, add_special_tokens=False).ids
    print("prompt", prompt, flush=True)
    model = load_model(bundle)
    generated, steps = [], []
    with torch.no_grad():
        for step in range(n_new):
            ids = torch.tensor([prompt + generated], dtype=torch.long)
            # An explicit index keeps `transformers` from slicing the sequence
            # before its KV-shared layers (an optimisation that assumes
            # per-layer inputs exist); every position is still computed.
            keep = torch.tensor([ids.shape[1] - 1])
            logits = model(input_ids=ids, logits_to_keep=keep).logits[0, -1].float().numpy()
            sampled = int(np.argmax(logits))
            snap, margin = snapshot(step, logits, sampled)
            steps.append(snap)
            generated.append(sampled)
            print(f"step {step}: token {sampled} logit {logits[sampled]:.4f} margin {margin:.4f}",
                  flush=True)
    corpus = {
        "schema_version": "magnetar.inference-qualification.logit-reference/v1",
        "checkpoint": {
            "name": REPO,
            "revision": REVISION,
            "weights_digest": "sha256:" + WEIGHTS_SHA256,
            "digest_verified": True,
        },
        "provider": "transformers-f32",
        "dtype": "f32",
        "prompt_token_ids": prompt,
        "generated_token_ids": generated,
        "steps": steps,
    }
    with open(out_path, "w") as f:
        json.dump(corpus, f, indent=2)
        f.write("\n")
    print("generated", generated)


if __name__ == "__main__":
    main()
