"""transformers reference logits for the real DeepSeek-V2-Lite-Chat checkpoint,
greedy, the whole sequence recomputed at every step (no KV cache), written as
a magnetar.inference-qualification.logit-reference/v1 document.

The bundle is the pinned `deepseek-ai/DeepSeek-V2-Lite-Chat` Hugging Face
export (four BF16 safetensors shards, about 31.4 GB). The script verifies
every shard against its pinned digest before trusting it. The weights do not
fit in one Device's memory, so the model is sharded across the available
GPUs and the host with accelerate's device_map; it stays in bfloat16 (an
f32 copy would need about 63 GB), and each step's logits are cast to f32 for
the snapshots.

The prompt is encoded with the checkpoint's own `tokenizer.json`: the
declared beginning-of-sequence token first, then the raw encoding, as
Magnetar encodes a plain-text prompt.

Usage: deepseek_v2_real_reference_logits.py <bundle dir> <n_new> <out.json> <prompt text> [max_memory]
  max_memory: optional comma-separated device:size list for accelerate, e.g.
  "0:10GiB,1:10GiB,cpu:24GiB". Omit it to let accelerate balance on its own.
Requires torch, transformers (5.23.0 was used), accelerate, tokenizers, numpy.
"""
import hashlib
import json
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import DeepseekV2ForCausalLM

REPO = "deepseek-ai/DeepSeek-V2-Lite-Chat"
REVISION = "85864749cd611b4353ce1decdb286193298f64c7"
SHARDS = [
    ("model-00001-of-000004.safetensors",
     "a314b79a30810b1038f9db08345178e16fb5742aa266c4a3dc05054c59800082"),
    ("model-00002-of-000004.safetensors",
     "b0bd088feada0af954614da3a5b179c4d4d5d8bb2482ec83194d101f3fe91796"),
    ("model-00003-of-000004.safetensors",
     "d31b192e488f0b3a04e007d842c3c9ba5783d944cb1cc27402fe8b8bb837c490"),
    ("model-00004-of-000004.safetensors",
     "304499be0ea06bf8a3937d7a3cc515bc3738dbd288bdd0bbc1b2d3560fce4930"),
]

SNAPSHOT_TOP_K = 32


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


def prompt_ids(bundle, prompt_text):
    """The prompt the way production encodes it: the declared beginning-of-
    sequence token first, then the raw encoding."""
    tokenizer = Tokenizer.from_file(f"{bundle}/tokenizer.json")
    ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
    config = json.load(open(f"{bundle}/tokenizer_config.json"))
    bos = config.get("bos_token")
    if isinstance(bos, dict):
        bos = bos.get("content")
    if bos:
        bos_id = tokenizer.token_to_id(bos)
        if bos_id is None:
            raise SystemExit(f"tokenizer_config.json declares bos_token {bos!r} but the tokenizer lacks it")
        ids = [bos_id] + ids
    return ids


def main():
    bundle, n_new, out_path, prompt_text = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    max_memory = None
    if len(sys.argv) > 5:
        max_memory = {}
        for entry in sys.argv[5].split(","):
            device, size = entry.split(":")
            max_memory[device if device == "cpu" else int(device)] = size
    combined = hashlib.sha256()
    for name, pinned in SHARDS:
        actual = sha256_file(f"{bundle}/{name}")
        if actual != pinned:
            raise SystemExit(f"{name} does not match its pinned digest")
        with open(f"{bundle}/{name}", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                combined.update(chunk)
    weights_digest = "sha256:" + combined.hexdigest()
    prompt = prompt_ids(bundle, prompt_text)
    print("prompt", prompt, flush=True)
    kwargs = {"dtype": torch.bfloat16, "device_map": "balanced"}
    if max_memory:
        kwargs["max_memory"] = max_memory
    model = DeepseekV2ForCausalLM.from_pretrained(bundle, **kwargs).eval()
    generated, steps = [], []
    with torch.no_grad():
        for step in range(n_new):
            ids = torch.tensor([prompt + generated], dtype=torch.long).to(model.device)
            logits = model(input_ids=ids).logits[0, -1].float().cpu().numpy()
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
            "weights_digest": weights_digest,
            "digest_verified": True,
        },
        "provider": "transformers-bf16",
        "dtype": "bf16",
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
