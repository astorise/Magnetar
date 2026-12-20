"""Derive a DeepSeek-V3 loader fixture from the pinned upstream Kimi fixture.

Run with argument 1 or 2 after generating ../kimi/tiny-top1 and tiny-top2
with ../kimi/make_reference.py.
Only the model family and Kimi-specific, unused rotary buffers change.
"""

import json
import hashlib
from pathlib import Path
import shutil
import struct
import sys

top_k = int(sys.argv[1])
if top_k not in (1, 2):
    raise ValueError("top_k must be 1 or 2")
source = Path(__file__).resolve().parents[1] / "kimi" / f"tiny-top{top_k}"
target = Path(__file__).resolve().parent / f"tiny-top{top_k}"
target.mkdir(exist_ok=True)
for name in ("reference.json", "tokenizer.json", "tokenizer_config.json"):
    shutil.copyfile(source / name, target / name)

config = (source / "config.json").read_text()
assert config.count('"model_type": "kimi_k2"') == 1
(target / "config.json").write_text(
    config.replace('"model_type": "kimi_k2"', '"model_type": "deepseek_v3"')
)

data = (source / "model.safetensors").read_bytes()
header_length = struct.unpack_from("<Q", data)[0]
header = json.loads(data[8 : 8 + header_length])
payload = data[8 + header_length :]
new_header = {}
new_payload = bytearray()
removed = 0
for name, info in header.items():
    if name == "__metadata__":
        new_header[name] = info
        continue
    if name.endswith(".self_attn.rotary_emb.inv_freq"):
        assert info["dtype"] == "BF16" and info["shape"] == [56]
        removed += 1
        continue
    start, end = info["data_offsets"]
    new_start = len(new_payload)
    new_payload.extend(payload[start:end])
    new_header[name] = {**info, "data_offsets": [new_start, len(new_payload)]}
assert removed == 2
encoded = json.dumps(new_header, separators=(",", ":")).encode()
encoded += b" " * (-len(encoded) % 8)
weights = struct.pack("<Q", len(encoded)) + encoded + new_payload
(target / "model.safetensors").write_bytes(weights)

reference = json.loads((target / "reference.json").read_text())
reference["checkpoint"]["name"] = f"tiny-deepseek-v3-fp8-top{top_k}"
reference["checkpoint"]["weights_digest"] = "sha256:" + hashlib.sha256(weights).hexdigest()
(target / "reference.json").write_text(json.dumps(reference, indent=2) + "\n")
