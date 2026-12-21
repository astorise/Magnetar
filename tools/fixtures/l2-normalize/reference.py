"""Generate CPU F.normalize and logit examples with PyTorch 2.15.0.

Usage: python tools/fixtures/l2-normalize/reference.py
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows = torch.tensor(
    [
        [3.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [3e-13, 4e-13, 0.0, 0.0],
        [-2.0, 1.5, -4.0, 0.25],
    ],
    dtype=torch.float32,
)
head = torch.tensor(
    [[0.2, -0.5, 0.3], [0.1, 0.4, -0.2], [-0.3, 0.2, 0.7], [0.6, -0.1, 0.5]],
    dtype=torch.float32,
)
normalized = F.normalize(rows, p=2.0, dim=-1, eps=1e-12)
wide = ((torch.arange(1536, dtype=torch.int64) * 37) % 509 - 254).float() / 113.0
wide_normalized = F.normalize(wide, p=2.0, dim=-1, eps=1e-12)
wide_indices = [0, 1, 3, 111, 768, 1535]
fixture = {
    "pytorch": torch.__version__,
    "epsilon": 1e-12,
    "input": rows.reshape(-1).tolist(),
    "head": head.reshape(-1).tolist(),
    "normalized": normalized.reshape(-1).tolist(),
    "logits": (normalized @ head).reshape(-1).tolist(),
    "wide_norm": torch.linalg.vector_norm(wide).item(),
    "wide_indices": wide_indices,
    "wide_normalized": wide_normalized[wide_indices].tolist(),
}
destination = Path(__file__).resolve().parents[3] / "magnetar-runtime/fixtures/l2-normalize-reference.json"
destination.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
print(destination)
