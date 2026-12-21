"""Generate a tiny f32 reference for Olala's offset SiLU attention gate."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F


gate = torch.tensor([[-2.0, -1.0, 0.0], [0.2, 0.9, 3.0]], dtype=torch.float32)
branch = torch.tensor([[0.4, -0.5, 1.2], [-1.3, 0.7, 2.1]], dtype=torch.float32)
offset = 1.15
shifted = gate + offset
activated = F.silu(shifted)
fixture = {
    "offset": offset,
    "gate": gate.flatten().tolist(),
    "branch": branch.flatten().tolist(),
    "shifted": shifted.flatten().tolist(),
    "activated": activated.flatten().tolist(),
    "output": (branch * activated).flatten().tolist(),
}
destination = Path(__file__).resolve().parents[3] / "magnetar-runtime/fixtures/olala-attention-gate-reference.json"
destination.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
print(destination)
