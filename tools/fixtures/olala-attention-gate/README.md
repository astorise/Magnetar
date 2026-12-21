The tiny fixture checks the f32 composition `branch * silu(gate + 1.15)`.
It uses deterministic synthetic inputs and PyTorch's f32 operations. It does
not qualify a complete Olala attention block, checkpoint or GPU Provider.

Regenerate with PyTorch:

```sh
python tools/fixtures/olala-attention-gate/reference.py
```
