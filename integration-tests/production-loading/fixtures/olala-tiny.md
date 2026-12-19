# Tiny Olala checkpoint fixture

`magnetar-runtime/fixtures/olala-tiny.safetensors` is a small, synthetic F32
checkpoint for the mixed Olala fixture. Its SHA-256 is
`e8b420c973d1f143d8a85802c9df0725fb18ad349bee318fde4b814c0701575e`. It contains the same canonical tensor
names and shapes as the `weights` map in `olala-hybrid-reference.json`; it is
not a downloaded or production checkpoint. The Safetensors writer sorts tensor
names lexicographically (the Rust `BTreeMap` order), writes F32 values in
little-endian form, and emits no metadata.

The reference JSON remains the independent PyTorch oracle for logits and
recurrent/attention states. During reference generation, the script builds the
upstream PyTorch modules with the deterministic seed, checks every canonical
checkpoint name, shape and value against those module weights, reloads every
tensor from Safetensors into its corresponding module (including transposes,
permutations, reshapes, and parameter/buffer handling), then executes the
upstream model to produce the JSON oracle. This verifies checkpoint-to-module
reconstruction without making the JSON derive its expected outputs from the
Magnetar implementation.

## Recreate the fixture

From the repository root, create a Python environment and install the pinned
reference dependencies:

```powershell
python -m venv target/olala-venv
target/olala-venv/Scripts/python -m pip install torch==2.15.0 einops==0.8.2 safetensors==0.8.0 numpy
```

Download the exact upstream source to `target/modeling_olala.py` and verify its
SHA-256 before use:

```powershell
Invoke-WebRequest -Uri https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/b40f8165ee2254c18601220e19842600c6d91794/modeling_olala.py -OutFile target/modeling_olala.py
Get-FileHash target/modeling_olala.py -Algorithm SHA256
```

Expected source SHA-256:
`357c01b34490ee8650a42a8acdd38bc186bd35863edbbeb4e2bf0746e9b31bcf`.

Generate the checkpoint from the deterministic tiny upstream module weights,
then generate the independent PyTorch reference from that checkpoint:

```powershell
target/olala-venv/Scripts/python integration-tests/production-loading/fixtures/generate_olala_hybrid_reference.py --write-checkpoint target/modeling_olala.py
target/olala-venv/Scripts/python integration-tests/production-loading/fixtures/generate_olala_hybrid_reference.py target/modeling_olala.py magnetar-runtime/fixtures/olala-hybrid-reference.json
```

The second command checks the source digest and validates all checkpoint
tensors before running the upstream PyTorch prefill and cached decode. The
generated JSON is expected to be identical to the checked-in oracle after
normalizing line endings. No real model weights or GPU are needed.
