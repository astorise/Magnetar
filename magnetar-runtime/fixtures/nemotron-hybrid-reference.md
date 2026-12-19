# Synthetic mixed Nemotron-H reference

`nemotron-hybrid-reference.json` contains deterministic synthetic weights,
token IDs, logits and states. The generator executes the actual PyTorch
Mamba-2 mixer, attention, dense MLP, router, MoE and RMSNorm definitions from
the pinned NVIDIA model source (SHA-256
`52273a23a2c768ffe5938e96f6832afd762029293a8be9bfed886757ba6a39b5`), and
the gated normalization reference from mamba-ssm v2.2.4 (SHA-256
`eb6252e247b90f1c8a75946efbc1a221e0c4da701b6757ddae49f3495cf7a42f`).
It uses a cache shim for the source's inconsistent cache interface. Its
composition passes attention history explicitly; the pinned whole-model block
does not. This fixture therefore validates that explicit composition, not
cached equivalence to the unmodified whole-model block.

The real Wasmtime Component builds a four-block graph for these weights. The
Reference CPU test compares full prefill, a shorter prefill followed by four
cached steps, convolution and SSM states, attention K/V, and a new session
after release. While the first cache remains live at position seven, a second
session independently prefills to position four and decodes to position five.
After releasing the second session, the first continues from its original KV
history to position eight and matches the upstream logits, recurrent states
and attention K/V. The test checks the upstream singleton axes before
comparing the corresponding CPU shapes. For example, each K/V tensor has
shape `[1, 1, n, 5]` in PyTorch and `[n, 5]` in the Runtime. The test also
executes two prefill chunks and compares logits and both recurrent and
attention states at each boundary with the upstream composition. It rejects
unsupported position settings and missing weights.
The fixture does not contain checkpoint weights and does not qualify checkpoint
loading, native BF16 arithmetic or GPU execution.

A separate check runs the same synthetic weights and tokens through the
`NemotronHBlock` and mixer definitions in the Transformers source at commit
[`e742ccf13e3fd2284675c55cea113e7f5b265af6`](https://github.com/huggingface/transformers/blob/e742ccf13e3fd2284675c55cea113e7f5b265af6/src/transformers/models/nemotron_h/modeling_nemotron_h.py)
(SHA-256 `e469efaf59df2a3a3d2b373fac5fb09cc3e9298a523c793bf650c54bedb05894`).
Unlike the pinned NVIDIA whole-model block, this implementation forwards its
cache and attention mask to the attention layer. The check compares logits and
the convolution, SSM and attention K/V states for full prefill, a prefix and
four cached steps, chunked continuation and a fresh session. It executes the
upstream layer methods with integration decorators removed, supplies a small
test cache implementing the non-recording dynamic-cache interface, and builds
the causal mask explicitly. It covers the fixture's single selected expert
group, unpadded f32 inputs and zero-to-unbounded Mamba time-step limit only.
It does not execute Transformers' full model or cache implementation, prove
equivalence to the pinned NVIDIA block, or qualify the real checkpoint.

Reproduce this separate check with PyTorch and the unmodified source file:

```sh
python integration-tests/production-loading/fixtures/compare_nemotron_transformers_reference.py \
  /path/to/transformers/modeling_nemotron_h.py
```

Reproduce with PyTorch, Transformers and einops, supplying the two verified
source files:

```sh
python integration-tests/production-loading/fixtures/generate_nemotron_hybrid_reference.py \
  /path/to/modeling_nemotron_h.py /path/to/layernorm_gated.py \
  magnetar-runtime/fixtures/nemotron-hybrid-reference.json
```
