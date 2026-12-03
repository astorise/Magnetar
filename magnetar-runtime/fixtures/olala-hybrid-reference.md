# Synthetic mixed Olala reference

`olala-hybrid-reference.json` contains synthetic f32 weights and token IDs for
two ordered blocks: a Mamba-3 mixer and a differential TPA mixer, each followed
by the routed/shared expert network and its geodesic residual updates. The
generator executes the pinned upstream PyTorch block, mixer, attention, expert
and geodesic methods, using a small cache adapter for their state interfaces.
It records full prefill, a prefix and four single-token cached steps, together
with the separate Mamba, raw token-shift and bounded attention-history states.

The Runtime test executes the graph built by the experimental Olala Component
at commit `0a317a1b810574ca738ec89dbc52bee761578d7e` through Wasmtime and the
reference CPU Provider. The Component fixture SHA-256 is
`cf68eccfcf5fd658f7f144a843d8fe031d700464ebf7ad8f2c885b0cde443a7d`.
The test checks logits and state values with absolute tolerance `3e-5` and
relative tolerance `2e-5`, as well as tensor shapes and a fresh session.

This is not a real checkpoint, a BF16 projection or a GPU qualification. The
underlying Component export contract does not yet expose multi-token cached
prefill, so this fixture does not establish that behavior.

Regenerate with PyTorch 2.15, einops 0.8.1 and the unmodified upstream file at
revision `b40f8165ee2254c18601220e19842600c6d91794`, SHA-256
`357c01b34490ee8650a42a8acdd38bc186bd35863edbbeb4e2bf0746e9b31bcf`:

```sh
python integration-tests/production-loading/fixtures/generate_olala_hybrid_reference.py \
  /path/to/modeling_olala.py magnetar-runtime/fixtures/olala-hybrid-reference.json
```
