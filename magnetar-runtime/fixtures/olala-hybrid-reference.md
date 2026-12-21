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
It also builds history-aware prefill graphs from experimental Component commit
`5197fa9dcdb7474d015c1144375d3fb0a9257ba9`, fixture SHA-256
`8c2e4b9becb4d743f6bcebf844a055969afd705b3353ca82edcfa711b57b2210`, and
executes the seven tokens in passes of two, one, two and two. It checks logits
against the full upstream reference and states at the available boundaries,
before and after the three-row attention window saturates. A separate single-device CPU run executes both layer segments as independently
prepared graphs for spans of three, two and two tokens. It passes the hidden
rows between segments, checks the exact sequence length guard, compares logits
and state at each boundary, and commits all six recurrent slots with attention
history only after the second segment succeeds.
The Component fixture was built with Rust 1.100.0 and wasm-tools 1.245.1.
The chunk test advances a validated execution plan for each changing chunk size
and stages KV and recurrent state without publishing intermediate boundaries.
It also rejects a mismatched continuation, discards staged state,
and retries the initial chunk against the upstream logits. It also injects a
non-finite weight that fails a CPU operator after preceding nodes ran, and
checks that the earlier staged recurrent and history tensors are unchanged.
The [tiny synthetic checkpoint](../../integration-tests/production-loading/fixtures/olala-tiny.md)
stores all 51 canonical F32 tensors. The external Safetensors parser checks
their names, offsets, shapes and exact contents against the upstream fixture.
The Runtime verifies the file digest and loads the weight payload as a
production-shaped Model Artifact. With chunking enabled on Reference CPU,
production generation runs seven tokens in unpadded passes of two, two, two
and one using the 1.19 Component.
Its logits and subsequent decode steps match an unchunked generation, and its
first generated logits match the upstream full-prefill logits. The test also
checks a repeated session, default-off and disable behavior, and the 1.18
Component's single-pass fallback.
The 1.19 production test also supplies its synthetic token embedding through a
row-mapped source that refuses whole-table reads; prefill and decode still match
the synthetic reference. Two step sessions on that loaded checkpoint each
compare the last prefix row and four teacher-forced cached decode logits
directly with the upstream oracle. Each session is cancelled with a pending
step to exercise reset.

This CPU test uses synthetic weights. It does not qualify the released 7A1B
weights, BF16 projection, GPU execution or a multi-device pipeline.

Regenerate with PyTorch 2.15.0, einops 0.8.2, safetensors 0.8.0 and the upstream file at
revision `b40f8165ee2254c18601220e19842600c6d91794`, SHA-256
`357c01b34490ee8650a42a8acdd38bc186bd35863edbbeb4e2bf0746e9b31bcf`:

```sh
python integration-tests/production-loading/fixtures/generate_olala_hybrid_reference.py \
  /path/to/modeling_olala.py magnetar-runtime/fixtures/olala-hybrid-reference.json
```
