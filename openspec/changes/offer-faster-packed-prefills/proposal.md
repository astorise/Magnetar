## Why

A prompt of more than 64 tokens dequantizes each packed weight for the call and multiplies it on the Tensor Cores with three bfloat16 terms of each operand, six products (`packed-prefill-tensor-cores`). Those matmuls are 91 % of the time Mistral 7B `Q4_K_M` takes to the first token of a 4,096-token prompt on an RTX 3060, 22.9 s (run 51346478848).

Two cheaper products exist in the CUDA Provider and reach that token in 12.8 s and 6.8 s. Neither keeps every greedy token of the three-term path, so neither may be a default (`docs/owner-decisions.md`, A3), and the specification names three terms as the only path. An operator who prefers the faster prompt has no way to ask for it that the specification describes.

## What Changes

- **Three terms stay the default**, with the requirement and tolerances they have.
- **Two options of the CUDA Provider**, off unless asked for:
  - two bfloat16 terms of each operand, three products (`MAGNETAR_CUDA_PACKED_PREFILL_TWO_TERMS=1`);
  - int8 products of the weight's own codes and the prompt's activations rounded to 8 bits a run of 32, as decode steps already round them (`MAGNETAR_CUDA_PACKED_PREFILL_INT8=1`).
- **Each option's cost in quality is measured and written down** next to its speed, on the checkpoints it was measured with.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `packed-prefill-tensor-cores`: the three-term path is the default rather than the only path, and the two options are described.

## Impact

- `providers/cuda`: the two options (astorise/Magnetar-provider-CUDA#98 and astorise/Magnetar-provider-CUDA#99 for the first), and the pin.
- No Runtime, Component or WIT change.

## Non-goals

- Making either option a default. That takes identical greedy tokens on the qualification set, or a new entry in `docs/owner-decisions.md`.
- Longer prompts. The options hold less scratch memory, but a 22,528-token prompt of Mistral 7B still runs out of Device memory with each of them (run 51358293966): its f32 KV history alone takes 5.9 GB.
