## ADDED Requirements

### Requirement: B06 Qualified fused kernels

Providers SHALL qualify RMSNorm plus residual, RoPE plus QKV, SiLU/SwiGLU plus MatMul and epilogue fusion against the unfused graph with equivalent ordering, aliasing and dtype semantics.

#### Scenario: B06 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** a validated fusion pattern is selected
- **THEN** fused outputs meet numerical tolerances and launches, synchronization and workspace are compared with the unfused path

#### Scenario: B06 Ineligible or failed execution

- **WHEN** an alias, layout or shape violates the fusion preconditions
- **THEN** the unfused qualified path is selected and no partial graph rewrite is published

### Requirement: B07 Optimized attention profiles

Providers SHALL implement explicitly qualified FlashAttention-style or SDPA attention profiles covering GQA, masks, long contexts, prefill and incremental decode with declared workspace and dtype limits.

#### Scenario: B07 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** supported GQA and masking cases execute through a real checkpoint
- **THEN** logits, KV growth, memory and phase latency match the profile acceptance criteria

#### Scenario: B07 Ineligible or failed execution

- **WHEN** a mask, context length or head arrangement is unsupported
- **THEN** planning rejects that optimized candidate and retains a valid reference attention path

### Requirement: Attention inputs are named by attributes

Graph validation SHALL refuse an `attention` node's inputs beyond Q, K and V unless an attribute names them. It SHALL require exactly three inputs without `token_selection` true or `latent_kv_width`, four with `token_selection` true, and five with `latent_kv_width`, and SHALL refuse both attributes together.

#### Scenario: A tensor no attribute names

- **WHEN** an `attention` node carries a fourth tensor, such as a mask, and sets neither `token_selection` nor `latent_kv_width`
- **THEN** graph validation refuses the graph before any node is dispatched

### Requirement: fused-kernel-and-attention-profiles promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed
