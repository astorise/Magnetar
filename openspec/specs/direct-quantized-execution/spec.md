# direct-quantized-execution Specification

## Purpose
This specification defines how weights stored in quantized blocks run: from the blocks themselves, without a whole-model conversion to `f32`; how the form each weight took is recorded; and when weights that had to be dequantized may be loaded.
## Requirements
### Requirement: B03 Direct GGUF quantized execution

Providers SHALL compute directly from validated Q8_0 and then Q4_K/Q5_K packed weights, preserving block scales, zero conventions and layouts without mandatory whole-model F32 dequantization.

#### Scenario: B03 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** a real checkpoint in a supported quantized profile generates multiple tokens
- **THEN** kernel and residency evidence proves packed-weight computation and quality passes

#### Scenario: B03 Ineligible or failed execution

- **WHEN** a block is truncated or quantization metadata is incompatible
- **THEN** ingestion or preparation rejects it before dispatch and does not silently relabel dequantized execution as direct

### Requirement: The form of each weight is recorded

The Runtime SHALL record, for every weight of a Model Instance, whether the Provider keeps the artifact's blocks or its dequantized `f32` values, and in the second case whether the Provider declined the packed weight, was not offered it, or received the values a loader had dequantized. The record SHALL be readable from the instance and from the loaded model.

#### Scenario: A Provider declines a packed weight

- **WHEN** the Provider declines a block-quantized weight and Model Loading stages its `f32` values
- **THEN** the weight is recorded as dequantized from its format, declined by the Provider, with the bytes its `f32` values take
- **AND** it is not counted among the packed weights

#### Scenario: A loader dequantized the weight

- **WHEN** a loader serves a quantized tensor as full-precision values, and declares the quantization it undid
- **THEN** the weight is recorded as dequantized from that quantization by its loader, never as full precision

#### Scenario: Blocks do not fit the declared shape

- **WHEN** a weight's bytes are cut inside a block, or hold fewer or more blocks than its shape needs
- **THEN** the load fails before the weight is stored, whether or not the Provider takes packed weights

### Requirement: Weights a loader dequantized are loaded only on request

Model Loading SHALL refuse, with `quantization-unsupported`, a Model Artifact some of whose tensors declare that their loader dequantized them from GPTQ, AWQ or BitsAndBytes, which the Runtime has no packed format for, unless the request's quantization policy allows dequantization. The refusal SHALL come before any payload is read, and name the quantizations, one of the tensors and the memory these weights would take as `f32`. The production load SHALL refuse them by default, and take an option that allows them.

#### Scenario: The caller did not allow it

- **WHEN** a checkpoint with BitsAndBytes weights, or with GPTQ or AWQ projections no packed format holds, is loaded with the default options
- **THEN** the load fails with the quantization it cannot keep packed, and no weight is read

#### Scenario: The caller allowed it

- **WHEN** the same checkpoint is loaded with dequantized weights allowed
- **THEN** it computes the logits that its dequantized values give stored as `F32`
- **AND** each of these weights is recorded as dequantized by its loader

#### Scenario: A loader cut the weight out of a GGUF block tensor

- **WHEN** a GGUF loader serves as `f32` the part of a block-quantized tensor that a graph reads as a weight of its own
- **THEN** the file loads without the option, and that weight is recorded as dequantized by its loader

### Requirement: B04 Direct GPTQ and AWQ matrix execution

Qualified GPTQ/AWQ profiles SHALL validate the packing, the bit width, the group sizes, the scales, the zero points and the convention they are stored in, and execute direct matrix kernels on real checkpoints. A qualification SHALL name the export it ran on by its revision and the digests of its files. The data an export was calibrated on is out of scope: the export does not declare it.

#### Scenario: B04 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** a declared GPTQ or AWQ checkpoint completes generation
- **THEN** logits, downstream quality and memory are compared against its calibrated reference

#### Scenario: A group has its own zero point

- **WHEN** a 4-bit AWQ or GPTQ projection whose groups are whole blocks of 32 inputs has zero points of its own
- **THEN** it is kept in 5 bits a value, as blocks that hold a scale and a zero point each, with the very values its loader would dequantize it to
- **AND** the CUDA and CPU Providers multiply from these blocks, and match the Reference CPU over the dequantized values

#### Scenario: A zero point that is no 4-bit code

- **WHEN** a block holds a zero point above 15, or a non-zero padding byte
- **THEN** the load fails before the weight reaches a Provider

#### Scenario: A scale that is NaN or infinite

- **WHEN** a packed block holds an `f16` scale that is NaN or infinite (the block's `d`, and the `dmin` of a super-block that has one; for `Iq1M`, the `d` assembled from the top nibbles of its scale words)
- **THEN** the load fails before the weight reaches a Provider, with the index of the block, because every value of such a block would be NaN or infinite and a Provider would return it silently
- **AND** a negative finite scale is valid
- **AND** the refusal holds on every path that holds packed blocks: `PackedWeight::new`, the raw-bytes tensors of Model Loading, and the experts an expert table reads, which are checked once per expert, on the bytes read from the file and never on the page-locked memory a Provider copies them into

#### Scenario: B04 Ineligible or failed execution

- **WHEN** a packing, a bit width, a group layout or a zero-point convention is unsupported
- **THEN** the loader or planner returns an explicit incompatibility and any dequantized fallback is opt-in and separately measured

### Requirement: direct-quantized-execution promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed
