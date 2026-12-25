## ADDED Requirements

### Requirement: B01 End to end native half precision

Validated profiles SHALL store dense BF16 weight matrices, and dense F16 weight matrices under exact-only F16 storage (a weight whose every value is exactly representable in F16), in two bytes per value on the Device, without loss. A weight of fewer than 65,536 values stays F32 in both cases. Validated profiles SHALL keep the KV history in the precision the profile declares (F32 or BF16). Activations, intermediates and accumulations SHALL be F32, and every point where a half-precision value becomes F32 SHALL be declared: inside the Kernel that reads it, or once when an operand has no Kernel for its form.

#### Scenario: B01 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** a qualified half-precision checkpoint generates multiple tokens
- **THEN** residency and copy traces demonstrate no mandatory global F32 weight expansion
- **AND** the bytes the Provider reports for each weight, read after those tokens, agree with those traces

#### Scenario: B01 Ineligible or failed execution

- **WHEN** a required operator lacks the selected dtype
- **THEN** planning returns Unsupported or selects an explicitly authorized conversion/fallback before execution

### Requirement: B02 CUDA Tensor Core matrix execution

The CUDA Provider SHALL run prefill matmuls over BF16 weights on Tensor Cores where the Device supports them, with declared F32 accumulation, alignment and epilogues, and SHALL run every other shape, precision or Device on its CUDA-core Kernels. Both SHALL be checked against the Reference CPU. A weight stored as F16 SHALL take the CUDA-core Kernels.

#### Scenario: B02 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** aligned and tail-shaped matrices execute on supported CUDA hardware
- **THEN** results meet dtype tolerances and end-to-end gains and memory are measured

#### Scenario: B02 Ineligible or failed execution

- **WHEN** the Device SM, alignment or precision is unsupported
- **THEN** eligibility rejects that candidate and uses a policy-approved baseline without advertising Tensor Core execution

### Requirement: native-half-precision-execution promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed
