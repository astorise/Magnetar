## ADDED Requirements

### Requirement: B10 Device resident logits and sampling

Provider-assisted sampling SHALL keep supported logits processing and token selection on Device, preserve ordered processors, RNG and stop semantics, and transfer only policy-required outputs.

#### Scenario: B10 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** a seeded multi-step generation uses device sampling
- **THEN** token decisions and quality satisfy the reference profile and traces show no full-logit host round trip in decode, except for a step its candidates do not settle

#### Scenario: B10 Ineligible or failed execution

- **WHEN** a requested processor is unsupported on Device
- **THEN** the planner explicitly uses an allowed reference path or rejects before starting the request

### Requirement: Sampling candidates selected by the Provider

For a decode step whose logits are not observed, the Runtime SHALL ask the Provider for the columns the request can still choose, and SHALL settle the step from them only when the columns left out cannot change the token, its rank, its probability or the random state. It SHALL read the whole row otherwise. `MAGNETAR_DEVICE_SELECTION=0` SHALL turn the Provider's selection off.

#### Scenario: Candidates settle a drawn step

- **GIVEN** a seeded request with top-k or top-p, on a Provider that selects candidates
- **WHEN** enough candidates score above the Provider's cut for the request's rules
- **THEN** the step's result is, bit for bit, the one the whole row gives, and the row is not read to the host

#### Scenario: Candidates do not settle the step

- **WHEN** the Provider selects no candidates, or a column left out could still count in top-k or in the nucleus
- **THEN** the step reads the whole row and selects on the host

### Requirement: device-resident-sampling promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed
