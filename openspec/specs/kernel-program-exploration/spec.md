# kernel-program-exploration Specification

## Purpose
This specification keeps kernel programs shipped by a Component (a language, an IR, its verifier, interpreter and lowerings) behind measured evidence, and keeps the authority boundaries any such program must respect. The exploration that wrote it (archived as `2026-12-19-explore-component-kernel-ir-and-device-routing`) passed its decision gate with track B not justified now; the work reopens only on the conditions recorded there and in `docs/owner-decisions.md` (F15).
## Requirements
### Requirement: Kernel program work is measurement gated

No language, IR, verifier, interpreter or lowering for programs shipped by a Component SHALL be specified or implemented until the spikes of `explore-component-kernel-ir-and-device-routing` (S1, S2, S3) have recorded their readouts and the decision gate of that change's design has been passed.

#### Scenario: Spikes have not reported

- **WHEN** a proposal asks for an IR specification or a kernel program Capability before the readouts of S1, S2 and S3 are recorded in the design
- **THEN** the work is held, and no spec delta for the IR or the Capability is added

#### Scenario: A spike runs

- **WHEN** a spike runs on the real export and the node's Devices
- **THEN** it runs on a measurement branch, one GPU job at a time, and its readout is recorded in the design with the run it comes from and the limits of a single run
- **AND** it does not land on `main` as a feature

### Requirement: Exploration preserves existing authority boundaries

Whatever form of shipped kernel program the exploration retains SHALL keep the existing boundaries: a Component selects no Provider or Device and holds no native pointer, the Provider owns compilation and native handles, the Runtime owns admission, eligibility and cache keys, no compilation or qualification blocks the token decode path, and a digest or a cache hit does not imply trust, qualification or permission to execute.

#### Scenario: A source format is not advertised

- **WHEN** a compilation is requested in a `KernelSourceFormat` the Provider does not advertise
- **THEN** the request is rejected before compilation

#### Scenario: A compiled program is found in the cache

- **WHEN** a cache entry exists for a program's digest, target and compiler
- **THEN** the Runtime still evaluates trust, qualification, compatibility and activation before the Provider prepares it

#### Scenario: A native path is faster but outside the boundaries

- **WHEN** a proposed path, shipped or native, is faster than the reference but selects a Device from a Component, holds a native pointer in a Component, or compiles during decode
- **THEN** it is rejected regardless of measured speed

