# generated-kernel-qualification Specification

## ADDED Requirements

### Requirement: Evidence Travels As A Document

The evidence of a test bench SHALL have a document form that a host can read from a file and pass to a kernel delivery. Reading it SHALL check its form only: a delivery judges it like evidence made in the same process. The document SHALL name the bundle, the qualified blob, the operator, the architecture, the Provider version, the dtype, the layout, the suite, the profile, the oracle and the outcome, a refusal included. An unknown field, a missing one, and an artifact that is not a blob of the bundle SHALL refuse the document. Evidence that the document cannot say in full SHALL NOT be written.

The document is not signed. The deployment's operator answers for it, and it SHALL replace neither trust in the publisher nor the execution permission.

#### Scenario: A kernel delivered from files

- **WHEN** a host reads the bundle, the trust store, the signature and the evidence from files, and delivers the kernel
- **THEN** the kernel is delivered as it would be with the values the bench held in memory

#### Scenario: The bench rejected the kernel

- **WHEN** the document says `rejected`
- **THEN** the delivery is refused at its qualification step

#### Scenario: Evidence limited to some shapes

- **WHEN** a bench writes evidence that has a shape envelope
- **THEN** nothing is written, because a reader would take it for evidence about every shape
