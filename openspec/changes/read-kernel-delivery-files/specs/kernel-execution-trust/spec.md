# kernel-execution-trust Specification

## ADDED Requirements

### Requirement: Detached Signature Document

The signature of a kernel bundle or of a campaign result SHALL have one document form, which names the algorithm, the key identifier, the signed digest and the signature. Reading it SHALL verify nothing. The trust store SHALL decide, for the purpose of the submission, as it does for a signature that never left memory.

#### Scenario: A signature read from a file

- **WHEN** a host reads the signature of a bundle from a file and delivers the bundle
- **THEN** the trust store evaluates it like the signature the publisher made

#### Scenario: Another algorithm

- **WHEN** the document names an algorithm other than `ed25519`
- **THEN** it is refused, and the refusal names the algorithm
