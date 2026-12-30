# kernel-execution-trust Specification

## Purpose
Define when a deployment trusts the publisher of a kernel, and when it permits a Provider to execute one. The two decisions are separate, and both are refused by default.
## Requirements
### Requirement: Kernel Trust Store

The Runtime SHALL evaluate kernel bundle trust against a deployment-owned kernel trust store holding trusted publisher Ed25519 keys, revoked keys and pinned manifest digests. It SHALL verify a bundle's signature envelope over the manifest digest with the same verifier Component and Model Artifacts use. The outcome SHALL be trusted (with the publisher bound to the key), untrusted, revoked or invalid, and only a verified signature under a trusted, unrevoked key, or a pinned manifest digest, SHALL yield trusted.

#### Scenario: A signed bundle from a trusted publisher

- **WHEN** a bundle's envelope signs its manifest digest with a trusted, unrevoked key
- **THEN** the bundle is trusted, and the decision records the publisher and key identifier

#### Scenario: A signature over another digest

- **WHEN** the envelope's signed digest is not the bundle's manifest digest
- **THEN** the bundle is invalid, whatever the signature verifies against

#### Scenario: A revoked key

- **WHEN** the signing key is listed as revoked
- **THEN** the bundle is revoked, and it stays revoked on re-import

#### Scenario: Envelope metadata alone

- **WHEN** a manifest carries a publisher claim and a signature envelope that does not verify
- **THEN** the bundle is not trusted, and the claim is recorded as a claim only

### Requirement: Decentralized Signing, Operator Authorization

Each publisher SHALL sign its own kernel bundles with its own private key, outside the Runtime. The Runtime SHALL verify those signatures only against public keys that the deployment's operator has authorized in the kernel trust store. Neither the Runtime nor any Component SHALL hold, receive or use a private key, and no WIT contract SHALL carry key material or a signing operation.

An operator-authorized key SHALL be authorized for the purposes the operator grants it: bundle publishing, campaign results, or both. A key that names no purpose carries both. A key authorized for one purpose SHALL be refused for the other, and the refusal SHALL name the purpose the key lacks.

#### Scenario: A valid signature under an unauthorized key

- **WHEN** a bundle's signature verifies under a publisher key the operator has not authorized
- **THEN** the bundle is untrusted, and the decision names the unauthorized key identifier

#### Scenario: A bundle publishing key signs a campaign result

- **WHEN** a campaign result verifies under a key authorized only for bundle publishing
- **THEN** the result is untrusted, and the decision names the key and the purpose it lacks

#### Scenario: A campaign result key signs a bundle

- **WHEN** a bundle verifies under a key authorized only for campaign results
- **THEN** the bundle is untrusted, and the decision names the key and the purpose it lacks

#### Scenario: A Component bundles its own key

- **WHEN** a kernel-package Component serves bundles together with the public key that signed them
- **THEN** that key is ignored for trust unless the operator has authorized it in the trust store

#### Scenario: No signing capability reaches a Component

- **WHEN** the kernel-package world and its host are inspected
- **THEN** no import, export or host call exposes a private key or a signing operation

### Requirement: Execution Permission Is Separate From Trust

The Runtime SHALL require, before asking a Provider to prepare a kernel artifact, a deployment-granted execution permission for that Provider identity, artifact format and publisher, in addition to trust. Permissions SHALL be denied by default. Neither trust, a passed qualification nor a Component's own signature SHALL grant one.

#### Scenario: A trusted bundle without permission

- **WHEN** a trusted `nvidia:cubin` bundle has no execution permission for the CUDA Provider
- **THEN** it is not prepared, and the decision names the missing permission

#### Scenario: Permission is per format

- **WHEN** a publisher holds permission for `nvidia:cubin` on the CUDA Provider
- **THEN** a native CPU shared object from the same publisher still needs its own permission

### Requirement: Embedded Bundles Are Verified As Kernels

The Runtime SHALL verify a bundle served by a Component as a kernel bundle, with its own envelope and trust decision. The Component Artifact's trust SHALL NOT extend to the bundles it serves.

#### Scenario: A trusted Component serves an unsigned bundle

- **WHEN** a trusted, signed kernel-package Component serves a bundle with no kernel signature, under the production policy
- **THEN** the bundle is untrusted and is quarantined or rejected by policy

### Requirement: Preparation Eligibility

The Runtime SHALL consider a kernel artifact eligible for Provider preparation only when it is trusted, permitted for that Provider, qualified for the requested envelope, compatible with the target, and neither revoked nor quarantined.

#### Scenario: Revocation after qualification

- **WHEN** a qualified, prepared artifact's publisher key is revoked
- **THEN** it becomes ineligible, receives no new work, and follows the registry's revocation policy for work in flight

### Requirement: Detached Signature Document

The signature of a kernel bundle or of a campaign result SHALL have one document form, which names the algorithm, the key identifier, the signed digest and the signature. Reading it SHALL verify nothing. The trust store SHALL decide, for the purpose of the submission, as it does for a signature that never left memory.

#### Scenario: A signature read from a file

- **WHEN** a host reads the signature of a bundle from a file and delivers the bundle
- **THEN** the trust store evaluates it like the signature the publisher made

#### Scenario: Another algorithm

- **WHEN** the document names an algorithm other than `ed25519`
- **THEN** it is refused, and the refusal names the algorithm

