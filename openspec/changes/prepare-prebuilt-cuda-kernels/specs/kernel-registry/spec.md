## ADDED Requirements

### Requirement: Candidates From Provider-Prepared Artifacts

The Runtime SHALL register the advertisement of a prepared external kernel under Provider authority, bound to its bundle identity and blob digest as a prepared generation, beside the Provider's built-in kernels for the same operator. Preparing a kernel SHALL NOT change what runs: such a candidate SHALL stay out of selection until the configuration pins it, since nothing has measured it against the built-in kernel yet.

#### Scenario: Two candidates for one operator

- **WHEN** a prepared `silu-mul` and the built-in `silu-mul` are both registered and no pin names the prepared one
- **THEN** the built-in one is selected, whatever their names and registration order

#### Scenario: A pinned candidate

- **WHEN** the configuration pins the prepared `silu-mul` and it is compatible with the request, which is bound to its Provider and Device
- **THEN** it is selected before the built-in one, and the selection observation names it as pinned

### Requirement: Explicit Pin For Experiments

The Runtime SHALL accept an explicit pin of an operator to an eligible prepared candidate from its policy configuration, and from its host while it runs, and from nothing else. It SHALL record the pin in dispatch observations and SHALL refuse a pin to an ineligible candidate rather than fall back silently. A pin SHALL apply to the requests that start after it. A revocation SHALL reach the requests already running at their next step, replayed steps included.

#### Scenario: A pin to a revoked artifact

- **WHEN** the configured pin names a revoked bundle
- **THEN** the pin is refused with a structured error, and selection proceeds without it

#### Scenario: A pin changed during a generation

- **WHEN** the host changes a pin while a request is decoding
- **THEN** that request keeps the kernel it started with, replayed steps included, and the next request selects the newly pinned one

#### Scenario: A revocation during a generation

- **WHEN** a pinned kernel is revoked while a request that uses it is decoding
- **THEN** the request's next step selects the built-in kernel, and no captured step runs the revoked one

### Requirement: Pinned Manifest Digest Trust

The Runtime SHALL treat a bundle whose manifest digest the operator pins (`pinned_manifest_digests`) as trusted without a publisher. This is by design: a pinned digest names no publisher and grants no execution permission. A bundle trusted only by such a pin SHALL be refused at the permission step, even when it also carries a signature. Trust does not select: a prepared candidate that passes trust and permission stays out of selection until the configuration pins it, as the Candidates requirement above states.

#### Scenario: A pinned digest permits nothing

- **WHEN** a bundle whose manifest digest is pinned is delivered without a publisher permission, with or without a signature
- **THEN** the delivery is refused at the permission step, before the Provider is asked to prepare it (test `a_pinned_manifest_digest_is_trusted_and_permits_nothing`)

