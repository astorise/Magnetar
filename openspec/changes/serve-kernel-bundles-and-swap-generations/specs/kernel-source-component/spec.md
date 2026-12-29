## ADDED Requirements

### Requirement: Kernel Package World

The Runtime SHALL host Components of the `magnetar:kernel-source@0.1.0` world `kernel-package` as Kernel Artifact Sources. Such a Component SHALL export `source` (`list-bundles`, `read-chunk`) and SHALL import nothing. A Component whose linking requires any import SHALL be refused.

#### Scenario: A kernel-package Component that imports a Capability

- **WHEN** a kernel-package Component imports `graph-builder` or any WASI interface
- **THEN** instantiation fails at linking, and no read happens

### Requirement: Bounded Component Execution

The Runtime SHALL instantiate a kernel-package Component only after Component trust verification, with a linear-memory limit, a fuel budget per call and an epoch deadline per call. A trap, exhaustion or deadline SHALL fail only the current ingestion transaction.

#### Scenario: A Component that loops

- **WHEN** `read-chunk` never returns
- **THEN** the epoch deadline interrupts it, the transaction fails, and inference is unaffected

### Requirement: Embedded And Resolvable Bundles

A descriptor marked `embedded` SHALL be read through `read-chunk` only. A descriptor marked `resolvable` SHALL be resolved by the Runtime, by manifest digest, from an operator-configured source through its source authority, and only if such a source is configured. The Component SHALL supply no location or credential, and its descriptors SHALL remain claims bounded by the gateway.

#### Scenario: A resolvable bundle without a configured source

- **WHEN** a Component lists a `resolvable` bundle and no OCI source is configured
- **THEN** the bundle stays discovered and unavailable, and the Runtime makes no network request (a design rule: no test checks the absence of a network request)

#### Scenario: The same bundle embedded and from OCI

- **WHEN** one manifest digest arrives embedded from a Component and from an authorized OCI source
- **THEN** both resolve to one bundle identity with distinct observed sources

### Requirement: OCI Sources Are Local Image Layouts

An authorized OCI source SHALL be an OCI image layout in a directory the operator configures. The Runtime SHALL read it from disk, SHALL make no network request for it, and SHALL not follow a tag. It SHALL find a bundle by the kernel manifest digest its image manifest names, and SHALL treat that name, the sizes and the digests in the layout as claims that the gateway and the ingestion check.

Test status of the rules in this requirement: "makes no network request" and "does not follow a tag" are design rules without a test. The layout code reads files only and reads no tag annotation, but no test asserts either. "Treat that name ... as claims" is tested for the name by `an_image_that_names_another_bundle_never_reaches_the_provider` (`magnetar-runtime/src/kernel_bundle_layout/tests.rs`); the test does not cover the sizes or the tag.

#### Scenario: A layout whose blob was altered

- **WHEN** the blob of a bundle in a configured layout no longer matches its layer digest
- **THEN** the read is refused at staging and the bundle never reaches a Provider

#### Scenario: An image that names another bundle

- **WHEN** an image manifest names a kernel manifest digest that is not that of the bundle in its layer
- **THEN** ingestion refuses the bundle and it never reaches a Provider

### Requirement: Component-Served Bytes Are Ordinary Bundles

Bytes from a kernel-package Component SHALL be a Kernel Exchange Bundle archive, validated by the existing extractor, path safety and manifest validation, and subject to lot 0 trust and execution permission like any other source.

#### Scenario: A corrupt embedded bundle

- **WHEN** a Component serves an archive whose blob does not match its digest
- **THEN** the bundle is rejected or quarantined by policy and never reaches a Provider
