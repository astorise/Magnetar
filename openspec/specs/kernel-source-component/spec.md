# kernel-source-component Specification

## Purpose
This specification defines how a WebAssembly Component carries kernels to a Runtime: the `kernel-package` world, the bounds it runs under, the bundles it serves or only names, and the OCI image layouts an operator configures.

It comes from the change `serve-kernel-bundles-and-swap-generations`, archived on 2026-12-29 with tasks 1.5, 2.1 to 2.5, 3.1, 3.2 and 3.6 open. The requirements below state what the code does, not the whole of those tasks. What is delivered this way is then trusted, permitted and prepared as `kernel-artifact-source` and `kernel-execution-trust` state.

## Requirements

### Requirement: Kernel Package World

Magnetar SHALL host Components of the `magnetar:kernel-source@0.1.0` world `kernel-package` as Kernel Artifact Sources. Such a Component SHALL export `source` (`list-bundles`, `read-chunk`) and SHALL import nothing. A Component whose linking requires any import SHALL be refused.

- **Status:** the embedding deployment loads the Component. No configuration field names one.

#### Scenario: A kernel-package Component that imports a Capability

- **WHEN** a kernel-package Component imports `graph-builder` or any WASI interface
- **THEN** instantiation fails at linking, and no read happens

### Requirement: Bounded Component Execution

A kernel-package Component SHALL be instantiated only after its trust is verified, with a linear-memory limit, and SHALL run each call under a fuel budget and an epoch deadline of its own. A trap, an exhausted budget or a deadline SHALL fail only the delivery in progress.

- **Status:** a delivery holds its Runtime while it reads the Component. That Runtime serves no request until the read ends or is stopped.

#### Scenario: A Component that loops

- **WHEN** `read-chunk` never returns
- **THEN** the fuel budget or the epoch deadline stops it, the delivery fails and registers nothing, and a later delivery works

### Requirement: Embedded And Resolvable Bundles

A descriptor marked `embedded` SHALL be read through `read-chunk` only. The Component source SHALL NOT read one marked `resolvable`: when the host asks for its manifest digest, the Runtime SHALL look it up only in the sources the operator configured and its source authority allows. The Component SHALL supply no location or credential, and its descriptors SHALL remain claims bounded by the gateway.

- **Status:** the Runtime has no registry client, so it makes no network request for a bundle. That is read in the code: no test shows it.

#### Scenario: A resolvable bundle without a configured source

- **WHEN** a Component lists a `resolvable` bundle and the operator configured no source
- **THEN** the Component source does not read it, and the lookup of its digest answers that no configured source holds it

#### Scenario: The same bundle embedded and from OCI

- **WHEN** one manifest digest arrives embedded from a Component and from a configured OCI image layout
- **THEN** both give one bundle identity, and each source keeps its own kind

### Requirement: OCI Sources Are Local Image Layouts

An authorized OCI source SHALL be an OCI image layout in a directory the operator configures. The Runtime SHALL read it from disk, SHALL make no network request for it, and SHALL not follow a tag. It SHALL find a bundle by the kernel manifest digest its image manifest names, and SHALL treat that name, the sizes and the digests in the layout as claims that the gateway and the ingestion check. It SHALL refuse a layout whose `blobs/` or `blobs/sha256/` directory is a link, which would lead a read outside the layout.

- **Status:** that no network request is made and no tag is followed are rules of the design. The code has no registry client and reads no tag; no test shows either.

#### Scenario: A layout whose blob was altered

- **WHEN** the blob of a bundle in a configured layout no longer matches its layer digest
- **THEN** the bundle never reaches a Provider: it is not found if the blob's size changed, and its read is refused at staging otherwise

#### Scenario: An image that names another bundle

- **WHEN** an image manifest names a kernel manifest digest that is not that of the bundle in its layer
- **THEN** ingestion refuses the bundle and it never reaches a Provider

### Requirement: Component-Served Bytes Are Ordinary Bundles

Bytes from a kernel-package Component SHALL be a Kernel Exchange Bundle archive, validated by the existing extractor, path safety and manifest validation, and subject to trust and execution permission like those of any other source.

#### Scenario: A corrupt embedded bundle

- **WHEN** a Component serves an archive that does not validate as a bundle
- **THEN** the delivery is refused at ingestion and the bytes never reach a Provider
