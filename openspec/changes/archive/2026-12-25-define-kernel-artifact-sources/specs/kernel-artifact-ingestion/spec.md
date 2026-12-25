## ADDED Requirements

### Requirement: Component-Served Observed Source

The ingestion gateway SHALL record a bundle served by a Component as observed from a Component-served source identified by that Component Artifact's digest, distinct from the manifest's source claim. Like every observed source, it SHALL NOT grant trust.

#### Scenario: Observed and claimed sources differ

- **WHEN** a Component serves a bundle whose manifest claims a vendor source
- **THEN** the transaction records the Component-served source and the claim separately, and reports them as conflicting

### Requirement: Delivered Archives Stay In Memory

The Runtime SHALL validate a delivered bundle archive in memory and SHALL NOT write its entries to disk. This covers delivery through the Runtime: `extract_kernel_exchange_archive`, which tools may call to get the files, is outside it, and the Runtime SHALL NOT call it. An archive that is cut or corrupt SHALL fail its transaction before any Provider is asked to prepare it, and its staged bytes SHALL be discarded.

#### Scenario: An archive is cut in the middle of a blob

- **WHEN** a source serves an archive that ends inside a blob, with a declared size that matches
- **THEN** ingestion refuses it, no Provider is asked to prepare it, nothing is registered, and no file is left behind
