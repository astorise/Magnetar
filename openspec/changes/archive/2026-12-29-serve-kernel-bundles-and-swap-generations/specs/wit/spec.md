## ADDED Requirements

### Requirement: Kernel Source WIT Package

The Runtime SHALL define `magnetar:kernel-source@0.1.0` as a WIT package of its own, with an interface `source` (`list-bundles`, `read-chunk`) and a world `kernel-package` that exports it and imports nothing.

- **Status:** a test checks the export, the two functions and that no resource or handle is declared. The types below are read in `magnetar-runtime/wit/kernel-source.wit`; no test names them.

#### Scenario: The package carries no native types

- **WHEN** the package is read
- **THEN** it declares no resource or handle, and no pointer, Provider, Device or path type: its functions exchange manifest digests, sizes, labels, offsets, an availability, errors and bytes
