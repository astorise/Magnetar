# wit Specification

## Purpose
This specification defines WIT package/version validation, compatibility, release packaging, and Component interface freeze requirements.
## Requirements
### Requirement: WIT Package Release Versions

WIT packages SHALL have explicit release versions.

#### Scenario: WIT released

Given WIT package is included in release

When metadata is inspected

Then package version is declared.

---

### Requirement: WIT Breaking Change Policy

Breaking WIT changes SHALL require a major version bump.

#### Scenario: Interface removed

Given WIT interface is removed

When release validation runs

Then major version bump is required.

---

### Requirement: WIT Supported Version Matrix

Release documentation SHALL include supported WIT versions.

#### Scenario: Runtime supports compute WIT v2

Given release docs are generated

When WIT support is inspected

Then supported package versions are listed.

### Requirement: WIT Release Gate

Included WIT contracts SHALL have release gate coverage.

#### Scenario: WIT version missing

Given included WIT package has no version

When release validation runs

Then stable release is blocked.

---

### Requirement: WIT Compatibility Matrix Entry

Release compatibility matrix SHALL include WIT package statuses.

#### Scenario: WIT matrix

Given release notes are generated

When WIT packages are listed

Then each included package has a compatibility status.

### Requirement: WIT Cutover Version Confirmation

Cutover SHALL confirm included WIT package versions before stable release.

#### Scenario: Missing WIT matrix

Given WIT package exists but is missing from compatibility matrix

When cutover runs

Then release is blocked.

---

### Requirement: WIT Cutover Gate Before Tag

WIT validation SHALL complete before stable release tag.

#### Scenario: Tag before WIT validation

Given stable tag is created before WIT validation

When cutover validates sequence

Then release is invalid.

---

### Requirement: Kernel Source WIT Package

The Runtime SHALL define `magnetar:kernel-source@0.1.0` as a WIT package of its own, with an interface `source` (`list-bundles`, `read-chunk`) and a world `kernel-package` that exports it and imports nothing.

- **Status:** a test checks the export, the two functions and that no resource or handle is declared. The types below are read in `magnetar-runtime/wit/kernel-source.wit`; no test names them.

#### Scenario: The package carries no native types

- **WHEN** the package is read
- **THEN** it declares no resource or handle, and no pointer, Provider, Device or path type: its functions exchange manifest digests, sizes, labels, offsets, an availability, errors and bytes
