## ADDED Requirements

### Requirement: Published Kernel Bundles Name Their Kernel Manifest

The OCI manifest of a published Kernel Exchange Bundle SHALL carry the annotation `org.magnetar.kernel-manifest-digest` with the digest of the bundle's own kernel manifest, computed from the archive being published. Publication SHALL refuse an archive that does not validate as a Kernel Exchange Bundle. The annotation SHALL NOT be treated as trust identity.

#### Scenario: A kernel bundle is prepared for publication

- **WHEN** the OCI manifest of a valid Kernel Exchange Bundle is constructed
- **THEN** its annotation names the digest of the kernel manifest in the archive, and the Runtime finds the bundle by that digest in the resulting layout

#### Scenario: An archive that is not a valid bundle

- **WHEN** the archive is gzip-compressed but its manifest or a blob is not valid
- **THEN** no OCI manifest is built
