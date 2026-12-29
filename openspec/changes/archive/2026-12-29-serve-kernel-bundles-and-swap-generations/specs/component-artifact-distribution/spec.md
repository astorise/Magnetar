## ADDED Requirements

### Requirement: Published Kernel Bundles Name Their Kernel Manifest

The OCI manifest of a published Kernel Exchange Bundle SHALL carry the annotation `org.magnetar.kernel-manifest-digest` with the digest of the bundle's own kernel manifest, computed from the archive being published. Publication SHALL refuse an archive that does not validate as a Kernel Exchange Bundle. The annotation SHALL NOT be treated as trust identity. Publishing again a bundle that had no annotation gives the OCI image a new digest, that of its image manifest. The digest of the kernel manifest, which is the bundle's identity and what a Component names, does not change.

- **Status:** that trust ignores the annotation is a rule of the design: trust is evaluated on the digest of the bundle's own manifest, and no test is made for it. A bundle whose manifest is not the one the annotation names is refused (`an_image_that_names_another_bundle_never_reaches_the_provider`). The refusal of an archive is tested with a truncated one and with gzip bytes that hold no bundle.

#### Scenario: A kernel bundle is prepared for publication

- **WHEN** the OCI manifest of a valid Kernel Exchange Bundle is constructed
- **THEN** its annotation names the digest of the kernel manifest in the archive, and the Runtime finds the bundle by that digest in the resulting layout

#### Scenario: An archive that is not a valid bundle

- **WHEN** the archive is gzip-compressed but holds no valid bundle
- **THEN** no OCI manifest is built
