## ADDED Requirements

### Requirement: Published Kernel Bundles Name Their Kernel Manifest

The OCI manifest of a published Kernel Exchange Bundle SHALL carry the annotation `org.magnetar.kernel-manifest-digest` with the digest of the bundle's own kernel manifest, computed from the archive being published. Publication SHALL refuse an archive that does not validate as a Kernel Exchange Bundle. The annotation SHALL NOT be treated as trust identity.

"A new digest" in this requirement and in its publication documents means the OCI image digest, the digest of the OCI image manifest. Republishing a bundle with this annotation, including one published before the annotation existed, gives the OCI image a new digest, because its image manifest changes. The kernel manifest digest, the identity of the bundle that a Component names, does not change when the same bundle is republished.

Test status: "not trust identity" is tested in part. `an_image_that_names_another_bundle_never_reaches_the_provider` (`magnetar-runtime/src/kernel_bundle_layout/tests.rs`) shows that the annotation's digest is checked against the content at ingestion; it does not test the publication side.

#### Scenario: A kernel bundle is prepared for publication

- **WHEN** the OCI manifest of a valid Kernel Exchange Bundle is constructed
- **THEN** its annotation names the digest of the kernel manifest in the archive, and the Runtime finds the bundle by that digest in the resulting layout

#### Scenario: An archive that is not a valid bundle

- **WHEN** the archive is gzip-compressed but its manifest or a blob is not valid
- **THEN** no OCI manifest is built
