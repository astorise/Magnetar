//! A `kernel-package` Component as a Kernel Artifact Source
//! (`serve-kernel-bundles-and-swap-generations`, design D1 and D2).
//!
//! The listing is an untrusted claim and is bounded here. The bytes are bounded
//! by the gateway read loop and then validated like those of any other source.

use std::{
    collections::BTreeSet,
    sync::{Mutex, PoisonError},
};

use crate::component_wasmtime::{KernelPackage, KernelPackageAvailability, KernelPackageBundle};
use crate::kernel_artifact_manifest::KernelBlobDigest;
use crate::kernel_artifact_source::{
    KernelArtifactSource, KernelArtifactSourceKind, SourceBundleDescriptor, SourceError,
    signed_digest_string,
};
use crate::kernel_bundle_directory::MAX_BUNDLES;

const MAX_LABEL_BYTES: usize = 256;

pub struct ComponentServedSource {
    package: Mutex<KernelPackage>,
    component_digest: String,
    embedded: Vec<SourceBundleDescriptor>,
    resolvable: Vec<SourceBundleDescriptor>,
}

impl ComponentServedSource {
    /// Lists the Component's bundles once. One claim out of bounds refuses the
    /// whole listing.
    pub fn new(mut package: KernelPackage) -> Result<Self, SourceError> {
        let listing = package.list_bundles().map_err(unavailable)?;
        let (embedded, resolvable) = bounded_listing(listing)?;
        Ok(Self {
            component_digest: package.digest().value.clone(),
            package: Mutex::new(package),
            embedded,
            resolvable,
        })
    }

    /// Bundles the Component names without serving them. This source cannot
    /// read them.
    pub fn resolvable(&self) -> &[SourceBundleDescriptor] {
        &self.resolvable
    }
}

impl KernelArtifactSource for ComponentServedSource {
    fn kind(&self) -> KernelArtifactSourceKind {
        KernelArtifactSourceKind::ComponentServed
    }

    /// The digest of the verified Component artifact.
    fn locator(&self) -> &str {
        &self.component_digest
    }

    fn descriptors(&self) -> Result<Vec<SourceBundleDescriptor>, SourceError> {
        Ok(self.embedded.clone())
    }

    fn read_chunk(
        &self,
        manifest_digest: &KernelBlobDigest,
        offset: u64,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SourceError> {
        if !self
            .embedded
            .iter()
            .any(|descriptor| descriptor.manifest_digest == *manifest_digest)
        {
            return Err(unavailable("the Component does not embed this bundle"));
        }
        self.package
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .read_chunk(
                &signed_digest_string(manifest_digest),
                offset,
                u32::try_from(max_bytes).unwrap_or(u32::MAX),
            )
            .map_err(unavailable)?
            // The Component's own message is not repeated.
            .map_err(|_| unavailable("the Component refused the read"))
    }
}

fn unavailable(reason: impl ToString) -> SourceError {
    SourceError::Unavailable {
        reason: reason.to_string(),
    }
}

type Listing = (Vec<SourceBundleDescriptor>, Vec<SourceBundleDescriptor>);

/// The embedded and the resolvable descriptors of a listing.
fn bounded_listing(listing: Vec<KernelPackageBundle>) -> Result<Listing, SourceError> {
    if listing.len() > MAX_BUNDLES {
        return Err(unavailable("the Component lists too many bundles"));
    }
    let mut seen = BTreeSet::new();
    let (mut embedded, mut resolvable) = Listing::default();
    for bundle in listing {
        if bundle.label.len() > MAX_LABEL_BYTES {
            return Err(unavailable("a bundle label is too long"));
        }
        let manifest_digest = bundle
            .manifest_digest
            .strip_prefix("sha256:")
            .map(|value| KernelBlobDigest {
                algorithm: "sha256".into(),
                value: value.into(),
            })
            .filter(KernelBlobDigest::is_well_formed)
            .ok_or_else(|| unavailable("a manifest digest is malformed"))?;
        if !seen.insert(manifest_digest.clone()) {
            return Err(unavailable("a manifest digest is listed twice"));
        }
        let descriptor = SourceBundleDescriptor {
            manifest_digest,
            declared_size: bundle.size,
            transport_digest: None,
        };
        match bundle.availability {
            KernelPackageAvailability::Embedded => embedded.push(descriptor),
            KernelPackageAvailability::Resolvable => resolvable.push(descriptor),
        }
    }
    Ok((embedded, resolvable))
}

#[cfg(test)]
mod tests;
