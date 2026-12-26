//! A test fixture for precompiled kernels: checked-in CUDA sources, compiled
//! with NVRTC at run time, written as a Kernel Exchange Bundle and signed with
//! the caller's key. No binary is checked in.

pub mod bench;
pub mod component;

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    ffi::CString,
    fmt,
};

use ed25519_dalek::{Signer, SigningKey};
use magnetar_core::artifact_signature::{SignatureRecord, key_id_for};
use magnetar_core::{OperatorFamily, OperatorId};
use magnetar_kernel::cuda_launch::CUDA_LAUNCH_NAMESPACE;
use magnetar_kernel::kernel_artifact_manifest::{
    KernelArtifactFormat, KernelBlobDescriptor, KernelBlobDigest, KernelBlobRole,
    KernelManifestArtifact, KernelManifestExtension, KernelManifestV1, KernelSemanticBinding,
};
use magnetar_kernel::kernel_artifact_source::{
    KernelBundleIdentity, SourceBundleDescriptor, signed_digest_string,
};

/// A kernel this fixture can build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fixture {
    SiluMul,
    /// With its optional weight, as most models use it.
    RmsNorm,
}

impl Fixture {
    pub const ALL: [Self; 2] = [Self::SiluMul, Self::RmsNorm];

    pub fn operator(self) -> OperatorId {
        match self {
            Self::SiluMul => OperatorId::magnetar("silu-mul", 1, OperatorFamily::Activation),
            Self::RmsNorm => OperatorId::magnetar("rmsnorm", 1, OperatorFamily::Normalization),
        }
    }

    pub fn source(self) -> &'static str {
        match self {
            Self::SiluMul => include_str!("../kernels/silu_mul.cu"),
            Self::RmsNorm => include_str!("../kernels/rmsnorm.cu"),
        }
    }

    /// The `magnetar:cuda-launch@1` data of this kernel.
    fn launch(self) -> serde_json::Value {
        match self {
            Self::SiluMul => serde_json::json!({
                "entry": "silu_mul_f32",
                "parameters": [
                    {"input": 0}, {"input": 1}, {"output": 0},
                    {"element_count": {"input": 0}},
                ],
                "block": [256, 1, 1],
                "grid": {"ceil_div": {"element_count": {"input": 0}}, "by": 256},
                "dynamic_shared_bytes": 0,
            }),
            Self::RmsNorm => serde_json::json!({
                "entry": "rmsnorm_f32",
                "parameters": [
                    {"input": 0}, {"input": 1}, {"output": 0},
                    {"dimension": {"input": 0, "axis": 1}},
                    {"attribute": {"name": "epsilon", "type": "f32"}},
                ],
                "block": [256, 1, 1],
                "grid": {"ceil_div": {"dimension": {"input": 0, "axis": 0}}, "by": 1},
                "dynamic_shared_bytes": 1024,
            }),
        }
    }

    /// The optional inputs this kernel reads.
    fn bound_inputs(self) -> BTreeSet<u64> {
        match self {
            Self::SiluMul => [].into(),
            Self::RmsNorm => [1].into(),
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum CompileError {
    /// No NVRTC library can be loaded on this machine.
    NvrtcNotInstalled,
    /// NVRTC refused; the compiler's log.
    Refused(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NvrtcNotInstalled => f.write_str("NVRTC is not installed"),
            Self::Refused(log) => write!(f, "NVRTC refused the source: {log}"),
        }
    }
}

impl Error for CompileError {}

/// `source` as a CUBIN for `architecture`, such as `sm_86`.
pub fn compile_cubin(source: &str, architecture: &str) -> Result<Vec<u8>, CompileError> {
    use cudarc::nvrtc::sys;
    // SAFETY: only tries to open the library. cudarc panics on a call without it.
    if !unsafe { sys::is_culib_present() } {
        return Err(CompileError::NvrtcNotInstalled);
    }
    let refused = |what: &str| CompileError::Refused(what.to_owned());
    let source = CString::new(source).map_err(|_| refused("NUL in the source"))?;
    let option = CString::new(format!("--gpu-architecture={architecture}"))
        .map_err(|_| refused("NUL in the architecture"))?;
    let check = |result: sys::nvrtcResult| match result {
        sys::nvrtcResult::NVRTC_SUCCESS => Ok(()),
        other => Err(CompileError::Refused(format!("{other:?}"))),
    };
    let mut program = std::ptr::null_mut();
    // SAFETY: a NUL-terminated source and no headers.
    check(unsafe {
        sys::nvrtcCreateProgram(
            &mut program,
            source.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    })?;
    let options = [option.as_ptr()];
    // SAFETY: `program` is live and `options` outlives the call.
    let compiled = check(unsafe { sys::nvrtcCompileProgram(program, 1, options.as_ptr()) });
    let image = match compiled {
        Ok(()) => {
            let mut size = 0;
            // SAFETY: the image buffer has the size NVRTC reported.
            check(unsafe { sys::nvrtcGetCUBINSize(program, &mut size) }).and_then(|()| {
                let mut image = vec![0u8; size];
                // SAFETY: as above.
                check(unsafe { sys::nvrtcGetCUBIN(program, image.as_mut_ptr().cast()) })?;
                Ok(image)
            })
        }
        Err(error) => {
            let mut size = 0;
            // SAFETY: the log buffer has the size NVRTC reported.
            let log =
                check(unsafe { sys::nvrtcGetProgramLogSize(program, &mut size) }).and_then(|()| {
                    let mut log = vec![0u8; size];
                    // SAFETY: as above.
                    check(unsafe { sys::nvrtcGetProgramLog(program, log.as_mut_ptr().cast()) })?;
                    Ok(String::from_utf8_lossy(&log)
                        .trim_end_matches('\0')
                        .to_owned())
                });
            Err(CompileError::Refused(
                log.unwrap_or_else(|_| error.to_string()),
            ))
        }
    };
    // SAFETY: `program` is live and not used again.
    check(unsafe { sys::nvrtcDestroyProgram(&mut program) })?;
    image
}

/// One signed bundle: a kernel for one exact `[rows, width]` shape on one
/// architecture.
pub struct KernelBundle {
    pub manifest: KernelManifestV1,
    pub archive: Vec<u8>,
    pub identity: KernelBundleIdentity,
    pub blob: KernelBlobDigest,
    pub signature: SignatureRecord,
    pub public_key: [u8; 32],
}

impl KernelBundle {
    pub fn sign(
        fixture: Fixture,
        rows: u64,
        width: u64,
        architecture: &str,
        image: &[u8],
        key: &SigningKey,
    ) -> std::io::Result<Self> {
        Self::build(
            fixture,
            rows,
            width,
            architecture,
            image,
            BTreeMap::new(),
            key,
        )
    }

    /// [`Self::sign`] marked with `revision`: the same kernel under another
    /// bundle identity.
    #[allow(clippy::too_many_arguments)]
    pub fn sign_revision(
        fixture: Fixture,
        rows: u64,
        width: u64,
        architecture: &str,
        image: &[u8],
        revision: &str,
        key: &SigningKey,
    ) -> std::io::Result<Self> {
        let annotations = [("magnetar:fixture-revision".to_owned(), revision.to_owned())].into();
        Self::build(fixture, rows, width, architecture, image, annotations, key)
    }

    fn build(
        fixture: Fixture,
        rows: u64,
        width: u64,
        architecture: &str,
        image: &[u8],
        annotations: BTreeMap<String, String>,
        key: &SigningKey,
    ) -> std::io::Result<Self> {
        let blob = KernelBlobDigest::of_bytes(image);
        let mut artifact = KernelManifestArtifact::new(KernelBlobDescriptor::new(
            KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
            KernelArtifactFormat::new("nvidia", "cubin"),
            blob.clone(),
            image.len() as u64,
        ));
        artifact.semantic_binding = Some(KernelSemanticBinding::single(fixture.operator()));
        artifact.specialization.exact_dimensions =
            [("rows".to_owned(), rows), ("width".to_owned(), width)].into();
        artifact.specialization.dtype = Some("f32".into());
        artifact.specialization.layout = Some("contiguous".into());
        artifact.specialization.bound_inputs = fixture.bound_inputs();
        artifact.target.architecture = Some(architecture.to_owned());
        let manifest = KernelManifestV1 {
            annotations,
            artifacts: vec![artifact],
            extensions: vec![KernelManifestExtension {
                namespace: CUDA_LAUNCH_NAMESPACE.into(),
                required: true,
                data: fixture.launch(),
            }],
            ..KernelManifestV1::new()
        };

        let mut builder = tar::Builder::new(Vec::new());
        let blob_path = format!("blobs/sha256/{}", blob.value);
        for (path, data) in [
            (
                "kernel.manifest.json",
                manifest.canonical_bytes().as_slice(),
            ),
            (blob_path.as_str(), image),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append_data(&mut header, path, data)?;
        }
        let signed = signed_digest_string(&manifest.digest());
        let public_key = key.verifying_key().to_bytes();
        Ok(Self {
            archive: builder.into_inner()?,
            identity: KernelBundleIdentity::from_manifest(&manifest),
            blob,
            signature: SignatureRecord::new(
                key_id_for(&public_key),
                key.sign(signed.as_bytes()).to_bytes(),
                signed,
            ),
            public_key,
            manifest,
        })
    }

    pub fn descriptor(&self) -> SourceBundleDescriptor {
        SourceBundleDescriptor {
            manifest_digest: self.manifest.digest(),
            declared_size: self.archive.len() as u64,
            transport_digest: None,
        }
    }
}

#[cfg(test)]
mod tests;
