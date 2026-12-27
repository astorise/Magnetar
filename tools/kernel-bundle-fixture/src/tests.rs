use std::io::Read;

use magnetar_core::artifact_signature::PublisherIdentity;
use magnetar_kernel::cuda_launch::{CudaLaunchLimits, parse_cuda_launch_descriptor};
use magnetar_kernel::kernel_artifact_manifest::{
    KernelExchangeArchiveLimits, KernelManifestLimits, validate_kernel_exchange_archive,
};
use magnetar_kernel::kernel_execution_trust::{KernelTrustOutcome, KernelTrustStore};

use super::*;

fn ephemeral_key() -> SigningKey {
    let mut seed = [0; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut source| source.read_exact(&mut seed))
        .expect("the system gives random bytes");
    SigningKey::from_bytes(&seed)
}

fn accepts(fixture: Fixture, image: &[u8]) {
    let bundle = KernelBundle::sign(fixture, 3, 257, "sm_86", image, &ephemeral_key()).unwrap();
    let contents = validate_kernel_exchange_archive(
        &bundle.archive,
        &KernelManifestLimits::default(),
        &KernelExchangeArchiveLimits::default(),
    )
    .unwrap();
    assert_eq!(
        contents.validated.digest,
        bundle.descriptor().manifest_digest
    );
    assert_eq!(&*contents.blobs[&bundle.blob], image);
    let artifact = &contents.validated.manifest.artifacts[0];
    let launch = parse_cuda_launch_descriptor(
        &contents.validated.manifest.extensions[0],
        artifact.semantic_binding.as_ref().unwrap(),
        &artifact.specialization,
        &CudaLaunchLimits::default(),
    )
    .unwrap();
    assert!(fixture.source().contains(&launch.entry));
    let trust = KernelTrustStore::default()
        .trust_publisher_key(bundle.public_key, PublisherIdentity::new("fixture"));
    let decision = trust.evaluate(&contents.validated.digest, Some(&bundle.signature));
    assert_eq!(decision.outcome, KernelTrustOutcome::Trusted);
    let other = KernelTrustStore::default().trust_publisher_key(
        ephemeral_key().verifying_key().to_bytes(),
        PublisherIdentity::new("fixture"),
    );
    let decision = other.evaluate(&contents.validated.digest, Some(&bundle.signature));
    assert_ne!(decision.outcome, KernelTrustOutcome::Trusted);
}

#[test]
fn a_signed_bundle_passes_the_checks_a_delivery_runs() {
    for fixture in Fixture::ALL {
        accepts(fixture, b"stands in for a CUBIN");
    }
}

/// What the NVRTC test does when NVRTC is absent: skip quietly, or fail
/// because `MAGNETAR_REQUIRE_CUDA=1` asked for CUDA, as the hardware tests do.
#[derive(Debug, PartialEq, Eq)]
enum WithoutNvrtc {
    Skip,
    Fail,
}

/// Decides [`WithoutNvrtc`] from the raw value of `MAGNETAR_REQUIRE_CUDA`;
/// only the exact value `1` makes the absence of NVRTC a failure.
fn without_nvrtc(require_cuda: Option<&str>) -> WithoutNvrtc {
    if require_cuda == Some("1") {
        WithoutNvrtc::Fail
    } else {
        WithoutNvrtc::Skip
    }
}

#[test]
fn absent_nvrtc_skips_unless_cuda_is_required() {
    assert_eq!(without_nvrtc(None), WithoutNvrtc::Skip);
    assert_eq!(without_nvrtc(Some("0")), WithoutNvrtc::Skip);
    assert_eq!(without_nvrtc(Some("")), WithoutNvrtc::Skip);
    assert_eq!(without_nvrtc(Some("1")), WithoutNvrtc::Fail);
}

#[test]
fn a_revision_is_the_same_kernel_under_another_identity() {
    let key = ephemeral_key();
    let image: &[u8] = b"stands in for a CUBIN";
    let first = KernelBundle::sign(Fixture::SiluMul, 1, 8, "sm_86", image, &key).unwrap();
    let revision = |name| {
        KernelBundle::sign_revision(Fixture::SiluMul, 1, 8, "sm_86", image, name, &key).unwrap()
    };
    let next = revision("n+1");
    assert_ne!(next.identity, first.identity);
    assert_ne!(next.identity, revision("n+2").identity);
    assert_eq!(next.identity, revision("n+1").identity);
    assert_eq!(next.blob, first.blob);
    let contents = validate_kernel_exchange_archive(
        &next.archive,
        &KernelManifestLimits::default(),
        &KernelExchangeArchiveLimits::default(),
    )
    .unwrap();
    assert_eq!(contents.validated.digest, next.descriptor().manifest_digest);
}

#[test]
fn nvrtc_compiles_each_fixture_into_a_bundle() {
    for fixture in Fixture::ALL {
        let image = match compile_cubin(fixture.source(), "sm_86") {
            Ok(image) => image,
            Err(CompileError::NvrtcNotInstalled) => {
                let require_cuda = std::env::var("MAGNETAR_REQUIRE_CUDA").ok();
                if without_nvrtc(require_cuda.as_deref()) == WithoutNvrtc::Fail {
                    panic!("MAGNETAR_REQUIRE_CUDA=1 but NVRTC is not installed");
                }
                eprintln!("skipped: {}", CompileError::NvrtcNotInstalled);
                return;
            }
            Err(error) => panic!("{fixture:?}: {error}"),
        };
        assert!(image.starts_with(b"\x7fELF"), "{fixture:?}");
        println!("{fixture:?}: {} bytes of sm_86 CUBIN", image.len());
        accepts(fixture, &image);
    }
}

#[test]
fn a_source_nvrtc_refuses_reports_its_log() {
    match compile_cubin("this is not CUDA", "sm_86") {
        Err(CompileError::Refused(log)) => assert!(log.contains("error"), "{log}"),
        Err(CompileError::NvrtcNotInstalled) => eprintln!("skipped: NVRTC is not installed"),
        Ok(_) => panic!("nonsense compiled"),
    }
}
