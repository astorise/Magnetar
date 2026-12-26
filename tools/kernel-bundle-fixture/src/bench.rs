//! Qualification of a precompiled kernel, outside the Runtime
//! (`prepare-prebuilt-cuda-kernels` 5.2): the Provider prepares it, its output
//! is compared with the Reference CPU kernel's, and the evidence says what was
//! measured.

use std::{collections::BTreeMap, time::Duration, time::Instant};

use ed25519_dalek::SigningKey;
use magnetar_core::{ComputeDType, TensorLayoutKind, binding::ProviderBinding};
use magnetar_kernel::kernel_artifact::CompiledKernelArtifactId;
use magnetar_kernel::kernel_artifact_source::signed_digest_string;
use magnetar_kernel::kernel_preparation::{
    KernelPreparationRequest, KernelPreparationTarget, artifact_launch_descriptor,
};
use magnetar_kernel::kernel_qualification::{
    CorrectnessOracleIdentity, DifferentialOutcome, KernelQualificationEvidence,
    QualificationIdentity, QualificationProfile, QualificationRecord, ToleranceProfile,
    evaluate_differential,
};
use magnetar_provider_api::provider_api::Provider;
use magnetar_provider_api::tensor::HostTensor;

use crate::{Fixture, KernelBundle};

mod launch;
pub use launch::{Launched, launch_once};

pub const SUITE_VERSION: &str = "kernel-bundle-bench@1";

/// The tolerance each fixture is held to. `rmsnorm` sums a whole row, in a
/// different order from the oracle.
pub fn tolerance(fixture: Fixture) -> ToleranceProfile {
    let bound = match fixture {
        Fixture::SiluMul => 1e-5,
        Fixture::RmsNorm => 1e-4,
    };
    ToleranceProfile {
        absolute: Some(bound),
        relative: Some(bound),
        ..ToleranceProfile::default()
    }
}

/// `[rows, width]` shapes: one element, tails below and past a block of 256,
/// several rows, and the shape the kernel is delivered for.
pub fn shapes(delivered: [u64; 2]) -> Vec<[u64; 2]> {
    let mut shapes = vec![[1, 1], [3, 7], [1, 255], [1, 257], [5, 257], [3, 1000]];
    shapes.push([delivered[0], delivered[1] + 1]);
    shapes.push(delivered);
    shapes.dedup();
    shapes
}

/// How far `actual` is from `expected`.
pub fn compare(actual: &[f32], expected: &[f32]) -> DifferentialOutcome {
    let mut outcome = DifferentialOutcome::matching();
    outcome.shape_match = actual.len() == expected.len();
    for (&actual, &expected) in actual.iter().zip(expected) {
        if !actual.is_finite() || !expected.is_finite() {
            outcome.nan_inf_behavior_match &=
                actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan();
            continue;
        }
        let error = (f64::from(actual) - f64::from(expected)).abs();
        outcome.max_absolute_error = outcome.max_absolute_error.max(error);
        if expected != 0.0 {
            let relative = error / f64::from(expected).abs();
            outcome.max_relative_error = outcome.max_relative_error.max(relative);
        }
    }
    outcome
}

/// The worst of two measurements.
pub fn worst(a: DifferentialOutcome, b: DifferentialOutcome) -> DifferentialOutcome {
    DifferentialOutcome {
        shape_match: a.shape_match && b.shape_match,
        dtype_match: a.dtype_match && b.dtype_match,
        max_absolute_error: a.max_absolute_error.max(b.max_absolute_error),
        max_relative_error: a.max_relative_error.max(b.max_relative_error),
        nan_inf_behavior_match: a.nan_inf_behavior_match && b.nan_inf_behavior_match,
        aliasing_behavior_match: a.aliasing_behavior_match && b.aliasing_behavior_match,
        mutation_behavior_match: a.mutation_behavior_match && b.mutation_behavior_match,
        error_behavior_match: a.error_behavior_match && b.error_behavior_match,
    }
}

/// The evidence for `bundle` from what was measured against `oracle`:
/// qualified when the outcome is within tolerance, rejected otherwise.
pub fn evidence(
    fixture: Fixture,
    bundle: &KernelBundle,
    architecture: &str,
    provider_version: &str,
    oracle: &dyn Provider,
    outcome: &DifferentialOutcome,
) -> KernelQualificationEvidence {
    let operator = fixture.operator();
    let mut identity = QualificationIdentity::new(
        CompiledKernelArtifactId::from_digest(signed_digest_string(&bundle.blob)),
        operator.version(),
        SUITE_VERSION,
        architecture,
        provider_version,
    );
    identity.dtype.insert(ComputeDType::Float32);
    identity.layout.insert(TensorLayoutKind::Contiguous);
    let oracle = oracle.metadata();
    let mut record = QualificationRecord::new(
        identity,
        QualificationProfile::baseline_correctness(),
        CorrectnessOracleIdentity {
            provider: ProviderBinding::new(oracle.name),
            version: oracle.version,
        },
    );
    record.start_qualifying().expect("a new record starts");
    if evaluate_differential(outcome, &tolerance(fixture)).is_ok() {
        record.mark_qualified(None).expect("qualifies");
    } else {
        record.reject().expect("rejects");
    }
    KernelQualificationEvidence {
        bundle: bundle.identity.clone(),
        operator,
        record,
    }
}

/// What the bench measured.
pub struct Qualification {
    pub outcome: DifferentialOutcome,
    /// The first launch of the kernel of the delivered shape.
    pub first_launch: Duration,
    /// Preparing that kernel.
    pub preparation: Duration,
}

/// Prepares `image` once per shape, runs it against `reference`, the
/// Reference CPU, on the same inputs and releases it. The last shape is the delivered one.
pub fn qualify(
    provider: &dyn Provider,
    reference: &dyn Provider,
    fixture: Fixture,
    image: &[u8],
    target: &KernelPreparationTarget,
    delivered: [u64; 2],
    key: &SigningKey,
) -> Qualification {
    let api = provider
        .kernel_preparation_api()
        .expect("the Provider prepares precompiled kernels");
    let mut result = Qualification {
        outcome: DifferentialOutcome::matching(),
        first_launch: Duration::ZERO,
        preparation: Duration::ZERO,
    };
    for [rows, width] in shapes(delivered) {
        let bundle =
            KernelBundle::sign(fixture, rows, width, &target.architecture, image, key).unwrap();
        let artifact = &bundle.manifest.artifacts[0];
        let started = Instant::now();
        let handle = api
            .prepare(KernelPreparationRequest {
                bundle: bundle.identity.clone(),
                blob: bundle.blob.clone(),
                bytes: image.into(),
                format: artifact.blob.format.clone(),
                architecture: target.architecture.clone(),
                launch: artifact_launch_descriptor(&bundle.manifest, artifact, target)
                    .expect("the fixture's launch descriptor fits the Device"),
                semantic: artifact.semantic_binding.clone().unwrap(),
                specialization: artifact.specialization.clone(),
                device: target.device.clone(),
            })
            .unwrap_or_else(|error| panic!("{fixture:?} [{rows}, {width}]: {error:?}"));
        result.preparation = started.elapsed();

        let values = |seed: u64, shape: &[u64]| {
            let values: Vec<f32> = (0..shape.iter().product())
                .map(|i: u64| ((i * 37 + seed * 11) % 101) as f32 / 13.0 - 3.5)
                .collect();
            HostTensor::new(shape, values).expect("as many values as the shape has")
        };
        let inputs = match fixture {
            Fixture::SiluMul => [values(1, &[rows, width]), values(2, &[rows, width])],
            Fixture::RmsNorm => [values(1, &[rows, width]), values(2, &[width])],
        };
        let attributes = match fixture {
            Fixture::SiluMul => BTreeMap::new(),
            Fixture::RmsNorm => launch::epsilon(1e-5),
        };
        let oracle = reference
            .kernel_advertisements()
            .into_iter()
            .find(|advertisement| advertisement.id.operator == fixture.operator())
            .expect("the Reference CPU implements the operator");
        let shape = [rows, width];
        let expected = launch_once(reference, &oracle, &inputs, shape, &attributes)
            .expect("the Reference CPU runs");
        let measured =
            match launch_once(provider, &handle.advertisement, &inputs, shape, &attributes) {
                Ok(Launched { output, elapsed }) => {
                    result.first_launch = elapsed;
                    compare(&output, &expected.output)
                }
                Err(error) => {
                    eprintln!("{fixture:?} [{rows}, {width}]: {error}");
                    DifferentialOutcome {
                        error_behavior_match: false,
                        ..DifferentialOutcome::matching()
                    }
                }
            };
        result.outcome = worst(result.outcome, measured);
        api.release(&handle.id)
            .unwrap_or_else(|error| panic!("release: {error:?}"));
    }
    result
}
