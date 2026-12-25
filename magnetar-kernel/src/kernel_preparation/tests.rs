use super::*;
use crate::{
    GridAxis, KernelBlobDescriptor, KernelBlobRole, KernelManifestArtifact, KernelManifestV1,
};
use magnetar_core::{OperatorFamily, OperatorId, device::DeviceId};

#[test]
fn a_specialization_fixes_the_shape_of_every_required_operand() {
    let shapes = |operator: &str, dimensions: &[(&str, u64)]| {
        let catalog = shared_initial_operator_catalog();
        let operator = catalog
            .operators
            .values()
            .map(|spec| &spec.id)
            .find(|id| id.name() == operator)
            .expect("in the catalog");
        specialized_operand_shapes(
            operator,
            &KernelManifestSpecialization {
                exact_dimensions: dimensions
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), *value))
                    .collect(),
                ..Default::default()
            },
        )
    };
    let expected = |inputs: &[&[u64]], output: &[u64]| {
        Some(KernelOperandShapes {
            inputs: inputs.iter().map(|shape| shape.to_vec()).collect(),
            outputs: vec![output.to_vec()],
        })
    };
    assert_eq!(
        shapes("matmul", &[("m", 1), ("k", 4), ("n", 8)]),
        expected(&[&[1, 4], &[4, 8]], &[1, 8])
    );
    let rows = [("rows", 1), ("width", 8)];
    assert_eq!(
        shapes("silu-mul", &rows),
        expected(&[&[1, 8], &[1, 8]], &[1, 8])
    );
    assert_eq!(shapes("rmsnorm", &rows), expected(&[&[1, 8]], &[1, 8]));
    let bound = |input| {
        let operator = OperatorId::magnetar("rmsnorm", 1, OperatorFamily::Normalization);
        specialized_operand_shapes(
            &operator,
            &KernelManifestSpecialization {
                exact_dimensions: [("rows".to_owned(), 1), ("width".to_owned(), 8)].into(),
                bound_inputs: [input].into(),
                ..Default::default()
            },
        )
    };
    assert_eq!(bound(1), expected(&[&[1, 8], &[8]], &[1, 8]));
    // Not an optional input of this operator.
    assert_eq!(bound(0), None);
    assert_eq!(bound(2), None);
    assert_eq!(shapes("matmul", &[("m", 1), ("k", 4)]), None);
    assert_eq!(shapes("add", &rows), None);
}

#[test]
fn target_check_binds_device_format_architecture_and_staged_bytes() {
    let bytes: Arc<[u8]> = Arc::from(b"fixture".as_slice());
    let blob = KernelBlobDigest::of_bytes(&bytes);
    let format = KernelArtifactFormat::new("nvidia", "cubin");
    let artifact = KernelManifestArtifact::new(KernelBlobDescriptor::new(
        KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
        format.clone(),
        blob.clone(),
        bytes.len() as u64,
    ));
    let mut manifest = KernelManifestV1::default();
    manifest.artifacts.push(artifact);
    let device = DeviceBinding::new(DeviceId::new("cuda:0"));
    let mut request = KernelPreparationRequest {
        bundle: KernelBundleIdentity::from_manifest(&manifest),
        blob,
        bytes,
        format: format.clone(),
        architecture: "sm_86".into(),
        launch: LaunchDescriptor {
            entry: "example".into(),
            parameters: vec![],
            block: [1; 3],
            grid: std::array::from_fn(|_| GridAxis::Constant(1)),
            dynamic_shared_bytes: 0,
        },
        semantic: KernelSemanticBinding::single(OperatorId::magnetar(
            "matmul",
            1,
            OperatorFamily::LinearAlgebra,
        )),
        specialization: KernelManifestSpecialization::default(),
        device: device.clone(),
    };
    let mut capability = KernelPreparationCapability::default();
    let incompatible = Err(KernelPreparationError::IncompatibleTarget);
    assert_eq!(request.check_target(&capability), incompatible);
    capability.targets.push(KernelPreparationTarget {
        device,
        format,
        architecture: "sm_86".into(),
        limits: CudaLaunchLimits::default(),
    });
    assert_eq!(
        request.check_target(&capability),
        Ok(CudaLaunchLimits::default())
    );
    request.architecture = "sm_90".into();
    assert_eq!(request.check_target(&capability), incompatible);
    request.architecture = "sm_86".into();
    request.device = DeviceBinding::new(DeviceId::new("cuda:1"));
    assert_eq!(request.check_target(&capability), incompatible);
    request.device = capability.targets[0].device.clone();
    request.format = KernelArtifactFormat::new("nvidia", "ptx");
    assert_eq!(request.check_target(&capability), incompatible);
    request.format = capability.targets[0].format.clone();
    request.bytes = Arc::from(b"changed".as_slice());
    assert_eq!(
        request.check_target(&capability),
        Err(KernelPreparationError::BlobMismatch)
    );
    request.blob = KernelBlobDigest::of_bytes(&request.bytes);
    assert_eq!(
        request.check_target(&capability),
        Err(KernelPreparationError::BlobMismatch)
    );
}
