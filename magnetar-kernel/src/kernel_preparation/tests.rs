use super::*;
use crate::{
    GridAxis, KernelBlobDescriptor, KernelBlobRole, KernelManifestArtifact, KernelManifestV1,
};
use magnetar_core::{OperatorFamily, OperatorId, device::DeviceId};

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
