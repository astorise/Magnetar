use super::*;
use magnetar_core::{OperatorFamily, OperatorId};
use serde_json::json;
use std::collections::BTreeMap;

fn inputs() -> (KernelSemanticBinding, KernelManifestSpecialization) {
    let semantic = KernelSemanticBinding::single(OperatorId::magnetar(
        "matmul",
        1,
        OperatorFamily::LinearAlgebra,
    ));
    let specialization = KernelManifestSpecialization {
        exact_dimensions: BTreeMap::from([("m".into(), 16), ("n".into(), 32), ("k".into(), 8)]),
        dtype: Some("f32".into()),
        layout: Some("contiguous".into()),
        ..Default::default()
    };
    (semantic, specialization)
}
fn extension(data: Value) -> KernelManifestExtension {
    KernelManifestExtension {
        namespace: CUDA_LAUNCH_NAMESPACE.into(),
        required: true,
        data,
    }
}
fn valid() -> Value {
    json!({"entry":"matmul_f32","parameters":[{"input":0},{"input":1},{"output":0},{"element_count":{"input":0}},{"constant":0}],"block":[16,16,1],"grid":[{"ceil_div":{"dimension":{"input":0,"axis":0}},"by":16},1,1],"dynamic_shared_bytes":0})
}

#[test]
fn accepts_closed_descriptor_and_builds_typed_model() {
    let (semantic, specialization) = inputs();
    let parsed = parse_cuda_launch_descriptor(
        &extension(valid()),
        &semantic,
        &specialization,
        &CudaLaunchLimits::default(),
    )
    .unwrap();
    assert_eq!(parsed.entry, "matmul_f32");
    assert_eq!(parsed.block, [16, 16, 1]);
    assert_eq!(parsed.parameters[0], LaunchParameter::Input(0));
}

#[test]
fn rejects_unknown_namespace_and_optional_extension() {
    let (s, p) = inputs();
    let mut ext = extension(valid());
    ext.namespace = "other".into();
    assert_eq!(
        parse_cuda_launch_descriptor(&ext, &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::WrongNamespace)
    );
    let mut ext = extension(valid());
    ext.required = false;
    assert_eq!(
        parse_cuda_launch_descriptor(&ext, &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::NotRequired)
    );
}

#[test]
fn rejects_unknown_parameter_kinds_and_extra_keys() {
    let (s, p) = inputs();
    let mut v = valid();
    v["parameters"][0] = json!({"pointer_add":{"input":0}});
    assert!(matches!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::Unsupported(_))
    ));
    let mut v = valid();
    v["surprise"] = json!(true);
    assert!(matches!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::Malformed(_))
    ));
}

#[test]
fn rejects_input_output_and_dimension_indices_outside_contract() {
    let (s, p) = inputs();
    for bad in [
        json!({"input":2}),
        json!({"output":1}),
        json!({"dimension":{"input":0,"axis":16}}),
    ] {
        let mut v = valid();
        v["parameters"][0] = bad;
        assert!(
            parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default())
                .is_err()
        );
    }
}

#[test]
fn rejects_block_grid_shared_memory_and_arithmetic_overflow() {
    let (s, p) = inputs();
    let mut v = valid();
    v["block"] = json!([1024, 2, 1]);
    assert!(matches!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::Limit(_))
    ));
    let mut v = valid();
    v["dynamic_shared_bytes"] = json!(49153);
    assert!(matches!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::Limit(_))
    ));
    let mut v = valid();
    v["grid"][0] = json!({"ceil_div":{"element_count":{"input":0}},"by":0});
    assert!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()).is_err()
    );
    let mut v = valid();
    v["block"] = json!([4294967295u64, 4294967295u64, 2]);
    assert!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()).is_err()
    );
}

#[test]
fn rejects_fused_binding_unsupported_dtype_and_unbounded_i32() {
    let (s, p) = inputs();
    let fused = KernelSemanticBinding::fused([
        OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
        OperatorId::magnetar("matmul", 1, OperatorFamily::LinearAlgebra),
    ]);
    assert!(matches!(
        parse_cuda_launch_descriptor(
            &extension(valid()),
            &fused,
            &p,
            &CudaLaunchLimits::default()
        ),
        Err(LaunchDescriptorError::SemanticBinding(_))
    ));
    let mut unsupported = p.clone();
    unsupported.dtype = Some("f16".into());
    assert!(matches!(
        parse_cuda_launch_descriptor(
            &extension(valid()),
            &s,
            &unsupported,
            &CudaLaunchLimits::default()
        ),
        Err(LaunchDescriptorError::Specialization(_))
    ));
    let mut v = valid();
    v["parameters"][4] = json!({"attribute":{"name":"alpha","type":"i32"}});
    assert!(matches!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()),
        Err(LaunchDescriptorError::SemanticBinding(_))
    ));
}

#[test]
fn rejects_nonfinite_float_constant_and_malformed_entry() {
    let (s, p) = inputs();
    let mut v = valid();
    v["entry"] = json!("bad-name");
    assert!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()).is_err()
    );
    let mut v = valid();
    v["parameters"][4] = json!({"constant":1e100});
    assert!(
        parse_cuda_launch_descriptor(&extension(v), &s, &p, &CudaLaunchLimits::default()).is_err()
    );
}

#[test]
fn grid_and_parameter_bounds_come_from_the_referenced_input() {
    let (semantic, mut shape) = inputs();
    let mut data = valid();
    data["grid"] = json!({"ceil_div":{"element_count":{"input":0}},"by": 32});
    let mut limits = CudaLaunchLimits::default();
    let parse = |d: &Value, p: &KernelManifestSpecialization, l: &CudaLaunchLimits| {
        parse_cuda_launch_descriptor(&extension(d.clone()), &semantic, p, l)
    };
    limits.max_grid_dimensions[0] = 4;
    parse(&data, &shape, &limits).unwrap();
    limits.max_grid_dimensions[0] = 3;
    assert!(matches!(
        parse(&data, &shape, &limits),
        Err(LaunchDescriptorError::Limit(_))
    ));
    shape.exact_dimensions.insert("k".into(), i32::MAX as u64);
    assert!(matches!(
        parse(&data, &shape, &limits),
        Err(LaunchDescriptorError::Specialization(_))
    ));
    data["parameters"][3] = json!({"dimension":{"input":0,"axis":2}});
    assert!(matches!(
        parse(&data, &shape, &limits),
        Err(LaunchDescriptorError::Specialization(_))
    ));
}

#[test]
fn an_optional_input_is_accepted_only_when_the_specialization_binds_it() {
    let semantic = KernelSemanticBinding::single(OperatorId::magnetar(
        "rmsnorm",
        1,
        OperatorFamily::Normalization,
    ));
    let mut specialization = KernelManifestSpecialization {
        exact_dimensions: BTreeMap::from([("rows".into(), 1), ("width".into(), 8)]),
        dtype: Some("f32".into()),
        layout: Some("contiguous".into()),
        ..Default::default()
    };
    let weighted = json!({"entry":"rmsnorm_f32","parameters":[{"input":0},{"input":1},{"output":0},{"element_count":{"input":1}}],"block":[8,1,1],"grid":1,"dynamic_shared_bytes":0});
    let unweighted = json!({"entry":"rmsnorm_f32","parameters":[{"input":0},{"output":0}],"block":[8,1,1],"grid":1,"dynamic_shared_bytes":0});
    let parse = |data: &Value, specialization: &KernelManifestSpecialization| {
        parse_cuda_launch_descriptor(
            &extension(data.clone()),
            &semantic,
            specialization,
            &CudaLaunchLimits::default(),
        )
    };
    let refused = |result| matches!(result, Err(LaunchDescriptorError::SemanticBinding(_)));
    assert!(refused(parse(&weighted, &specialization)));
    parse(&unweighted, &specialization).unwrap();

    specialization.bound_inputs = [1].into();
    parse(&weighted, &specialization).unwrap();
    // Declared but not passed, and a required or unknown index.
    assert!(refused(parse(&unweighted, &specialization)));
    for input in [0, 2] {
        specialization.bound_inputs = [1, input].into();
        assert!(refused(parse(&weighted, &specialization)), "{input}");
    }
}
