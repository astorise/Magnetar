//! Cross-check the loader's non-mixer plans against the Olala Component.

use magnetar_component_olala::block_profile::{
    BlockWeightSpec, BlockWeightTransform, MiniBlockProfile,
};
use magnetar_loader_huggingface::olala_block_weights::{
    OlalaBlockWeightPlan, OlalaBlockWeightTransform, plan_pinned_mini_block_weights,
    plan_pinned_mini_model_weights,
};
use magnetar_runtime::ModelDType;
use std::collections::BTreeSet;

const CONFIG: &[u8] =
    include_bytes!("../../../components/olala/tests/fixtures/olala-mini.config.json");
const HEADER: &[u8] =
    include_bytes!("../../../loaders/huggingface/testdata/olala-mini/model.header");

fn compare(
    actual: &[OlalaBlockWeightPlan],
    expected: &[BlockWeightSpec],
    names: &mut BTreeSet<String>,
) {
    assert_eq!(actual.len(), expected.len());
    for (plan, spec) in actual.iter().zip(expected) {
        assert_eq!(plan.checkpoint_name(), spec.checkpoint_name);
        assert_eq!(
            plan.checkpoint_shape(),
            spec.checkpoint_shape
                .iter()
                .map(|&n| n as u64)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            plan.operator_shape(),
            spec.operator_shape
                .iter()
                .map(|&n| n as u64)
                .collect::<Vec<_>>()
        );
        let dtype = match spec.checkpoint_dtype {
            "F32" => ModelDType::F32,
            "BF16" => ModelDType::Bf16,
            other => panic!("unexpected Component dtype {other}"),
        };
        assert_eq!(plan.storage_dtype(), dtype);
        let transform = match spec.transform {
            BlockWeightTransform::Identity => OlalaBlockWeightTransform::Identity,
            BlockWeightTransform::TransposeMatrix => OlalaBlockWeightTransform::Transpose,
            BlockWeightTransform::PackExpertInput => OlalaBlockWeightTransform::PackExpertInput,
            BlockWeightTransform::PackExpertOutput => OlalaBlockWeightTransform::PackExpertOutput,
        };
        assert_eq!(plan.transform(), transform);
        assert!(names.insert(plan.logical_name().to_owned()));
    }
}

#[test]
fn pinned_olala_non_mixer_plans_match_component_specs() {
    let profile = MiniBlockProfile::from_huggingface_config(CONFIG).unwrap();
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    let mut names = BTreeSet::new();
    compare(
        &plan_pinned_mini_model_weights(CONFIG, &inventory).unwrap(),
        &profile.model_weights(),
        &mut names,
    );
    for layer in 0..36 {
        compare(
            &plan_pinned_mini_block_weights(CONFIG, &inventory, layer).unwrap(),
            &profile.plan_layer(layer).unwrap().weights,
            &mut names,
        );
    }
    assert_eq!(names.len(), 477);
}
