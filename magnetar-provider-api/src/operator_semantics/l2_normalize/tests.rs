use super::*;

#[test]
fn normalizes_rows_and_clamps_the_norm_not_the_squared_norm() {
    let input = HostTensor::new([3, 2], vec![3.0, 4.0, 0.0, 0.0, 3e-13, 4e-13]).unwrap();
    let original = input.clone();
    let output = l2_normalize(&input, 1e-12).unwrap();
    assert_eq!(output.shape, [3, 2]);
    for (actual, expected) in output.data.iter().zip([0.6, 0.8, 0.0, 0.0, 0.3, 0.4]) {
        assert!((actual - expected).abs() < 1e-6);
    }
    assert_eq!(input, original);
    let batched = HostTensor::new([2, 1, 2], vec![3.0, 4.0, -5.0, 12.0]).unwrap();
    let batched = l2_normalize(&batched, 1e-12).unwrap();
    assert_eq!(batched.shape, [2, 1, 2]);
    for (actual, expected) in batched
        .data
        .iter()
        .zip([0.6, 0.8, -5.0 / 13.0, 12.0 / 13.0])
    {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn rejects_invalid_shapes_values_and_epsilon() {
    assert!(l2_normalize_validate(&[]).is_err());
    assert!(l2_normalize_validate(&[1, 0]).is_err());
    assert!(l2_normalize_validate(&[2, u64::MAX]).is_err());
    assert!(l2_normalize_validate(&[67_108_865]).is_err());
    assert!(
        l2_normalize(
            &HostTensor {
                shape: vec![2],
                data: vec![1.0],
            },
            1e-12,
        )
        .is_err()
    );
    let input = HostTensor::new([2], vec![1.0, f32::NAN]).unwrap();
    assert!(l2_normalize(&input, 1e-12).is_err());
    let overflow = HostTensor::new([1], vec![f32::MAX]).unwrap();
    assert!(l2_normalize(&overflow, 1e-12).is_err());
    let valid = HostTensor::new([1], vec![1.0]).unwrap();
    for epsilon in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        assert!(l2_normalize(&valid, epsilon).is_err());
    }
    assert!(l2_normalize_epsilon(&BTreeMap::new()).is_err());
    for epsilon in [0.0, -1.0, f64::INFINITY, f64::NAN, 1e-100] {
        let attrs = BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(epsilon))]);
        assert!(l2_normalize_epsilon(&attrs).is_err());
    }
}
