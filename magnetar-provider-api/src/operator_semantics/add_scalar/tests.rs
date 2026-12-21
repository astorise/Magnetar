use super::*;

#[test]
fn adds_a_signed_scalar_without_changing_the_input() {
    let input = HostTensor::new([2, 3], vec![-3.0, -1.0, 0.0, 1.0, 3.0, 7.0]).unwrap();
    let before = input.clone();
    let output = add_scalar(&input, -0.5).unwrap();
    assert_eq!(output.shape, [2, 3]);
    assert_eq!(output.data, [-3.5, -1.5, -0.5, 0.5, 2.5, 6.5]);
    assert_eq!(input, before);
    let nonfinite = HostTensor::new([2], vec![f32::INFINITY, f32::NAN]).unwrap();
    let output = add_scalar(&nonfinite, 1.15).unwrap();
    assert_eq!(output.data[0], f32::INFINITY);
    assert!(output.data[1].is_nan());
}

#[test]
fn invalid_attributes_and_malformed_tensors_are_rejected() {
    assert!(add_scalar_value(&BTreeMap::new()).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::MAX] {
        let attrs = BTreeMap::from([("value".into(), OperatorAttributeValue::Float(value))]);
        assert!(add_scalar_value(&attrs).is_err());
    }
    let wrong = BTreeMap::from([("value".into(), OperatorAttributeValue::Integer(1))]);
    assert!(add_scalar_value(&wrong).is_err());
    let attrs = BTreeMap::from([("value".into(), OperatorAttributeValue::Float(1.15))]);
    assert_eq!(add_scalar_value(&attrs).unwrap(), 1.15_f32);
    let malformed = HostTensor {
        shape: vec![2],
        data: vec![1.0],
    };
    assert!(add_scalar(&malformed, 1.0).is_err());
    assert!(add_scalar(&HostTensor::new([1], vec![0.0]).unwrap(), f32::NAN).is_err());
}
