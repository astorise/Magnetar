use super::*;

#[test]
fn flattens_heads_in_order_and_rejects_invalid_shapes() {
    let input = HostTensor::new([2, 2, 3], (0..12).map(|n| n as f32).collect::<Vec<_>>()).unwrap();
    let output = flatten_heads(&input).unwrap();
    assert_eq!(output.shape, [2, 6]);
    assert_eq!(output.data, input.data);
    assert!(flatten_heads_shape(&[1, 2]).is_err());
    assert!(flatten_heads_shape(&[1, 0, 2]).is_err());
    assert!(flatten_heads_shape(&[2, u64::MAX, 2]).is_err());
    assert!(flatten_heads_shape(&[1, 67_108_865, 1]).is_err());
    assert!(
        flatten_heads(&HostTensor {
            shape: vec![1, 2, 3],
            data: vec![0.0]
        })
        .is_err()
    );
}
