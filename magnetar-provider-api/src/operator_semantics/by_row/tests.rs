use super::*;

fn attributes() -> BTreeMap<String, OperatorAttributeValue> {
    [
        ("head_count", 4),
        ("kv_head_count", 2),
        ("head_dimension", 8),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), OperatorAttributeValue::Integer(value)))
    .collect()
}

/// Two rows whose sessions have room for 5 and 9 rows.
fn shapes() -> Vec<Vec<u64>> {
    [
        &[2, 32][..],
        &[2, 16],
        &[2, 16],
        &[2],
        &[5, 16],
        &[5, 16],
        &[9, 16],
        &[9, 16],
    ]
    .into_iter()
    .map(<[u64]>::to_vec)
    .collect()
}

fn read(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
    shapes: &[Vec<u64>],
) -> Result<AttentionByRow, HostOperatorError> {
    let shapes: Vec<&[u64]> = shapes.iter().map(Vec::as_slice).collect();
    AttentionByRow::new(attributes, &shapes)
}

#[test]
fn positions_are_whole_numbers_one_per_row() {
    let tensor = |values: &[f32]| HostTensor::new([values.len() as u64], values.to_vec()).unwrap();
    assert_eq!(row_positions(&tensor(&[0.0, 7.0]), 2).unwrap(), vec![0, 7]);
    let largest = (ROW_POSITION_LIMIT - 1) as f32;
    assert_eq!(
        row_positions(&tensor(&[largest]), 1).unwrap(),
        vec![ROW_POSITION_LIMIT - 1]
    );
    for refused in [
        -1.0,
        0.5,
        f32::NAN,
        f32::INFINITY,
        ROW_POSITION_LIMIT as f32,
    ] {
        assert!(row_positions(&tensor(&[refused]), 1).is_err(), "{refused}");
    }
    assert!(row_positions(&tensor(&[1.0, 2.0]), 3).is_err());
    let matrix = HostTensor::new([1, 2], vec![1.0, 2.0]).unwrap();
    assert!(row_positions(&matrix, 2).is_err());
}

#[test]
fn an_invocation_is_read_from_its_attributes_and_shapes() {
    let mut attributes = attributes();
    let config = read(&attributes, &shapes()).unwrap();
    assert_eq!(
        config,
        AttentionByRow {
            rows: 2,
            head_count: 4,
            kv_head_count: 2,
            head_dimension: 8,
            window_size: None,
            scale: None,
        }
    );
    assert_eq!(config.kv_width(), 16);
    config.check_room(0, 4, 5).unwrap();
    assert!(config.check_room(0, 5, 5).is_err());

    attributes.insert("window_size".into(), OperatorAttributeValue::Integer(3));
    attributes.insert("scale".into(), OperatorAttributeValue::Float(0.5));
    let config = read(&attributes, &shapes()).unwrap();
    assert_eq!((config.window_size, config.scale), (Some(3), Some(0.5)));

    // Without its own count, K has as many heads as Q.
    attributes.remove("kv_head_count");
    let mut wide = shapes();
    wide[1..3].fill(vec![2, 32]);
    wide[4..].iter_mut().for_each(|store| store[1] = 32);
    assert_eq!(read(&attributes, &wide).unwrap().kv_head_count, 4);
}

#[test]
fn an_attribute_out_of_its_range_is_refused() {
    let refused = |name: &str, value: Option<OperatorAttributeValue>| {
        let mut attributes = attributes();
        match value {
            Some(value) => attributes.insert(name.into(), value),
            None => attributes.remove(name),
        };
        assert!(
            read(&attributes, &shapes()).is_err(),
            "{name}: {attributes:?}"
        );
    };
    refused("head_count", None);
    refused("head_dimension", None);
    for name in [
        "head_count",
        "kv_head_count",
        "head_dimension",
        "window_size",
    ] {
        refused(name, Some(OperatorAttributeValue::Integer(0)));
        refused(name, Some(OperatorAttributeValue::Float(2.0)));
    }
    refused("kv_head_count", Some(OperatorAttributeValue::Integer(3)));
    refused(
        "head_dimension",
        Some(OperatorAttributeValue::Integer(i64::MAX)),
    );
    refused("scale", Some(OperatorAttributeValue::Float(f64::NAN)));
    refused("scale", Some(OperatorAttributeValue::Integer(1)));
}

#[test]
fn every_input_must_have_the_shape_its_place_gives_it() {
    let shapes = shapes();
    for (index, shape) in [
        (0, vec![2, 31]),
        (0, vec![0, 32]),
        (0, vec![]),
        (1, vec![1, 16]),
        (2, vec![2, 32]),
        (3, vec![3]),
        (3, vec![1, 2]),
        (4, vec![5, 32]),
        (5, vec![4, 16]),
        (6, vec![9]),
        (7, vec![9, 16, 1]),
    ] {
        let mut wrong = shapes.clone();
        wrong[index] = shape;
        assert!(read(&attributes(), &wrong).is_err(), "{wrong:?}");
    }
    for count in [0, 3, 4, 6, 7] {
        assert!(read(&attributes(), &shapes[..count]).is_err(), "{count}");
    }
    let rows = ATTENTION_BY_ROW_MAX_ROWS as u64;
    let many = |rows: u64| {
        let mut many = vec![vec![rows, 32], vec![rows, 16], vec![rows, 16], vec![rows]];
        many.extend(vec![vec![5, 16]; 2 * rows as usize]);
        many
    };
    assert!(read(&attributes(), &many(rows)).is_ok());
    assert!(read(&attributes(), &many(rows + 1)).is_err());
}
