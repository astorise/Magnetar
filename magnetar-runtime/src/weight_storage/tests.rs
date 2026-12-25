use super::*;

#[test]
fn the_report_counts_each_form_apart() {
    let mut report = WeightStorageReport::default();
    assert_eq!(report.to_string(), "0 weights");
    for (name, form, bytes) in [
        (
            "a",
            WeightStorageForm::Packed(PackedWeightFormat::Q4K),
            1 << 20,
        ),
        (
            "b",
            WeightStorageForm::Packed(PackedWeightFormat::Q4K),
            1 << 20,
        ),
        (
            "c",
            WeightStorageForm::Dequantized {
                from: PackedWeightFormat::Q4K,
                reason: DequantizedReason::DeclinedByProvider,
            },
            8 << 20,
        ),
        ("d", WeightStorageForm::FullPrecision, 1 << 19),
        (
            "h",
            WeightStorageForm::DequantizedAtIngestion(ModelQuantizationFormat::Awq),
            2 << 20,
        ),
        ("e", WeightStorageForm::RowTable, 0),
        (
            "f",
            WeightStorageForm::ExpertTable(PackedWeightFormat::Q2_0),
            4096,
        ),
        (
            "g",
            WeightStorageForm::Dequantized {
                from: PackedWeightFormat::Q8_0,
                reason: DequantizedReason::NotOffered,
            },
            4 << 20,
        ),
    ] {
        report.record(name.into(), WeightStorage { form, bytes });
    }
    assert_eq!(
        report.to_string(),
        "8 weights: 1 dequantized from awq (by its loader) 2.0 MiB, \
         1 dequantized from q4_k (declined by the Provider) 8.0 MiB, \
         1 dequantized from q8_0 (not offered packed) 4.0 MiB, \
         1 expert tables q2_0 0.0 MiB, 1 full precision 0.5 MiB, \
         2 packed q4_k 2.0 MiB, 1 read by row 0.0 MiB"
    );
    let dequantized: Vec<_> = report.dequantized().map(|(name, _)| name).collect();
    assert_eq!(dequantized, ["c", "g", "h"]);
    report.clear();
    assert_eq!(report.iter().count(), 0);
}

#[test]
fn held_bytes_are_totalled_apart_from_the_weights_not_reported() {
    let mut storage = WeightStorageReport::default();
    for (name, bytes) in [("a", 4 << 20), ("b", 2 << 20), ("c", 1 << 20)] {
        let form = WeightStorageForm::FullPrecision;
        storage.record(name.into(), WeightStorage { form, bytes });
    }

    let report = HeldWeightReport::new(&storage, |name| match name {
        "a" => Some(2 << 20),
        "b" => Some(2 << 20),
        _ => None,
    });
    assert_eq!(report.accounted_bytes(), 7 << 20);
    assert_eq!(report.held_bytes(), Some(4 << 20));
    assert_eq!(report.not_reported(), 1);
    assert_eq!(
        report.iter().last(),
        Some((
            "c",
            HeldWeight {
                accounted: 1 << 20,
                held: None
            }
        ))
    );
    assert_eq!(
        report.to_string(),
        "3 weights: 4.0 MiB held of 6.0 MiB accounted, 1 not reported (1.0 MiB accounted)"
    );

    let silent = HeldWeightReport::new(&storage, |_| None);
    assert_eq!(silent.held_bytes(), None);
    assert_eq!(
        silent.to_string(),
        "3 weights: 3 not reported (7.0 MiB accounted)"
    );
}
