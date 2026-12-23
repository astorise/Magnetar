//! The form each weight of a Model Instance was stored in, so that a
//! block-quantized weight computed from its dequantized `f32` values is never
//! taken for one kept packed (`execute-direct-quantized-weights` task 2.3).
//!
//! Model Loading offers a block-quantized matrix packed to the Provider and
//! stages its `f32` values, four to eighteen times larger, when the Provider
//! declines it. The weight-materialization transaction records which of the
//! two happened, weight by weight, as it stages them.

use crate::packed_weight::PackedWeightFormat;
use std::collections::BTreeMap;
use std::fmt;

/// What a weight's values are read from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightStorageForm {
    /// The Provider keeps the artifact's blocks. Its Kernels read them
    /// packed, or dequantize what they read where they have no direct path.
    Packed(PackedWeightFormat),
    /// The Provider reads the artifact's blocks expert by expert.
    ExpertTable(PackedWeightFormat),
    /// The rows a step names are read from the artifact.
    RowTable,
    /// The artifact holds blocks, and the Provider their `f32` values: not
    /// direct quantized execution.
    Dequantized {
        from: PackedWeightFormat,
        reason: DequantizedReason,
    },
    /// The artifact holds no blocks; the values were staged as `f32`.
    FullPrecision,
}

/// Why a block-quantized weight was staged as `f32`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DequantizedReason {
    /// The Provider declined the packed weight.
    DeclinedByProvider,
    /// It was not offered packed: it is not a matrix whose stored rows are
    /// whole blocks, or the caller supplied its values already dequantized.
    NotOffered,
}

/// One weight's form, and the bytes the Memory Manager accounts for it: one
/// page for an expert table, none for a table read by row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeightStorage {
    pub form: WeightStorageForm,
    pub bytes: u64,
}

/// The form of every weight of a Model Instance, by canonical tensor name.
/// Its `Display` is one line: how many weights are in each form, and their
/// bytes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WeightStorageReport {
    weights: BTreeMap<String, WeightStorage>,
}

impl WeightStorageReport {
    pub(crate) fn record(&mut self, name: String, storage: WeightStorage) {
        self.weights.insert(name, storage);
    }

    pub(crate) fn clear(&mut self) {
        self.weights.clear();
    }

    pub fn get(&self, name: &str) -> Option<WeightStorage> {
        self.weights.get(name).copied()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, WeightStorage)> {
        self.weights
            .iter()
            .map(|(name, storage)| (name.as_str(), *storage))
    }

    /// The block-quantized weights whose `f32` values were staged.
    pub fn dequantized(&self) -> impl Iterator<Item = (&str, WeightStorage)> {
        self.iter()
            .filter(|(_, storage)| matches!(storage.form, WeightStorageForm::Dequantized { .. }))
    }
}

impl fmt::Display for WeightStorageForm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Packed(format) => write!(f, "packed {}", format.as_str()),
            Self::ExpertTable(format) => write!(f, "expert tables {}", format.as_str()),
            Self::RowTable => f.write_str("read by row"),
            Self::Dequantized { from, reason } => write!(
                f,
                "dequantized from {} ({})",
                from.as_str(),
                match reason {
                    DequantizedReason::DeclinedByProvider => "declined by the Provider",
                    DequantizedReason::NotOffered => "not offered packed",
                }
            ),
            Self::FullPrecision => f.write_str("full precision"),
        }
    }
}

impl fmt::Display for WeightStorageReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut forms: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for storage in self.weights.values() {
            let (count, bytes) = forms.entry(storage.form.to_string()).or_default();
            *count += 1;
            *bytes += storage.bytes;
        }
        write!(f, "{} weights", self.weights.len())?;
        for (index, (form, (count, bytes))) in forms.iter().enumerate() {
            let separator = if index == 0 { ": " } else { ", " };
            let mebibytes = *bytes as f64 / f64::from(1 << 20);
            write!(f, "{separator}{count} {form} {mebibytes:.1} MiB")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
            "7 weights: 1 dequantized from q4_k (declined by the Provider) 8.0 MiB, \
             1 dequantized from q8_0 (not offered packed) 4.0 MiB, \
             1 expert tables q2_0 0.0 MiB, 1 full precision 0.5 MiB, \
             2 packed q4_k 2.0 MiB, 1 read by row 0.0 MiB"
        );
        let dequantized: Vec<_> = report.dequantized().map(|(name, _)| name).collect();
        assert_eq!(dequantized, ["c", "g"]);
        report.clear();
        assert_eq!(report.iter().count(), 0);
    }
}
