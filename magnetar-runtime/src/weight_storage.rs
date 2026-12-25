//! The form each weight of a Model Instance was stored in, so that a
//! block-quantized weight computed from its dequantized `f32` values is never
//! taken for one kept packed (`execute-direct-quantized-weights` task 2.3).
//!
//! Model Loading offers a block-quantized matrix packed to the Provider and
//! stages its `f32` values, four to eighteen times larger, when the Provider
//! declines it. The weight-materialization transaction records which of the
//! two happened, weight by weight, as it stages them. A loader that serves a
//! quantized tensor's dequantized values declares it, and that is recorded too.

use crate::model::ModelQuantizationFormat;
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
    /// The loader dequantized the artifact's values, in a quantization the
    /// Runtime has no packed format for: not direct quantized execution.
    DequantizedAtIngestion(ModelQuantizationFormat),
    /// The artifact holds the values unquantized; they were staged as `f32`.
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

    pub fn iter(&self) -> impl Iterator<Item = (&str, WeightStorage)> {
        self.weights
            .iter()
            .map(|(name, storage)| (name.as_str(), *storage))
    }

    /// The quantized weights whose `f32` values were staged.
    pub fn dequantized(&self) -> impl Iterator<Item = (&str, WeightStorage)> {
        self.iter().filter(|(_, storage)| {
            matches!(
                storage.form,
                WeightStorageForm::Dequantized { .. }
                    | WeightStorageForm::DequantizedAtIngestion(_)
            )
        })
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
            Self::DequantizedAtIngestion(from) => {
                write!(f, "dequantized from {} (by its loader)", from.as_str())
            }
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

/// What one weight takes: the bytes the Memory Manager accounts for it and
/// the bytes its Provider says it holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeldWeight {
    pub accounted: u64,
    /// `None`: the Provider did not say.
    pub held: Option<u64>,
}

/// [`WeightStorageReport`] beside what the Provider holds at the moment it was
/// asked, by canonical tensor name: a Provider may keep a weight in fewer
/// bytes than are accounted, and may expand it later. Its `Display` is one
/// line of totals, the weights not reported apart from the others.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HeldWeightReport {
    weights: BTreeMap<String, HeldWeight>,
}

impl HeldWeightReport {
    pub fn new(storage: &WeightStorageReport, held: impl Fn(&str) -> Option<u64>) -> Self {
        let weights = storage
            .iter()
            .map(|(name, storage)| {
                let weight = HeldWeight {
                    accounted: storage.bytes,
                    held: held(name),
                };
                (name.to_string(), weight)
            })
            .collect();
        Self { weights }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, HeldWeight)> {
        self.weights
            .iter()
            .map(|(name, weight)| (name.as_str(), *weight))
    }

    pub fn accounted_bytes(&self) -> u64 {
        self.weights.values().map(|weight| weight.accounted).sum()
    }

    /// The sum over the weights the Provider answered for; `None` when it
    /// answered for none.
    pub fn held_bytes(&self) -> Option<u64> {
        self.weights
            .values()
            .filter_map(|weight| weight.held)
            .reduce(|total, held| total + held)
    }

    pub fn not_reported(&self) -> usize {
        self.weights
            .values()
            .filter(|weight| weight.held.is_none())
            .count()
    }
}

impl fmt::Display for HeldWeightReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mebibytes = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        let silent = self.weights.values().filter(|weight| weight.held.is_none());
        let silent: u64 = silent.map(|weight| weight.accounted).sum();
        write!(f, "{} weights: ", self.weights.len())?;
        if let Some(held) = self.held_bytes() {
            write!(
                f,
                "{:.1} MiB held of {:.1} MiB accounted, ",
                mebibytes(held),
                mebibytes(self.accounted_bytes() - silent)
            )?;
        }
        write!(
            f,
            "{} not reported ({:.1} MiB accounted)",
            self.not_reported(),
            mebibytes(silent)
        )
    }
}

#[cfg(test)]
mod tests;
