//! Routed experts kept in their artifact and read by expert
//! (`support-qwen38-flash-next`, design D11).
//!
//! The real Qwen3.8-Flash-Next export has 24,576 experts of 1.2 to 1.5 MB:
//! 35 GB that neither the host nor the Devices can hold. A layer's stacked
//! expert tensor is not staged whole; the Runtime hands the Provider an
//! [`ExpertTable`] over the bytes the artifact's loader maps, and the Provider
//! reads only the experts a step's router selects (and may keep the busy ones
//! where it computes). An expert is one contiguous byte range of the stored,
//! transposed packed matrix: the table's rows are the experts' output rows, in
//! expert order.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::packed_weight::{PackedWeight, PackedWeightFormat, check_finite_scales};

/// The bytes of a table, read at an offset: what a mapping of the artifact's
/// file gives. Owned by whoever mapped it, so the Provider never holds a
/// path or a handle.
///
/// Contract: the bytes of a table never change while it lives. An
/// [`ExpertTable`] relies on this to verify an expert once and then read it
/// again without checking it.
pub trait ExpertBytes: Send + Sync + std::fmt::Debug {
    /// The length of the whole table in bytes.
    fn len(&self) -> u64;

    /// Whether the table has no bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copies `out.len()` bytes starting at `offset` into `out`.
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String>;

    /// Hints that these `(offset, length)` spans will be read soon. It never
    /// blocks, never fails and may do nothing.
    fn prefetch(&self, spans: &[(u64, u64)]);
}

/// One projection of every routed expert of a layer: `experts` matrices of
/// `rows_per_expert x stored_cols` in `format`, stacked in expert order, each
/// row a whole number of blocks.
#[derive(Clone, Debug)]
pub struct ExpertTable {
    bytes: Arc<dyn ExpertBytes>,
    format: PackedWeightFormat,
    experts: u64,
    rows_per_expert: u64,
    stored_cols: u64,
    /// One flag per expert: set once its block scales have passed
    /// [`check_finite_scales`]. Shared by clones, which share `bytes`.
    verified: Arc<[AtomicBool]>,
}

impl ExpertTable {
    /// A table over `bytes`, which must hold exactly `experts` matrices.
    pub fn new(
        bytes: Arc<dyn ExpertBytes>,
        format: PackedWeightFormat,
        experts: u64,
        rows_per_expert: u64,
        stored_cols: u64,
    ) -> Result<Self, String> {
        if experts == 0 || rows_per_expert == 0 || stored_cols == 0 {
            return Err("an expert table needs experts, rows and columns".into());
        }
        if !stored_cols.is_multiple_of(format.block_elements()) {
            return Err(format!(
                "a {} row of {stored_cols} values is not a whole number of {}-value blocks",
                format.as_str(),
                format.block_elements()
            ));
        }
        let expected = (stored_cols / format.block_elements())
            .checked_mul(format.block_bytes())
            .and_then(|row_bytes| row_bytes.checked_mul(rows_per_expert))
            .and_then(|expert_bytes| expert_bytes.checked_mul(experts))
            .ok_or_else(|| "expert table byte size overflowed".to_string())?;
        if bytes.len() != expected {
            return Err(format!(
                "{experts} experts of {rows_per_expert}x{stored_cols} {} need {expected} bytes, \
                 the mapping has {}",
                format.as_str(),
                bytes.len()
            ));
        }
        let verified = (0..experts).map(|_| AtomicBool::new(false)).collect();
        Ok(Self {
            bytes,
            format,
            experts,
            rows_per_expert,
            stored_cols,
            verified,
        })
    }

    pub fn format(&self) -> PackedWeightFormat {
        self.format
    }

    pub fn experts(&self) -> u64 {
        self.experts
    }

    /// The rows of one expert's stored matrix (its output width).
    pub fn rows_per_expert(&self) -> u64 {
        self.rows_per_expert
    }

    /// The columns of one expert's stored matrix (its input width).
    pub fn stored_cols(&self) -> u64 {
        self.stored_cols
    }

    /// The bytes one expert takes.
    pub fn expert_bytes(&self) -> u64 {
        self.bytes.len() / self.experts
    }

    fn span(&self, expert: u64) -> Result<(u64, u64), String> {
        if expert >= self.experts {
            return Err(format!(
                "expert {expert} is past the table's {} experts",
                self.experts
            ));
        }
        let length = self.expert_bytes();
        Ok((expert * length, length))
    }

    /// Hints that `experts` are about to be read (those past the table are
    /// ignored; the read that follows reports them).
    pub fn prefetch(&self, experts: &[u64]) {
        let spans: Vec<(u64, u64)> = experts
            .iter()
            .filter_map(|&expert| self.span(expert).ok())
            .collect();
        self.bytes.prefetch(&spans);
    }

    /// The whole table as one packed matrix of `experts * rows_per_expert`
    /// rows, read in full: what staging the stacked tensor would have held,
    /// for a Kernel that does not read experts by expert.
    pub fn whole(&self) -> Result<PackedWeight, String> {
        let mut bytes = vec![0u8; self.bytes.len() as usize];
        self.bytes.read_at(0, &mut bytes)?;
        PackedWeight::new(
            self.format,
            self.experts * self.rows_per_expert,
            self.stored_cols,
            true,
            bytes,
        )
    }

    /// Copies expert `expert`'s matrix bytes (the stored blocks, `expert_bytes()`
    /// of them) into `out`, which must be that long: a Provider that stages
    /// them in memory of its own (page-locked, for a copy to a Device) passes
    /// that memory here. `out` is only ever written, never read back.
    ///
    /// The first read of each expert reads its bytes into a buffer of this
    /// table's own, checks their block scales (as [`PackedWeight::new`] checks
    /// them) and only then copies them into `out`; it allocates one expert's
    /// bytes on the first read of each expert only. A refused expert leaves
    /// `out` untouched and is checked again on the next read. Once an expert
    /// has passed, its reads go straight from the bytes to `out`, with no
    /// allocation and no scan (see [`ExpertBytes`] for why its bytes cannot
    /// change).
    pub fn read_expert_into(&self, expert: u64, out: &mut [u8]) -> Result<(), String> {
        let (offset, length) = self.span(expert)?;
        if out.len() as u64 != length {
            return Err(format!(
                "an expert takes {length} bytes, the destination has {}",
                out.len()
            ));
        }
        let flag = &self.verified[expert as usize];
        if flag.load(Ordering::Relaxed) {
            return self.bytes.read_at(offset, out);
        }
        let mut source = vec![0u8; length as usize];
        self.bytes.read_at(offset, &mut source)?;
        check_finite_scales(self.format, &source)
            .map_err(|error| format!("expert {expert}: {error}"))?;
        out.copy_from_slice(&source);
        flag.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Whether expert `expert` has passed its scale check (see
    /// [`ExpertTable::read_expert_into`]).
    #[cfg(test)]
    pub(crate) fn is_verified(&self, expert: u64) -> bool {
        self.verified[expert as usize].load(Ordering::Relaxed)
    }

    /// Expert `expert`'s matrix, read from the table, in the transposed
    /// packed layout a projection weight has (its logical shape is
    /// `[stored_cols, rows_per_expert]`).
    pub fn expert(&self, expert: u64) -> Result<PackedWeight, String> {
        let (offset, length) = self.span(expert)?;
        let mut bytes = vec![0u8; length as usize];
        self.bytes.read_at(offset, &mut bytes)?;
        PackedWeight::new(
            self.format,
            self.rows_per_expert,
            self.stored_cols,
            true,
            bytes,
        )
    }
}

/// A Provider's answer to [`crate::ProviderExecutionApi::write_expert_table`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertTableWrite {
    /// The Provider keeps the table and reads experts from it; every Kernel
    /// reading its resource must accept it.
    Stored,
    /// The Provider does not read experts from a table; nothing was stored,
    /// and Model Loading stages the whole tensor as usual.
    Declined,
}

#[cfg(test)]
mod tests;
