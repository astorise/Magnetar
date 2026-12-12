//! A table read by row and never held whole (`support-qwen38-flash-next`,
//! design D8). Qwen4-Exp's n-gram embedding table has about 320 million
//! rows: it stays in its artifact, and a step reads only the rows it needs
//! through a [`MappedPayload`] the payload source owns.
//!
//! A step's rows are known before the step runs (the hash depends on token
//! ids alone), so [`RowTable::prefetch`] queues every read at once, sorted
//! and merged by page; a batched prefetch measured six times faster than the
//! best threaded `pread` on a cold cache (design D8). [`RowTable::read_rows`]
//! then copies each row out and converts it to `f32`. A row of a block-quantized
//! table (`IQ4_NL`, the n-gram table of the ISTA-DASLab export: 160 values in 5
//! blocks of 18 bytes) is dequantized on its own, whole blocks at a time.

use std::sync::Arc;

use crate::production_model_ingestion::{MappedPayload, ProductionIngestionError};
use crate::{
    ModelDType,
    quantization::{
        IQ4_NL_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS, bf16_to_f32, dequantize_iq4_nl, f16_to_f32,
    },
};

/// The operating system's read granularity: prefetch spans are rounded to it
/// so that rows sharing a page become one read.
const PAGE: u64 = 4096;

/// The storage types a table row may have.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowTableDType {
    F32,
    F16,
    Bf16,
    /// `IQ4_NL`: 32 values per block of 18 bytes, a row a whole number of
    /// blocks.
    Iq4Nl,
}

impl RowTableDType {
    /// The row type for a tensor's storage type, `None` for a type a row
    /// cannot be read in (such a table is read whole and dequantized
    /// instead).
    pub fn from_model(dtype: ModelDType) -> Option<Self> {
        match dtype {
            ModelDType::F32 => Some(Self::F32),
            ModelDType::F16 => Some(Self::F16),
            ModelDType::Bf16 => Some(Self::Bf16),
            ModelDType::Iq4Nl => Some(Self::Iq4Nl),
            _ => None,
        }
    }

    /// Bytes of a row of `columns` values, `None` when a block-quantized
    /// row would not be a whole number of blocks or the size overflows.
    pub const fn row_bytes(self, columns: u64) -> Option<u64> {
        match self {
            Self::F32 => columns.checked_mul(4),
            Self::F16 | Self::Bf16 => columns.checked_mul(2),
            Self::Iq4Nl => {
                if !columns.is_multiple_of(Q8_0_BLOCK_ELEMENTS) {
                    return None;
                }
                (columns / Q8_0_BLOCK_ELEMENTS).checked_mul(IQ4_NL_BLOCK_BYTES)
            }
        }
    }
}

/// Why a row could not be read.
#[derive(Debug)]
pub enum RowTableError {
    /// The declared geometry does not match the mapping.
    Shape(String),
    /// A row index is past the table.
    OutOfRange { row: u64, rows: u64 },
    /// The mapping failed to read.
    Read(ProductionIngestionError),
}

impl std::fmt::Display for RowTableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(reason) => write!(f, "row table shape: {reason}"),
            Self::OutOfRange { row, rows } => {
                write!(f, "row {row} is past the table's {rows} rows")
            }
            Self::Read(error) => write!(f, "row table read failed: {error:?}"),
        }
    }
}

impl std::error::Error for RowTableError {}

/// A `[rows, columns]` table whose bytes stay in their artifact.
#[derive(Debug)]
pub struct RowTable {
    payload: Arc<dyn MappedPayload>,
    rows: u64,
    columns: u64,
    dtype: RowTableDType,
    transposed_storage: bool,
}

impl RowTable {
    /// A table over `payload`, which must hold exactly `rows * columns`
    /// elements of `dtype`.
    pub fn new(
        payload: Arc<dyn MappedPayload>,
        rows: u64,
        columns: u64,
        dtype: RowTableDType,
    ) -> Result<Self, RowTableError> {
        let expected = dtype
            .row_bytes(columns)
            .and_then(|row_bytes| row_bytes.checked_mul(rows))
            .ok_or_else(|| {
                RowTableError::Shape(format!(
                    "a row of {columns} {dtype:?} values is not a whole size, or the table's \
                     byte size overflows"
                ))
            })?;
        if rows == 0 || columns == 0 || payload.len() != expected {
            return Err(RowTableError::Shape(format!(
                "{rows} x {columns} {dtype:?} needs {expected} bytes, the mapping has {}",
                payload.len()
            )));
        }
        Ok(Self {
            payload,
            rows,
            columns,
            dtype,
            transposed_storage: false,
        })
    }

    /// Map stored rows for a logical `[rows, columns]` matrix whose bytes
    /// are stored as `[columns, rows]`. `read_rows` addresses stored rows;
    /// a graph consumer must explicitly support this orientation.
    pub fn new_transposed_storage(
        payload: Arc<dyn MappedPayload>,
        logical_rows: u64,
        logical_columns: u64,
        dtype: RowTableDType,
    ) -> Result<Self, RowTableError> {
        let mut table = Self::new(payload, logical_columns, logical_rows, dtype)?;
        table.transposed_storage = true;
        Ok(table)
    }

    /// Whether the stored rows are the transpose of the logical matrix.
    pub const fn has_transposed_storage(&self) -> bool {
        self.transposed_storage
    }

    pub const fn rows(&self) -> u64 {
        self.rows
    }

    pub const fn columns(&self) -> u64 {
        self.columns
    }

    fn row_bytes(&self) -> u64 {
        self.dtype
            .row_bytes(self.columns)
            .expect("checked when the table was made")
    }

    /// Hints that `rows` are about to be read: the pages they live in,
    /// sorted and merged, go to the mapping at once. Rows past the table are
    /// ignored (the read that follows reports them).
    pub fn prefetch(&self, rows: &[u64]) {
        let row_bytes = self.row_bytes();
        let mut spans: Vec<(u64, u64)> = rows
            .iter()
            .filter(|&&row| row < self.rows)
            .map(|&row| {
                let start = row * row_bytes;
                (
                    start / PAGE * PAGE,
                    (start + row_bytes).div_ceil(PAGE) * PAGE,
                )
            })
            .collect();
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        let total = self.payload.len();
        let spans: Vec<(u64, u64)> = merged
            .into_iter()
            .map(|(start, end)| (start, end.min(total) - start))
            .collect();
        self.payload.prefetch(&spans);
    }

    /// The rows `rows`, in that order, as `f32`: `rows.len() * columns`
    /// values.
    pub fn read_rows(&self, rows: &[u64]) -> Result<Vec<f32>, RowTableError> {
        let columns = self.columns as usize;
        let mut out = Vec::with_capacity(rows.len() * columns);
        let mut bytes = vec![0u8; self.row_bytes() as usize];
        for &row in rows {
            if row >= self.rows {
                return Err(RowTableError::OutOfRange {
                    row,
                    rows: self.rows,
                });
            }
            self.payload
                .read_at(row * self.row_bytes(), &mut bytes)
                .map_err(RowTableError::Read)?;
            match self.dtype {
                RowTableDType::F32 => out.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|chunk| f32::from_le_bytes(*chunk)),
                ),
                RowTableDType::F16 => out.extend(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|chunk| f16_to_f32(u16::from_le_bytes(*chunk))),
                ),
                RowTableDType::Bf16 => out.extend(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|chunk| bf16_to_f32(u16::from_le_bytes(*chunk))),
                ),
                RowTableDType::Iq4Nl => out.extend(dequantize_iq4_nl(&bytes)),
            }
        }
        Ok(out)
    }
}

/// A shared handle to a [`RowTable`] that two handles to the same table
/// compare equal through (a Model Instance's bindings compare as a whole).
#[derive(Clone, Debug)]
pub struct RowTableHandle(pub Arc<RowTable>);

impl PartialEq for RowTableHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for RowTableHandle {}

#[cfg(test)]
mod tests;
