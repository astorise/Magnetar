//! What `rope-by-row` and `attention-by-row` read and refuse, for every
//! Provider (`decode-sessions-in-one-pass`): one row per session, each at its
//! own position over its own stores.

use std::collections::BTreeMap;

mod replay;

pub use replay::{CapturedRowStores, PlacedRowStores};

use crate::{
    operator::{
        ATTENTION_BY_ROW_LEADING_INPUTS, ATTENTION_BY_ROW_MAX_ROWS, OperatorAttributeValue,
    },
    tensor::{HostOperatorError, HostOperatorErrorCode, HostTensor},
};

/// Positions travel as f32 values, exact below this one.
pub const ROW_POSITION_LIMIT: u64 = 1 << 24;

fn invalid(reason: impl Into<String>) -> HostOperatorError {
    HostOperatorError::new(HostOperatorErrorCode::ShapeUnsupported, reason)
}

/// The `[rows]` positions, or row counts, of a by-row operator.
pub fn row_positions(tensor: &HostTensor, rows: u64) -> Result<Vec<u64>, HostOperatorError> {
    if tensor.shape != [rows] || tensor.data.len() as u64 != rows {
        return Err(invalid(format!(
            "{rows} rows take a [{rows}] tensor of positions, not {:?}",
            tensor.shape
        )));
    }
    tensor
        .data
        .iter()
        .map(|&value| {
            if value >= 0.0 && value < ROW_POSITION_LIMIT as f32 && value.fract() == 0.0 {
                Ok(value as u64)
            } else {
                Err(invalid(format!("{value} is not a row position")))
            }
        })
        .collect()
}

/// One `attention-by-row` invocation, its shapes checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionByRow {
    pub rows: u64,
    pub head_count: u64,
    pub kv_head_count: u64,
    pub head_dimension: u64,
    pub window_size: Option<u64>,
    /// The factor on the scores; `None` is `1/sqrt(head_dimension)`.
    pub scale: Option<f32>,
}

impl AttentionByRow {
    /// Reads the attributes and checks the input shapes: Q `[B, heads *
    /// width]`, K and V `[B, kv_heads * width]`, the rows held `[B]`, then the
    /// K and V store of each row, both `[capacity, kv_heads * width]`. The
    /// capacities may differ from one row to the other.
    pub fn new(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        inputs: &[&[u64]],
    ) -> Result<Self, HostOperatorError> {
        let count = |name: &str| match attributes.get(name) {
            None => Ok(None),
            Some(OperatorAttributeValue::Integer(value)) if *value > 0 => Ok(Some(*value as u64)),
            Some(other) => Err(invalid(format!(
                "attention-by-row {name} must be a positive integer, not {other:?}"
            ))),
        };
        let required = |name: &str| {
            count(name)?.ok_or_else(|| invalid(format!("attention-by-row needs '{name}'")))
        };
        let head_count = required("head_count")?;
        let head_dimension = required("head_dimension")?;
        let kv_head_count = count("kv_head_count")?.unwrap_or(head_count);
        let window_size = count("window_size")?;
        let scale = match attributes.get("scale") {
            None => None,
            Some(OperatorAttributeValue::Float(value)) if (*value as f32).is_finite() => {
                Some(*value as f32)
            }
            Some(other) => {
                return Err(invalid(format!(
                    "attention-by-row scale must be finite, not {other:?}"
                )));
            }
        };
        if !head_count.is_multiple_of(kv_head_count) {
            return Err(invalid(format!(
                "head_count {head_count} is not a multiple of kv_head_count {kv_head_count}"
            )));
        }
        let widths = (
            head_count.checked_mul(head_dimension),
            kv_head_count.checked_mul(head_dimension),
        );
        let (Some(query_width), Some(kv_width)) = widths else {
            return Err(invalid("attention-by-row widths overflow"));
        };
        let Some((leading, stores)) = inputs.split_at_checked(ATTENTION_BY_ROW_LEADING_INPUTS)
        else {
            return Err(invalid("attention-by-row takes Q, K, V and the rows held"));
        };
        let rows = leading[0].first().copied().unwrap_or(0);
        if rows == 0 || rows > ATTENTION_BY_ROW_MAX_ROWS as u64 {
            return Err(invalid(format!(
                "attention-by-row serves 1 to {ATTENTION_BY_ROW_MAX_ROWS} rows, not {rows}"
            )));
        }
        let expected: [&[u64]; ATTENTION_BY_ROW_LEADING_INPUTS] = [
            &[rows, query_width],
            &[rows, kv_width],
            &[rows, kv_width],
            &[rows],
        ];
        if leading != expected {
            return Err(invalid(format!(
                "attention-by-row expects {expected:?} before the stores, not {leading:?}"
            )));
        }
        if stores.len() as u64 != 2 * rows {
            return Err(invalid(format!(
                "attention-by-row over {rows} rows takes {} stores, not {}",
                2 * rows,
                stores.len()
            )));
        }
        for (row, pair) in stores.as_chunks::<2>().0.iter().enumerate() {
            let &[capacity, width] = pair[0] else {
                return Err(invalid(format!("the K store of row {row} is not a matrix")));
            };
            if width != kv_width || pair[1] != [capacity, width] {
                return Err(invalid(format!(
                    "the stores of row {row} are {pair:?}, not two [capacity, {kv_width}]"
                )));
            }
        }
        Ok(Self {
            rows,
            head_count,
            kv_head_count,
            head_dimension,
            window_size,
            scale,
        })
    }

    /// The width of a K or V row.
    pub fn kv_width(&self) -> u64 {
        self.kv_head_count * self.head_dimension
    }

    /// Refuses a row that its session's stores cannot take.
    pub fn check_room(
        &self,
        row: usize,
        held: u64,
        capacity: u64,
    ) -> Result<(), HostOperatorError> {
        if held < capacity {
            Ok(())
        } else {
            Err(invalid(format!(
                "row {row}: its stores hold {held} rows of {capacity} and take no other"
            )))
        }
    }
}

#[cfg(test)]
mod tests;
