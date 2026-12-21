//! Flatten a contiguous attention-head tensor into token rows.

use crate::tensor::{HostOperatorError, HostOperatorErrorCode, HostTensor};

fn invalid() -> HostOperatorError {
    HostOperatorError::new(
        HostOperatorErrorCode::ShapeUnsupported,
        "flatten-heads requires bounded nonempty [tokens, heads, width]",
    )
}

/// Return the output shape `[tokens, heads * width]` after checking bounds.
pub fn flatten_heads_shape(input: &[u64]) -> Result<[u64; 2], HostOperatorError> {
    let [tokens, heads, width] = input else {
        return Err(invalid());
    };
    let columns = heads
        .checked_mul(*width)
        .filter(|&n| n > 0)
        .ok_or_else(invalid)?;
    tokens
        .checked_mul(columns)
        .filter(|&n| *tokens > 0 && n <= 67_108_864)
        .ok_or_else(invalid)?;
    Ok([*tokens, columns])
}

/// Copy the values in their existing row-major order into the flattened shape.
pub fn flatten_heads(input: &HostTensor) -> Result<HostTensor, HostOperatorError> {
    let shape = flatten_heads_shape(&input.shape)?;
    let count = usize::try_from(shape[0] * shape[1]).map_err(|_| invalid())?;
    if input.data.len() != count {
        return Err(invalid());
    }
    HostTensor::new(shape, input.data.clone())
}

#[cfg(test)]
mod tests;
