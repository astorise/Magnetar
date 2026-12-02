//! Bounded row-wise L2 normalization for contiguous F32 tensors.

use std::collections::BTreeMap;

use crate::{
    operator::OperatorAttributeValue,
    tensor::{HostTensor, ReferenceCpuError, ReferenceCpuErrorCode},
};

const MAX_ELEMENTS: u64 = 67_108_864;

fn invalid(reason: &str) -> ReferenceCpuError {
    ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, reason)
}

/// Read an explicitly declared positive, finite F32 epsilon.
pub fn l2_normalize_epsilon(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<f32, ReferenceCpuError> {
    match attributes.get("epsilon") {
        Some(OperatorAttributeValue::Float(value))
            if value.is_finite() && (*value as f32).is_finite() && (*value as f32) > 0.0 =>
        {
            Ok(*value as f32)
        }
        _ => Err(invalid("l2-normalize requires a positive finite epsilon")),
    }
}

/// Check shape and return the last-axis width before allocation.
pub fn l2_normalize_validate(shape: &[u64]) -> Result<usize, ReferenceCpuError> {
    let width = *shape
        .last()
        .ok_or_else(|| invalid("l2-normalize requires a nonempty shape"))?;
    shape
        .iter()
        .try_fold(1u64, |count, &dimension| {
            count
                .checked_mul(dimension)
                .filter(|&count| dimension > 0 && count <= MAX_ELEMENTS)
        })
        .ok_or_else(|| invalid("l2-normalize shape is empty or too large"))?;
    usize::try_from(width).map_err(|_| invalid("l2-normalize width is too large"))
}

/// Normalize each last-axis row by `max(sqrt(sum(x*x)), epsilon)`.
/// Input values and all intermediate/output values must be finite.
pub fn l2_normalize(input: &HostTensor, epsilon: f32) -> Result<HostTensor, ReferenceCpuError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(invalid("l2-normalize requires a positive finite epsilon"));
    }
    let width = l2_normalize_validate(&input.shape)?;
    let elements = input
        .shape
        .iter()
        .try_fold(1usize, |count, &dimension| {
            usize::try_from(dimension)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        })
        .ok_or_else(|| invalid("l2-normalize shape is too large"))?;
    if input.data.len() != elements || input.data.iter().any(|value| !value.is_finite()) {
        return Err(invalid("l2-normalize received invalid tensor values"));
    }
    let mut output = Vec::with_capacity(elements);
    for row in input.data.chunks_exact(width) {
        let sum = row.iter().fold(0.0f32, |sum, value| sum + value * value);
        if !sum.is_finite() {
            return Err(invalid("l2-normalize norm overflow"));
        }
        let denominator = sum.sqrt().max(epsilon);
        output.extend(row.iter().map(|value| value / denominator));
    }
    HostTensor::new(input.shape.clone(), output)
}

#[cfg(test)]
mod tests;
