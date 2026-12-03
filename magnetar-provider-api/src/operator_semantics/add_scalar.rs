//! Elementwise f32 addition of a configured scalar.

use std::collections::BTreeMap;

use crate::{
    operator::OperatorAttributeValue,
    tensor::{HostTensor, ReferenceCpuError, ReferenceCpuErrorCode},
};

/// Read a finite scalar that remains finite when rounded to f32.
pub fn add_scalar_value(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<f32, ReferenceCpuError> {
    match attributes.get("value") {
        Some(OperatorAttributeValue::Float(value))
            if value.is_finite() && (*value as f32).is_finite() =>
        {
            Ok(*value as f32)
        }
        _ => Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "add-scalar requires a finite f32 value",
        )),
    }
}

/// Add `value` to every element in f32, preserving shape and IEEE behavior.
pub fn add_scalar(input: &HostTensor, value: f32) -> Result<HostTensor, ReferenceCpuError> {
    if !value.is_finite() {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "add-scalar requires a finite value",
        ));
    }
    HostTensor::new(
        input.shape.clone(),
        input
            .data
            .iter()
            .map(|&element| element + value)
            .collect::<Vec<_>>(),
    )
}

#[cfg(test)]
mod tests;
