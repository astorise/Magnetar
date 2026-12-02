//! Portable f32 interface for an explicit-state gated-delta mixer.

use std::collections::BTreeMap;

use crate::{
    operator::OperatorAttributeValue,
    tensor::{HostTensor, ReferenceCpuError, ReferenceCpuErrorCode},
};

pub use super::gated_delta_core::{TaskRunner, ValueHeadOrder, run_in_sequence};
pub use super::gated_delta_mixer_core::MixerOutputGate;
use super::gated_delta_mixer_core::{
    MixerConfig, MixerGateWeights, MixerProjections, MixerState, MixerWeights, mixer_f32,
    mixer_recurrence_f32_across,
};

const MAX_ELEMENTS: u64 = 67_108_864;

/// Geometry and normalization for the single-sequence Qwen3.5-style profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDeltaMixer {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub epsilon: f32,
    /// The gate's activation (`output_gate_type`).
    pub output_gate: MixerOutputGate,
    /// Which key head each value head reads (`value_head_order`).
    pub value_head_order: ValueHeadOrder,
}

fn invalid(reason: &str) -> ReferenceCpuError {
    ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, reason)
}

pub fn gated_delta_mixer_from_attributes(
    attributes: &BTreeMap<String, OperatorAttributeValue>,
) -> Result<GatedDeltaMixer, ReferenceCpuError> {
    let positive = |name: &str| match attributes.get(name) {
        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => {
            usize::try_from(*value).map_err(|_| invalid("gated-delta geometry is too large"))
        }
        _ => Err(invalid("gated-delta geometry must be positive")),
    };
    let epsilon = match attributes.get("epsilon") {
        Some(OperatorAttributeValue::Float(value))
            if value.is_finite() && (*value as f32).is_finite() && *value as f32 > 0.0 =>
        {
            *value as f32
        }
        _ => return Err(invalid("gated-delta epsilon must be positive and finite")),
    };
    let config = GatedDeltaMixer {
        key_heads: positive("key_heads")?,
        value_heads: positive("value_heads")?,
        key_dim: positive("key_dim")?,
        value_dim: positive("value_dim")?,
        conv_kernel: positive("conv_kernel")?,
        epsilon,
        output_gate: match attributes.get("output_gate_type") {
            None => MixerOutputGate::Silu,
            Some(OperatorAttributeValue::String(kind)) if kind == "silu" => MixerOutputGate::Silu,
            Some(OperatorAttributeValue::String(kind)) if kind == "sigmoid" => {
                MixerOutputGate::Sigmoid
            }
            Some(_) => {
                return Err(invalid(
                    "gated-delta output_gate_type must be \"silu\" or \"sigmoid\"",
                ));
            }
        },
        value_head_order: match attributes.get("value_head_order") {
            None => ValueHeadOrder::Grouped,
            Some(OperatorAttributeValue::String(kind)) if kind == "grouped" => {
                ValueHeadOrder::Grouped
            }
            Some(OperatorAttributeValue::String(kind)) if kind == "tiled" => ValueHeadOrder::Tiled,
            Some(_) => {
                return Err(invalid(
                    "gated-delta value_head_order must be \"grouped\" or \"tiled\"",
                ));
            }
        },
    };
    if !config.value_heads.is_multiple_of(config.key_heads) {
        return Err(invalid(
            "gated-delta value heads must be a multiple of the key heads",
        ));
    }
    Ok(config)
}

fn check(tensor: &HostTensor, shape: &[u64]) -> Result<(), ReferenceCpuError> {
    let count = shape.iter().try_fold(1u64, |count, &dim| {
        count
            .checked_mul(dim)
            .filter(|&value| dim > 0 && value <= MAX_ELEMENTS)
    });
    if tensor.shape != shape
        || count.and_then(|value| usize::try_from(value).ok()) != Some(tensor.data.len())
        || tensor.data.iter().any(|value| !value.is_finite())
    {
        return Err(invalid("invalid gated-delta input shape or values"));
    }
    Ok(())
}

/// Inputs: hidden, prior convolution, prior recurrence, QKV/Z/A/B matrices,
/// depthwise convolution, A_log, dt_bias, normalization, output matrix and
/// a 0/1 attention mask. Projection matrices use checkpoint order [out, in].
/// Outputs: hidden activation and the two next states, in the same shapes as
/// the first three inputs. Initial state is explicit, including at reset.
pub fn gated_delta_mixer(
    inputs: &[HostTensor],
    config: GatedDeltaMixer,
) -> Result<[HostTensor; 3], ReferenceCpuError> {
    // Twelve inputs: no token mask, every token is valid.
    if !(12..=13).contains(&inputs.len()) {
        return Err(invalid(
            "gated-delta mixer requires twelve or thirteen inputs",
        ));
    }
    let [tokens, hidden] = inputs[0].shape.as_slice() else {
        return Err(invalid("gated-delta hidden input must be rank two"));
    };
    let kh = config.key_heads as u64;
    let vh = config.value_heads as u64;
    let kd = config.key_dim as u64;
    let vd = config.value_dim as u64;
    let kernel = config.conv_kernel as u64;
    let key_width = kh
        .checked_mul(kd)
        .ok_or_else(|| invalid("geometry overflow"))?;
    let value_width = vh
        .checked_mul(vd)
        .ok_or_else(|| invalid("geometry overflow"))?;
    let channels = key_width
        .checked_mul(2)
        .and_then(|value| value.checked_add(value_width))
        .ok_or_else(|| invalid("geometry overflow"))?;
    if kh == 0
        || vh == 0
        || !vh.is_multiple_of(kh)
        || kd == 0
        || vd == 0
        || kernel == 0
        || !config.epsilon.is_finite()
        || config.epsilon <= 0.0
    {
        return Err(invalid("invalid gated-delta geometry"));
    }
    let shapes = [
        vec![*tokens, *hidden],
        vec![channels, kernel],
        vec![vh, kd, vd],
        vec![channels, *hidden],
        vec![value_width, *hidden],
        vec![vh, *hidden],
        vec![vh, *hidden],
        vec![channels, kernel],
        vec![vh],
        vec![vh],
        vec![vd],
        vec![*hidden, value_width],
        vec![*tokens],
    ];
    for (input, shape) in inputs.iter().zip(&shapes) {
        check(input, shape)?;
    }
    let mask = inputs
        .get(12)
        .map(|mask| {
            mask.data
                .iter()
                .map(|value| match *value {
                    0.0 => Ok(0),
                    1.0 => Ok(1),
                    _ => Err(invalid("gated-delta mask must contain only zero or one")),
                })
                .collect::<Result<Vec<u8>, _>>()
        })
        .transpose()?;
    let output = mixer_f32(
        MixerConfig {
            hidden: usize::try_from(*hidden).map_err(|_| invalid("hidden size too large"))?,
            key_heads: config.key_heads,
            value_heads: config.value_heads,
            key_dim: config.key_dim,
            value_dim: config.value_dim,
            conv_kernel: config.conv_kernel,
            norm_epsilon: config.epsilon,
            output_gate: config.output_gate,
            value_head_order: config.value_head_order,
        },
        usize::try_from(*tokens).map_err(|_| invalid("token count too large"))?,
        &inputs[0].data,
        mask.as_deref(),
        MixerWeights {
            in_qkv: &inputs[3].data,
            in_z: &inputs[4].data,
            in_a: &inputs[5].data,
            in_b: &inputs[6].data,
            convolution: &inputs[7].data,
            a_log: &inputs[8].data,
            dt_bias: &inputs[9].data,
            norm: &inputs[10].data,
            out: &inputs[11].data,
        },
        Some(MixerState {
            convolution: &inputs[1].data,
            recurrent: &inputs[2].data,
        }),
    )
    .map_err(|error| invalid(&error.to_string()))?;
    Ok([
        HostTensor::new(shapes[0].clone(), output.values)?,
        HostTensor::new(shapes[1].clone(), output.convolution_state)?,
        HostTensor::new(shapes[2].clone(), output.recurrent_state)?,
    ])
}

/// The gated-delta mixer between its input and output projections, for a
/// Provider that computes the projections itself: `projections` are the
/// chunk's `[tokens, width]` QKV, Z, A and B projections (a masked token's
/// all zero), `states` the prior convolution and recurrent states, and
/// `weights` the depthwise convolution, `A_log`, `dt_bias` and the norm
/// weight, in the Operator's shapes. Returns the gated RMSNorm output
/// `[tokens, value_heads * value_dim]`, which the output projection
/// consumes, and the next convolution and recurrent states: the same
/// values [`gated_delta_mixer`] computes from the same projections.
pub fn gated_delta_mixer_from_projections(
    projections: [&[f32]; 4],
    tokens: u64,
    states: [&HostTensor; 2],
    weights: [&HostTensor; 4],
    config: GatedDeltaMixer,
) -> Result<[HostTensor; 3], ReferenceCpuError> {
    gated_delta_mixer_from_projections_across(
        projections,
        tokens,
        states,
        weights,
        config,
        &run_in_sequence,
    )
}

/// [`gated_delta_mixer_from_projections`] with the recurrence's value heads
/// run by `run`, which a Provider backs with its worker pool: the same
/// values, bit for bit.
pub fn gated_delta_mixer_from_projections_across(
    projections: [&[f32]; 4],
    tokens: u64,
    states: [&HostTensor; 2],
    weights: [&HostTensor; 4],
    config: GatedDeltaMixer,
    run: TaskRunner<'_>,
) -> Result<[HostTensor; 3], ReferenceCpuError> {
    let kh = config.key_heads as u64;
    let vh = config.value_heads as u64;
    let kd = config.key_dim as u64;
    let vd = config.value_dim as u64;
    let kernel = config.conv_kernel as u64;
    let value_width = vh
        .checked_mul(vd)
        .ok_or_else(|| invalid("geometry overflow"))?;
    let channels = kh
        .checked_mul(kd)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(value_width))
        .ok_or_else(|| invalid("geometry overflow"))?;
    let shapes = [
        vec![channels, kernel],
        vec![vh, kd, vd],
        vec![channels, kernel],
        vec![vh],
        vec![vh],
        vec![vd],
    ];
    for (input, shape) in states.iter().chain(&weights).zip(&shapes) {
        check(input, shape)?;
    }
    let [qkv, z, a, b] = projections;
    let recurrence = mixer_recurrence_f32_across(
        MixerConfig {
            hidden: 0,
            key_heads: config.key_heads,
            value_heads: config.value_heads,
            key_dim: config.key_dim,
            value_dim: config.value_dim,
            conv_kernel: config.conv_kernel,
            norm_epsilon: config.epsilon,
            output_gate: config.output_gate,
            value_head_order: config.value_head_order,
        },
        usize::try_from(tokens).map_err(|_| invalid("token count too large"))?,
        MixerProjections { qkv, z, a, b },
        MixerGateWeights {
            convolution: &weights[0].data,
            a_log: &weights[1].data,
            dt_bias: &weights[2].data,
            norm: &weights[3].data,
        },
        Some(MixerState {
            convolution: &states[0].data,
            recurrent: &states[1].data,
        }),
        run,
    )
    .map_err(|error| invalid(&error.to_string()))?;
    Ok([
        HostTensor::new([tokens, value_width], recurrence.normalized)?,
        HostTensor::new(shapes[0].clone(), recurrence.convolution_state)?,
        HostTensor::new(shapes[1].clone(), recurrence.recurrent_state)?,
    ])
}

#[cfg(test)]
mod tests;
