//! Validated, declarative CUDA launch metadata (`magnetar:cuda-launch@1`).
//! This parser accepts data only; it has no expression or pointer arithmetic
//! language and never loads or executes a kernel.

use crate::kernel_artifact_manifest::{
    KernelManifestExtension, KernelManifestSpecialization, KernelSemanticBinding,
};
use magnetar_core::{OperatorAttributeKind, OperatorFamily, shared_initial_operator_catalog};
use serde_json::Value;
use std::fmt;

#[cfg(test)]
#[path = "cuda_launch/tests.rs"]
mod tests;

pub const CUDA_LAUNCH_NAMESPACE: &str = "magnetar:cuda-launch@1";

#[derive(Clone, Debug, PartialEq)]
pub struct LaunchDescriptor {
    pub entry: String,
    pub parameters: Vec<LaunchParameter>,
    pub block: [u32; 3],
    pub grid: [GridAxis; 3],
    pub dynamic_shared_bytes: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LaunchParameter {
    Input(usize),
    Output(usize),
    Attribute { name: String, kind: AttributeKind },
    Dimension { input: usize, axis: usize },
    ElementCount { input: usize },
    ConstantI32(i32),
    ConstantF32(f32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttributeKind {
    I32,
    I64,
    F32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GridAxis {
    Constant(u32),
    CeilDiv {
        input: usize,
        axis: usize,
        divisor: u32,
    },
    CeilDivElements {
        input: usize,
        divisor: u32,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaLaunchLimits {
    pub max_block_dimensions: [u32; 3],
    pub max_threads_per_block: u32,
    pub max_grid_dimensions: [u32; 3],
    pub max_dynamic_shared_bytes: u32,
}

impl Default for CudaLaunchLimits {
    fn default() -> Self {
        Self {
            max_block_dimensions: [1024, 1024, 64],
            max_threads_per_block: 1024,
            max_grid_dimensions: [i32::MAX as u32, 65535, 65535],
            max_dynamic_shared_bytes: 48 * 1024,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LaunchDescriptorError {
    WrongNamespace,
    NotRequired,
    Malformed(&'static str),
    Unsupported(&'static str),
    SemanticBinding(&'static str),
    Specialization(&'static str),
    Limit(&'static str),
}
impl fmt::Display for LaunchDescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CUDA launch descriptor invalid: {self:?}")
    }
}
impl std::error::Error for LaunchDescriptorError {}

pub fn parse_cuda_launch_descriptor(
    extension: &KernelManifestExtension,
    semantic: &KernelSemanticBinding,
    specialization: &KernelManifestSpecialization,
    limits: &CudaLaunchLimits,
) -> Result<LaunchDescriptor, LaunchDescriptorError> {
    if extension.namespace != CUDA_LAUNCH_NAMESPACE {
        return Err(LaunchDescriptorError::WrongNamespace);
    }
    if !extension.required {
        return Err(LaunchDescriptorError::NotRequired);
    }
    semantic
        .validate()
        .map_err(|_| LaunchDescriptorError::SemanticBinding("invalid binding"))?;
    specialization
        .validate()
        .map_err(|_| LaunchDescriptorError::Specialization("invalid declared range"))?;
    if semantic.operators.len() != 1 {
        return Err(LaunchDescriptorError::SemanticBinding(
            "CUDA descriptor requires one non-fused operator",
        ));
    }
    let operator = &semantic.operators[0];
    let spec = shared_initial_operator_catalog()
        .get(operator)
        .map_err(|_| {
            LaunchDescriptorError::SemanticBinding("operator is absent from the shared catalog")
        })?;
    if operator.family() == OperatorFamily::Control {
        return Err(LaunchDescriptorError::SemanticBinding(
            "control operator has no CUDA tensor launch",
        ));
    }
    if !matches!(specialization.dtype.as_deref(), Some("f32" | "bf16"))
        || specialization
            .layout
            .as_deref()
            .is_none_or(|s| s != "contiguous" && s != "row_major_contiguous")
    {
        return Err(LaunchDescriptorError::Specialization(
            "POC permits contiguous f32 or bf16 only",
        ));
    }
    let root = object(&extension.data, "descriptor")?;
    exact_keys(
        root,
        &[
            "entry",
            "parameters",
            "block",
            "grid",
            "dynamic_shared_bytes",
        ],
        "descriptor",
    )?;
    let entry = string(root.get("entry"), "entry")?;
    if entry.is_empty()
        || entry.len() > 256
        || !entry
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || entry.as_bytes()[0].is_ascii_digit()
    {
        return Err(LaunchDescriptorError::Malformed(
            "entry must be a bounded C identifier",
        ));
    }
    let parameters = array(root.get("parameters"), "parameters")?
        .iter()
        .map(parse_parameter)
        .collect::<Result<Vec<_>, _>>()?;
    if parameters.is_empty() || parameters.len() > 64 {
        return Err(LaunchDescriptorError::Limit(
            "parameter count must be 1..=64",
        ));
    }
    let block = triple(root.get("block"), "block")?;
    let threads = block
        .iter()
        .try_fold(1u32, |a, b| a.checked_mul(*b))
        .ok_or(LaunchDescriptorError::Limit("block product overflow"))?;
    if block.contains(&0)
        || block
            .iter()
            .zip(limits.max_block_dimensions)
            .any(|(a, b)| *a > b)
        || threads > limits.max_threads_per_block
    {
        return Err(LaunchDescriptorError::Limit("block exceeds device limits"));
    }
    let grid = match &root["grid"] {
        Value::Array(v) if v.len() == 3 => {
            [parse_grid(&v[0])?, parse_grid(&v[1])?, parse_grid(&v[2])?]
        }
        v => [parse_grid(v)?, GridAxis::Constant(1), GridAxis::Constant(1)],
    };
    let dynamic_shared_bytes = uint(root.get("dynamic_shared_bytes"), "dynamic_shared_bytes")?;
    if dynamic_shared_bytes > limits.max_dynamic_shared_bytes {
        return Err(LaunchDescriptorError::Limit(
            "dynamic shared memory exceeds device limit",
        ));
    }
    // An optional input has a pointer only when the specialization binds it.
    for &input in &specialization.bound_inputs {
        let optional = (spec.min_inputs as u64..spec.inputs as u64).contains(&input);
        let passed = parameters
            .iter()
            .any(|p| matches!(p, LaunchParameter::Input(i) if *i as u64 == input));
        if !optional || !passed {
            return Err(LaunchDescriptorError::SemanticBinding(
                "a bound input must be an optional input the kernel is passed",
            ));
        }
    }
    let has_input = |input: usize| {
        input < spec.min_inputs || specialization.bound_inputs.contains(&(input as u64))
    };
    let input_bound = |input: usize, axis: Option<usize>| {
        if !has_input(input) {
            return Err(LaunchDescriptorError::SemanticBinding(
                "input is missing or optional",
            ));
        }
        let dims = &specialization.exact_dimensions;
        let names = match (operator.name(), input) {
            ("matmul", 0) => &["m", "k"][..],
            ("matmul", 1) => &["k", "n"][..],
            ("silu-mul", 0 | 1) | ("rmsnorm", 0) => &["rows", "width"][..],
            ("rmsnorm", 1) => &["width"][..],
            _ => {
                return Err(LaunchDescriptorError::Specialization(
                    "no exact shape rule for this input",
                ));
            }
        };
        let dim =
            |name: &str| {
                dims.get(name).copied().filter(|n| *n > 0).ok_or(
                    LaunchDescriptorError::Specialization("missing or zero dimension"),
                )
            };
        if let Some(axis) = axis {
            dim(names
                .get(axis)
                .ok_or(LaunchDescriptorError::Specialization(
                    "axis outside input rank",
                ))?)
        } else {
            names.iter().try_fold(1u64, |acc, name| {
                acc.checked_mul(dim(name)?)
                    .ok_or(LaunchDescriptorError::Specialization(
                        "element count overflow",
                    ))
            })
        }
    };
    for p in &parameters {
        match p {
            LaunchParameter::Input(i) if !has_input(*i) => {
                return Err(LaunchDescriptorError::SemanticBinding(
                    "input is missing or optional",
                ));
            }
            LaunchParameter::Output(i) if *i >= spec.outputs => {
                return Err(LaunchDescriptorError::SemanticBinding(
                    "output index out of range",
                ));
            }
            LaunchParameter::Attribute { name, kind } => {
                let rule = spec
                    .attributes
                    .rules
                    .get(name)
                    .ok_or(LaunchDescriptorError::SemanticBinding("unknown attribute"))?;
                if !rule.required
                    || !matches!(
                        (kind, rule.kind),
                        (
                            AttributeKind::I32 | AttributeKind::I64,
                            OperatorAttributeKind::Integer
                        ) | (AttributeKind::F32, OperatorAttributeKind::Float)
                    )
                {
                    return Err(LaunchDescriptorError::SemanticBinding(
                        "missing or incompatible attribute",
                    ));
                }
                // V1 has no signed attribute ranges. Tensor dimensions cannot prove this conversion.
                if *kind == AttributeKind::I32 {
                    return Err(LaunchDescriptorError::Specialization(
                        "unbounded i32 attribute",
                    ));
                }
            }
            LaunchParameter::ElementCount { input } => {
                checked_i32(input_bound(*input, None)?)?;
            }
            LaunchParameter::Dimension { input, axis } => {
                checked_i32(input_bound(*input, Some(*axis))?)?;
            }
            _ => {}
        }
    }
    for (axis, limit) in grid.iter().zip(limits.max_grid_dimensions) {
        let n = match axis {
            GridAxis::Constant(v) => u64::from(*v),
            GridAxis::CeilDiv {
                input,
                axis,
                divisor,
            } => input_bound(*input, Some(*axis))?.div_ceil(u64::from(*divisor)),
            GridAxis::CeilDivElements { input, divisor } => {
                input_bound(*input, None)?.div_ceil(u64::from(*divisor))
            }
        };
        if n == 0 || n > u64::from(limit) {
            return Err(LaunchDescriptorError::Limit("grid exceeds device limits"));
        }
    }
    Ok(LaunchDescriptor {
        entry: entry.to_owned(),
        parameters,
        block,
        grid,
        dynamic_shared_bytes,
    })
}

fn checked_i32(value: u64) -> Result<i32, LaunchDescriptorError> {
    i32::try_from(value)
        .map_err(|_| LaunchDescriptorError::Specialization("derived parameter exceeds i32"))
}

fn element_input(value: &Value) -> Result<usize, LaunchDescriptorError> {
    let source = object(value, "element_count")?;
    exact_keys(source, &["input"], "element_count")?;
    index(&source["input"], "input")
}

fn parse_parameter(v: &Value) -> Result<LaunchParameter, LaunchDescriptorError> {
    let o = object(v, "parameter")?;
    if o.len() != 1 {
        return Err(LaunchDescriptorError::Malformed(
            "parameter must contain exactly one kind",
        ));
    }
    let (k, v) = o.iter().next().unwrap();
    Ok(match k.as_str() {
        "input" => LaunchParameter::Input(index(v, "input")?),
        "output" => LaunchParameter::Output(index(v, "output")?),
        "element_count" => LaunchParameter::ElementCount {
            input: element_input(v)?,
        },
        "dimension" => {
            let x = object(v, "dimension")?;
            exact_keys(x, &["input", "axis"], "dimension")?;
            LaunchParameter::Dimension {
                input: index(&x["input"], "input")?,
                axis: index(&x["axis"], "axis")?,
            }
        }
        "attribute" => {
            let x = object(v, "attribute")?;
            exact_keys(x, &["name", "type"], "attribute")?;
            let name = string(x.get("name"), "attribute name")?.to_owned();
            let kind = match string(x.get("type"), "attribute type")? {
                "i32" => AttributeKind::I32,
                "i64" => AttributeKind::I64,
                "f32" => AttributeKind::F32,
                _ => return Err(LaunchDescriptorError::Unsupported("attribute type")),
            };
            LaunchParameter::Attribute { name, kind }
        }
        "constant" => {
            if v.is_u64() && !v.is_i64() {
                return Err(LaunchDescriptorError::Limit("integer constant exceeds i32"));
            }
            if let Some(n) = v.as_i64() {
                LaunchParameter::ConstantI32(
                    i32::try_from(n).map_err(|_| {
                        LaunchDescriptorError::Limit("integer constant exceeds i32")
                    })?,
                )
            } else {
                let f = v.as_f64().filter(|x| x.is_finite()).ok_or(
                    LaunchDescriptorError::Malformed("constant must be finite i32 or f32"),
                )?;
                let f = f as f32;
                if !f.is_finite() {
                    return Err(LaunchDescriptorError::Limit("float constant exceeds f32"));
                }
                LaunchParameter::ConstantF32(f)
            }
        }
        _ => return Err(LaunchDescriptorError::Unsupported("unknown parameter kind")),
    })
}
fn parse_grid(v: &Value) -> Result<GridAxis, LaunchDescriptorError> {
    if let Some(n) = v.as_u64() {
        return Ok(GridAxis::Constant(u32::try_from(n).map_err(|_| {
            LaunchDescriptorError::Limit("grid constant overflow")
        })?));
    }
    let o = object(v, "grid axis")?;
    exact_keys(o, &["ceil_div", "by"], "grid axis")?;
    let by = uint(o.get("by"), "ceil divisor")?;
    if by == 0 {
        return Err(LaunchDescriptorError::Malformed("ceil divisor is zero"));
    }
    let c = object(o.get("ceil_div").unwrap(), "ceil_div")?;
    if c.len() != 1 {
        return Err(LaunchDescriptorError::Malformed(
            "ceil_div requires one source",
        ));
    }
    let (k, v) = c.iter().next().unwrap();
    match k.as_str() {
        "element_count" => Ok(GridAxis::CeilDivElements {
            input: element_input(v)?,
            divisor: by,
        }),
        "dimension" => {
            let x = object(v, "dimension")?;
            exact_keys(x, &["input", "axis"], "dimension")?;
            Ok(GridAxis::CeilDiv {
                input: index(&x["input"], "input")?,
                axis: index(&x["axis"], "axis")?,
                divisor: by,
            })
        }
        _ => Err(LaunchDescriptorError::Unsupported("grid source")),
    }
}
fn object<'a>(
    v: &'a Value,
    c: &'static str,
) -> Result<&'a serde_json::Map<String, Value>, LaunchDescriptorError> {
    v.as_object().ok_or(LaunchDescriptorError::Malformed(c))
}
fn array<'a>(
    v: Option<&'a Value>,
    c: &'static str,
) -> Result<&'a Vec<Value>, LaunchDescriptorError> {
    v.and_then(Value::as_array)
        .ok_or(LaunchDescriptorError::Malformed(c))
}
fn string<'a>(v: Option<&'a Value>, c: &'static str) -> Result<&'a str, LaunchDescriptorError> {
    v.and_then(Value::as_str)
        .ok_or(LaunchDescriptorError::Malformed(c))
}
fn uint(v: Option<&Value>, c: &'static str) -> Result<u32, LaunchDescriptorError> {
    v.and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(LaunchDescriptorError::Malformed(c))
}
fn index(v: &Value, c: &'static str) -> Result<usize, LaunchDescriptorError> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(LaunchDescriptorError::Malformed(c))
}
fn triple(v: Option<&Value>, c: &'static str) -> Result<[u32; 3], LaunchDescriptorError> {
    let a = array(v, c)?;
    if a.len() != 3 {
        return Err(LaunchDescriptorError::Malformed(c));
    }
    Ok([uint(a.first(), c)?, uint(a.get(1), c)?, uint(a.get(2), c)?])
}
fn exact_keys(
    o: &serde_json::Map<String, Value>,
    keys: &[&str],
    c: &'static str,
) -> Result<(), LaunchDescriptorError> {
    if o.len() != keys.len() || o.keys().any(|k| !keys.contains(&k.as_str())) {
        Err(LaunchDescriptorError::Malformed(c))
    } else {
        Ok(())
    }
}
