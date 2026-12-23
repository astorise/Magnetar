//! The advisory expert ranking a Model Component may serve.
//!
//! Contract `1.20.0` adds the `expert-priors` export: a ranking of the
//! `(layer, expert)` pairs of a mixture-of-experts checkpoint, the most routed
//! first, with the layer count and routed experts per layer it was made for
//! and a description of its source (`serve-expert-popularity-from-components`).
//!
//! What a Component returns is untrusted data (design D2). [`validate_expert_ranking`]
//! is the Runtime's only way from it to an [`ExpertRanking`]; a ranking that fails it is
//! dropped with a diagnostic and the Model Instance runs as if the export were absent.
//! The Runtime asks once per Model Instance (D3), after `model-config` is
//! bound, keeps the outcome with the instance, and offers a valid ranking once
//! to the instance's Provider ([`offer_expert_ranking`]).

use super::*;
use std::fmt;

pub use magnetar_provider_api::{
    ExpertRanking, ExpertRankingError, MAX_EXPERT_RANKING_PAIRS, ProviderExpertPopularityApi,
};

/// The bytes of `source` the Runtime accepts; it is only ever displayed.
pub const MAX_EXPERT_RANKING_SOURCE_BYTES: usize = 1024;

/// A ranking as a Component returned it, before any check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UncheckedExpertRanking {
    pub layers: u32,
    pub experts_per_layer: u32,
    /// `layer << 16 | expert`, the most routed first.
    pub pairs: Vec<u32>,
    pub source: String,
}

/// Why a ranking was not kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertRankingRejection {
    /// The Component's `expert-priors` call failed or trapped.
    InvocationFailed(String),
    /// The result is not an `option<expert-ranking>`.
    Malformed(String),
    /// The Model Instance declares no mixture of experts.
    NoMixtureOfExperts,
    /// The ranking was made for another layer count or expert count.
    ShapeMismatch {
        declared: (u32, u32),
        expected: (u32, u32),
    },
    /// More pairs than the model has, or than the Runtime accepts.
    TooLong { pairs: u64, limit: u64 },
    /// A pair names a layer or an expert the model does not have.
    PairOutOfRange {
        rank: usize,
        layer: u32,
        expert: u32,
    },
    /// A pair appears twice.
    RepeatedPair {
        rank: usize,
        layer: u32,
        expert: u32,
    },
    /// The description of the source is longer than the Runtime accepts.
    SourceTooLong { bytes: usize },
}

impl fmt::Display for ExpertRankingRejection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvocationFailed(reason) => write!(formatter, "expert-priors failed: {reason}"),
            Self::Malformed(reason) => write!(formatter, "expert-priors returned {reason}"),
            Self::NoMixtureOfExperts => {
                write!(formatter, "the model declares no mixture of experts")
            }
            Self::ShapeMismatch { declared, expected } => write!(
                formatter,
                "the ranking is for {} layers of {} experts, the model has {} of {}",
                declared.0, declared.1, expected.0, expected.1
            ),
            Self::TooLong { pairs, limit } => {
                write!(
                    formatter,
                    "the ranking holds {pairs} pairs, at most {limit}"
                )
            }
            Self::PairOutOfRange {
                rank,
                layer,
                expert,
            } => write!(
                formatter,
                "pair {rank} names layer {layer}, expert {expert}, which the model does not have"
            ),
            Self::RepeatedPair {
                rank,
                layer,
                expert,
            } => write!(
                formatter,
                "pair {rank} (layer {layer}, expert {expert}) appears more than once"
            ),
            Self::SourceTooLong { bytes } => write!(
                formatter,
                "the source description is {bytes} bytes, at most {MAX_EXPERT_RANKING_SOURCE_BYTES}"
            ),
        }
    }
}

impl std::error::Error for ExpertRankingRejection {}

impl From<ExpertRankingError> for ExpertRankingRejection {
    fn from(error: ExpertRankingError) -> Self {
        match error {
            ExpertRankingError::TooLong { pairs, limit } => Self::TooLong { pairs, limit },
            ExpertRankingError::PairOutOfRange {
                rank,
                layer,
                expert,
            } => Self::PairOutOfRange {
                rank,
                layer,
                expert,
            },
            ExpertRankingError::RepeatedPair {
                rank,
                layer,
                expert,
            } => Self::RepeatedPair {
                rank,
                layer,
                expert,
            },
        }
    }
}

/// What the Runtime keeps with a Model Instance after asking its Component
/// once.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum ExpertRankingOutcome {
    /// The Component does not serve a ranking: it targets a contract before
    /// `1.20.0`, or it returned `none`.
    #[default]
    NotServed,
    /// A ranking that passed [`validate_expert_ranking`].
    Valid(ExpertRanking),
    /// A ranking was served and not kept. The diagnostic is for display; the
    /// Model Instance runs as if the export were absent.
    Dropped(ExpertRankingRejection),
}

impl ExpertRankingOutcome {
    /// The ranking to hand to a Provider, if there is one.
    pub fn ranking(&self) -> Option<&ExpertRanking> {
        match self {
            Self::Valid(ranking) => Some(ranking),
            Self::NotServed | Self::Dropped(_) => None,
        }
    }
}

/// What became of a Model Instance's ranking at its Provider.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum ExpertRankingHandoff {
    /// There was no valid ranking, so nothing was offered.
    #[default]
    NoRanking,
    /// The Provider exposes no [`ProviderExpertPopularityApi`]: it was offered
    /// nothing.
    NotAccepted,
    /// The Provider took the ranking. What it did with it is its own report.
    Taken,
    /// The Provider answered with an error, kept here for display. The Model
    /// Instance runs as if no ranking had been served.
    Refused(String),
}

/// Offers `outcome`'s ranking, when there is a valid one, to `provider`, when it
/// declares it can use one (design D3). The ranking is advice, so an error the
/// Provider answers costs the hint alone and does not stop the load. A panic in
/// the Provider's call is caught here and kept as a refusal, for the same reason.
pub fn offer_expert_ranking(
    outcome: &ExpertRankingOutcome,
    provider: &dyn Provider,
) -> ExpertRankingHandoff {
    let Some(ranking) = outcome.ranking() else {
        return ExpertRankingHandoff::NoRanking;
    };
    let offered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        provider
            .expert_popularity_api()
            .map(|api| api.offer_expert_ranking(ranking))
    }));
    match offered {
        Ok(None) => ExpertRankingHandoff::NotAccepted,
        Ok(Some(Ok(()))) => ExpertRankingHandoff::Taken,
        Ok(Some(Err(error))) => ExpertRankingHandoff::Refused(error.to_string()),
        Err(payload) => ExpertRankingHandoff::Refused(format!(
            "the Provider panicked: {}",
            panic_message(payload.as_ref())
        )),
    }
}

/// The text of a panic payload, for display.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("a panic without a message")
}

/// Checks a ranking against the Model Instance's configuration (design D2).
/// `config` is the `model-config` the Component read when it made the ranking.
pub fn validate_expert_ranking(
    unchecked: UncheckedExpertRanking,
    config: &ModelArchitectureConfig,
) -> Result<ExpertRanking, ExpertRankingRejection> {
    let experts = config
        .mixture_of_experts
        .ok_or(ExpertRankingRejection::NoMixtureOfExperts)?
        .experts;
    let expected = (config.num_hidden_layers, experts);
    let declared = (unchecked.layers, unchecked.experts_per_layer);
    if declared != expected {
        return Err(ExpertRankingRejection::ShapeMismatch { declared, expected });
    }
    if unchecked.source.len() > MAX_EXPERT_RANKING_SOURCE_BYTES {
        return Err(ExpertRankingRejection::SourceTooLong {
            bytes: unchecked.source.len(),
        });
    }
    Ok(ExpertRanking::new(
        unchecked.layers,
        unchecked.experts_per_layer,
        unchecked.pairs,
        unchecked.source,
    )?)
}

/// Reads the result of `expert-priors`, an `option<expert-ranking>`.
pub fn decode_expert_priors_result(
    values: &[ComponentValue],
) -> Result<Option<UncheckedExpertRanking>, ExpertRankingRejection> {
    let malformed = |reason: &str| ExpertRankingRejection::Malformed(reason.to_string());
    let [ComponentValue::Option(option)] = values else {
        return Err(malformed("not a single option value"));
    };
    let Some(inner) = option else {
        return Ok(None);
    };
    let ComponentValue::Record(fields) = inner.as_ref() else {
        return Err(malformed("an option of something other than a record"));
    };
    let field = |name: &str| {
        fields
            .iter()
            .find(|(field_name, _)| field_name == name)
            .map(|(_, value)| value)
    };
    let count = |name: &str| match field(name) {
        Some(ComponentValue::U32(value)) => Ok(*value),
        _ => Err(malformed(&format!("a record without a `{name}` u32"))),
    };
    let pairs = match field("pairs") {
        Some(ComponentValue::List(items)) => items
            .iter()
            .map(|item| match item {
                ComponentValue::U32(value) => Ok(*value),
                _ => Err(malformed("a `pairs` entry that is not a u32")),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(malformed("a record without a `pairs` list")),
    };
    let source = match field("source") {
        Some(ComponentValue::String(text)) => text.clone(),
        _ => return Err(malformed("a record without a `source` string")),
    };
    Ok(Some(UncheckedExpertRanking {
        layers: count("layers")?,
        experts_per_layer: count("experts-per-layer")?,
        pairs,
        source,
    }))
}

/// Turns what a Component returned into the outcome a Model Instance keeps.
pub fn expert_ranking_outcome(
    result: Result<Vec<ComponentValue>, String>,
    config: &ModelArchitectureConfig,
) -> ExpertRankingOutcome {
    let values = match result {
        Ok(values) => values,
        Err(reason) => {
            return ExpertRankingOutcome::Dropped(ExpertRankingRejection::InvocationFailed(reason));
        }
    };
    match decode_expert_priors_result(&values) {
        Ok(None) => ExpertRankingOutcome::NotServed,
        Ok(Some(unchecked)) => match validate_expert_ranking(unchecked, config) {
            Ok(ranking) => ExpertRankingOutcome::Valid(ranking),
            Err(rejection) => ExpertRankingOutcome::Dropped(rejection),
        },
        Err(rejection) => ExpertRankingOutcome::Dropped(rejection),
    }
}

/// Asks the registered Component for its ranking once, with `config` bound as
/// its `model-config`, and keeps the checked outcome. A Component that does
/// not target contract `1.20.0` is not asked: the call would name an export
/// it does not have.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn request_expert_ranking_from_named_component(
    digest: &ComponentDigest,
    config: &ModelArchitectureConfig,
) -> Result<ExpertRankingOutcome, E2eConformanceError> {
    let runtime = named_component_runtime(digest)?;
    if !runtime.expert_priors_contract {
        return Ok(ExpertRankingOutcome::NotServed);
    }
    let mut manager = runtime.manager.lock().unwrap();
    let instance = manager
        .instantiate_prepared_component(runtime.definition)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    let Some(engine_key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "component instance has no engine key".into(),
        });
    };
    runtime
        .model_config_capability
        .bind_config(&engine_key, config.clone());
    runtime
        .expert_priors_invocations
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let result = manager
        .invoke(ComponentInvocation::new(
            instance,
            WitInterface::new(
                "magnetar:model-component-graph/model-component-graph-producer",
                "1.0.0",
            ),
            "expert-priors",
        ))
        .map(|result| result.values)
        .map_err(|error| error.to_string());
    runtime.model_config_capability.clear_config(&engine_key);
    let _ = manager.destroy_instance(instance);
    Ok(expert_ranking_outcome(result, config))
}

/// How many times the Runtime has invoked `expert-priors` on the Component
/// registered under `digest`, since it was registered: one for each Model Instance
/// loaded with it, and none for a Component compiled against an earlier contract,
/// which has no such export. A diagnostic.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn registered_component_expert_priors_invocations(
    digest: &ComponentDigest,
) -> Result<u64, E2eConformanceError> {
    Ok(named_component_runtime(digest)?
        .expert_priors_invocations
        .load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
mod tests;
