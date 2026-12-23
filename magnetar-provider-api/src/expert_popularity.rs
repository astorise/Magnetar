//! The expert ranking the Runtime may hand a Provider, and the optional API a
//! Provider takes it through (`serve-expert-popularity-from-components`, D3
//! and owner decision C8).
//!
//! A Model Component may serve a ranking of its checkpoint's `(layer, expert)`
//! pairs, the most routed first. The Runtime checks it, keeps it with the Model
//! Instance and offers it once to the instance's Provider, after the Provider
//! got its host memory quota and holds the weights, and before any request.
//!
//! It is a hint, not a command: a Provider without
//! [`crate::Provider::expert_popularity_api`] is not offered one, and a Provider that
//! takes it decides what to do with it within the budgets it already has. The
//! Runtime does not change any token because of the ranking; a Provider that
//! acts on it must keep its tokens the same, which its own tests show. Nothing
//! here is part of the execution boundary.
//!
//! No Provider shipped in this repository implements [`ProviderExpertPopularityApi`]
//! yet, so a load with one ends with the hint not accepted. The Provider that
//! implements it is `astorise/Magnetar-provider-CUDA`, whose pull request 96
//! (merged) takes the ranking behind its `expert_priors` switch. The test Providers
//! in this repository implement it only to record what they are offered
//! (`integration-tests/resident-provider`, and the unit tests).

use std::collections::HashSet;
use std::fmt;

use crate::ProviderExecutionError;

/// The most pairs a ranking holds, whatever the model's shape: 48 layers of 512
/// experts, 98,304 bytes as `u32` (owner decision C8).
pub const MAX_EXPERT_RANKING_PAIRS: u64 = 24_576;

/// A ranking of a mixture-of-experts model's `(layer, expert)` pairs, the most
/// routed first. Every pair is inside the shape and appears once:
/// [`ExpertRanking::new`] is the only way to one, so a Provider does not check
/// them again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertRanking {
    layers: u32,
    experts_per_layer: u32,
    /// `layer << 16 | expert`, as the Component contract packs a pair.
    pairs: Vec<u32>,
    source: String,
}

/// Why a list of pairs is not a ranking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertRankingError {
    /// More pairs than the shape has, or than [`MAX_EXPERT_RANKING_PAIRS`].
    TooLong { pairs: u64, limit: u64 },
    /// A pair names a layer or an expert outside the shape.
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
}

impl fmt::Display for ExpertRankingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
        }
    }
}

impl std::error::Error for ExpertRankingError {}

impl ExpertRanking {
    /// A ranking of `pairs` (`layer << 16 | expert`, the most routed first) over
    /// `layers` layers of `experts_per_layer` experts. It may list fewer pairs
    /// than the shape has, or none.
    pub fn new(
        layers: u32,
        experts_per_layer: u32,
        pairs: Vec<u32>,
        source: String,
    ) -> Result<Self, ExpertRankingError> {
        let limit =
            (u64::from(layers) * u64::from(experts_per_layer)).min(MAX_EXPERT_RANKING_PAIRS);
        let count = pairs.len() as u64;
        if count > limit {
            return Err(ExpertRankingError::TooLong {
                pairs: count,
                limit,
            });
        }
        let mut seen = HashSet::with_capacity(pairs.len());
        for (rank, &pair) in pairs.iter().enumerate() {
            let (layer, expert) = (pair >> 16, pair & 0xFFFF);
            if layer >= layers || expert >= experts_per_layer {
                return Err(ExpertRankingError::PairOutOfRange {
                    rank,
                    layer,
                    expert,
                });
            }
            if !seen.insert(pair) {
                return Err(ExpertRankingError::RepeatedPair {
                    rank,
                    layer,
                    expert,
                });
            }
        }
        Ok(Self {
            layers,
            experts_per_layer,
            pairs,
            source,
        })
    }

    pub fn layers(&self) -> u32 {
        self.layers
    }

    pub fn experts_per_layer(&self) -> u32 {
        self.experts_per_layer
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// The `(layer, expert)` pairs, the most routed first.
    pub fn pairs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.pairs.iter().map(|&pair| (pair >> 16, pair & 0xFFFF))
    }

    /// Where the ranking comes from, for display only.
    pub fn source(&self) -> &str {
        &self.source
    }
}

/// The API a Provider that can use an expert ranking exposes through
/// [`crate::Provider::expert_popularity_api`].
pub trait ProviderExpertPopularityApi: Send + Sync {
    /// Takes the ranking of the Model Instance just loaded. Called once for each
    /// instance, after its weights are written and before its first request. The
    /// Provider decides what it admits, within its own cache and its host memory
    /// quota, and may do nothing.
    ///
    /// An error costs the hint and nothing else: the Runtime keeps it as a
    /// diagnostic, and the instance runs as if no ranking had been served. A
    /// panic is caught by the Runtime and kept the same way, as a refusal that
    /// carries the panic's message, so it does not stop the load; a Provider
    /// should still return an error rather than panic.
    fn offer_expert_ranking(&self, ranking: &ExpertRanking) -> Result<(), ProviderExecutionError>;
}

#[cfg(test)]
mod tests;
