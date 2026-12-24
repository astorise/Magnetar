//! Downstream quality of a lower-precision or alternative execution path
//! (A08), against the baseline path of the same checkpoint.
//!
//! Both paths run the texts of one pinned dataset twice: greedily, and forced
//! through the tokens that follow each text, which gives their loss (hence the
//! perplexity) and every step's logits. [`compare_quality`] holds the candidate
//! to a [`QualityProfile`] declared beforehand; identical tokens are one of its
//! gates, never the only one. A candidate that breaches a gate keeps its
//! evidence, and [`QualityComparison::selected_path`] stays on the baseline.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::campaign::{CheckpointIdentity, EvidenceClass};

pub const QUALITY_SCHEMA_VERSION: &str = "magnetar.inference-qualification.downstream-quality/v1";

/// Relative perplexity change a default path may show (owner decision A3).
pub const DEFAULT_PERPLEXITY_CHANGE: f64 = 0.005;
/// Relative perplexity change an opt-in path may show (owner decision A3).
pub const OPT_IN_PERPLEXITY_CHANGE: f64 = 0.02;
/// Greedy tokens compared after each text (owner decision A3).
pub const COMPARED_NEW_TOKENS: usize = 128;

/// Name of the profile a default format or kernel is held to.
pub const DEFAULT_PROFILE_NAME: &str = "a3-default-v1";
/// Name of the profile an opt-in format is held to.
pub const OPT_IN_PROFILE_NAME: &str = "a3-opt-in-v1";

fn sha256_hex(bytes: impl IntoIterator<Item = impl AsRef<[u8]>>) -> String {
    let mut hasher = Sha256::new();
    for chunk in bytes {
        hasher.update(chunk);
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// A fixed set of texts, named by the SHA-256 of its bytes. Perplexities
/// compare only between runs of the same dataset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityDataset {
    pub name: String,
    pub revision: String,
    pub sha256: String,
}

impl QualityDataset {
    /// The dataset whose bytes are `content`, refused when they are not the
    /// ones `sha256` pins.
    pub fn verified(
        name: impl Into<String>,
        revision: impl Into<String>,
        sha256: &str,
        content: &[u8],
    ) -> Result<Self, String> {
        let (name, revision) = (name.into(), revision.into());
        let actual = sha256_hex([content]);
        if actual != sha256 {
            return Err(format!(
                "dataset {name} {revision} has sha256 {actual}, expected {sha256}"
            ));
        }
        Ok(Self {
            name,
            revision,
            sha256: actual,
        })
    }
}

/// The negative log-probability of `token` under `logits`. Not finite when a
/// logit is not, or when `token` is outside the vocabulary.
pub fn loss_on(logits: &[f32], token: u32) -> f64 {
    let Some(chosen) = logits.get(token as usize) else {
        return f64::NAN;
    };
    // `f32::max` ignores a NaN; the sum below does not.
    let largest = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let total: f64 = logits.iter().map(|x| (f64::from(*x) - largest).exp()).sum();
    total.ln() + largest - f64::from(*chosen)
}

/// What one path made of one text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextQuality {
    /// SHA-256 of the prompt's and the scored tokens' ids: both paths must
    /// have been given the same.
    pub input_sha256: String,
    pub greedy_token_ids: Vec<u32>,
    /// The tokens of the text after the prompt whose loss was measured.
    pub scored_tokens: usize,
    pub loss_sum: f64,
}

impl TextQuality {
    /// `forced[i]` holds the logits that predict `following[i]`.
    pub fn new(
        prompt: &[u32],
        following: &[u32],
        greedy_token_ids: Vec<u32>,
        forced: &[Vec<f32>],
    ) -> Self {
        let ids = |tokens: &[u32]| -> Vec<u8> {
            tokens
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect()
        };
        Self {
            input_sha256: sha256_hex([
                (prompt.len() as u64).to_le_bytes().to_vec(),
                ids(prompt),
                ids(following),
            ]),
            greedy_token_ids,
            scored_tokens: forced.len().min(following.len()),
            loss_sum: forced
                .iter()
                .zip(following)
                .map(|(logits, token)| loss_on(logits, *token))
                .sum(),
        }
    }
}

/// The differences between two paths' logits over the forced steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LogitDifferences {
    pub max_abs: f32,
    pub sum_abs: f64,
    pub compared: usize,
    /// Differences that are not finite, or logits one path did not give.
    pub invalid: usize,
}

impl LogitDifferences {
    pub fn observe(&mut self, baseline: &[f32], candidate: &[f32]) {
        self.invalid += baseline.len().abs_diff(candidate.len());
        for (expected, actual) in baseline.iter().zip(candidate) {
            let difference = (expected - actual).abs();
            if difference.is_finite() {
                self.max_abs = self.max_abs.max(difference);
                self.sum_abs += f64::from(difference);
                self.compared += 1;
            } else {
                self.invalid += 1;
            }
        }
    }

    pub fn mean_abs(&self) -> f64 {
        self.sum_abs / self.compared.max(1) as f64
    }
}

/// One execution path over the texts of a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualityMeasurement {
    /// The path as the harness selects it, such as `kv bf16`.
    pub path: String,
    pub provider: String,
    pub evidence_class: EvidenceClass,
    pub checkpoint: CheckpointIdentity,
    pub dataset: QualityDataset,
    pub texts: Vec<TextQuality>,
}

impl QualityMeasurement {
    /// Over every scored token; not finite when there is none.
    pub fn perplexity(&self) -> f64 {
        let loss: f64 = self.texts.iter().map(|text| text.loss_sum).sum();
        let tokens: usize = self.texts.iter().map(|text| text.scored_tokens).sum();
        (loss / tokens as f64).exp()
    }
}

/// The acceptance thresholds, declared before the candidate runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualityProfile {
    pub name: String,
    /// The higher-precision path compared with, and kept on a failure.
    pub baseline_path: String,
    pub dataset: QualityDataset,
    /// How many of the dataset's texts both paths run: a run cut short fails.
    pub texts: usize,
    /// The greedy tokens both paths generate after each text, end token or
    /// not: a generation cut short fails.
    pub new_tokens: usize,
    pub max_relative_perplexity_change: f64,
    /// Whether every text must give the baseline's tokens; reported otherwise.
    pub require_identical_tokens: bool,
    /// Largest accepted absolute difference of any logit; the differences are
    /// reported, not gated, when no limit is declared.
    pub max_abs_logit_difference: Option<f32>,
}

impl QualityProfile {
    /// A3's rule for a default format or kernel.
    pub fn default_path(
        baseline_path: impl Into<String>,
        dataset: QualityDataset,
        texts: usize,
    ) -> Self {
        Self {
            name: DEFAULT_PROFILE_NAME.into(),
            baseline_path: baseline_path.into(),
            dataset,
            texts,
            new_tokens: COMPARED_NEW_TOKENS,
            max_relative_perplexity_change: DEFAULT_PERPLEXITY_CHANGE,
            require_identical_tokens: true,
            max_abs_logit_difference: None,
        }
    }

    /// A3's rule for an opt-in format.
    pub fn opt_in_path(
        baseline_path: impl Into<String>,
        dataset: QualityDataset,
        texts: usize,
    ) -> Self {
        Self {
            name: OPT_IN_PROFILE_NAME.into(),
            max_relative_perplexity_change: OPT_IN_PERPLEXITY_CHANGE,
            require_identical_tokens: false,
            ..Self::default_path(baseline_path, dataset, texts)
        }
    }
}

/// A text whose greedy tokens differ, and how many agree before that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenDivergence {
    pub text: usize,
    pub agreeing_tokens: usize,
}

/// A candidate against its baseline, kept whole on a failure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualityComparison {
    pub schema_version: String,
    pub profile: QualityProfile,
    pub baseline: QualityMeasurement,
    pub candidate: QualityMeasurement,
    pub baseline_perplexity: f64,
    pub candidate_perplexity: f64,
    /// `candidate / baseline - 1`.
    pub relative_perplexity_change: f64,
    pub divergences: Vec<TokenDivergence>,
    pub logits: LogitDifferences,
    pub failures: Vec<String>,
}

impl QualityComparison {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }

    /// The path to run: the candidate once it passed, the baseline otherwise.
    pub fn selected_path(&self) -> &str {
        if self.passed() {
            &self.candidate.path
        } else {
            &self.profile.baseline_path
        }
    }

    /// Whether this is evidence for production: a fixture's never is, and
    /// neither is a pass against the looser opt-in profile.
    pub fn qualifies_production(&self) -> bool {
        self.passed()
            && self.profile.name == DEFAULT_PROFILE_NAME
            && [&self.baseline, &self.candidate].iter().all(|side| {
                side.evidence_class == EvidenceClass::RealCheckpoint
                    && side.checkpoint.digest_verified
            })
    }
}

/// Holds `candidate` to `profile`, `logits` being its differences from
/// `baseline` over the forced steps. Evidence that is missing or was taken on
/// other inputs fails: it never counts as a pass.
pub fn compare_quality(
    baseline: &QualityMeasurement,
    candidate: &QualityMeasurement,
    logits: LogitDifferences,
    profile: &QualityProfile,
) -> QualityComparison {
    let mut failures = Vec::new();
    if baseline.path != profile.baseline_path {
        failures.push(format!(
            "the baseline ran {}, the profile declares {}",
            baseline.path, profile.baseline_path
        ));
    }
    if baseline.checkpoint.weights_digest.is_none()
        || baseline.checkpoint.weights_digest != candidate.checkpoint.weights_digest
    {
        failures.push("the two paths are not bound to one checkpoint digest".into());
    }
    for side in [baseline, candidate] {
        if side.dataset != profile.dataset {
            failures.push(format!(
                "{} ran dataset {} {} ({}), the profile declares {} {} ({})",
                side.path,
                side.dataset.name,
                side.dataset.revision,
                side.dataset.sha256,
                profile.dataset.name,
                profile.dataset.revision,
                profile.dataset.sha256
            ));
        }
        if side.texts.len() != profile.texts {
            failures.push(format!(
                "{} ran {} texts of the {} declared",
                side.path,
                side.texts.len(),
                profile.texts
            ));
        }
        for (text, quality) in side.texts.iter().enumerate() {
            let generated = quality.greedy_token_ids.len();
            if generated != profile.new_tokens {
                failures.push(format!(
                    "text {text}: {} generated {generated} tokens, the profile declares {}",
                    side.path, profile.new_tokens
                ));
            }
        }
    }

    let mut divergences = Vec::new();
    for (text, (expected, actual)) in baseline.texts.iter().zip(&candidate.texts).enumerate() {
        if expected.input_sha256 != actual.input_sha256
            || expected.scored_tokens != actual.scored_tokens
        {
            failures.push(format!("text {text}: the two paths ran different tokens"));
        }
        if expected.greedy_token_ids != actual.greedy_token_ids {
            divergences.push(TokenDivergence {
                text,
                agreeing_tokens: expected
                    .greedy_token_ids
                    .iter()
                    .zip(&actual.greedy_token_ids)
                    .take_while(|(a, b)| a == b)
                    .count(),
            });
        }
    }
    if profile.require_identical_tokens && !divergences.is_empty() {
        failures.push(format!(
            "the greedy tokens of {} of {} texts differ",
            divergences.len(),
            baseline.texts.len()
        ));
    }

    let (baseline_perplexity, candidate_perplexity) =
        (baseline.perplexity(), candidate.perplexity());
    let relative_perplexity_change = candidate_perplexity / baseline_perplexity - 1.0;
    if !relative_perplexity_change.is_finite() {
        failures.push("a perplexity is not finite, or no token was scored".into());
    } else if relative_perplexity_change.abs() > profile.max_relative_perplexity_change {
        failures.push(format!(
            "the perplexity changes by {:+.4} %, more than {} %",
            relative_perplexity_change * 100.0,
            profile.max_relative_perplexity_change * 100.0
        ));
    }

    if logits.compared == 0 {
        failures.push("no logits were compared".into());
    }
    if logits.invalid > 0 {
        failures.push(format!(
            "{} logits are missing or not finite",
            logits.invalid
        ));
    }
    if let Some(limit) = profile.max_abs_logit_difference
        && logits.max_abs > limit
    {
        failures.push(format!(
            "a logit differs by {}, more than {limit}",
            logits.max_abs
        ));
    }

    QualityComparison {
        schema_version: QUALITY_SCHEMA_VERSION.into(),
        profile: profile.clone(),
        baseline: baseline.clone(),
        candidate: candidate.clone(),
        baseline_perplexity,
        candidate_perplexity,
        relative_perplexity_change,
        divergences,
        logits,
        failures,
    }
}

#[cfg(test)]
#[path = "quality_tests.rs"]
mod tests;
