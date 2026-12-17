//! Qualification bench for quantized KV history (`quantize-kv-history` task
//! group 4), and the pure gates and default policy that read its measurements
//! (`docs/owner-decisions.md` A3, A4, A5, B1 to B3).
//!
//! Three layers, each usable on its own:
//!
//! - [`measure_kv_format`] drives a loaded model through the public step API:
//!   teacher-forced logits over a fixed text (logit error and pinned
//!   perplexity), greedy tokens over each prompt, the bytes one token takes and
//!   the longest context a budget admits. Every number is taken under the
//!   precision the stores resolved to, and a format the stores did not resolve
//!   to is reported as not measured.
//! - [`qualify_format`] and [`qualify_profile`] compare candidate measurements
//!   with the f32 reference and give every gate a verdict. A missing datum, an
//!   undeclared threshold or an unmeasured speed campaign is `Skipped` with its
//!   reason, never `Passed`.
//! - [`select_kv_default`] chooses a per-Provider default from reports. It is
//!   pure, considers only `q8_0` then `bf16` for K and V, and returns `f32`
//!   unless the caller selects [`KvDefaultSelection::OptIn`].
//!
//! The synthetic Qwen fixture checks the mechanism only. No output of this
//! module is a measurement of a real checkpoint.

use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[cfg(test)]
mod tests;

/// Greedy tokens every default candidate must reproduce on every prompt (A3).
pub const DEFAULT_GREEDY_TOKENS: usize = 128;
/// Relative pinned-perplexity bound of a default format (A3).
pub const DEFAULT_PERPLEXITY_BOUND: f64 = 0.005;
/// Relative pinned-perplexity bound of an opt-in format (A3).
pub const OPT_IN_PERPLEXITY_BOUND: f64 = 0.02;
/// Hot runs a speed campaign needs before its evidence counts (A6).
pub const MIN_SPEED_RUNS: u32 = 5;
/// Relative TPOT and TTFT regression at p50 and p95 that blocks a promotion (A3).
pub const MAX_SPEED_REGRESSION: f64 = 0.05;
/// The environment variable that selects [`KvDefaultSelection`] (`disabled` or
/// `opt_in`). Unset means `disabled`.
pub const KV_DEFAULT_SELECTION_ENV: &str = "MAGNETAR_KV_DEFAULT_SELECTION";

/// Largest absolute logit error a storage precision may show against the f32
/// history of the same text (A4). The gate is `max_abs` and `mean_abs` over
/// every position and vocabulary entry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitLimit {
    pub max_abs: f64,
    pub mean_abs: f64,
}

/// The logit limit of one storage precision, applied to K and to V alike.
///
/// These are qualification thresholds, not results. Each non-f32 value is the
/// worst measurement of the Qwen fixture (`wide_model` of the bench tests, two
/// fixed texts, 8 greedy tokens) times two, rounded up. The fixture is
/// synthetic and its context is 32 positions, so the limits must be confirmed
/// on a real checkpoint before any promotion (`docs/owner-decisions.md`, A4).
/// f32 is its own reference, so its limit is zero.
pub fn logit_limit(precision: KvStorePrecision) -> LogitLimit {
    let (max_abs, mean_abs) = match precision {
        KvStorePrecision::F32 => (0.0, 0.0),
        KvStorePrecision::Bf16 => (0.18, 0.02),
        KvStorePrecision::Q8_0 => (0.8, 0.07),
        KvStorePrecision::Q4_0 => (11.0, 1.3),
        KvStorePrecision::Q2_0 => (25.0, 3.4),
        KvStorePrecision::Tq4 => (10.0, 1.6),
        KvStorePrecision::Tq3 => (17.0, 2.2),
    };
    LogitLimit { max_abs, mean_abs }
}

/// The logit limit of a K and V pair: the looser of the two roles' limits,
/// componentwise. A mixed pair is therefore never held to less than its
/// coarser role.
pub fn logit_limit_for_pair(k: KvStorePrecision, v: KvStorePrecision) -> LogitLimit {
    let (left, right) = (logit_limit(k), logit_limit(v));
    LogitLimit {
        max_abs: left.max_abs.max(right.max_abs),
        mean_abs: left.mean_abs.max(right.mean_abs),
    }
}

/// The precision names reports use.
pub fn precision_name(precision: KvStorePrecision) -> &'static str {
    match precision {
        KvStorePrecision::F32 => "f32",
        KvStorePrecision::Bf16 => "bf16",
        KvStorePrecision::Q8_0 => "q8_0",
        KvStorePrecision::Q4_0 => "q4_0",
        KvStorePrecision::Q2_0 => "q2_0",
        KvStorePrecision::Tq4 => "tq4",
        KvStorePrecision::Tq3 => "tq3",
    }
}

/// The text a model's tokenizer gives `text`, encoded as the request path
/// encodes a prompt. Used to tokenize the fixed qualification text and prompts.
pub fn encode_text(
    model: &mut ProductionLoadedModel,
    text: &str,
) -> Result<Vec<TokenId>, InferenceApiError> {
    let prepared = model.prepare_generation(
        ProductionGenerationRequest {
            prompt: PromptInput::PlainText(text.into()),
            parameters: GenerationParameters::greedy(),
            stop_conditions: StopConditions::default(),
            max_new_tokens: Some(1),
            max_generation_millis: None,
        },
        None,
    )?;
    let tokens = prepared.generation_request.input_token_ids.to_vec();
    let _ = model.cleanup_failed_request(
        &prepared.session,
        Some(&prepared.generation_request),
        InferenceApiError::Unsupported {
            reason: "kv qualification: tokenization only".into(),
        },
    );
    Ok(tokens)
}

/// One greedy run: the tokens chosen for prompt number `prompt`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GreedyRun {
    pub prompt: usize,
    pub tokens: Vec<TokenId>,
}

/// What one KV precision pair measured on one loaded model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvFormatMeasurement {
    /// The K and V precisions asked for, by name (`f32`, `bf16`, `q8_0`, ...).
    pub requested_k: String,
    pub requested_v: String,
    /// The precisions the stores resolved to after the request.
    pub resolved_k: String,
    pub resolved_v: String,
    /// The KV bytes one token takes in the resolved precisions.
    pub bytes_per_token: u64,
    /// The KV budget the longest context was taken against.
    pub budget_bytes: u64,
    /// The longest context `budget_bytes` admits at `bytes_per_token`.
    pub max_context_within_budget: Option<u64>,
    /// The forced tokens: the fixed text after its first token.
    pub teacher_targets: Vec<TokenId>,
    /// One logits row per forced token: the row that predicts it.
    pub teacher_logits: Vec<Vec<f32>>,
    /// The number of greedy tokens each prompt was run for.
    pub greedy_tokens: usize,
    pub greedy: Vec<GreedyRun>,
}

impl KvFormatMeasurement {
    /// Whether the stores resolved to the precisions that were requested.
    pub fn resolved_as_requested(&self) -> bool {
        self.requested_k == self.resolved_k && self.requested_v == self.resolved_v
    }
}

/// Measures one precision pair on `model`: teacher-forced logits over `text`,
/// greedy tokens of `greedy_tokens` for each prompt, and the bytes and the
/// longest context a `budget_bytes` KV budget admits. Each session is closed
/// (or cancelled on error) before the next one starts.
pub fn measure_kv_format(
    model: &mut ProductionLoadedModel,
    precisions: KvPrecisions,
    text: &[TokenId],
    prompts: &[Vec<TokenId>],
    greedy_tokens: usize,
    budget_bytes: u64,
) -> Result<KvFormatMeasurement, InferenceApiError> {
    if text.len() < 2 {
        return Err(unsupported(
            "kv qualification: the fixed text needs at least two tokens",
        ));
    }
    model.request_kv_precisions(precisions);
    let teacher = teacher_forced_run(model, text, budget_bytes)?;
    let mut greedy = Vec::with_capacity(prompts.len());
    for (prompt_index, prompt) in prompts.iter().enumerate() {
        greedy.push(GreedyRun {
            prompt: prompt_index,
            tokens: greedy_run(model, prompt, greedy_tokens)?,
        });
    }
    Ok(KvFormatMeasurement {
        requested_k: precision_name(precisions.k).into(),
        requested_v: precision_name(precisions.v).into(),
        resolved_k: precision_name(teacher.resolved.k).into(),
        resolved_v: precision_name(teacher.resolved.v).into(),
        bytes_per_token: teacher.bytes_per_token,
        budget_bytes,
        max_context_within_budget: teacher.max_context,
        teacher_targets: text[1..].to_vec(),
        teacher_logits: teacher.rows,
        greedy_tokens,
        greedy,
    })
}

struct TeacherRun {
    rows: Vec<Vec<f32>>,
    resolved: KvPrecisions,
    bytes_per_token: u64,
    max_context: Option<u64>,
}

fn teacher_forced_run(
    model: &mut ProductionLoadedModel,
    text: &[TokenId],
    budget_bytes: u64,
) -> Result<TeacherRun, InferenceApiError> {
    let mut session = model.begin_step_session(PromptInput::TokenIds(vec![text[0]]), text.len())?;
    let outcome = teacher_steps(model, &mut session, text, budget_bytes);
    close_session(model, &mut session, outcome)
}

/// Prefills the first token, then commits each forced token and reads the
/// logits of the position after it. Row `i` predicts `text[i + 1]`.
fn teacher_steps(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    text: &[TokenId],
    budget_bytes: u64,
) -> Result<TeacherRun, InferenceApiError> {
    let mut current = model.step_prefill(session)?;
    let resolved = model
        .kv_precision_resolution()
        .map(|resolution| resolution.resolved)
        .ok_or_else(|| unsupported("kv qualification: no precision resolution after prefill"))?;
    let bytes_per_token = model.kv_bytes_per_token();
    let max_context = model.kv_context_tokens_within(budget_bytes);
    let mut rows = Vec::with_capacity(text.len() - 1);
    for index in 1..text.len() {
        rows.push(std::mem::take(&mut current));
        model.step_commit(session, text[index])?;
        if index + 1 < text.len() {
            current = model.step_decode(session)?;
        }
    }
    Ok(TeacherRun {
        rows,
        resolved,
        bytes_per_token,
        max_context,
    })
}

fn greedy_run(
    model: &mut ProductionLoadedModel,
    prompt: &[TokenId],
    tokens: usize,
) -> Result<Vec<TokenId>, InferenceApiError> {
    if prompt.is_empty() || tokens == 0 {
        return Err(unsupported(
            "kv qualification: a greedy run needs a prompt and at least one token",
        ));
    }
    let mut session = model.begin_step_session(PromptInput::TokenIds(prompt.to_vec()), tokens)?;
    // The bench measures the production greedy path: every token is selected
    // by the generation loop's own selection (exclusions included), not by a
    // raw argmax over the logits.
    session.set_selection(&GenerationParameters::greedy());
    let outcome = greedy_steps(model, &mut session, tokens);
    close_session(model, &mut session, outcome)
}

fn greedy_steps(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    tokens: usize,
) -> Result<Vec<TokenId>, InferenceApiError> {
    let mut logits = model.step_prefill(session)?;
    let mut chosen = Vec::with_capacity(tokens);
    for step in 0..tokens {
        let token = session.select_token(std::mem::take(&mut logits))?;
        chosen.push(token);
        model.step_commit(session, token)?;
        if step + 1 < tokens {
            logits = model.step_decode(session)?;
        }
    }
    Ok(chosen)
}

/// Finishes a session whose steps succeeded, or cancels it and returns the
/// error that stopped it.
fn close_session<T>(
    model: &mut ProductionLoadedModel,
    session: &mut FirstNativeStepSession,
    outcome: Result<T, InferenceApiError>,
) -> Result<T, InferenceApiError> {
    match outcome {
        Ok(value) => {
            model.step_finish(session)?;
            Ok(value)
        }
        Err(error) => {
            let _ = model.step_cancel(session);
            Err(error)
        }
    }
}

fn unsupported(reason: &str) -> InferenceApiError {
    InferenceApiError::Unsupported {
        reason: reason.into(),
    }
}

/// Logit error of a candidate against the reference, over every position and
/// vocabulary entry. A non-finite difference counts as infinite.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitError {
    pub max_abs: f64,
    pub mean_abs: f64,
}

/// The logit error of `candidate` against `reference`; `None` when the two
/// are not rows of the same shape.
pub fn logit_error(reference: &[Vec<f32>], candidate: &[Vec<f32>]) -> Option<LogitError> {
    if reference.is_empty() || reference.len() != candidate.len() {
        return None;
    }
    let mut max_abs = 0.0f64;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (row, other) in reference.iter().zip(candidate) {
        if row.is_empty() || row.len() != other.len() {
            return None;
        }
        for (left, right) in row.iter().zip(other) {
            let difference = (f64::from(*left) - f64::from(*right)).abs();
            let difference = if difference.is_nan() {
                f64::INFINITY
            } else {
                difference
            };
            max_abs = max_abs.max(difference);
            sum += difference;
            count += 1;
        }
    }
    Some(LogitError {
        max_abs,
        mean_abs: sum / count as f64,
    })
}

/// The mean negative log-likelihood per forced token, in nats. `None` when
/// the rows and targets do not match or a target is outside the vocabulary.
/// Any non-finite logit makes the whole value infinite, so it never passes.
pub fn pinned_mean_nll(logits: &[Vec<f32>], targets: &[TokenId]) -> Option<f64> {
    if logits.is_empty() || logits.len() != targets.len() {
        return None;
    }
    let mut total = 0.0f64;
    for (row, &target) in logits.iter().zip(targets) {
        let index = target as usize;
        if index >= row.len() {
            return None;
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Some(f64::INFINITY);
        }
        let largest = row
            .iter()
            .fold(f64::NEG_INFINITY, |max, value| max.max(f64::from(*value)));
        let partition: f64 = row
            .iter()
            .map(|value| (f64::from(*value) - largest).exp())
            .sum();
        total += largest + partition.ln() - f64::from(row[index]);
    }
    Some(total / logits.len() as f64)
}

/// Greedy agreement of a candidate with the reference, over the first
/// `required` tokens of every reference prompt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GreedyAgreement {
    pub identical: bool,
    pub matched_tokens: usize,
    pub total_tokens: usize,
}

/// The agreement, or the reason it cannot be read: no prompts, a prompt
/// missing from the candidate, or a run shorter than `required`.
pub fn greedy_agreement(
    reference: &[GreedyRun],
    candidate: &[GreedyRun],
    required: usize,
) -> Result<GreedyAgreement, String> {
    if reference.is_empty() {
        return Err("no greedy prompts were measured".into());
    }
    let mut matched = 0usize;
    let mut total = 0usize;
    for run in reference {
        let other = candidate
            .iter()
            .find(|other| other.prompt == run.prompt)
            .ok_or_else(|| format!("no candidate run for prompt {}", run.prompt))?;
        if run.tokens.len() < required || other.tokens.len() < required {
            return Err(format!(
                "prompt {} has fewer than {required} greedy tokens",
                run.prompt
            ));
        }
        matched += run.tokens[..required]
            .iter()
            .zip(&other.tokens[..required])
            .filter(|(left, right)| left == right)
            .count();
        total += required;
    }
    Ok(GreedyAgreement {
        identical: matched == total,
        matched_tokens: matched,
        total_tokens: total,
    })
}

/// The tier a candidate is qualified for (`docs/owner-decisions.md` A3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// A default: greedy identity on the whole set, and the default bound.
    Default,
    /// An opt-in format: the opt-in perplexity bound. Greedy is reported only.
    OptIn,
}

/// The thresholds a qualification applies. A logit limit left `None` is an
/// undeclared threshold (task 4.2): the logit gate is then `Skipped`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualificationThresholds {
    pub tier: Tier,
    pub perplexity_relative: f64,
    pub max_logit_error: Option<f64>,
    pub mean_logit_error: Option<f64>,
}

impl QualificationThresholds {
    /// The owner's perplexity bound for `tier`, with no logit limit declared.
    pub fn for_tier(tier: Tier) -> Self {
        Self {
            tier,
            perplexity_relative: match tier {
                Tier::Default => DEFAULT_PERPLEXITY_BOUND,
                Tier::OptIn => OPT_IN_PERPLEXITY_BOUND,
            },
            max_logit_error: None,
            mean_logit_error: None,
        }
    }

    /// These thresholds with the logit limits declared.
    pub fn with_logit_limits(mut self, max_abs: f64, mean_abs: f64) -> Self {
        self.max_logit_error = Some(max_abs);
        self.mean_logit_error = Some(mean_abs);
        self
    }

    /// The owner's bounds for `tier`, with the logit limits of the K and V
    /// pair from [`logit_limit_for_pair`] declared.
    pub fn for_pair(tier: Tier, k: KvStorePrecision, v: KvStorePrecision) -> Self {
        let limit = logit_limit_for_pair(k, v);
        Self::for_tier(tier).with_logit_limits(limit.max_abs, limit.mean_abs)
    }
}

/// Speed evidence from a hot-run campaign on the profile (A3, A6). The
/// regressions are relative to the baseline; a negative value is a gain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeedEvidence {
    pub runs: u32,
    pub tpot_regression_p50: f64,
    pub tpot_regression_p95: f64,
    pub ttft_regression_p50: f64,
    pub ttft_regression_p95: f64,
}

/// A gate's outcome. Only `Passed` counts as a pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Verdict {
    Passed,
    Failed { reason: String },
    Skipped { reason: String },
}

/// One gate of a candidate. A reported gate informs but never decides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gate {
    pub name: String,
    pub gating: bool,
    pub verdict: Verdict,
}

/// A candidate's qualification against the f32 reference on one profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FormatQualification {
    pub k: String,
    pub v: String,
    pub tier: Tier,
    /// Whether the stores resolved to the requested precisions. A candidate
    /// that did not is `Skipped`: its numbers would be another format's.
    pub measured: bool,
    pub bytes_per_token: u64,
    pub max_context_within_budget: Option<u64>,
    pub logit_error: Option<LogitError>,
    pub perplexity_reference: Option<f64>,
    pub perplexity_candidate: Option<f64>,
    pub perplexity_relative: Option<f64>,
    pub greedy: Option<GreedyAgreement>,
    pub gates: Vec<Gate>,
    pub verdict: Verdict,
}

/// The qualification of candidates on one Provider profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualificationReport {
    pub provider: String,
    pub profile: String,
    pub tier: Tier,
    pub budget_bytes: u64,
    pub reference_bytes_per_token: u64,
    pub reference_max_context_within_budget: Option<u64>,
    pub formats: Vec<FormatQualification>,
}

impl QualificationReport {
    /// The entry for the K and V precisions `k` and `v`.
    pub fn format(&self, k: &str, v: &str) -> Option<&FormatQualification> {
        self.formats
            .iter()
            .find(|format| format.k == k && format.v == v)
    }

    /// The report as pretty JSON.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

fn verdict_from(gates: &[Gate]) -> Verdict {
    let gating = gates.iter().filter(|gate| gate.gating);
    if let Some(reason) = gating.clone().find_map(|gate| match &gate.verdict {
        Verdict::Failed { reason } => Some(format!("{}: {reason}", gate.name)),
        _ => None,
    }) {
        return Verdict::Failed { reason };
    }
    if let Some(reason) = gating.clone().find_map(|gate| match &gate.verdict {
        Verdict::Skipped { reason } => Some(format!("{}: {reason}", gate.name)),
        _ => None,
    }) {
        return Verdict::Skipped { reason };
    }
    Verdict::Passed
}

fn gate(name: &str, gating: bool, verdict: Verdict) -> Gate {
    Gate {
        name: name.into(),
        gating,
        verdict,
    }
}

fn skipped(reason: impl Into<String>) -> Verdict {
    Verdict::Skipped {
        reason: reason.into(),
    }
}

/// Qualifies `candidate` against `reference` (both measured on one profile).
/// `speed` is the hot-run campaign's evidence; `None` means none was run.
pub fn qualify_format(
    reference: &KvFormatMeasurement,
    candidate: &KvFormatMeasurement,
    thresholds: &QualificationThresholds,
    speed: Option<&SpeedEvidence>,
) -> FormatQualification {
    let mut result = FormatQualification {
        k: candidate.requested_k.clone(),
        v: candidate.requested_v.clone(),
        tier: thresholds.tier,
        measured: candidate.resolved_as_requested(),
        bytes_per_token: candidate.bytes_per_token,
        max_context_within_budget: candidate.max_context_within_budget,
        logit_error: None,
        perplexity_reference: None,
        perplexity_candidate: None,
        perplexity_relative: None,
        greedy: None,
        gates: Vec::new(),
        verdict: skipped("not measured"),
    };
    if !result.measured {
        result.verdict = skipped(format!(
            "stores resolved to K {} and V {}, not the requested {} and {}",
            candidate.resolved_k,
            candidate.resolved_v,
            candidate.requested_k,
            candidate.requested_v
        ));
        return result;
    }

    // Greedy identity gates a default; an opt-in format only reports it.
    let required = match thresholds.tier {
        Tier::Default => DEFAULT_GREEDY_TOKENS,
        Tier::OptIn => 1,
    };
    let greedy = greedy_agreement(&reference.greedy, &candidate.greedy, required);
    let greedy_verdict = match (&greedy, thresholds.tier) {
        (Ok(agreement), Tier::Default) if agreement.identical => Verdict::Passed,
        (Ok(agreement), Tier::Default) => Verdict::Failed {
            reason: format!(
                "{} of {} greedy tokens match",
                agreement.matched_tokens, agreement.total_tokens
            ),
        },
        (Ok(_), Tier::OptIn) => skipped("reported only for an opt-in format"),
        (Err(reason), _) => skipped(reason.clone()),
    };
    result.greedy = greedy.ok();
    result.gates.push(gate(
        "greedy_agreement",
        thresholds.tier == Tier::Default,
        greedy_verdict,
    ));

    // Logit error: the numbers are always reported; the gate needs declared limits.
    result.logit_error = logit_error(&reference.teacher_logits, &candidate.teacher_logits);
    let logit_verdict = match (
        result.logit_error,
        thresholds.max_logit_error,
        thresholds.mean_logit_error,
    ) {
        (_, None, _) | (_, _, None) => skipped("logit limits are not declared (A4, task 4.2)"),
        (None, _, _) => skipped("logit rows are missing or of another shape"),
        (Some(error), Some(max_limit), Some(mean_limit)) => {
            if error.max_abs > max_limit {
                Verdict::Failed {
                    reason: format!("max logit error {} above {max_limit}", error.max_abs),
                }
            } else if error.mean_abs > mean_limit {
                Verdict::Failed {
                    reason: format!("mean logit error {} above {mean_limit}", error.mean_abs),
                }
            } else {
                Verdict::Passed
            }
        }
    };
    result.gates.push(gate("logit_error", true, logit_verdict));

    // Pinned perplexity: the text and its targets must be the reference's.
    let perplexity_verdict = if reference.teacher_targets != candidate.teacher_targets {
        skipped("the candidate was run on another text")
    } else {
        match (
            pinned_mean_nll(&reference.teacher_logits, &reference.teacher_targets),
            pinned_mean_nll(&candidate.teacher_logits, &candidate.teacher_targets),
        ) {
            (Some(reference_nll), Some(candidate_nll)) => {
                let reference_ppl = reference_nll.exp();
                let candidate_ppl = candidate_nll.exp();
                let relative = (candidate_ppl - reference_ppl).abs() / reference_ppl;
                result.perplexity_reference = Some(reference_ppl);
                result.perplexity_candidate = Some(candidate_ppl);
                result.perplexity_relative = Some(relative);
                if relative.is_nan() || relative > thresholds.perplexity_relative {
                    Verdict::Failed {
                        reason: format!(
                            "relative perplexity change {relative} above {}",
                            thresholds.perplexity_relative
                        ),
                    }
                } else {
                    Verdict::Passed
                }
            }
            _ => skipped("teacher-forced rows are missing or of another shape"),
        }
    };
    result
        .gates
        .push(gate("perplexity", true, perplexity_verdict));

    // Speed: TPOT and TTFT against the baseline, from a hot-run campaign.
    let speed_verdict = match speed {
        None => skipped("no hot-run speed campaign on this profile (A3, task 4.1)"),
        Some(evidence) if evidence.runs < MIN_SPEED_RUNS => Verdict::Failed {
            reason: format!("{} hot runs, {MIN_SPEED_RUNS} required", evidence.runs),
        },
        Some(evidence) => {
            let regressions = [
                evidence.tpot_regression_p50,
                evidence.tpot_regression_p95,
                evidence.ttft_regression_p50,
                evidence.ttft_regression_p95,
            ];
            // Validated before the reduction: `f64::max` ignores a NaN, so a
            // missing or invalid measurement must be refused here, not reduced.
            if let Some(invalid) = regressions.iter().find(|value| !value.is_finite()) {
                Verdict::Failed {
                    reason: format!("a speed regression is not finite: {invalid}"),
                }
            } else {
                let worst = regressions.into_iter().fold(f64::NEG_INFINITY, f64::max);
                if worst > MAX_SPEED_REGRESSION {
                    Verdict::Failed {
                        reason: format!("worst regression {worst} above {MAX_SPEED_REGRESSION}"),
                    }
                } else {
                    Verdict::Passed
                }
            }
        }
    };
    result.gates.push(gate("speed", true, speed_verdict));

    result.verdict = verdict_from(&result.gates);
    result
}

/// Qualifies every candidate of one profile against the f32 reference.
/// Fails when `reference` is not the f32 pair, or when it did not resolve to f32.
pub fn qualify_profile(
    provider: &str,
    profile: &str,
    reference: &KvFormatMeasurement,
    candidates: &[KvFormatMeasurement],
    thresholds: &QualificationThresholds,
    speed: Option<&SpeedEvidence>,
) -> Result<QualificationReport, String> {
    if reference.requested_k != "f32"
        || reference.requested_v != "f32"
        || !reference.resolved_as_requested()
    {
        return Err("the reference must be the f32 pair, resolved as requested".into());
    }
    let formats = candidates
        .iter()
        .map(|candidate| qualify_format(reference, candidate, thresholds, speed))
        .collect();
    Ok(QualificationReport {
        provider: provider.into(),
        profile: profile.into(),
        tier: thresholds.tier,
        budget_bytes: reference.budget_bytes,
        reference_bytes_per_token: reference.bytes_per_token,
        reference_max_context_within_budget: reference.max_context_within_budget,
        formats,
    })
}

/// Whether the KV default may leave `f32`. `Disabled` is the default: the
/// effective default stays `f32` whatever the reports say (B1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvDefaultSelection {
    #[default]
    Disabled,
    OptIn,
}

impl KvDefaultSelection {
    /// Parses `disabled` or `opt_in`; an unknown value is an error.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim() {
            "disabled" => Ok(Self::Disabled),
            "opt_in" => Ok(Self::OptIn),
            other => Err(format!(
                "{KV_DEFAULT_SELECTION_ENV}='{other}' is not a KV default selection (disabled, opt_in)"
            )),
        }
    }

    /// From [`KV_DEFAULT_SELECTION_ENV`]: unset is [`Self::Disabled`], so the
    /// default stays `f32` unless the operator opts in.
    pub fn from_env() -> Result<Self, String> {
        match std::env::var(KV_DEFAULT_SELECTION_ENV) {
            Err(_) => Ok(Self::Disabled),
            Ok(value) => Self::parse(&value),
        }
    }
}

/// The candidates a default may take, in preference order (B1, B2). K and V
/// both take the same one. `q2_0` and `q4_0` are never here: `q4_0` V is a
/// later opt-in extension and `q4_0` K is never proposed as a default.
pub const DEFAULT_CANDIDATES: [&str; 2] = ["q8_0", "bf16"];

/// The default chosen for one Provider.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProviderKvDefault {
    pub provider: String,
    pub k: String,
    pub v: String,
    pub reason: String,
}

/// Chooses each Provider's KV default from its default-tier reports: the first
/// of [`DEFAULT_CANDIDATES`] that passes on every profile of that Provider,
/// else `f32`. With [`KvDefaultSelection::Disabled`] every Provider gets `f32`.
pub fn select_kv_default(
    selection: KvDefaultSelection,
    reports: &[QualificationReport],
) -> Vec<ProviderKvDefault> {
    let mut by_provider: BTreeMap<&str, Vec<&QualificationReport>> = BTreeMap::new();
    for report in reports {
        by_provider
            .entry(report.provider.as_str())
            .or_default()
            .push(report);
    }
    by_provider
        .into_iter()
        .map(|(provider, profiles)| {
            let (choice, reason) = match selection {
                KvDefaultSelection::Disabled => (
                    "f32",
                    "selection disabled: f32 stays the default until a campaign passes".to_owned(),
                ),
                KvDefaultSelection::OptIn => choose(&profiles),
            };
            ProviderKvDefault {
                provider: provider.into(),
                k: choice.into(),
                v: choice.into(),
                reason,
            }
        })
        .collect()
}

fn choose(profiles: &[&QualificationReport]) -> (&'static str, String) {
    for candidate in DEFAULT_CANDIDATES {
        let passes_everywhere = profiles.iter().all(|report| {
            report.tier == Tier::Default
                && report
                    .format(candidate, candidate)
                    .is_some_and(|format| format.verdict == Verdict::Passed)
        });
        if passes_everywhere {
            return (
                candidate,
                format!("{candidate} passes every profile of this provider at the default tier"),
            );
        }
    }
    (
        "f32",
        "no candidate passes every profile of this provider; f32 stays the default".to_owned(),
    )
}
