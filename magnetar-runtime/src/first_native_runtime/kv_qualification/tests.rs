//! Tests of the KV qualification bench. The pure parts (metrics, gates,
//! policy) run on synthetic measurements; the measurement itself runs on the
//! synthetic Qwen fixture over Reference CPU. Nothing here is a real checkpoint.

use super::super::production::*;
use super::super::session_steps::greedy_token_from_logits;
use super::super::tests::*;
use super::*;
use crate::qwen_model_component::first_native_architecture_metadata;
use crate::{FirstNativeModelConfig, FirstNativeRopeConfig};

/// The Qwen fixture's beginning-of-sequence token.
const BOS_TOKEN: TokenId = 257;

fn loaded_over(
    (fixture, payload_source): (E2eFixture, ProductionIntegrationPayloadSource),
) -> ProductionLoadedModel {
    let component_trust = ComponentTrustStore::default()
        .trust_digest(&ComponentDigest::sha256(QWEN_REAL_COMPONENT_BYTES).value);
    let digest = register_inference_component_artifact(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        &component_trust,
    )
    .expect("registration succeeds")
    .digest;
    ProductionLoadedModel::load_with_component(
        fixture.clone(),
        &payload_source,
        ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        Arc::new(ReferenceCpuProvider::new()),
        Some(digest),
    )
    .expect("production loading succeeds")
}

/// Head width 32 (every block precision admits it). Two layers, two KV heads:
/// 2 x 2 x 32 values per token and role.
fn wide_model() -> ProductionLoadedModel {
    let architecture = first_native_architecture_metadata(64, 2, 2, 2, 32, 64, 258, 32);
    let mut config = FirstNativeModelConfig::new(architecture, FirstNativeRopeConfig::standard(32));
    config.hidden_activation = Some("silu".into());
    loaded_over(production_shaped_fixture(config))
}

fn canonical_model() -> ProductionLoadedModel {
    loaded_over(production_shaped_canonical_fixture())
}

const TEXT: &str = "the quick brown fox";
const BUDGET: u64 = 1 << 20;

fn precisions(k: KvStorePrecision, v: KvStorePrecision) -> KvPrecisions {
    KvPrecisions {
        k,
        v,
        exact_rows: 0,
    }
}

fn measure_pair(
    model: &mut ProductionLoadedModel,
    pair: KvPrecisions,
    text: &[TokenId],
    prompts: &[Vec<TokenId>],
    greedy: usize,
) -> KvFormatMeasurement {
    measure_kv_format(model, pair, text, prompts, greedy, BUDGET).expect("measurement succeeds")
}

#[test]
fn f32_measurement_matches_the_generation_loop_and_the_formula_bytes() {
    let mut model = wide_model();
    let text = encode_text(&mut model, TEXT).expect("text encodes");
    let prompt = encode_text(&mut model, "abababab").expect("prompt encodes");
    let reference = measure_pair(
        &mut model,
        precisions(KvStorePrecision::F32, KvStorePrecision::F32),
        &text,
        std::slice::from_ref(&prompt),
        6,
    );

    // The greedy run is the generation loop's tokens for the same prompt.
    let looped = model
        .generate(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(prompt.clone()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(6),
                max_generation_millis: None,
            },
            None,
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids;
    assert_eq!(reference.greedy[0].tokens, looped);

    // K and V, 2 layers x 2 heads x 32 values, 4 bytes each.
    assert_eq!(reference.resolved_k, "f32");
    assert_eq!(reference.bytes_per_token, 2 * 2 * 2 * 32 * 4);
    assert_eq!(reference.max_context_within_budget, Some(BUDGET / 1024));
    assert_eq!(reference.teacher_targets, text[1..].to_vec());
    assert_eq!(reference.teacher_logits.len(), text.len() - 1);
}

#[test]
fn a_candidate_is_its_own_reference_with_zero_error() {
    let mut model = wide_model();
    let text = encode_text(&mut model, TEXT).expect("text encodes");
    let prompt = encode_text(&mut model, "abababab").expect("prompt encodes");
    let pair = precisions(KvStorePrecision::F32, KvStorePrecision::F32);
    let first = measure_pair(&mut model, pair, &text, std::slice::from_ref(&prompt), 8);
    let second = measure_pair(&mut model, pair, &text, std::slice::from_ref(&prompt), 8);
    assert_eq!(first, second, "a repeated f32 run is bit-identical");
    let report = qualify_profile(
        "reference-cpu",
        "fixture",
        &first,
        std::slice::from_ref(&second),
        &QualificationThresholds::for_tier(Tier::Default),
        None,
    )
    .expect("reference is f32");
    let format = &report.formats[0];
    assert_eq!(format.logit_error.map(|error| error.max_abs), Some(0.0));
    // Eight greedy tokens cannot qualify a default (128 are required), so the
    // greedy gate is skipped rather than passed on a short run.
    assert!(format.greedy.is_none());
    let greedy = format
        .gates
        .iter()
        .find(|gate| gate.name == "greedy_agreement");
    assert!(matches!(
        greedy.map(|gate| &gate.verdict),
        Some(Verdict::Skipped { .. })
    ));
    // The speed campaign and the undeclared logit limits keep it from passing.
    assert!(matches!(format.verdict, Verdict::Skipped { .. }));
}

#[test]
fn q8_0_is_measured_at_its_block_size_and_is_not_identical_to_f32() {
    let mut model = wide_model();
    let text = encode_text(&mut model, TEXT).expect("text encodes");
    let prompt = encode_text(&mut model, "abababab").expect("prompt encodes");
    let reference = measure_pair(
        &mut model,
        precisions(KvStorePrecision::F32, KvStorePrecision::F32),
        &text,
        std::slice::from_ref(&prompt),
        8,
    );
    let candidate = measure_pair(
        &mut model,
        precisions(KvStorePrecision::Q8_0, KvStorePrecision::Q8_0),
        &text,
        std::slice::from_ref(&prompt),
        8,
    );
    assert!(
        candidate.resolved_as_requested(),
        "q8_0 is admitted at width 32"
    );
    // 34 bytes per 32 values, per role and layer: 2 layers x 2 roles x 68.
    assert_eq!(candidate.bytes_per_token, 2 * 2 * 68);
    let error =
        logit_error(&reference.teacher_logits, &candidate.teacher_logits).expect("same shape");
    assert!(error.max_abs.is_finite());
    assert!(error.max_abs > 0.0, "q8_0 rounds, so its logits differ");
}

#[test]
fn a_precision_the_stores_do_not_admit_is_reported_and_skipped() {
    // The canonical fixture's head width is not a whole number of 32-value
    // blocks, so q8_0 resolves to f32 with a recorded fallback.
    let mut model = canonical_model();
    let text = encode_text(&mut model, TEXT).expect("text encodes");
    let prompt = encode_text(&mut model, "abababab").expect("prompt encodes");
    let reference = measure_pair(
        &mut model,
        precisions(KvStorePrecision::F32, KvStorePrecision::F32),
        &text,
        std::slice::from_ref(&prompt),
        8,
    );
    let candidate = measure_pair(
        &mut model,
        precisions(KvStorePrecision::Q8_0, KvStorePrecision::Q8_0),
        &text,
        std::slice::from_ref(&prompt),
        8,
    );
    assert!(
        !candidate.resolved_as_requested(),
        "q8_0 must fall back here"
    );
    let format = qualify_format(
        &reference,
        &candidate,
        &QualificationThresholds::for_tier(Tier::Default).with_logit_limits(1.0, 1.0),
        Some(&passing_speed()),
    );
    assert!(!format.measured);
    assert!(matches!(format.verdict, Verdict::Skipped { .. }));
}

#[test]
fn bf16_measures_on_the_canonical_fixture() {
    let mut model = canonical_model();
    let text = encode_text(&mut model, TEXT).expect("text encodes");
    let prompt = encode_text(&mut model, "abababab").expect("prompt encodes");
    let candidate = measure_pair(
        &mut model,
        precisions(KvStorePrecision::Bf16, KvStorePrecision::Bf16),
        &text,
        std::slice::from_ref(&prompt),
        4,
    );
    assert!(candidate.resolved_as_requested());
    assert_eq!(candidate.resolved_v, "bf16");
    assert_eq!(candidate.greedy[0].tokens.len(), 4);
}

fn passing_speed() -> SpeedEvidence {
    SpeedEvidence {
        runs: MIN_SPEED_RUNS,
        tpot_regression_p50: 0.0,
        tpot_regression_p95: 0.01,
        ttft_regression_p50: -0.1,
        ttft_regression_p95: 0.0,
    }
}

// ---------- Pure metrics ----------

fn run(prompt: usize, tokens: &[TokenId]) -> GreedyRun {
    GreedyRun {
        prompt,
        tokens: tokens.to_vec(),
    }
}

#[test]
fn logit_error_is_max_and_mean_absolute_difference() {
    let error = logit_error(&[vec![1.0, 2.0]], &[vec![1.0, 4.0]]).expect("same shape");
    assert_eq!(error.max_abs, 2.0);
    assert_eq!(error.mean_abs, 1.0);
    assert!(logit_error(&[vec![1.0]], &[vec![1.0, 2.0]]).is_none());
    let nan = logit_error(&[vec![1.0]], &[vec![f32::NAN]]).expect("shape");
    assert!(
        nan.max_abs.is_infinite(),
        "a NaN never reads as a small error"
    );
}

#[test]
fn pinned_nll_of_uniform_logits_is_log_of_vocabulary() {
    let nll = pinned_mean_nll(&[vec![0.0; 4], vec![3.0; 4]], &[1, 2]).expect("valid");
    assert!((nll - 4f64.ln()).abs() < 1e-9);
    let broken = pinned_mean_nll(&[vec![f32::INFINITY, 0.0]], &[0]).expect("valid");
    assert!(broken.is_infinite(), "non-finite logits never pass");
    assert!(
        pinned_mean_nll(&[vec![0.0; 2]], &[5]).is_none(),
        "target outside vocabulary"
    );
}

#[test]
fn greedy_agreement_counts_and_refuses_short_or_missing_runs() {
    let reference = [run(0, &[1, 2, 3, 4])];
    let same = greedy_agreement(&reference, &[run(0, &[1, 2, 3, 4])], 4).expect("readable");
    assert!(same.identical);
    let differ = greedy_agreement(&reference, &[run(0, &[1, 9, 3, 9])], 4).expect("readable");
    assert!(!differ.identical);
    assert_eq!(differ.matched_tokens, 2);
    assert!(greedy_agreement(&reference, &[run(0, &[1, 2])], 4).is_err());
    assert!(greedy_agreement(&reference, &[run(1, &[1, 2, 3, 4])], 4).is_err());
    assert!(greedy_agreement(&[], &[], 4).is_err());
}

// ---------- Gates on synthetic measurements ----------

fn synthetic(k: &str, v: &str, greedy: &[GreedyRun], logits: Vec<Vec<f32>>) -> KvFormatMeasurement {
    KvFormatMeasurement {
        requested_k: k.into(),
        requested_v: v.into(),
        resolved_k: k.into(),
        resolved_v: v.into(),
        bytes_per_token: 100,
        budget_bytes: 1000,
        max_context_within_budget: Some(10),
        teacher_targets: vec![0, 1],
        teacher_logits: logits,
        greedy_tokens: 128,
        greedy: greedy.to_vec(),
    }
}

fn full_greedy(prompt: usize) -> GreedyRun {
    GreedyRun {
        prompt,
        tokens: vec![7; DEFAULT_GREEDY_TOKENS],
    }
}

fn reference_measurement() -> KvFormatMeasurement {
    let logits = vec![vec![2.0, 0.0, 0.0], vec![0.0, 2.0, 0.0]];
    synthetic("f32", "f32", &[full_greedy(0)], logits)
}

#[test]
fn undeclared_logit_limits_skip_the_logit_gate_and_nothing_passes() {
    let reference = reference_measurement();
    let candidate = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        reference.teacher_logits.clone(),
    );
    let format = qualify_format(
        &reference,
        &candidate,
        &QualificationThresholds::for_tier(Tier::Default),
        Some(&passing_speed()),
    );
    let logit = format
        .gates
        .iter()
        .find(|gate| gate.name == "logit_error")
        .expect("gate");
    assert!(matches!(logit.verdict, Verdict::Skipped { .. }));
    assert!(
        matches!(format.verdict, Verdict::Skipped { .. }),
        "{:?}",
        format.verdict
    );
}

#[test]
fn a_qualified_default_passes_only_when_every_gate_passes() {
    let reference = reference_measurement();
    let candidate = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        reference.teacher_logits.clone(),
    );
    let thresholds = QualificationThresholds::for_tier(Tier::Default).with_logit_limits(0.1, 0.1);
    let format = qualify_format(&reference, &candidate, &thresholds, Some(&passing_speed()));
    assert_eq!(format.verdict, Verdict::Passed, "{format:?}");
}

#[test]
fn one_differing_greedy_token_fails_a_default() {
    let reference = reference_measurement();
    let mut changed = full_greedy(0);
    changed.tokens[127] = 8;
    let candidate = synthetic("q8_0", "q8_0", &[changed], reference.teacher_logits.clone());
    let thresholds = QualificationThresholds::for_tier(Tier::Default).with_logit_limits(0.1, 0.1);
    let format = qualify_format(&reference, &candidate, &thresholds, Some(&passing_speed()));
    assert!(
        matches!(format.verdict, Verdict::Failed { .. }),
        "{:?}",
        format.verdict
    );
}

#[test]
fn a_perplexity_change_between_the_two_bounds_fails_a_default_and_passes_an_opt_in() {
    let reference = reference_measurement();
    // Raising one target logit from 2.0 to 2.094 lowers that row's negative
    // log-likelihood by about 0.213 * 0.094, so the mean perplexity moves by
    // about 1.0 %: above the 0.5 % default bound, below the 2 % opt-in bound.
    let shifted = vec![vec![2.094, 0.0, 0.0], vec![0.0, 2.0, 0.0]];
    let candidate = synthetic("q8_0", "q8_0", &[full_greedy(0)], shifted);
    let limits = |tier| QualificationThresholds::for_tier(tier).with_logit_limits(10.0, 10.0);
    let perplexity = |format: &FormatQualification| {
        format
            .gates
            .iter()
            .find(|gate| gate.name == "perplexity")
            .map(|gate| gate.verdict.clone())
    };
    let default = qualify_format(
        &reference,
        &candidate,
        &limits(Tier::Default),
        Some(&passing_speed()),
    );
    assert!(
        matches!(perplexity(&default), Some(Verdict::Failed { .. })),
        "{:?}",
        default.gates
    );
    let relative = default.perplexity_relative.expect("computed");
    assert!(
        relative > DEFAULT_PERPLEXITY_BOUND && relative < OPT_IN_PERPLEXITY_BOUND,
        "{relative}"
    );
    let opt_in = qualify_format(
        &reference,
        &candidate,
        &limits(Tier::OptIn),
        Some(&passing_speed()),
    );
    assert_eq!(
        perplexity(&opt_in),
        Some(Verdict::Passed),
        "{:?}",
        opt_in.gates
    );
}

#[test]
fn an_opt_in_format_reports_greedy_without_gating_on_it() {
    let reference = reference_measurement();
    let mut changed = full_greedy(0);
    changed.tokens[0] = 8;
    let candidate = synthetic("q4_0", "q4_0", &[changed], reference.teacher_logits.clone());
    let thresholds = QualificationThresholds::for_tier(Tier::OptIn).with_logit_limits(0.1, 0.1);
    let format = qualify_format(&reference, &candidate, &thresholds, Some(&passing_speed()));
    let greedy = format
        .gates
        .iter()
        .find(|gate| gate.name == "greedy_agreement")
        .expect("gate");
    assert!(!greedy.gating);
    assert_eq!(format.verdict, Verdict::Passed, "{format:?}");
}

#[test]
fn a_speed_campaign_with_too_few_runs_or_a_regression_fails() {
    let reference = reference_measurement();
    let candidate = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        reference.teacher_logits.clone(),
    );
    let thresholds = QualificationThresholds::for_tier(Tier::Default).with_logit_limits(0.1, 0.1);
    let few = SpeedEvidence {
        runs: 4,
        ..passing_speed()
    };
    let slow = SpeedEvidence {
        ttft_regression_p95: 0.06,
        ..passing_speed()
    };
    for speed in [few, slow] {
        let format = qualify_format(&reference, &candidate, &thresholds, Some(&speed));
        assert!(
            matches!(format.verdict, Verdict::Failed { .. }),
            "{speed:?}"
        );
    }
}

#[test]
fn a_candidate_resolved_to_another_format_is_not_measured() {
    let reference = reference_measurement();
    let mut candidate = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        reference.teacher_logits.clone(),
    );
    candidate.resolved_k = "f32".into();
    let thresholds = QualificationThresholds::for_tier(Tier::Default).with_logit_limits(1.0, 1.0);
    let format = qualify_format(&reference, &candidate, &thresholds, Some(&passing_speed()));
    assert!(!format.measured);
    assert!(format.gates.is_empty());
    assert!(matches!(format.verdict, Verdict::Skipped { .. }));
}

// ---------- Default policy ----------

fn passing_format(k: &str, v: &str) -> FormatQualification {
    FormatQualification {
        k: k.into(),
        v: v.into(),
        tier: Tier::Default,
        measured: true,
        bytes_per_token: 0,
        max_context_within_budget: None,
        logit_error: None,
        perplexity_reference: None,
        perplexity_candidate: None,
        perplexity_relative: None,
        greedy: None,
        gates: Vec::new(),
        verdict: Verdict::Passed,
    }
}

fn failing_format(k: &str, v: &str) -> FormatQualification {
    FormatQualification {
        verdict: Verdict::Failed {
            reason: "test".into(),
        },
        ..passing_format(k, v)
    }
}

fn profile_report(profile: &str, formats: Vec<FormatQualification>) -> QualificationReport {
    QualificationReport {
        provider: "cuda".into(),
        profile: profile.into(),
        tier: Tier::Default,
        budget_bytes: 0,
        reference_bytes_per_token: 0,
        reference_max_context_within_budget: None,
        formats,
    }
}

#[test]
fn the_default_stays_f32_unless_the_selection_is_opted_in() {
    let reports = [profile_report("a", vec![passing_format("q8_0", "q8_0")])];
    let chosen = select_kv_default(KvDefaultSelection::Disabled, &reports);
    assert_eq!(chosen[0].k, "f32");
    assert_eq!(chosen[0].v, "f32");
    assert_eq!(KvDefaultSelection::default(), KvDefaultSelection::Disabled);
}

#[test]
fn q8_0_is_promoted_then_bf16_then_f32_per_provider_on_every_profile() {
    let all_q8 = [
        profile_report("a", vec![passing_format("q8_0", "q8_0")]),
        profile_report("b", vec![passing_format("q8_0", "q8_0")]),
    ];
    let q8 = select_kv_default(KvDefaultSelection::OptIn, &all_q8);
    assert_eq!((q8[0].k.as_str(), q8[0].v.as_str()), ("q8_0", "q8_0"));

    // One profile fails q8_0: bf16 is the fallback when it passes everywhere.
    let q8_fails_on_b = [
        profile_report(
            "a",
            vec![
                passing_format("q8_0", "q8_0"),
                passing_format("bf16", "bf16"),
            ],
        ),
        profile_report(
            "b",
            vec![
                failing_format("q8_0", "q8_0"),
                passing_format("bf16", "bf16"),
            ],
        ),
    ];
    let fallback = select_kv_default(KvDefaultSelection::OptIn, &q8_fails_on_b);
    assert_eq!(fallback[0].k, "bf16");

    let nothing = [profile_report("a", vec![failing_format("q8_0", "q8_0")])];
    assert_eq!(
        select_kv_default(KvDefaultSelection::OptIn, &nothing)[0].k,
        "f32"
    );
}

#[test]
fn q2_0_and_q4_0_are_never_promoted_even_when_they_pass() {
    let reports = [profile_report(
        "a",
        vec![
            passing_format("q2_0", "q2_0"),
            passing_format("q4_0", "q4_0"),
            passing_format("q4_0", "q8_0"),
            failing_format("q8_0", "q8_0"),
            failing_format("bf16", "bf16"),
        ],
    )];
    let chosen = select_kv_default(KvDefaultSelection::OptIn, &reports);
    assert_eq!(chosen[0].k, "f32", "{:?}", chosen[0].reason);
    assert!(!DEFAULT_CANDIDATES.contains(&"q2_0"));
    assert!(!DEFAULT_CANDIDATES.contains(&"q4_0"));
}

#[test]
fn report_serializes_skipped_and_failed_verdicts_with_their_reason() {
    let report = profile_report("a", vec![failing_format("q8_0", "q8_0")]);
    let json = report.to_json().expect("serializes");
    assert!(json.contains("\"status\": \"failed\""));
    let value: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(value["formats"][0]["k"], "q8_0");
}

/// The generation loop's tokens for `prompt`, under the production request.
fn loop_tokens(
    model: &mut ProductionLoadedModel,
    prompt: &[TokenId],
    tokens: usize,
) -> Vec<TokenId> {
    model
        .generate(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(prompt.to_vec()),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(tokens),
                max_generation_millis: None,
            },
            None,
        )
        .expect("generation loop succeeds")
        .result
        .output
        .generated_token_ids
}

/// The raw argmax of every step's logits, the choice the bench made before it
/// went through the generation loop's selection.
fn raw_argmax_tokens(
    model: &mut ProductionLoadedModel,
    prompt: &[TokenId],
    tokens: usize,
) -> Vec<TokenId> {
    let mut session = model
        .begin_step_session(PromptInput::TokenIds(prompt.to_vec()), tokens)
        .expect("session begins");
    let mut logits = model.step_prefill(&mut session).expect("prefill");
    let mut chosen = Vec::new();
    for step in 0..tokens {
        let token = greedy_token_from_logits(&logits).expect("a logits row");
        chosen.push(token);
        model.step_commit(&mut session, token).expect("commit");
        if step + 1 < tokens {
            logits = model.step_decode(&mut session).expect("decode");
        }
    }
    model.step_finish(&mut session).expect("finish");
    chosen
}

#[test]
fn greedy_bench_follows_the_generation_loop_when_a_special_token_leads() {
    // On the Qwen fixture the raw argmax of these prompts at a later step is
    // the BOS token (257), which the loop never selects after the first step.
    let mut model = wide_model();
    for prompt in [vec![1, 23], vec![3, 10], vec![4, 15]] {
        let expected = loop_tokens(&mut model, &prompt, 8);
        let raw = raw_argmax_tokens(&mut model, &prompt, 8);
        assert_ne!(
            raw, expected,
            "the raw argmax must lead to a special token: {prompt:?}"
        );
        assert!(
            !expected.contains(&BOS_TOKEN),
            "the loop never selects BOS after the first step: {expected:?}"
        );
        let bench = greedy_run(&mut model, &prompt, 8).expect("bench run");
        assert_eq!(
            bench, expected,
            "the bench must follow the loop for {prompt:?}"
        );
    }
}

#[test]
fn a_speed_regression_that_is_not_finite_never_passes() {
    let reference = reference_measurement();
    let candidate = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        reference.teacher_logits.clone(),
    );
    let thresholds = QualificationThresholds::for_tier(Tier::Default).with_logit_limits(0.1, 0.1);
    let invalid = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let mut cases = Vec::new();
    for value in invalid {
        // One invalid field among valid ones, at each of the four positions.
        cases.push(SpeedEvidence {
            tpot_regression_p50: value,
            ..passing_speed()
        });
        cases.push(SpeedEvidence {
            tpot_regression_p95: value,
            ..passing_speed()
        });
        cases.push(SpeedEvidence {
            ttft_regression_p50: value,
            ..passing_speed()
        });
        cases.push(SpeedEvidence {
            ttft_regression_p95: value,
            ..passing_speed()
        });
    }
    cases.push(SpeedEvidence {
        tpot_regression_p50: f64::NAN,
        tpot_regression_p95: f64::NAN,
        ttft_regression_p50: f64::NAN,
        ttft_regression_p95: f64::NAN,
        ..passing_speed()
    });
    for speed in cases {
        let format = qualify_format(&reference, &candidate, &thresholds, Some(&speed));
        assert!(
            matches!(format.verdict, Verdict::Failed { .. }),
            "{speed:?} must fail, got {:?}",
            format.verdict
        );
    }
}

#[test]
fn finite_speed_regressions_are_gated_by_value_alone() {
    let reference = reference_measurement();
    let candidate = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        reference.teacher_logits.clone(),
    );
    let thresholds = QualificationThresholds::for_tier(Tier::Default).with_logit_limits(0.1, 0.1);
    // Gains, and a regression exactly at the bound, pass.
    let gain = SpeedEvidence {
        runs: MIN_SPEED_RUNS,
        tpot_regression_p50: -0.3,
        tpot_regression_p95: -0.2,
        ttft_regression_p50: -0.1,
        ttft_regression_p95: -0.05,
    };
    let at_bound = SpeedEvidence {
        tpot_regression_p95: MAX_SPEED_REGRESSION,
        ..passing_speed()
    };
    for speed in [gain, at_bound] {
        let format = qualify_format(&reference, &candidate, &thresholds, Some(&speed));
        assert_eq!(format.verdict, Verdict::Passed, "{speed:?}");
    }
}

// ---------- Logit limits (A4, task 4.2) ----------

const ALL_PRECISIONS: [KvStorePrecision; 7] = KvStorePrecision::ALL;

#[test]
fn every_precision_declares_a_logit_limit_and_f32_is_its_own_zero_reference() {
    for precision in ALL_PRECISIONS {
        let limit = logit_limit(precision);
        assert!(
            limit.max_abs.is_finite() && limit.mean_abs.is_finite(),
            "{precision:?}"
        );
        assert!(limit.mean_abs <= limit.max_abs, "{precision:?}");
        assert_eq!(
            limit.max_abs == 0.0,
            precision == KvStorePrecision::F32,
            "{precision:?}"
        );
    }
    assert_eq!(
        logit_limit(KvStorePrecision::F32),
        LogitLimit {
            max_abs: 0.0,
            mean_abs: 0.0
        }
    );
}

#[test]
fn a_mixed_pair_is_held_to_its_coarser_role() {
    let pair = logit_limit_for_pair(KvStorePrecision::Q8_0, KvStorePrecision::Q4_0);
    assert_eq!(pair, logit_limit(KvStorePrecision::Q4_0));
    let same = logit_limit_for_pair(KvStorePrecision::Bf16, KvStorePrecision::Bf16);
    assert_eq!(same, logit_limit(KvStorePrecision::Bf16));
}

#[test]
fn a_declared_logit_limit_turns_the_gate_into_passed_or_failed() {
    let reference = reference_measurement();
    let thresholds = QualificationThresholds::for_pair(
        Tier::OptIn,
        KvStorePrecision::Bf16,
        KvStorePrecision::Bf16,
    );
    let logit_verdict = |shift: f32| {
        let mut logits = reference.teacher_logits.clone();
        logits[0][0] += shift;
        let candidate = synthetic("bf16", "bf16", &[full_greedy(0)], logits);
        qualify_format(&reference, &candidate, &thresholds, None)
            .gates
            .into_iter()
            .find(|gate| gate.name == "logit_error")
            .expect("gate")
            .verdict
    };
    // One entry of six moves by 0.05: max 0.05 and mean 0.008, inside bf16.
    assert_eq!(logit_verdict(0.05), Verdict::Passed);
    // A shift of 1.0 is above the bf16 max limit of 0.18.
    assert!(
        matches!(logit_verdict(1.0), Verdict::Failed { .. }),
        "{:?}",
        logit_verdict(1.0)
    );
}

#[test]
fn a_missing_logit_row_keeps_the_gate_skipped_even_with_limits_declared() {
    let reference = reference_measurement();
    let thresholds = QualificationThresholds::for_pair(
        Tier::Default,
        KvStorePrecision::Q8_0,
        KvStorePrecision::Q8_0,
    );
    let short = synthetic(
        "q8_0",
        "q8_0",
        &[full_greedy(0)],
        vec![reference.teacher_logits[0].clone()],
    );
    let format = qualify_format(&reference, &short, &thresholds, Some(&passing_speed()));
    let logit = format
        .gates
        .iter()
        .find(|gate| gate.name == "logit_error")
        .expect("gate");
    assert!(matches!(logit.verdict, Verdict::Skipped { .. }));
    assert!(matches!(format.verdict, Verdict::Skipped { .. }));
}

/// The measured fixture errors, per precision, against the declared limits.
/// This is the qualification check that would fail if a codec or a store
/// drifted: every precision on two fixed texts stays inside its limit.
#[test]
fn fixture_logit_errors_stay_inside_their_declared_limits() {
    let mut model = wide_model();
    let prompt = encode_text(&mut model, "abababab").expect("prompt encodes");
    for source in [TEXT, "sphinx of black quartz"] {
        let text = encode_text(&mut model, source).expect("text encodes");
        let reference = measure_pair(
            &mut model,
            precisions(KvStorePrecision::F32, KvStorePrecision::F32),
            &text,
            std::slice::from_ref(&prompt),
            8,
        );
        for precision in ALL_PRECISIONS {
            let candidate = measure_pair(
                &mut model,
                precisions(precision, precision),
                &text,
                std::slice::from_ref(&prompt),
                8,
            );
            let thresholds = QualificationThresholds::for_pair(Tier::OptIn, precision, precision);
            let format = qualify_format(&reference, &candidate, &thresholds, None);
            assert!(format.measured, "{precision:?} resolved as requested");
            let logit = format
                .gates
                .iter()
                .find(|gate| gate.name == "logit_error")
                .expect("gate");
            assert_eq!(
                logit.verdict,
                Verdict::Passed,
                "{precision:?} on {source:?}: {:?}",
                format.logit_error
            );
        }
    }
}

// ---------- Selection option (B1) ----------

#[test]
fn the_selection_option_parses_only_disabled_and_opt_in() {
    assert_eq!(
        KvDefaultSelection::parse("disabled"),
        Ok(KvDefaultSelection::Disabled)
    );
    assert_eq!(
        KvDefaultSelection::parse(" opt_in "),
        Ok(KvDefaultSelection::OptIn)
    );
    assert!(KvDefaultSelection::parse("on").is_err());
    assert!(KvDefaultSelection::parse("q8_0").is_err());
    if std::env::var(KV_DEFAULT_SELECTION_ENV).is_err() {
        assert_eq!(
            KvDefaultSelection::from_env(),
            Ok(KvDefaultSelection::Disabled),
            "unset means disabled"
        );
    }
}
