use super::*;

const TEXT: &[u8] = b"a fixed text";
const TEXT_SHA256: &str = "be4354e1d9bb63252391f46291c64ef28148d25913b7be274ec9586a5806b32f";

fn dataset(revision: &str) -> QualityDataset {
    QualityDataset {
        name: "corpus".into(),
        revision: revision.into(),
        sha256: TEXT_SHA256.into(),
    }
}

/// Two texts whose two forced steps give the target `logit` against 0, and
/// whose 128 greedy tokens start with `greedy`.
fn measurement(path: &str, greedy: &[u32], logit: f32) -> QualityMeasurement {
    let mut greedy = greedy.to_vec();
    greedy.resize(COMPARED_NEW_TOKENS, 5);
    let forced = vec![vec![0.0, logit]; 2];
    QualityMeasurement {
        path: path.into(),
        provider: "cuda".into(),
        evidence_class: EvidenceClass::RealCheckpoint,
        checkpoint: CheckpointIdentity {
            name: "model".into(),
            revision: Some("r1".into()),
            weights_digest: Some("w".into()),
            digest_verified: true,
        },
        dataset: dataset("v1"),
        texts: (0..2)
            .map(|text| TextQuality::new(&[text, 7], &[1, 1], greedy.clone(), &forced))
            .collect(),
    }
}

fn differences(a: f32, b: f32) -> LogitDifferences {
    let mut differences = LogitDifferences::default();
    for _ in 0..4 {
        differences.observe(&[0.0, a], &[0.0, b]);
    }
    differences
}

fn judge(
    candidate: &QualityMeasurement,
    logit: f32,
    profile: &QualityProfile,
) -> QualityComparison {
    let baseline = measurement("kv f32", &[1, 2, 3], 0.0);
    compare_quality(&baseline, candidate, differences(0.0, logit), profile)
}

fn default_path() -> QualityProfile {
    QualityProfile::default_path("kv f32", dataset("v1"), 2)
}

fn opt_in_path() -> QualityProfile {
    QualityProfile::opt_in_path("kv f32", dataset("v1"), 2)
}

#[test]
fn a_dataset_is_bound_to_its_bytes() {
    let verified = QualityDataset::verified("corpus", "v1", TEXT_SHA256, TEXT).unwrap();
    assert_eq!(verified, dataset("v1"));
    let error = QualityDataset::verified("corpus", "v1", TEXT_SHA256, b"another").unwrap_err();
    assert!(error.contains(TEXT_SHA256), "{error}");
}

#[test]
fn the_loss_is_the_negative_log_probability() {
    // Two equal logits: each token has half the probability.
    assert!((loss_on(&[3.0, 3.0], 1) - 2.0_f64.ln()).abs() < 1e-12);
    assert!((loss_on(&[1.0e4, 0.0], 1) - 1.0e4).abs() < 1e-6);
    assert!(!loss_on(&[f32::NAN, 0.0], 1).is_finite());
    assert!(!loss_on(&[0.0], 1).is_finite());
}

#[test]
fn a_lower_precision_path_is_compared_with_its_baseline_and_dataset() {
    let candidate = measurement("kv bf16", &[1, 2, 3], 0.001);
    let comparison = judge(&candidate, 0.001, &default_path());
    assert!(comparison.passed(), "{:?}", comparison.failures);
    assert_eq!(comparison.selected_path(), "kv bf16");
    assert!(comparison.qualifies_production());
    assert!((comparison.baseline_perplexity - 2.0).abs() < 1e-9);
    // The target's probability rises by about 0.05 %.
    let change = comparison.relative_perplexity_change;
    assert!((-6e-4..-4e-4).contains(&change), "{change}");
    assert_eq!(comparison.logits.max_abs, 0.001);
    assert_eq!(comparison.logits.compared, 8);
    assert!((comparison.logits.mean_abs() - 0.0005).abs() < 1e-9);
    // The evidence names both paths, the dataset's revision and the checkpoint.
    let json = serde_json::to_value(&comparison).unwrap();
    assert_eq!(json["profile"]["dataset"]["revision"], "v1");
    assert_eq!(json["candidate"]["checkpoint"]["weights_digest"], "w");
    let read: QualityComparison = serde_json::from_value(json).unwrap();
    assert_eq!(read, comparison);
}

#[test]
fn identical_tokens_do_not_hide_a_breached_quality_threshold() {
    // The same text for 128 tokens, and a perplexity 1 % away: not a default.
    let candidate = measurement("kv q8_0", &[1, 2, 3], -0.02);
    let comparison = judge(&candidate, -0.02, &default_path());
    assert!(comparison.divergences.is_empty());
    assert_eq!(comparison.failures.len(), 1, "{:?}", comparison.failures);
    assert!(comparison.failures[0].contains("perplexity changes by +1.0"));
    assert_eq!(comparison.selected_path(), "kv f32");
    assert!(!comparison.qualifies_production());
    // An option may; 4 % away is neither.
    assert_eq!(
        judge(&candidate, -0.02, &opt_in_path()).selected_path(),
        "kv q8_0"
    );
    let worse = measurement("kv q4_0", &[1, 2, 3], -0.08);
    assert_eq!(
        judge(&worse, -0.08, &opt_in_path()).selected_path(),
        "kv f32"
    );
    // A perplexity that drops as far is as suspect as one that rises.
    let lower = measurement("kv q8_0", &[1, 2, 3], 0.02);
    assert!(!judge(&lower, 0.02, &default_path()).passed());
}

#[test]
fn other_tokens_fail_a_default_and_are_reported_for_an_option() {
    let candidate = measurement("kv q8_0", &[1, 9, 3], 0.0);
    let expected = [0, 1].map(|text| TokenDivergence {
        text,
        agreeing_tokens: 1,
    });
    let default = judge(&candidate, 0.0, &default_path());
    assert_eq!(default.divergences, expected);
    assert_eq!(default.selected_path(), "kv f32");
    let option = judge(&candidate, 0.0, &opt_in_path());
    assert_eq!(option.divergences, expected);
    assert_eq!(option.selected_path(), "kv q8_0");
}

#[test]
fn a_declared_logit_limit_gates() {
    let candidate = measurement("kv bf16", &[1, 2, 3], 0.001);
    let limited = |limit| QualityProfile {
        max_abs_logit_difference: Some(limit),
        ..default_path()
    };
    assert!(judge(&candidate, 0.001, &limited(0.001)).passed());
    assert!(!judge(&candidate, 0.001, &limited(0.0005)).passed());
}

#[test]
fn missing_or_foreign_evidence_never_passes() {
    let good = measurement("kv bf16", &[1, 2, 3], 0.0);
    let failing = |change: &dyn Fn(&mut QualityMeasurement)| {
        let mut candidate = good.clone();
        change(&mut candidate);
        let comparison = judge(&candidate, 0.0, &default_path());
        assert_eq!(comparison.selected_path(), "kv f32");
        assert!(!comparison.passed());
        comparison.failures.join("; ")
    };
    assert!(failing(&|c| c.dataset = dataset("v2")).contains("corpus v2"));
    assert!(failing(&|c| c.checkpoint.weights_digest = None).contains("checkpoint digest"));
    assert!(failing(&|c| c.texts.truncate(1)).contains("1 texts of the 2"));
    assert!(failing(&|c| c.texts[1].greedy_token_ids.truncate(127)).contains("generated 127"));
    assert!(failing(&|c| c.texts[1].input_sha256.clear()).contains("text 1"));
    assert!(failing(&|c| c.texts[0].scored_tokens = 1).contains("text 0"));
    assert!(failing(&|c| c.texts[0].loss_sum = f64::NAN).contains("not finite"));

    let baseline = measurement("kv f32", &[1, 2, 3], 0.0);
    let with = |logits| compare_quality(&baseline, &good, logits, &default_path());
    assert!(!with(LogitDifferences::default()).passed());
    assert!(!with(differences(0.0, f32::NAN)).passed());
    let mut short = differences(0.0, 0.0);
    short.observe(&[0.0, 0.0], &[0.0]);
    assert!(!with(short).passed());
    // Both paths stopped early, on the same tokens: not the 128 declared.
    let stopped = |path| {
        let mut side = measurement(path, &[1, 2, 3], 0.0);
        side.texts[0].greedy_token_ids.truncate(3);
        side
    };
    for profile in [default_path(), opt_in_path()] {
        let (baseline, candidate) = (stopped("kv f32"), stopped("kv bf16"));
        let short = compare_quality(&baseline, &candidate, differences(0.0, 0.0), &profile);
        assert!(short.divergences.is_empty());
        assert!(short.failures[0].contains("kv f32 generated 3 tokens"));
        assert_eq!(short.selected_path(), "kv f32");
    }
    // A baseline other than the declared one.
    let other = QualityProfile::default_path("kv bf16", dataset("v1"), 2);
    assert!(!compare_quality(&baseline, &good, differences(0.0, 0.0), &other).passed());
}

#[test]
fn a_fixture_or_an_unverified_checkpoint_never_qualifies_production() {
    let good = measurement("kv bf16", &[1, 2, 3], 0.0);
    assert!(judge(&good, 0.0, &default_path()).qualifies_production());
    let mut fixture = good.clone();
    fixture.evidence_class = EvidenceClass::FixtureOnly;
    let mut unverified = good;
    unverified.checkpoint.digest_verified = false;
    for candidate in [fixture, unverified] {
        let comparison = judge(&candidate, 0.0, &default_path());
        assert!(comparison.passed());
        assert!(!comparison.qualifies_production());
    }
}

/// A pass against a looser profile, on a real checkpoint too, is no evidence
/// for a default.
#[test]
fn only_a3s_rule_for_a_default_qualifies_production() {
    let good = measurement("kv bf16", &[1, 2, 3], 0.0);
    let default = default_path();
    let looser = [
        opt_in_path(),
        QualityProfile {
            require_identical_tokens: false,
            ..default.clone()
        },
        QualityProfile {
            max_relative_perplexity_change: OPT_IN_PERPLEXITY_CHANGE,
            ..default.clone()
        },
    ];
    for profile in looser {
        let comparison = judge(&good, 0.0, &profile);
        assert!(comparison.passed(), "{:?}", comparison.failures);
        assert!(!comparison.qualifies_production(), "{profile:?}");
    }
    // Fewer tokens than A3 compares, all of them generated and identical.
    let short = |path| {
        let mut short = measurement(path, &[1, 2, 3], 0.0);
        for text in &mut short.texts {
            text.greedy_token_ids.truncate(8);
        }
        short
    };
    let profile = QualityProfile {
        new_tokens: 8,
        ..default
    };
    let comparison = compare_quality(
        &short("kv f32"),
        &short("kv bf16"),
        differences(0.0, 0.0),
        &profile,
    );
    assert!(comparison.passed(), "{:?}", comparison.failures);
    assert!(!comparison.qualifies_production());
}

/// The constants are the owner's: another figure in the decision, or here,
/// fails this test.
#[test]
fn the_thresholds_are_those_of_decision_a3() {
    let decisions = include_str!("../../../docs/owner-decisions.md");
    let rule = |gate: &str| {
        decisions
            .lines()
            .find(|line| line.starts_with(&format!("| {gate} |")))
            .unwrap_or_else(|| panic!("A3 has no row {gate:?}"))
    };
    let default = rule("Default format or kernel");
    assert!(default.contains("Greedy tokens identical on the whole qualification set"));
    assert!(default.contains(&format!("({COMPARED_NEW_TOKENS} new tokens, every prompt)")));
    let percent = |change: f64| format!("at most {} % relative", change * 100.0);
    assert!(default.contains(&percent(DEFAULT_PERPLEXITY_CHANGE)));
    let option = rule("Opt-in format");
    assert!(option.contains(&percent(OPT_IN_PERPLEXITY_CHANGE)));
}
