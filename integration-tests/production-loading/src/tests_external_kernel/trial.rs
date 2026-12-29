//! A loaded model measures delivered kernels itself
//! (`serve-kernel-bundles-and-swap-generations` 3.2): `silu-mul` against the
//! built-in kernels, then against the same image under another identity, which
//! shows what the measurement makes of no difference. The first comparison is
//! decided as a signed document, as another Runtime would get it
//! (`sign-kernel-campaign-results`), the second as evidence. A tuning campaign
//! then runs by itself on that pair (`run-bounded-external-autotuning` 2.1).
//!
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!    a_loaded_model_measures_real_kernels -- --include-ignored --test-threads=1 --nocapture`

use super::swap::{Bench, generate, on_a_device, without_a_device};
use super::*;
use ed25519_dalek::SigningKey;
use magnetar_runtime::ab_comparison::{Arm, Bootstrap, DEFAULT_RESAMPLES};
use magnetar_runtime::artifact_signature::PublisherIdentity;
use magnetar_runtime::kernel_execution_trust::KernelTrustStore;
use magnetar_runtime::tuning_campaign::{CampaignBudget, CampaignConfig, CampaignPhase};
use magnetar_runtime::tuning_promotion::{
    DeviceTarget, HardwareTarget, ObservationWindows, PromotionDecision, PromotionPolicy,
    RejectReason,
};
use magnetar_runtime::{
    DeliveredKernel, KernelCampaignResult, KernelPromotionError, KernelTrial, KernelTrialConfig,
    KernelTrialWorkload, KernelTuner, KernelTunerConfig, PrimaryLatency,
    campaign_signature_document, parse_campaign_signature,
};

const PAIRS: u32 = 10;
const WORKLOAD: &str = "two-short-prompts";

const BOOTSTRAP: Bootstrap = Bootstrap {
    resamples: DEFAULT_RESAMPLES,
    seed: 1,
};

fn workload(bench: &Bench<'_>) -> KernelTrialWorkload {
    let request = |prompt: &PromptInput| ProductionGenerationRequest {
        prompt: prompt.clone(),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(bench.tokens),
        max_generation_millis: None,
    };
    KernelTrialWorkload {
        id: WORKLOAD.into(),
        requests: bench.prompts[..2].iter().map(request).collect(),
        primary: PrimaryLatency::Tpot,
    }
}

fn trial_config() -> KernelTrialConfig {
    KernelTrialConfig {
        measured_pairs: PAIRS,
        // The Reference CPU declares no total memory, so the test states one:
        // the stand-in free memory plus half of it, so that the free figure
        // fits under the total. The factor 1.5 is not derived: any total
        // above the stand-in would do.
        device_memory_bytes: Some(STAND_IN_MEMORY + STAND_IN_MEMORY / 2),
    }
}

/// Measures `candidate` and what serves. The host serves a request between
/// every two steps, on the kernel in force.
fn measure(
    bench: &Bench<'_>,
    model: &mut ProductionLoadedModel,
    label: &str,
    candidate: &DeliveredKernel,
    expected: &[u32],
) -> KernelTrial {
    let mut trial = model
        .begin_kernel_trial(
            &candidate.operator,
            Some(candidate.record.identity()),
            workload(bench),
            trial_config(),
        )
        .expect("the trial begins");
    let counters = |model: &ProductionLoadedModel| {
        let report = model.kernel_swap_report();
        (report.swaps, report.rollbacks, report.releases)
    };
    let before = counters(model);
    let mut spent = Duration::ZERO;
    while !trial.is_finished() {
        let started = Instant::now();
        model.step_kernel_trial(&mut trial).expect("a step");
        spent += started.elapsed();
        let (tokens, _) = generate(model, bench, expected.len());
        assert_eq!(tokens, expected, "{label}: a request between two steps");
    }
    assert_eq!(counters(model), before, "{label}: a trial swaps nothing");

    for arm in [Arm::Incumbent, Arm::Candidate] {
        let of = |figure: fn(&magnetar_runtime::ab_comparison::RunSample) -> f64| {
            let runs = trial.runs().iter().filter(|run| run.arm == arm);
            summarize(&runs.map(figure).collect::<Vec<_>>())
                .expect("runs")
                .p50
        };
        println!(
            "[trial] {label}, {arm:?}, median of {PAIRS} runs: TPOT {:.3} ms, TTFT {:.2} ms, \
             p95 end-to-end {:.1} ms, peak memory {:.1} MiB",
            of(|run| run.tpot_us) / 1_000.0,
            of(|run| run.ttft_us) / 1_000.0,
            of(|run| run.p95_latency_us) / 1_000.0,
            of(|run| run.peak_memory_bytes as f64) / 1_048_576.0,
        );
        let runs = trial.runs().iter().filter(|run| run.arm == arm);
        let first_tokens: Vec<_> = runs
            .map(|run| format!("{:.2}", run.ttft_us / 1_000.0))
            .collect();
        println!(
            "[trial] {label}, {arm:?}, TTFT of each run: {} ms",
            first_tokens.join(", ")
        );
    }
    let comparison = trial
        .comparison(label, BOOTSTRAP)
        .expect("both arms gave the same tokens");
    println!(
        "[trial] {label}: {} steps in {:.1} s, {comparison:?}",
        2 * PAIRS + 2,
        spent.as_secs_f64(),
    );
    trial
}

/// Decides a finished trial as the document another Runtime would get: written,
/// signed, checked, then submitted.
fn submit_signed(
    bench: &Bench<'_>,
    model: &mut ProductionLoadedModel,
    trial: &KernelTrial,
    label: &str,
) -> PromotionDecision {
    let result = trial.campaign_result(label, BOOTSTRAP).expect("a result");
    let document = result.document().expect("written");
    let key = SigningKey::from_bytes(&[11; 32]);
    let (signed, signature) = campaign_result::sign(&document, &key).expect("signs");
    assert_eq!(signed, result, "what the parser reads is what was measured");
    let signature = campaign_signature_document(&signature).expect("written");
    println!("[trial] {label}, campaign result: {document}\n{signature}");

    let signature = parse_campaign_signature(&signature).expect("a signature");
    let trust = KernelTrustStore::default().trust_publisher_key(
        key.verifying_key().to_bytes(),
        PublisherIdentity::new("test-bench"),
    );
    let checked = KernelCampaignResult::verify(&document, &signature, &trust);
    assert_eq!(checked, Ok(result), "the check a submitter can make first");
    let free = (bench.free_memory)().unwrap_or(STAND_IN_MEMORY);
    let record = model
        .submit_campaign_result(&document, Some(&signature), &trust, free, false)
        .expect("the result is of what serves");
    record.decision
}

/// A campaign on `candidate` that steps itself to its end, with a request of
/// the host between every two steps. Returns the phase it ended in.
fn tune(
    bench: &Bench<'_>,
    model: &mut ProductionLoadedModel,
    candidate: &DeliveredKernel,
    expected: &[u32],
) -> CampaignPhase {
    let operator = &candidate.operator;
    // The budget, argument by argument (`CampaignBudget::new`). None of the
    // values is derived from a measurement; each is a ceiling chosen to be
    // far above what the test needs, so that no cap ends the campaign:
    // - 4 candidate evaluations (evidence rounds). The one candidate needs one
    //   round at hysteresis 1, so 4 is headroom.
    // - 600_000_000 compute ticks. A compute tick is a microsecond (the tuner
    //   charges the microseconds a step took), so this is 600 s, at most 10
    //   minutes of runs. The campaign charged 9.8 s in run 52244288748.
    // - 1 << 30 memory bytes, 1 GiB, charged in total as the rise of the
    //   Device memory peak. It equals the stand-in memory; the campaign
    //   charged 2.5 MiB in that run.
    // - 1_000 wall ticks. A wall tick is a tick of `advance_kernel_promotions`.
    //   This test never advances the ticks, so this cap is never reached.
    let budget = CampaignBudget::new(4, 600_000_000, 1 << 30, 1_000).expect("a budget");
    model
        .start_tuning_campaign(
            operator,
            vec![candidate.record.identity().clone()],
            budget,
            CampaignConfig::new(1, 0, 1, false).expect("a configuration"),
        )
        .expect("the campaign starts");
    let config = KernelTunerConfig {
        trial: trial_config(),
        evidence_prefix: "device-test".into(),
        bootstrap: BOOTSTRAP,
    };
    let mut tuner =
        KernelTuner::new(operator.clone(), workload(bench), config).expect("a valid tuner");
    let (mut runs, mut submissions) = (0, 0);
    // An evidence trial and a canary one take 2 warm-ups and the pairs each.
    for _ in 0..2 * (2 + 2 * PAIRS + 1) {
        let step = model.step_kernel_tuning(&mut tuner).expect("a step");
        assert_eq!(step.dropped, None, "both images give the same tokens");
        runs += u32::from(step.ran.is_some());
        submissions += u32::from(step.submitted);
        let (tokens, _) = generate(model, bench, expected.len());
        assert_eq!(tokens, expected, "a request between two tuning steps");
        if !step.phase.is_running() {
            break;
        }
    }
    let report = model
        .tuning_campaign_report(operator)
        .expect("the campaign is there");
    println!(
        "[trial] campaign: {:?} after {runs} runs and {submissions} finished trials; charged \
         {:.1} s and {:.1} MiB",
        report.phase,
        report.usage.compute_ticks as f64 / 1_000_000.0,
        report.usage.memory_bytes as f64 / 1_048_576.0,
    );
    assert!(submissions > 0 && report.usage.compute_ticks > 0);
    report.phase
}

/// Returns the decisions on an image against the built-in kernel and against
/// itself under a second identity, and the phase in which a campaign on the two
/// identities ended.
fn measure_kernels(bench: &Bench<'_>) -> ([PromotionDecision; 2], CampaignPhase) {
    let n = bench.candidate("n");
    let mut model = bench.model(&n, None);
    let (expected, _) = generate(&mut model, bench, bench.tokens);
    let first = bench.deliver(&mut model, &n);
    let twin = bench.deliver(&mut model, &bench.candidate("the same image"));
    let operator = first.operator.clone();
    let target = match model.hardware_target(&bench.provider, &bench.device) {
        // Nothing outside this test reads the target.
        Err(KernelPromotionError::UnreportedHardware) => {
            let device = DeviceTarget::Accelerator {
                architecture: bench.architecture.to_owned(),
            };
            HardwareTarget::new(&bench.provider, device, 1)
                .map_err(KernelPromotionError::Controller)
        }
        reported => reported,
    }
    .expect("a target");
    println!("[trial] target {}", target.key());
    model
        .start_kernel_promotions(
            &operator,
            target,
            PromotionPolicy::default()
                .with_qualified_workloads([WORKLOAD])
                .expect("a policy"),
            ObservationWindows::new(1, 1).expect("windows"),
        )
        .expect("promotions start");

    let mut decide = |label: &str, candidate: &DeliveredKernel, signed: bool| {
        let trial = measure(bench, &mut model, label, candidate, &expected);
        let decision = if signed {
            submit_signed(bench, &mut model, &trial, label)
        } else {
            let comparison = trial.comparison(label, BOOTSTRAP).expect("comparable");
            let record = model.submit_kernel_evidence(&operator, comparison.evidence, false);
            record.expect("the evidence is of what serves").decision
        };
        println!("[trial] {label}: {decision:?}");
        // The next comparison is against this one, promoted or not.
        model
            .swap_kernel_pin(
                &operator,
                Some(candidate.record.identity()),
                "next incumbent",
            )
            .expect("pins");
        decision
    };
    let decisions = [
        decide("external-against-built-in", &first, true),
        decide("one-image-two-identities", &twin, false),
    ];
    // The second identity serves: the first one is its candidate.
    let phase = tune(bench, &mut model, &first, &expected);
    model.unload().expect("unloads");
    (decisions, phase)
}

#[test]
#[ignore = "needs a CUDA Device, NVRTC and the real checkpoint"]
fn a_loaded_model_measures_real_kernels() {
    on_a_device(|bench| {
        let (decisions, phase) = measure_kernels(bench);
        // The image computes what the built-in kernel does, so neither
        // comparison has a gain. The guards are read before the gain, and
        // compare noisy timings.
        for decision in decisions {
            assert!(
                matches!(
                    decision,
                    PromotionDecision::Reject(
                        RejectReason::NotSignificant
                            | RejectReason::GainBelowManualOffer { .. }
                            | RejectReason::GuardedRegression { .. }
                    )
                ),
                "no gain to promote: {decision:?}"
            );
        }
        assert_eq!(phase, CampaignPhase::Completed, "nothing to promote");
    });
}

/// Its timings mean nothing, so neither do its decisions: this test asserts
/// only that the campaign ends, whatever it decides. It is a smoke test of the
/// path on a Device with no kernel timings, not a test of a decision.
#[test]
fn a_campaign_ends_on_the_cpu_whatever_its_decisions() {
    without_a_device(ReferenceCpuProvider::new(), |bench| {
        let (_, phase) = measure_kernels(bench);
        assert!(!phase.is_running(), "{phase:?}");
    });
}
