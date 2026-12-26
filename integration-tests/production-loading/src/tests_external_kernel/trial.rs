//! A loaded model measures delivered kernels itself
//! (`serve-kernel-bundles-and-swap-generations` 3.2): `silu-mul` against the
//! built-in kernels, then against the same image under another identity, which
//! shows what the measurement makes of no difference.
//!
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!    a_loaded_model_measures_real_kernels -- --include-ignored --test-threads=1 --nocapture`

use super::swap::{Bench, generate, on_a_device, without_a_device};
use super::*;
use magnetar_runtime::ab_comparison::{AbComparison, Arm, Bootstrap, DEFAULT_RESAMPLES};
use magnetar_runtime::tuning_promotion::{
    DeviceTarget, HardwareTarget, ObservationWindows, PromotionDecision, PromotionPolicy,
    RejectReason,
};
use magnetar_runtime::{DeliveredKernel, KernelTrialConfig, KernelTrialWorkload, PrimaryLatency};

const PAIRS: u32 = 10;

/// Compares `candidate` with what serves. The host serves a request between
/// every two steps, on the kernel in force.
fn measure(
    bench: &Bench<'_>,
    model: &mut ProductionLoadedModel,
    label: &str,
    candidate: &DeliveredKernel,
    expected: &[u32],
    free_at_load: u64,
) -> AbComparison {
    let request = |prompt: &PromptInput| ProductionGenerationRequest {
        prompt: prompt.clone(),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(bench.tokens),
        max_generation_millis: None,
    };
    let workload = KernelTrialWorkload {
        id: "two-short-prompts".into(),
        requests: bench.prompts[..2].iter().map(request).collect(),
        primary: PrimaryLatency::Tpot,
    };
    let config = KernelTrialConfig {
        measured_pairs: PAIRS,
        // The Reference CPU declares no total memory.
        device_memory_bytes: Some(STAND_IN_MEMORY + STAND_IN_MEMORY / 2),
    };
    let mut trial = model
        .begin_kernel_trial(
            &candidate.operator,
            Some(candidate.record.identity()),
            workload,
            config,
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
    }
    let comparison = trial
        .comparison(
            label,
            free_at_load,
            Bootstrap {
                resamples: DEFAULT_RESAMPLES,
                seed: 1,
            },
        )
        .expect("both arms gave the same tokens");
    println!(
        "[trial] {label}: TPOT gain {:.1} %, 95 % interval {:.1} to {:.1} %; {} steps in {:.1} s",
        f64::from(comparison.evidence.gain_permille) / 10.0,
        f64::from(comparison.evidence.gain_lower_bound_permille) / 10.0,
        f64::from(comparison.gain_upper_bound_permille) / 10.0,
        2 * PAIRS + 2,
        spent.as_secs_f64(),
    );
    comparison
}

/// Returns the decision on two identities of one image.
fn measure_kernels(bench: &Bench<'_>) -> PromotionDecision {
    let n = bench.candidate("n");
    let free_at_load = (bench.free_memory)().unwrap_or(STAND_IN_MEMORY);
    let mut model = bench.model(&n, None);
    let (expected, _) = generate(&mut model, bench, bench.tokens);
    let first = bench.deliver(&mut model, &n);
    let twin = bench.deliver(&mut model, &bench.candidate("the same image"));
    let operator = first.operator.clone();
    let device = DeviceTarget::Accelerator {
        architecture: bench.architecture.to_owned(),
    };
    // No Provider reports its driver, and nothing outside this test reads the
    // target.
    let target = HardwareTarget::new(&bench.provider, device, 1).expect("a target");
    model
        .start_kernel_promotions(
            &operator,
            target,
            PromotionPolicy::default(),
            ObservationWindows::new(1, 1).expect("windows"),
        )
        .expect("promotions start");

    let mut decide = |label: &str, candidate: &DeliveredKernel| {
        let comparison = measure(bench, &mut model, label, candidate, &expected, free_at_load);
        let record = model
            .submit_kernel_evidence(&operator, comparison.evidence, false)
            .expect("the evidence is of what serves");
        println!("[trial] {label}: {:?}", record.decision);
        // The next comparison is against this one, promoted or not.
        model
            .swap_kernel_pin(&operator, Some(candidate.record.identity()))
            .expect("pins");
        record.decision
    };
    decide("external-against-built-in", &first);
    let decision = decide("one-image-two-identities", &twin);
    model.unload().expect("unloads");
    decision
}

#[test]
#[ignore = "needs a CUDA Device, NVRTC and the real checkpoint"]
fn a_loaded_model_measures_real_kernels() {
    on_a_device(|bench| {
        let decision = measure_kernels(bench);
        assert!(
            matches!(
                decision,
                PromotionDecision::Reject(
                    RejectReason::NotSignificant | RejectReason::GainBelowManualOffer { .. }
                )
            ),
            "an image against itself: {decision:?}"
        );
    });
}

/// Its timings mean nothing, so neither do its decisions.
#[test]
fn a_loaded_model_measures_kernels_without_a_device() {
    without_a_device(|bench| {
        measure_kernels(bench);
    });
}
