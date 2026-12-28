//! A tuning campaign stepped by `step_kernel_tuning` alone, over the scripted
//! Provider, with a scripted clock and scripted free memory
//! (`run-bounded-external-autotuning` task 2.1).

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::kernel_delivery_tests::captured;
use super::kernel_promotion_tests::{Campaign, held, latency, replayed_kernels, start};
use super::kernel_trial_tests::{config as trial_config, identity, workload};
use super::kernel_tuner::canary_sample;
use super::kernel_tuning_tests::config;
use super::*;
use crate::ab_comparison::{AbRefusal, Arm, Bootstrap, DEFAULT_RESAMPLES, RunSample};
use crate::kernel_artifact_source::signed_digest_string;
use crate::kernel_delivery::DeliveredKernel;
use crate::kernel_delivery::tests::{delivery_for, matmul};
use crate::tuning_campaign::{
    BudgetDimension, CampaignBudget, CampaignConfig, CampaignPhase, StopReason,
    TuningCampaignError, TuningCampaignReport,
};
use crate::{OperatorFamily, OperatorId};

const EVALUATING: CampaignPhase = CampaignPhase::Evaluating {
    index: 0,
    qualifying: 0,
};

const CANARY: CampaignPhase = CampaignPhase::Canary {
    index: 0,
    passed_windows: 0,
};

fn budget_of(compute: u64, memory: u64) -> CampaignBudget {
    CampaignBudget::new(20, compute, memory, 1000).expect("budget")
}

fn ample() -> CampaignBudget {
    budget_of(1 << 40, 1 << 40)
}

fn tuner_config() -> KernelTunerConfig {
    KernelTunerConfig {
        // A Device of 2000 bytes, so that what is free when a trial begins is
        // above its peak: every reading of these tests is 1000 above the one
        // the charges were worked out for.
        trial: KernelTrialConfig {
            device_memory_bytes: Some(2000),
            ..trial_config()
        },
        evidence_prefix: "tuner".into(),
        bootstrap: Bootstrap {
            resamples: DEFAULT_RESAMPLES,
            seed: 7,
        },
    }
}

/// The microseconds a clock reading adds, by the phase and arm of the call.
type Script = Box<dyn Fn(CampaignPhase, Arm) -> u64>;

struct Host {
    campaign: Campaign,
    tuner: KernelTuner,
    pace: Arc<AtomicU64>,
    script: Script,
    /// The arm the next run measures.
    arm: Arm,
    reference: Vec<TokenId>,
}

/// The candidate is 11% faster in every phase.
fn faster(_: CampaignPhase, arm: Arm) -> u64 {
    match arm {
        Arm::Incumbent => 100,
        Arm::Candidate => 89,
    }
}

impl Host {
    fn new(candidates: &[&str], budget: CampaignBudget, config: CampaignConfig) -> Self {
        let mut campaign = start();
        let kernels: Vec<DeliveredKernel> = candidates
            .iter()
            .map(|seed| match *seed {
                "n+1" => campaign.next.clone(),
                seed => {
                    let delivery = campaign.model.bundle(seed);
                    campaign.model.deliver(&delivery)
                }
            })
            .collect();
        Self::over(campaign, &kernels, budget, config)
    }

    fn over(
        mut campaign: Campaign,
        candidates: &[DeliveredKernel],
        budget: CampaignBudget,
        config: CampaignConfig,
    ) -> Self {
        let reference = campaign.model.generate();
        campaign.free_memory(&[1500]);
        campaign
            .start_tuning(&candidates.iter().collect::<Vec<_>>(), budget, config)
            .expect("starts");
        let mut tuner = KernelTuner::new(campaign.operator.clone(), workload(1), tuner_config())
            .expect("a tuner");
        let pace = Arc::new(AtomicU64::new(100));
        let (step, now) = (pace.clone(), AtomicU64::new(0));
        tuner.set_clock(Arc::new(move || {
            let step = step.load(Ordering::SeqCst);
            Duration::from_micros(now.fetch_add(step, Ordering::SeqCst) + step)
        }));
        Self {
            campaign,
            tuner,
            pace,
            script: Box::new(faster),
            arm: Arm::Incumbent,
            reference,
        }
    }

    fn report(&mut self) -> TuningCampaignReport {
        self.campaign.tuning()
    }

    fn call(&mut self) -> Result<KernelTuningStep, KernelTuningError> {
        let phase = self.report().phase;
        self.pace
            .store((self.script)(phase, self.arm), Ordering::SeqCst);
        let step = self
            .campaign
            .model
            .model
            .step_kernel_tuning(&mut self.tuner);
        self.arm = match &step {
            Ok(KernelTuningStep { ran: Some(run), .. }) if run.arm == Arm::Incumbent => {
                Arm::Candidate
            }
            _ => Arm::Incumbent,
        };
        step
    }

    fn step(&mut self) -> KernelTuningStep {
        self.call().expect("a step")
    }

    /// Steps, with an ordinary request after each, until `done`.
    fn until(&mut self, done: impl Fn(&KernelTuningStep) -> bool) -> KernelTuningStep {
        for _ in 0..200 {
            let step = self.step();
            assert_eq!(self.campaign.model.generate(), self.reference);
            if done(&step) {
                return step;
            }
        }
        panic!("the campaign never got there");
    }

    fn finish(&mut self) -> CampaignPhase {
        self.until(|step| {
            !matches!(
                step.phase,
                CampaignPhase::Evaluating { .. } | CampaignPhase::Canary { .. }
            )
        })
        .phase
    }

    fn run_some(&mut self, runs: usize) {
        for _ in 0..runs {
            assert!(self.step().ran.is_some());
        }
    }

    /// From now on the candidate `n+1` computes something else.
    fn skew_next(&mut self) {
        let name = self.campaign.next.kernel.name.clone();
        *self.campaign.model.executor.skew_kernel.lock().unwrap() = Some(name);
    }

    fn pin_sets_forgotten(&self) -> bool {
        self.campaign.model.model.kernel_swap_report().old_pin_sets == 0
    }
}

#[test]
fn a_faster_candidate_reaches_serving_through_steps_alone() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let (n, next) = (host.campaign.n.clone(), host.campaign.next.clone());
    let expected = host.campaign.model.session(3).committed_tokens().to_vec();
    let mut running = host.campaign.model.session(1);

    let mut runs = 0;
    let mut submissions = 0;
    loop {
        let step = host.step();
        assert_eq!(host.campaign.model.generate(), host.reference);
        assert!(step.ran.is_none() || !step.submitted);
        runs += usize::from(step.ran.is_some());
        submissions += usize::from(step.submitted);
        if step.phase == CampaignPhase::Completed {
            break;
        }
        assert!(runs <= 24, "{step:?}");
    }
    // An evidence trial and a canary window: 2 warm-ups and 5 pairs each.
    assert_eq!((runs, submissions), (24, 2));
    let decisions = host.campaign.report().decisions;
    assert_eq!(decisions.len(), 1);
    assert!(decisions[0].promoted);

    let executor = host.campaign.model.executor.clone();
    executor.state.lock().unwrap().replays.clear();
    host.campaign.model.decode(&mut running);
    host.campaign.model.decode(&mut running);
    assert_eq!(
        replayed_kernels(&executor),
        BTreeSet::from([n.kernel.name.clone()])
    );
    assert_eq!(running.committed_tokens(), expected);
    host.campaign.assert_serves(Some(&next));
    let after = host.step();
    assert_eq!((after.ran, after.submitted), (None, false));
}

#[test]
fn a_slower_candidate_gives_the_next_one_its_turn() {
    let mut host = Host::new(&["n+1", "n+2"], ample(), config(1, 21, 1));
    host.script = Box::new(|phase, arm| match (phase, arm) {
        (CampaignPhase::Evaluating { index: 0, .. }, Arm::Candidate) => 120,
        (_, Arm::Candidate) => 89,
        (_, Arm::Incumbent) => 100,
    });
    let second = CampaignPhase::Evaluating {
        index: 1,
        qualifying: 0,
    };
    assert_eq!(host.until(|step| step.submitted).phase, second);
    assert!(host.campaign.report().decisions.is_empty());
    assert_eq!(host.finish(), CampaignPhase::Completed);
    assert_eq!(host.campaign.report().decisions.len(), 1);
    let third = host.report().candidates[1].clone();
    assert_eq!(host.campaign.report().bundle, Some(third));
}

#[test]
fn a_slower_tail_in_the_canary_stops_the_campaign() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let n = host.campaign.n.clone();
    host.script = Box::new(|phase, arm| match (phase, arm) {
        (CampaignPhase::Canary { .. }, Arm::Candidate) => 110,
        (_, Arm::Candidate) => 89,
        (_, Arm::Incumbent) => 100,
    });
    // One request of 5 tokens reads the clock 7 times.
    assert_eq!(
        host.finish(),
        CampaignPhase::Stopped(StopReason::CanaryTailRegression {
            candidate_p95_us: 660,
            incumbent_p95_us: 600,
        })
    );
    assert!(host.campaign.report().decisions.is_empty());
    host.campaign.assert_serves(Some(&n));
}

#[test]
fn a_canary_sample_is_the_mean_p95_rounded_against_the_candidate() {
    let run = |arm, p95| RunSample {
        arm,
        primary_latency_us: p95,
        ttft_us: p95,
        tpot_us: p95,
        p95_latency_us: p95,
        peak_memory_bytes: 1,
        errors: 0,
        requests: 1,
        correct: true,
    };
    let runs = [
        run(Arm::Incumbent, 1000.0),
        run(Arm::Candidate, 900.0),
        run(Arm::Incumbent, 1001.0),
        run(Arm::Candidate, 1101.0),
    ];
    let sample = canary_sample(&runs);
    assert_eq!(
        (sample.candidate_p95_us, sample.incumbent_p95_us),
        (1001, 1000)
    );
}

#[test]
fn a_spent_compute_budget_ends_a_trial_in_the_middle() {
    // A run takes 700 microseconds of the scripted clock, or 623.
    let mut host = Host::new(&["n+1"], budget_of(5000, 1 << 40), config(1, 0, 1));
    let n = host.campaign.n.clone();
    let exhausted = CampaignPhase::Exhausted(BudgetDimension::ComputeTicks);
    let mut step = host.step();
    while step.phase != exhausted {
        assert!(!host.pin_sets_forgotten());
        step = host.step();
        assert!(!step.ran.expect("a run").finished);
    }
    assert!(host.pin_sets_forgotten());
    let captures = host.campaign.model.executor.counts().0;
    let after = host.step();
    assert_eq!((after.phase, after.ran), (exhausted, None));
    assert_eq!(host.campaign.model.executor.counts().0, captures);
    assert!(host.campaign.report().decisions.is_empty());
    host.campaign.assert_serves(Some(&n));
}

#[test]
fn a_budget_spent_outside_the_tuner_runs_nothing() {
    let mut host = Host::new(&["n+1"], budget_of(1 << 20, 1 << 40), config(1, 0, 1));
    host.run_some(3);
    let campaign = &mut host.campaign;
    campaign
        .model
        .model
        .charge_tuning_campaign(&campaign.operator, 1 << 30, 0)
        .expect("charged");
    let step = host.step();
    let exhausted = CampaignPhase::Exhausted(BudgetDimension::ComputeTicks);
    assert_eq!((step.phase, step.ran), (exhausted, None));
    assert!(host.pin_sets_forgotten());
}

#[test]
fn compute_is_the_time_the_steps_took() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    host.run_some(3);
    let usage = host.report().usage.compute_ticks;
    // The tuner reads the clock before a step and after it. A run of one
    // request of 5 tokens reads it 7 times. A warm-up is 3 of them, and a
    // measured run 2.
    let warm_ups = (3 * 7 + 1) * 100 + (3 * 7 + 1) * 89;
    let measured = (2 * 7 + 1) * 100;
    assert_eq!(usage, warm_ups + measured);
}

#[test]
fn memory_is_charged_for_what_rises_above_the_highest() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    // 500 bytes are in use when the first trial begins, then 600.
    host.campaign.free_memory(&[1500, 1400]);
    host.run_some(4);
    assert_eq!(host.report().usage.memory_bytes, 100);
    host.campaign.free_memory(&[1300]);
    host.run_some(2);
    assert_eq!(host.report().usage.memory_bytes, 200);
    host.until(|step| step.submitted);
    // The canary's trial begins with all of it in use.
    host.run_some(4);
    assert_eq!(host.report().usage.memory_bytes, 200);
}

#[test]
fn a_memory_budget_below_the_rise_exhausts_the_campaign() {
    let mut host = Host::new(&["n+1"], budget_of(1 << 40, 99), config(1, 0, 1));
    host.campaign.free_memory(&[1500, 1400]);
    assert_eq!(
        host.step().phase,
        CampaignPhase::Exhausted(BudgetDimension::MemoryBytes)
    );
}

#[test]
fn a_hold_measures_nothing_and_the_trial_goes_on_after_it() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    host.run_some(3);
    host.campaign.hold("incident").expect("held");
    let usage = host.report().usage;
    let captures = host.campaign.model.executor.counts().0;
    let refused = Err(KernelTuningError::Campaign(held("incident").into()));
    assert_eq!(host.call(), refused);
    assert_eq!(host.call(), refused);
    assert_eq!(host.report().usage, usage);
    assert_eq!(host.campaign.model.executor.counts().0, captures);

    host.campaign.resume("over").expect("resumed");
    let run = host.step().ran.expect("a run");
    assert_eq!((run.warmup, run.measured_pairs), (false, 1));
}

#[test]
fn a_hold_keeps_ready_evidence_and_submits_it_without_measuring() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    host.until(|step| step.ran.is_some_and(|run| run.finished));
    host.campaign.hold("incident").expect("held");
    assert!(host.call().is_err());
    assert_eq!(host.report().phase, EVALUATING);
    assert_eq!(host.report().usage.candidate_evaluations, 0);

    host.campaign.resume("over").expect("resumed");
    let step = host.step();
    assert_eq!((step.phase, step.ran, step.submitted), (CANARY, None, true));
}

#[test]
fn each_evidence_round_has_its_own_id() {
    let mut host = Host::new(&["n+1"], ample(), config(2, 0, 1));
    // The longest prefix there is room for still gives an identifier.
    let prefix = "p".repeat(35);
    host.tuner.config.evidence_prefix.clone_from(&prefix);
    assert_eq!(host.finish(), CampaignPhase::Completed);
    let digest = signed_digest_string(identity(&host.campaign.next).manifest_digest());
    let decisions = host.campaign.report().decisions;
    let round = decisions[0]
        .evidence
        .evidence_id
        .strip_prefix(&format!("{prefix}:{digest}:"))
        .expect("the prefix, the digest and a round");
    assert!(round.parse::<u64>().is_ok(), "{round}");
    assert!(decisions[0].promoted);
}

#[test]
fn two_tuners_with_one_prefix_never_number_a_round_alike() {
    let host = Host::new(&["n+1"], ample(), config(2, 0, 1));
    let candidate = identity(&host.campaign.next);
    let tuner = || {
        KernelTuner::new(host.campaign.operator.clone(), workload(1), tuner_config())
            .expect("a tuner")
    };
    let (first, second) = (tuner(), tuner());
    assert_eq!(first.config.evidence_prefix, second.config.evidence_prefix);
    let (round_a, round_b) = (
        first.next_evidence_id(&candidate),
        second.next_evidence_id(&candidate),
    );
    assert_ne!(round_a, round_b);
    assert_ne!(round_a, first.next_evidence_id(&candidate));
}

#[test]
fn a_tuner_is_refused_a_prefix_or_resamples_that_give_no_evidence() {
    let build = |config| {
        let operator = start().operator;
        KernelTuner::new(operator, workload(1), config).map(drop)
    };
    let prefixed = |prefix: String| KernelTunerConfig {
        evidence_prefix: prefix,
        ..tuner_config()
    };
    let resampled = |resamples| KernelTunerConfig {
        bootstrap: Bootstrap { resamples, seed: 7 },
        ..tuner_config()
    };
    assert_eq!(build(prefixed("p".repeat(35))), Ok(()));
    for config in [
        prefixed("p".repeat(36)),
        prefixed("a/b".into()),
        prefixed("a b".into()),
        prefixed(String::new()),
        resampled(1),
        resampled(u32::MAX),
    ] {
        assert!(matches!(build(config), Err(KernelTuningError::Config(_))));
    }
}

#[test]
fn a_candidate_that_never_dispatches_gives_the_next_one_its_turn() {
    let mut campaign = start();
    let wide = campaign.model.width + 1;
    let delivery = delivery_for("wide", 1, wide, wide);
    let other = campaign.model.deliver(&delivery);
    let next = campaign.next.clone();
    let kernels = [other, next.clone()];
    let mut host = Host::over(campaign, &kernels, ample(), config(1, 21, 1));
    assert!(host.step().ran.is_some(), "the incumbent's warm-up");
    let step = host.step();
    assert_eq!(
        step.dropped,
        Some(KernelTrialError::NotDispatched {
            arm: Arm::Candidate
        })
    );
    let second = CampaignPhase::Evaluating {
        index: 1,
        qualifying: 0,
    };
    assert_eq!((step.phase, step.ran), (second, None));
    assert!(host.pin_sets_forgotten());
    assert_eq!(host.finish(), CampaignPhase::Completed);
    host.campaign.assert_serves(Some(&next));
}

#[test]
fn a_budget_spent_by_the_trial_of_a_dropped_candidate_ends_the_campaign() {
    let mut campaign = start();
    let wide = campaign.model.width + 1;
    let delivery = delivery_for("wide", 1, wide, wide);
    let other = campaign.model.deliver(&delivery);
    // The incumbent's warm-up spends 2200 of it, the candidate's 1958.
    let budget = budget_of(3000, 1 << 40);
    let mut host = Host::over(campaign, &[other], budget, config(1, 0, 1));
    host.run_some(1);
    let step = host.step();
    assert!(step.dropped.is_some());
    assert_eq!(
        step.phase,
        CampaignPhase::Exhausted(BudgetDimension::ComputeTicks)
    );
}

#[test]
fn a_trial_that_cannot_begin_is_charged_too() {
    let mut host = Host::new(&["n+1"], budget_of(250, 1 << 40), config(1, 0, 1));
    host.campaign.free_memory(&[]);
    let no_memory = Err(KernelTuningError::Trial(KernelTrialError::NoFreeMemory));
    assert_eq!(host.call(), no_memory);
    assert_eq!(host.report().usage.compute_ticks, 100);
    assert_eq!(host.call(), no_memory);
    assert_eq!(host.call(), no_memory);
    assert_eq!(
        host.step().phase,
        CampaignPhase::Exhausted(BudgetDimension::ComputeTicks)
    );
}

#[test]
fn a_candidate_with_wrong_tokens_gives_the_next_one_its_turn() {
    let mut host = Host::new(&["n+1", "n+2"], ample(), config(1, 21, 1));
    host.skew_next();
    let step = host.until(|step| step.dropped.is_some());
    assert!(matches!(
        step.dropped,
        Some(KernelTrialError::Comparison(
            AbRefusal::CorrectnessFailed { .. }
        ))
    ));
    let second = CampaignPhase::Evaluating {
        index: 1,
        qualifying: 0,
    };
    assert_eq!((step.phase, step.submitted), (second, false));
    assert_eq!(host.report().usage.candidate_evaluations, 0);
    assert_eq!(host.finish(), CampaignPhase::Completed);
    let third = host.report().candidates[1].clone();
    assert_eq!(host.campaign.report().bundle, Some(third));
}

#[test]
fn wrong_tokens_in_the_canary_stop_the_campaign() {
    let mut host = Host::new(&["n+1", "n+2"], ample(), config(1, 21, 1));
    let n = host.campaign.n.clone();
    host.until(|step| step.submitted);
    assert_eq!(host.report().phase, CANARY);
    host.skew_next();
    assert_eq!(
        host.finish(),
        CampaignPhase::Stopped(StopReason::CanaryNotComparable { index: 0 })
    );
    assert!(host.campaign.report().decisions.is_empty());
    host.campaign.assert_serves(Some(&n));
}

#[test]
fn a_revoked_candidate_stops_the_campaign() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    host.run_some(3);
    host.campaign.revoke("n+1");
    let step = host.step();
    let stopped = CampaignPhase::Stopped(StopReason::CandidateRevoked { index: 0 });
    assert_eq!((step.phase, step.ran), (stopped, None));
    assert!(host.pin_sets_forgotten());
}

#[test]
fn a_manual_swap_stops_the_campaign() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let n = host.campaign.n.clone();
    host.run_some(3);
    host.campaign
        .model
        .model
        .swap_kernel_pin(&n.operator, None, "test")
        .expect("unpins");
    let step = host.step();
    let stopped = CampaignPhase::Stopped(StopReason::ServingChanged);
    assert_eq!((step.phase, step.ran), (stopped, None));
    host.campaign.model.generate();
    assert!(host.pin_sets_forgotten());
    host.campaign.assert_serves(None);
}

#[test]
fn another_source_of_promotion_stops_the_campaign() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let delivery = host.campaign.model.bundle("n+2");
    let third = host.campaign.model.deliver(&delivery);
    host.run_some(3);
    let evidence = host.campaign.measure("elsewhere", &third, latency(890.0));
    assert!(host.campaign.submit(evidence, false).promoted);
    let step = host.step();
    let stopped = CampaignPhase::Stopped(StopReason::ServingChanged);
    assert_eq!((step.phase, step.ran), (stopped, None));
    host.campaign.assert_serves(Some(&third));
}

#[test]
fn another_operators_pin_ends_the_trial_and_not_the_campaign() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    host.run_some(3);
    let mut foreign = matmul();
    foreign.id.name = "test.foreign".into();
    foreign.id.conformance_profile = None;
    // No node of the model can take it.
    foreign.id.operator = OperatorId::new("test", "unused", 1, OperatorFamily::Attention);
    foreign.implemented_operator = foreign.id.operator.clone();
    let registry = host.campaign.model.model.runtime.kernel_registry_mut();
    registry
        .register_external_advertisement(foreign.clone())
        .expect("registers");
    registry.pin_kernel(&foreign.id).expect("pins");

    let step = host.step();
    assert_eq!((step.phase, step.ran), (EVALUATING, None));
    assert!(host.pin_sets_forgotten());
    let run = host.step().ran.expect("a new trial");
    assert_eq!((run.arm, run.warmup), (Arm::Incumbent, true));
}

#[test]
fn a_campaign_that_moved_on_drops_the_trial() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let delivery = host.campaign.model.bundle("n+2");
    let third = host.campaign.model.deliver(&delivery);
    host.run_some(3);
    host.campaign.end().expect("ends");
    host.campaign
        .start_tuning(&[&third], ample(), config(1, 0, 1))
        .expect("starts");
    host.arm = Arm::Incumbent;
    let run = host.step().ran.expect("a run");
    assert_eq!((run.arm, run.warmup), (Arm::Incumbent, true));
    // The first candidate's recordings are gone.
    host.campaign.model.generate();
    let next = host.campaign.next.kernel.name.clone();
    let kernels = captured(&host.campaign.model.executor);
    assert!(kernels.values().all(|of| !of.contains(&next)));
}

/// Ended and started again between two calls, over the same candidate.
#[test]
fn a_campaign_started_again_measures_and_pays_for_itself() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let next = host.campaign.next.clone();
    host.campaign.free_memory(&[1500, 1400]);
    host.run_some(3);
    assert_eq!(host.report().usage.memory_bytes, 100);
    host.campaign.end().expect("ends");
    host.campaign
        .start_tuning(&[&next], ample(), config(1, 0, 1))
        .expect("starts");
    host.arm = Arm::Incumbent;
    host.campaign.free_memory(&[1500, 1400]);
    let run = host.step().ran.expect("a run");
    assert_eq!((run.arm, run.warmup), (Arm::Incumbent, true));
    assert_eq!(host.report().usage.memory_bytes, 100);
}

#[test]
fn a_phase_moved_by_the_caller_drops_the_trial() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    host.run_some(3);
    let next = host.campaign.next.clone();
    let evidence = host.campaign.gain("by-hand", &next);
    assert_eq!(host.campaign.tune(evidence), Ok(CANARY));
    host.arm = Arm::Incumbent;
    let run = host.step().ran.expect("a canary trial");
    assert_eq!((run.arm, run.warmup), (Arm::Incumbent, true));
}

#[test]
fn a_new_incumbent_drops_the_trial() {
    let mut host = Host::new(&["n+1"], ample(), config(1, 0, 1));
    let next = host.campaign.next.clone();
    let delivery = host.campaign.model.bundle("n+2");
    let third = host.campaign.model.deliver(&delivery);
    host.run_some(3);
    host.campaign.end().expect("ends");
    host.campaign
        .model
        .model
        .swap_kernel_pin(&third.operator, Some(&identity(&third)), "test")
        .expect("pins");
    host.campaign
        .start_tuning(&[&next], ample(), config(1, 0, 1))
        .expect("starts");
    host.arm = Arm::Incumbent;
    let run = host.step().ran.expect("a run");
    assert_eq!((run.arm, run.warmup), (Arm::Incumbent, true));
}

#[test]
fn a_tuner_without_a_campaign_runs_nothing() {
    let mut campaign = start();
    let mut tuner =
        KernelTuner::new(campaign.operator.clone(), workload(1), tuner_config()).expect("a tuner");
    assert_eq!(
        campaign.model.model.step_kernel_tuning(&mut tuner),
        Err(KernelTuningError::Campaign(TuningCampaignError::NoCampaign))
    );
}
