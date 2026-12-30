//! Kernel trials on a production model over the scripted Provider of
//! `kernel_delivery::tests`, with a scripted clock and scripted free memory
//! (`serve-kernel-bundles-and-swap-generations` task 3.2).

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::kernel_campaign_tests::{FREE_MEMORY, key, sign_with, signers};
use super::kernel_promotion_tests::{
    Campaign, policy, replayed_kernels, start, start_on, target_of, windows,
};
use super::kernel_release_tests::load;
use super::kernel_trial::{Timing, device_total, dispatch_fault, latencies};
use super::*;
use crate::ab_comparison::{AbRefusal, Arm, Bootstrap, DEFAULT_RESAMPLES};
use crate::kernel_artifact_source::KernelBundleIdentity;
use crate::kernel_delivery::tests::{ARCHITECTURE, delivery_for};
use crate::kernel_delivery::{DeliveredKernel, KernelSwapReport};
use crate::tuning_promotion::{AbEvidence, PromotionDecision, PromotionPolicy};
use crate::{KernelCampaignResult, KernelPromotionError, OperatorId};

const PAIRS: u32 = 5;
const TOKENS: usize = 5;

pub(super) fn request(prompt: &str) -> ProductionGenerationRequest {
    ProductionGenerationRequest {
        prompt: PromptInput::PlainText(prompt.into()),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(TOKENS),
        max_generation_millis: None,
    }
}

pub(super) fn workload(requests: usize) -> KernelTrialWorkload {
    KernelTrialWorkload {
        id: "qwen-decode".into(),
        requests: (0..requests).map(|_| request("hi")).collect(),
        primary: PrimaryLatency::EndToEnd,
    }
}

pub(super) fn config() -> KernelTrialConfig {
    KernelTrialConfig {
        measured_pairs: PAIRS,
        device_memory_bytes: Some(1000),
    }
}

pub(super) fn identity(kernel: &DeliveredKernel) -> KernelBundleIdentity {
    kernel.record.identity().clone()
}

/// What makes a request one a trial refuses.
type Change = fn(&mut ProductionGenerationRequest);

/// The microseconds each clock reading adds.
type Pace = Arc<AtomicU64>;

impl Campaign {
    pub(super) fn free_memory(&self, readings: &[u64]) {
        let script = &self.model.script.script;
        *script.free_memory.lock().unwrap() = readings.iter().copied().collect();
    }

    fn try_begin(
        &mut self,
        candidate: Option<&KernelBundleIdentity>,
        workload: KernelTrialWorkload,
        config: KernelTrialConfig,
    ) -> Result<KernelTrial, KernelTrialError> {
        self.model
            .model
            .begin_kernel_trial(&self.operator, candidate, workload, config)
    }

    /// A trial on a scripted clock. Begin reads 800 bytes of the 1000 free,
    /// and the steps that follow read 500.
    fn begin(
        &mut self,
        candidate: Option<&DeliveredKernel>,
        requests: usize,
    ) -> (KernelTrial, Pace) {
        self.free_memory(&[800, 500]);
        let candidate = candidate.map(identity);
        let mut trial = self
            .try_begin(candidate.as_ref(), workload(requests), config())
            .expect("begins");
        let pace = Pace::new(AtomicU64::new(100));
        let (step, now) = (pace.clone(), AtomicU64::new(0));
        trial.set_clock(Arc::new(move || {
            let step = step.load(Ordering::SeqCst);
            Duration::from_micros(now.fetch_add(step, Ordering::SeqCst) + step)
        }));
        (trial, pace)
    }

    fn step(&mut self, trial: &mut KernelTrial) -> Result<KernelTrialProgress, KernelTrialError> {
        self.model.model.step_kernel_trial(trial)
    }

    fn steps(&mut self, trial: &mut KernelTrial, count: usize) {
        for _ in 0..count {
            self.step(trial).expect("a step");
        }
    }

    fn finish(&mut self, trial: &mut KernelTrial) {
        while !trial.is_finished() {
            self.step(trial).expect("a step");
        }
    }

    fn swaps(&self) -> KernelSwapReport {
        self.model.model.kernel_swap_report()
    }

    /// Captures made since the model was loaded.
    fn captured(&self) -> u64 {
        self.model.executor.counts().0
    }
}

fn bootstrap() -> Bootstrap {
    Bootstrap {
        resamples: DEFAULT_RESAMPLES,
        seed: 7,
    }
}

#[test]
fn a_faster_candidate_is_measured_and_promoted() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let (mut trial, pace) = campaign.begin(Some(&next), 1);
    assert_eq!(
        trial.comparison("early", bootstrap()),
        Err(KernelTrialError::NotFinished)
    );

    let mut progress = Vec::new();
    while !trial.is_finished() {
        // The candidate's clock runs 11% faster.
        let candidate = progress.len() % 2 == 1;
        pace.store(if candidate { 89 } else { 100 }, Ordering::SeqCst);
        progress.push(campaign.step(&mut trial).expect("a step"));
    }
    assert_eq!(progress.len(), 2 + 2 * PAIRS as usize);
    for (index, step) in progress.iter().enumerate() {
        let arm = [Arm::Incumbent, Arm::Candidate][index % 2];
        assert_eq!((step.arm, step.warmup), (arm, index < 2));
        assert_eq!(step.measured_pairs, (index as u32).saturating_sub(1) / 2);
        assert_eq!(step.finished, index == progress.len() - 1);
    }
    for (index, run) in trial.runs().iter().enumerate() {
        let (arm, pace) = [(Arm::Incumbent, 100.0), (Arm::Candidate, 89.0)][index % 2];
        assert_eq!(run.arm, arm);
        // The clock is read at the start, at each token and at the end.
        let end_to_end = pace * (TOKENS + 1) as f64;
        assert!(
            (run.primary_latency_us - end_to_end).abs() < 1e-6,
            "{run:?}"
        );
        assert!((run.p95_latency_us - end_to_end).abs() < 1e-6);
        assert!((run.ttft_us - pace).abs() < 1e-6);
        assert!((run.tpot_us - pace).abs() < 1e-6);
        assert_eq!(run.peak_memory_bytes, 500);
        // Each request ran untimed first.
        assert_eq!((run.errors, run.requests, run.correct), (0, 2, true));
    }
    assert_eq!(campaign.step(&mut trial), Err(KernelTrialError::Over));

    // Refused without losing the runs: a valid id then gives the comparison.
    assert_eq!(
        trial.comparison("not valid", bootstrap()),
        Err(KernelTrialError::InvalidId {
            id: "not valid".into()
        })
    );
    let comparison = trial
        .comparison("measured", bootstrap())
        .expect("comparable");
    assert_eq!(comparison.evidence.gain_permille, 110);
    assert_eq!(comparison.evidence.workload_id, "qwen-decode");
    campaign.assert_serves(Some(&n));
    let record = campaign.submit(comparison.evidence, false);
    assert_eq!(record.decision, PromotionDecision::AutoPromote);
    campaign.assert_serves(Some(&next));
}

/// A finished trial of `n+1` over what serves, whose clock runs 11% faster.
fn faster_candidate(campaign: &mut Campaign) -> KernelTrial {
    let next = campaign.next.clone();
    let (mut trial, pace) = campaign.begin(Some(&next), 1);
    for step in 0.. {
        if trial.is_finished() {
            break;
        }
        pace.store([100, 89][step % 2], Ordering::SeqCst);
        campaign.step(&mut trial).expect("a step");
    }
    trial
}

#[test]
fn a_trial_gives_the_result_that_promotes_its_candidate_on_another_runtime() {
    let mut measured = start();
    let n = measured.n.clone();
    let trial = faster_candidate(&mut measured);
    let result = trial
        .campaign_result("campaign-1", bootstrap())
        .expect("a finished trial");
    let document = result.document().expect("written");
    assert_eq!(KernelCampaignResult::parse(&document), Ok(result.clone()));
    let evidence = trial
        .comparison("campaign-1", bootstrap())
        .expect("comparable")
        .evidence;
    measured.assert_serves(Some(&n));

    // The same bundles, delivered to a second model.
    let mut deciding = start();
    let signature = sign_with(&key(), &document);
    let record = deciding
        .model
        .model
        .submit_campaign_result(&document, Some(&signature), &signers(), FREE_MEMORY, false)
        .expect("admitted");
    assert_eq!(record.decision, PromotionDecision::AutoPromote);
    // What was measured, and the memory of the Runtime that decides.
    assert_eq!(
        record.evidence,
        AbEvidence {
            free_device_memory_bytes: FREE_MEMORY,
            loaded_memory_bytes: record.evidence.loaded_memory_bytes,
            ..evidence
        }
    );
    let next = deciding.next.clone();
    deciding.assert_serves(Some(&next));
    measured.assert_serves(Some(&n));
}

/// Every key of a JSON value, at any depth.
fn json_keys(value: &serde_json::Value, keys: &mut Vec<String>) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                keys.push(key.clone());
                json_keys(child, keys);
            }
        }
        serde_json::Value::Array(items) => {
            items.iter().for_each(|item| json_keys(item, keys));
        }
        _ => {}
    }
}

#[test]
fn the_result_document_leaves_out_the_free_memory_of_the_measuring_machine() {
    let mut measured = start();
    let trial = faster_candidate(&mut measured);
    let result = trial
        .campaign_result("campaign-1", bootstrap())
        .expect("a finished trial");
    let document = result.document().expect("written");
    let read: serde_json::Value = serde_json::from_str(&document).expect("the document is JSON");
    let mut keys = Vec::new();
    json_keys(&read, &mut keys);
    assert!(
        keys.iter().all(|key| !key.contains("free")),
        "a key names free memory: {keys:?}"
    );
    assert!(
        !document.contains("free"),
        "the document mentions free memory: {document}"
    );
}

#[test]
fn a_result_over_the_built_in_kernels_names_no_base() {
    let mut campaign = start();
    let operator = campaign.operator.clone();
    campaign
        .model
        .model
        .swap_kernel_pin(&operator, None, "test")
        .expect("unpins");
    let trial = faster_candidate(&mut campaign);
    let result = trial
        .campaign_result("first", bootstrap())
        .expect("a result");
    assert_eq!(result.based_on, None);
    assert_eq!(
        &result.candidate,
        campaign.next.record.identity().manifest_digest()
    );
}

#[test]
fn a_trial_gives_no_result_before_its_end_nor_of_the_built_in_kernels() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (trial, _) = campaign.begin(Some(&next), 1);
    assert_eq!(
        trial.campaign_result("early", bootstrap()),
        Err(KernelTrialError::NotFinished)
    );
    let (mut trial, _) = campaign.begin(None, 1);
    campaign.finish(&mut trial);
    assert_eq!(
        trial.campaign_result("built-in", bootstrap()),
        Err(KernelTrialError::CandidateIsBuiltIn)
    );
}

#[test]
fn a_trial_changes_nothing_that_serves() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    campaign.assert_serves(Some(&n));
    campaign.model.model.release_unused_kernels();
    let (swaps, promotions) = (campaign.swaps(), campaign.report());

    let (mut trial, _) = campaign.begin(Some(&next), 1);
    for _ in 0..3 {
        campaign.step(&mut trial).expect("a step");
    }
    // The candidate ran last but one: the host is served by `n` in between.
    campaign.assert_serves(Some(&n));
    campaign.finish(&mut trial);

    campaign.model.model.release_unused_kernels();
    let mut after = campaign.swaps();
    after.drains = swaps.drains;
    assert_eq!(after, swaps);
    assert_eq!(campaign.report(), promotions);
    campaign.assert_serves(Some(&n));
}

#[test]
fn the_built_in_kernels_are_a_candidate_and_an_incumbent() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let (mut trial, _) = campaign.begin(None, 1);
    campaign.finish(&mut trial);
    campaign.assert_serves(Some(&n));

    campaign
        .model
        .model
        .swap_kernel_pin(&n.operator, None, "test")
        .expect("unpins");
    let (mut trial, _) = campaign.begin(Some(&n), 1);
    campaign.finish(&mut trial);
    assert!(trial.comparison("back", bootstrap()).is_ok());
    campaign.assert_serves(None);
}

#[test]
fn a_kernel_the_workload_never_dispatches_stops_the_trial() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let wide = campaign.model.width + 1;
    let delivery = delivery_for("wide", 1, wide, wide);
    let other = campaign.model.deliver(&delivery);
    let (mut trial, _) = campaign.begin(Some(&other), 1);
    campaign.step(&mut trial).expect("the incumbent's warm-up");
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::NotDispatched {
            arm: Arm::Candidate
        })
    );
    assert_eq!(campaign.step(&mut trial), Err(KernelTrialError::Over));
    // The error left the pins as they were.
    campaign.assert_serves(Some(&n));
}

/// The model has replayed the prefills of what serves before the trial.
#[test]
fn a_kernel_of_the_prefill_alone_is_seen_when_prefills_replay() {
    let mut model = load();
    model.rows = 8;
    let mut campaign = start_on(model);
    let next = campaign.next.clone();
    let serving = BTreeSet::from([campaign.n.kernel.name.clone()]);
    assert_eq!(campaign.serving(), serving);

    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.finish(&mut trial);
    // Prefills still replay for what serves.
    assert_eq!(campaign.serving(), serving);
}

#[test]
fn only_the_operators_kernels_show_an_arm() {
    let mut campaign = start();
    let n = identity(&campaign.n);
    let kernels = vec![(campaign.n.kernel.clone(), n.clone())];
    let mut foreign = campaign.n.kernel.clone();
    foreign.name = "another operator's".to_owned();
    let other = BTreeSet::from([foreign]);
    let own = BTreeSet::from([campaign.n.kernel.clone()]);
    let arm = Arm::Candidate;
    assert_eq!(dispatch_fault(arm, None, &kernels, &other), None);
    assert_eq!(
        dispatch_fault(arm, None, &kernels, &own),
        Some(KernelTrialError::BuiltInDispatchedDelivered { arm })
    );
    assert_eq!(dispatch_fault(arm, Some(&n), &kernels, &own), None);
    assert_eq!(
        dispatch_fault(arm, Some(&n), &kernels, &other),
        Some(KernelTrialError::NotDispatched { arm })
    );
    let next = identity(&campaign.next);
    assert!(dispatch_fault(arm, Some(&next), &kernels, &own).is_some());
    campaign.assert_serves(Some(&campaign.n.clone()));
}

/// Two bundles name their kernel alike. The incumbent dispatches; the
/// candidate, a kernel of the same name, never does. Only the identity of
/// the kernel tells them apart, so the candidate is refused as not dispatched.
#[test]
fn a_candidate_sharing_the_incumbents_kernel_name_is_not_dispatched() {
    let campaign = start();
    let incumbent = campaign.n.kernel.clone();
    let mut twin = incumbent.clone();
    twin.version.patch += 1;
    assert_eq!(twin.name, incumbent.name);
    assert_ne!(twin, incumbent);
    let kernels = vec![
        (incumbent.clone(), identity(&campaign.n)),
        (twin, identity(&campaign.next)),
    ];
    let dispatched = BTreeSet::from([incumbent]);
    let arm = Arm::Candidate;
    assert_eq!(
        dispatch_fault(arm, Some(&identity(&campaign.next)), &kernels, &dispatched),
        Some(KernelTrialError::NotDispatched { arm })
    );
    assert_eq!(
        dispatch_fault(arm, Some(&identity(&campaign.n)), &kernels, &dispatched),
        None
    );
}

#[test]
fn a_step_releases_nothing() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 2);
    let before = campaign.swaps();
    while !trial.is_finished() {
        campaign.step(&mut trial).expect("a step");
        let now = campaign.swaps();
        // Every request of a step ends, and none of them drains.
        assert_eq!((now.drains, now.releases), (before.drains, before.releases));
    }
}

#[test]
fn recordings_of_both_arms_survive_requests_between_steps() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    while !trial.is_finished() {
        campaign.model.generate();
        let before = campaign.captured();
        campaign.step(&mut trial).expect("a step");
        assert_eq!(campaign.captured(), before, "a measured run recorded");
    }
    // The trial is over: the next drain forgets the candidate's recordings.
    campaign.model.generate();
    assert_eq!(campaign.swaps().old_pin_sets, 0);
    let kernels = super::kernel_delivery_tests::captured(&campaign.model.executor);
    assert!(kernels.values().all(|of| !of.contains(&next.kernel.name)));
    assert!(kernels.values().any(|of| of.contains(&n.kernel.name)));
}

/// A change of pins ends every cached plan, and a step changes them.
#[test]
fn no_plan_is_prepared_in_the_time_of_a_measured_run() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 2);
    let plans = campaign.model.model.graph_cache.clone();
    let before = plans.plan_preparations();
    // A preparation takes a second, and nothing else takes a millisecond.
    let (cache, readings) = (plans.clone(), AtomicU64::new(0));
    trial.set_clock(Arc::new(move || {
        let reading = readings.fetch_add(1, Ordering::SeqCst) + 1;
        Duration::from_micros(cache.plan_preparations() * 1_000_000 + reading)
    }));
    while !trial.is_finished() {
        campaign.model.generate();
        campaign.step(&mut trial).expect("a step");
    }
    assert!(plans.plan_preparations() > before + u64::from(PAIRS));
    for run in trial.runs() {
        assert!(run.p95_latency_us < 1000.0, "{run:?}");
    }
}

#[test]
fn a_dropped_trial_is_forgotten_by_the_next_drain() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    campaign.model.generate();
    assert!(campaign.swaps().old_pin_sets > 0);
    drop(trial);
    campaign.model.generate();
    assert_eq!(campaign.swaps().old_pin_sets, 0);
}

#[test]
fn an_open_session_keeps_its_plans_across_a_trial() {
    let mut campaign = start();
    let (n, next) = (campaign.n.clone(), campaign.next.clone());
    let expected = campaign.model.session(3).committed_tokens().to_vec();
    let mut running = campaign.model.session(1);
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 4);
    let executor = campaign.model.executor.clone();
    executor.state.lock().unwrap().replays.clear();
    campaign.model.decode(&mut running);
    campaign.model.decode(&mut running);
    assert_eq!(
        replayed_kernels(&executor),
        BTreeSet::from([n.kernel.name.clone()])
    );
    assert_eq!(running.committed_tokens(), expected);
}

/// Both models have the same bundles, pins and numbers.
#[test]
fn a_trial_only_runs_on_the_model_that_began_it() {
    let (mut campaign, mut other) = (start(), start());
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    other.free_memory(&[500]);
    assert_eq!(other.step(&mut trial), Err(KernelTrialError::OtherModel));
    campaign.finish(&mut trial);
    assert_eq!(other.step(&mut trial), Err(KernelTrialError::Over));
}

#[test]
fn a_change_of_what_serves_ends_the_trial() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 3);
    campaign
        .model
        .model
        .swap_kernel_pin(&next.operator, None, "test")
        .expect("unpins");
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::ServingChanged)
    );
    assert_eq!(campaign.step(&mut trial), Err(KernelTrialError::Over));
    campaign.assert_serves(None);
}

#[test]
fn a_revoked_candidate_ends_the_trial() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let delivery = campaign.model.bundle("n+2");
    let third = campaign.model.deliver(&delivery);
    let (mut trial, _) = campaign.begin(Some(&third), 1);
    campaign.steps(&mut trial, 3);
    let mut revoking = delivery.trust.clone();
    revoking
        .revoked_manifest_digests
        .insert(crate::kernel_artifact_source::signed_digest_string(
            identity(&third).manifest_digest(),
        ));
    campaign
        .model
        .model
        .runtime
        .revoke_delivered_kernels(&revoking);
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::CandidateRevoked)
    );
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_candidate_with_other_tokens_is_not_comparable() {
    let mut campaign = start();
    let next = campaign.next.clone();
    *campaign.model.executor.skew_kernel.lock().unwrap() = Some(next.kernel.name.clone());
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.finish(&mut trial);
    for run in trial.runs() {
        assert_eq!(run.correct, run.arm == Arm::Incumbent, "{run:?}");
    }
    let refusal = KernelTrialError::Comparison(AbRefusal::CorrectnessFailed { run: 1 });
    assert_eq!(trial.comparison("wrong", bootstrap()), Err(refusal.clone()));
    assert_eq!(trial.campaign_result("wrong", bootstrap()), Err(refusal));
}

#[test]
fn other_tokens_in_the_untimed_pass_make_a_run_incorrect() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    let (executor, readings) = (campaign.model.executor.clone(), Arc::new(AtomicU64::new(0)));
    let (skewed, count) = (executor.clone(), readings.clone());
    trial.set_clock(Arc::new(move || {
        let reading = count.fetch_add(1, Ordering::SeqCst) + 1;
        // The start, each token, then the end of the untimed request.
        if reading == TOKENS as u64 + 2 {
            *skewed.skew_kernel.lock().unwrap() = None;
        }
        Duration::from_micros(reading)
    }));
    campaign.steps(&mut trial, 3);
    *executor.skew_kernel.lock().unwrap() = Some(next.kernel.name.clone());
    readings.store(0, Ordering::SeqCst);
    campaign.step(&mut trial).expect("a step");
    assert_eq!(*executor.skew_kernel.lock().unwrap(), None);
    let correct: Vec<_> = trial.runs().iter().map(|run| run.correct).collect();
    assert_eq!(correct, [true, false]);
}

#[test]
fn a_failed_request_counts_as_an_error_and_a_run_of_failures_stops() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let next = campaign.next.clone();
    // Every step runs per node, so that a submission can be made to fail.
    campaign.model.model.set_step_replay(false);
    let (mut trial, _) = campaign.begin(Some(&next), 2);
    campaign.steps(&mut trial, 2);
    let executor = campaign.model.executor.clone();
    executor.fail_submission_in.store(1, Ordering::SeqCst);
    campaign.step(&mut trial).expect("one request failed");
    // The timed pass is not run after the first pass failed: two requests, one pass.
    let run = trial.runs()[0];
    assert_eq!((run.errors, run.requests, run.correct), (1, 2, true));

    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    // How many submissions a request makes, to fail the timed one's first and
    // not the untimed one's.
    executor.fail_submission_in.store(1000, Ordering::SeqCst);
    campaign.model.generate();
    let left = executor.fail_submission_in.load(Ordering::SeqCst);
    executor
        .fail_submission_in
        .store(1000 - left + 1, Ordering::SeqCst);
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::NoLatency {
            arm: Arm::Incumbent
        })
    );
    campaign.model.model.set_step_replay(true);
    campaign.assert_serves(Some(&n));
}

#[test]
fn a_first_pass_that_fails_is_not_timed_again() {
    let mut campaign = start();
    let next = campaign.next.clone();
    // Every step runs per node, so that a submission can be made to fail.
    campaign.model.model.set_step_replay(false);
    let (mut trial, _) = campaign.begin(Some(&next), 2);
    // The incumbent's warm-up and measured run, then the candidate's warm-up.
    campaign.steps(&mut trial, 3);
    let executor = campaign.model.executor.clone();
    // The candidate's first pass fails its first request, the next submission.
    executor.fail_submission_in.store(1, Ordering::SeqCst);
    // Counts the clock readings of the step: each request reads it at its
    // start and its end, and at each of its tokens.
    let readings = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counter = readings.clone();
    trial.set_clock(Arc::new(move || {
        let call = counter.fetch_add(1, Ordering::SeqCst);
        Duration::from_micros(call * 100)
    }));
    campaign.step(&mut trial).expect("a run");
    let run = trial.runs()[1];
    assert_eq!(run.arm, Arm::Candidate);
    assert_eq!((run.errors, run.requests, run.correct), (1, 2, true));
    // One pass: the failed request reads its start, the one token it drew
    // before it failed and its end (three), the other reads its start, its
    // five tokens and its end (seven). A timed pass would read 14 more.
    assert_eq!(readings.load(Ordering::SeqCst), 10);
}

#[test]
fn the_first_pass_free_memory_counts_towards_the_peak() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    // The first pass reads six times, at the request's start and at each of its
    // five tokens, and its least is 100. The timed pass reads 600 only.
    campaign.free_memory(&[900, 900, 900, 900, 900, 100, 600, 600, 600, 600, 600, 600]);
    campaign.step(&mut trial).expect("a run");
    assert_eq!(trial.runs()[0].peak_memory_bytes, 900);
}

#[test]
fn a_failing_incumbent_warm_up_stops_the_trial() {
    let mut campaign = start();
    let next = campaign.next.clone();
    campaign.model.model.set_step_replay(false);
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    let executor = campaign.model.executor.clone();
    executor.fail_submission_in.store(1, Ordering::SeqCst);
    assert!(matches!(
        campaign.step(&mut trial),
        Err(KernelTrialError::WarmupFailed { index: 0, .. })
    ));
}

#[test]
fn peak_memory_is_the_total_less_the_least_free_seen() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    // One reading a token.
    campaign.free_memory(&[700, 400, 100, 600, 900]);
    campaign.step(&mut trial).expect("a run");
    assert_eq!(trial.runs()[0].peak_memory_bytes, 900);

    campaign.free_memory(&[1000]);
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::DeviceMemoryTotalTooSmall {
            total: 1000,
            free: 1000
        })
    );
}

#[test]
fn memory_that_is_not_reported_is_never_invented() {
    let mut campaign = start();
    let next = identity(&campaign.next);
    assert_eq!(
        campaign
            .try_begin(Some(&next), workload(1), config())
            .expect_err("no free memory"),
        KernelTrialError::NoFreeMemory
    );
    campaign.free_memory(&[500]);
    let no_total = KernelTrialConfig {
        device_memory_bytes: None,
        ..config()
    };
    assert_eq!(
        campaign
            .try_begin(Some(&next), workload(1), no_total)
            .expect_err("no total"),
        KernelTrialError::NoDeviceMemoryTotal
    );
    let mut trial = campaign
        .try_begin(Some(&next), workload(1), config())
        .expect("begins");
    campaign.free_memory(&[]);
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::NoFreeMemory)
    );

    assert_eq!(device_total(16, Some(8)), Some(16));
    assert_eq!(device_total(0, Some(8)), Some(8));
    assert_eq!(device_total(0, Some(0)), None);
}

#[test]
fn a_run_averages_its_requests_and_takes_the_p95_of_their_latencies() {
    let timing = |ttft: f64, tpot: Option<f64>, end: f64| Timing {
        ttft_us: Some(ttft),
        tpot_us: tpot,
        end_to_end_us: end,
    };
    let timings = [
        timing(10.0, Some(1.0), 300.0),
        timing(20.0, Some(3.0), 100.0),
        timing(60.0, None, 200.0),
    ];
    let of = |primary| latencies(&timings, primary).expect("latencies");
    assert_eq!(of(PrimaryLatency::EndToEnd), [200.0, 30.0, 2.0, 300.0]);
    assert_eq!(of(PrimaryLatency::Ttft)[0], 30.0);
    assert_eq!(of(PrimaryLatency::Tpot)[0], 2.0);
    let many: Vec<Timing> = (1..=20)
        .map(|end| timing(1.0, Some(1.0), f64::from(end)))
        .collect();
    assert_eq!(latencies(&many, PrimaryLatency::EndToEnd).unwrap()[3], 19.0);
    assert!(latencies(&[timing(1.0, None, 2.0)], PrimaryLatency::EndToEnd).is_none());
    assert!(latencies(&[], PrimaryLatency::EndToEnd).is_none());
}

#[test]
fn a_hold_stops_promoting_and_not_measuring() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let operator = campaign.operator.clone();
    campaign
        .model
        .model
        .hold_kernel_promotions(&operator, "maintenance")
        .expect("holds");
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.finish(&mut trial);
    let evidence = trial
        .comparison("held", bootstrap())
        .expect("comparable")
        .evidence;
    assert_eq!(
        campaign
            .model
            .model
            .submit_kernel_evidence(&operator, evidence, false),
        Err(KernelPromotionError::Held {
            reason: "maintenance".into()
        })
    );
}

#[test]
fn a_trial_that_cannot_give_evidence_is_refused_at_the_start() {
    let mut campaign = start();
    let (n, next) = (identity(&campaign.n), identity(&campaign.next));
    campaign.free_memory(&[500]);
    let refused = |campaign: &mut Campaign, candidate, workload, config| {
        campaign
            .try_begin(candidate, workload, config)
            .expect_err("refused")
    };
    assert_eq!(
        refused(&mut campaign, Some(&n), workload(1), config()),
        KernelTrialError::CandidateIsIncumbent
    );
    assert_eq!(
        refused(&mut campaign, Some(&next), workload(0), config()),
        KernelTrialError::EmptyWorkload
    );
    let named = KernelTrialWorkload {
        id: "two prompts".into(),
        ..workload(1)
    };
    assert_eq!(
        refused(&mut campaign, Some(&next), named, config()),
        KernelTrialError::InvalidId {
            id: "two prompts".into()
        }
    );
    let named = KernelTrialWorkload {
        id: "qwen-prefill".into(),
        ..workload(1)
    };
    assert_eq!(
        refused(&mut campaign, Some(&next), named, config()),
        KernelTrialError::UnqualifiedWorkload {
            id: "qwen-prefill".into()
        }
    );
    let few = KernelTrialConfig {
        measured_pairs: PromotionPolicy::default().min_runs_per_generation() - 1,
        ..config()
    };
    assert_eq!(
        refused(&mut campaign, Some(&next), workload(1), few),
        KernelTrialError::TooFewPairs {
            required: 5,
            found: 4
        }
    );
    let bad: [(Change, &str); 4] = [
        (
            |request| {
                request.parameters = GenerationParameters {
                    temperature: 1.0,
                    sampling_enabled: true,
                    greedy: false,
                    ..GenerationParameters::default()
                }
            },
            "is not greedy",
        ),
        (
            |request| request.parameters.prefix_scope = Some("shared".into()),
            "takes the step path",
        ),
        (
            |request| request.max_new_tokens = None,
            "does not ask for two new tokens or more",
        ),
        (
            |request| request.max_new_tokens = Some(1),
            "does not ask for two new tokens or more",
        ),
    ];
    for (change, reason) in bad {
        let mut workload = workload(2);
        change(&mut workload.requests[1]);
        assert_eq!(
            refused(&mut campaign, Some(&next), workload, config()),
            KernelTrialError::Request { index: 1, reason }
        );
    }

    let mut unstarted = load();
    let delivery = unstarted.bundle("n");
    let kernel = unstarted.deliver(&delivery);
    let operator: OperatorId = kernel.operator.clone();
    let begin = |model: &mut ProductionLoadedModel| {
        model.begin_kernel_trial(&operator, Some(&identity(&kernel)), workload(1), config())
    };
    assert_eq!(
        begin(&mut unstarted.model).expect_err("not started"),
        KernelTrialError::Promotion(KernelPromotionError::NotStarted)
    );
    unstarted
        .model
        .start_kernel_promotions(&operator, target_of(ARCHITECTURE), policy(), windows())
        .expect("starts");
    assert_eq!(
        begin(&mut unstarted.model).expect_err("no free memory"),
        KernelTrialError::NoFreeMemory
    );
}

#[test]
fn the_evidence_takes_the_free_memory_the_trial_read_at_begin() {
    let mut campaign = start();
    let next = campaign.next.clone();
    // Begin reads 800 free; the readings of the steps are not the evidence's.
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.free_memory(&[900]);
    campaign.finish(&mut trial);
    let comparison = trial
        .comparison("from-begin", bootstrap())
        .expect("comparable");
    assert_eq!(comparison.evidence.free_device_memory_bytes, 800);
    // Total 1000 less the 800 free that begin read: 200 was in use at load.
    assert_eq!(comparison.evidence.loaded_memory_bytes, 200);
}

#[test]
fn a_panic_in_a_warm_up_puts_the_replay_flags_back() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let n = campaign.n.clone();
    campaign.model.model.step_replay.set_enabled(true);
    campaign.model.model.step_replay.set_prefill_enabled(true);
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    // The first pass of a warm-up runs with the replay off: the clock fails then.
    trial.set_clock(Arc::new(|| -> Duration { panic!("the clock fails") }));
    let outcome =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| campaign.step(&mut trial)));
    assert!(outcome.is_err());
    let replay = &campaign.model.model.step_replay;
    assert!(replay.is_enabled());
    assert!(replay.prefill_enabled());
    campaign.assert_serves(Some(&n));
}

#[test]
fn pins_that_cannot_be_put_back_are_reported() {
    let mut campaign = start();
    let n = campaign.n.clone();
    let delivery = campaign.model.bundle("n+2");
    let third = campaign.model.deliver(&delivery);
    let mut revoking = delivery.trust.clone();
    revoking
        .revoked_manifest_digests
        .insert(crate::kernel_artifact_source::signed_digest_string(
            identity(&third).manifest_digest(),
        ));
    campaign
        .model
        .model
        .runtime
        .revoke_delivered_kernels(&revoking);
    // A revoked kernel cannot be pinned again, so putting it back is refused.
    let operator = n.operator.clone();
    assert!(matches!(
        campaign
            .model
            .model
            .runtime
            .leave_trial_arm(&operator, std::slice::from_ref(&third.kernel)),
        Err(crate::kernel_registry::KernelRegistryError::KernelRevoked { .. })
    ));
}

#[test]
fn the_reading_at_a_request_start_counts_towards_the_peak() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    // Six readings for one request of five tokens. The first is taken before
    // the first token, the last at the fifth token: a run that reads only at
    // its tokens never sees the 100 bytes free.
    campaign.free_memory(&[900, 900, 900, 900, 900, 100]);
    campaign.step(&mut trial).expect("a run");
    assert_eq!(trial.runs()[0].peak_memory_bytes, 900);
}

#[test]
fn the_memory_of_a_pass_that_stops_reporting_is_charged() {
    let mut campaign = start();
    let next = campaign.next.clone();
    let script = campaign.model.script.script.clone();
    let (mut trial, _) = campaign.begin(Some(&next), 1);
    campaign.steps(&mut trial, 2);
    campaign.free_memory(&[200]);
    // The clock is read at the request's start, then at its first token: from
    // there the Provider reports no free memory.
    let calls = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counter = calls.clone();
    trial.set_clock(Arc::new(move || {
        let call = counter.fetch_add(1, Ordering::SeqCst);
        if call == 1 {
            script.free_memory.lock().unwrap().clear();
        }
        Duration::from_micros(call * 100)
    }));
    assert_eq!(
        campaign.step(&mut trial),
        Err(KernelTrialError::NoFreeMemory)
    );
    // The reading before the first token was 200 free, and it is charged.
    assert_eq!(trial.most_used(), 800);
}
