//! Swapping generations of `silu-mul` under running requests
//! (`serve-kernel-bundles-and-swap-generations` 4.3 and 4.4). The same scenario
//! runs on a CUDA Device with the real checkpoint and, without a Device, on a
//! tiny model whose prepared kernels a CPU Provider executes: the Reference CPU,
//! which captures no step, and the optimized one, which does.
//!
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml \
//!    a_real_kernel_is_swapped_while_requests_run -- --include-ignored --test-threads=1 --nocapture`

use super::*;
use crate::test_support::INTERMEDIATE_SIZE;
use magnetar_provider_cpu::native::{NativeCpuExecutor, NativeCpuProvider};
use magnetar_runtime::KernelId;
use magnetar_runtime::kernel_registry::RevocationInFlightPolicy;
use magnetar_runtime::{
    DeliveredKernel, FirstNativeStepSession, KernelSwapReport, KernelSwapState,
};

const CYCLES: usize = 100;
const NEW_IDENTITIES: usize = 20;
// A KV store leaked by each cycle of the real model (24 KiB a row, at least 16
// rows) adds up to more than this between cycles 10 and 100.
const MEMORY_BOUND: u64 = 32 * 1024 * 1024;

/// One Provider on which a `silu-mul` image is delivered and swapped.
pub(super) struct Bench<'a> {
    pub(super) provider: String,
    version: String,
    pub(super) device: DeviceId,
    pub(super) architecture: &'a str,
    image: &'a [u8],
    outcome: DifferentialOutcome,
    key: SigningKey,
    width: u64,
    pub(super) prompts: [PromptInput; 4],
    /// Tokens of a full and of a short request.
    pub(super) tokens: usize,
    short: usize,
    load: &'a dyn Fn(RuntimeConfig) -> ProductionLoadedModel,
    pub(super) free_memory: &'a dyn Fn() -> Option<u64>,
    /// Whether the Provider captures steps: a capture then holds the kernels it
    /// launched.
    captures: bool,
    /// How many captures it holds, where it says. On the optimized CPU Provider
    /// this counts the captures that the test wrapper `RunsPreparedKernels`
    /// launched (its own bookkeeping, `launched.captures`), not the capture table
    /// of `NativeCpuExecutor`, which the test cannot read.
    held_captures: &'a dyn Fn() -> Option<usize>,
    /// How many prepared kernels (modules) the Provider holds, where it says.
    prepared_modules: &'a dyn Fn() -> Option<usize>,
}

/// One bundle ready to be delivered.
pub(super) struct Candidate {
    bundle: KernelBundle,
    source: ComponentServedSource,
    descriptor: SourceBundleDescriptor,
    evidence: [KernelQualificationEvidence; 1],
}

/// A step session and the tokens it committed.
struct Running {
    session: FirstNativeStepSession,
    tokens: Vec<u32>,
}

fn start(model: &mut ProductionLoadedModel, prompt: &PromptInput, tokens: usize) -> Running {
    let mut session = model
        .begin_step_session(prompt.clone(), tokens)
        .expect("a step session opens");
    let first = greedy(&model.step_prefill(&mut session).expect("prefill"));
    model
        .step_commit(&mut session, first)
        .expect("prefill commits");
    Running {
        session,
        tokens: vec![first],
    }
}

fn start_all(model: &mut ProductionLoadedModel, bench: &Bench<'_>) -> Vec<Running> {
    bench
        .prompts
        .iter()
        .map(|prompt| start(model, prompt, bench.tokens))
        .collect()
}

/// Decodes the sessions in turn, one token each, until each has `tokens`.
fn advance(model: &mut ProductionLoadedModel, running: &mut [Running], tokens: usize) {
    while running.iter().any(|one| one.tokens.len() < tokens) {
        for one in running.iter_mut().filter(|one| one.tokens.len() < tokens) {
            let token = greedy(&model.step_decode(&mut one.session).expect("decode"));
            model
                .step_commit(&mut one.session, token)
                .expect("decode commits");
            one.tokens.push(token);
        }
    }
}

fn finish(model: &mut ProductionLoadedModel, mut running: Running) {
    model.step_finish(&mut running.session).expect("finishes");
}

/// Four interleaved sessions to their end, with their tokens.
fn sessions(model: &mut ProductionLoadedModel, bench: &Bench<'_>) -> Vec<Vec<u32>> {
    let mut running = start_all(model, bench);
    advance(model, &mut running, bench.tokens);
    running
        .into_iter()
        .map(|mut one| {
            model.step_finish(&mut one.session).expect("finishes");
            one.tokens
        })
        .collect()
}

/// One whole request on the first prompt: its tokens and pinned dispatches.
/// The first one under a set of pins records its steps, so its dispatches are
/// observed; a replayed step reports none.
pub(super) fn generate(
    model: &mut ProductionLoadedModel,
    bench: &Bench<'_>,
    tokens: usize,
) -> (Vec<u32>, BTreeMap<String, usize>) {
    let request = ProductionGenerationRequest {
        prompt: bench.prompts[0].clone(),
        parameters: GenerationParameters::greedy(),
        stop_conditions: StopConditions::default(),
        max_new_tokens: Some(tokens),
        max_generation_millis: None,
    };
    let generation = model
        .generate_streaming(request, None, &mut |_| ControlFlow::Continue(()))
        .expect("the request generates");
    (
        generation.result.output.generated_token_ids,
        pinned_dispatches(generation.observer.observations()),
    )
}

/// A request that dispatches `kernel` and no other pinned one.
fn served_by(
    model: &mut ProductionLoadedModel,
    bench: &Bench<'_>,
    kernel: &DeliveredKernel,
    expected: &[u32],
) -> usize {
    let (tokens, pinned) = generate(model, bench, expected.len());
    assert_eq!(tokens, expected, "{}", kernel.kernel.name);
    assert_eq!(
        pinned.keys().collect::<Vec<_>>(),
        [&kernel.kernel.name],
        "the pinned kernel is the one dispatched"
    );
    pinned[&kernel.kernel.name]
}

/// Checks that the pinned dispatches made were all of `kernel`, and some.
fn assert_dispatches_only(
    counts: &BTreeMap<KernelId, usize>,
    kernel: &DeliveredKernel,
    what: &str,
) {
    assert_eq!(
        counts.keys().collect::<Vec<_>>(),
        [&kernel.kernel],
        "{what}: the pinned kernels dispatched"
    );
    assert!(counts[&kernel.kernel] > 0, "{what}: nothing dispatched");
}

fn state(report: &KernelSwapReport, kernel: &DeliveredKernel) -> KernelSwapState {
    report
        .kernels
        .iter()
        .find(|status| &status.bundle == kernel.record.identity())
        .expect("the kernel is reported")
        .state
}

/// The plans holding a replaced kernel while it drains.
fn holders(report: &KernelSwapReport, kernel: &DeliveredKernel) -> usize {
    match state(report, kernel) {
        KernelSwapState::Draining { holders } => holders,
        other => panic!("{}: {other:?}", kernel.kernel.name),
    }
}

fn pin(model: &mut ProductionLoadedModel, kernel: &DeliveredKernel) {
    model
        .swap_kernel_pin(&kernel.operator, Some(kernel.record.identity()), "test")
        .expect("pins");
}

/// The counters that must be exact: swaps, rollbacks and releases.
fn counters(model: &ProductionLoadedModel) -> (u64, u64, u64) {
    let report = model.kernel_swap_report();
    (report.swaps, report.rollbacks, report.releases)
}

impl Bench<'_> {
    pub(super) fn candidate(&self, revision: &str) -> Candidate {
        let bundle = KernelBundle::sign_revision(
            Fixture::SiluMul,
            1,
            self.width,
            self.architecture,
            self.image,
            revision,
            &self.key,
        )
        .expect("bundles");
        let component = kernel_package(&[&bundle], &[]).expect("the Component");
        let source = ComponentServedSource::new(load(&component)).expect("the listing");
        let descriptor = source.descriptors().expect("lists").remove(0);
        let mut record = evidence(
            Fixture::SiluMul,
            &bundle,
            self.architecture,
            &self.version,
            &ReferenceCpuProvider::new(),
            &self.outcome,
        );
        // Without a Device the Reference CPU is the Provider under test too.
        if record.record.oracle.provider == ProviderBinding::new(self.provider.clone()) {
            record.record.oracle.provider = ProviderBinding::new("stand-in-oracle");
        }
        Candidate {
            bundle,
            source,
            descriptor,
            evidence: [record],
        }
    }

    pub(super) fn deliver(
        &self,
        model: &mut ProductionLoadedModel,
        candidate: &Candidate,
    ) -> DeliveredKernel {
        model
            .deliver_kernel(
                &KernelDeliveryRequest {
                    source: &candidate.source,
                    descriptor: &candidate.descriptor,
                    limits: SourceReadLimits::default(),
                    trust: &trust(&candidate.bundle),
                    signature: Some(&candidate.bundle.signature),
                    evidence: &candidate.evidence,
                    operator: Fixture::SiluMul.operator(),
                    provider: ProviderBinding::new(self.provider.clone()),
                    device: DeviceBinding::new(self.device.clone()),
                },
                &mut || 0,
            )
            .expect("the bundle is delivered")
    }

    /// A model that permits the fixture's kernels and pins `pinned`.
    pub(super) fn model(
        &self,
        pinned: &Candidate,
        policy: Option<RevocationInFlightPolicy>,
    ) -> ProductionLoadedModel {
        let kernels = [(Fixture::SiluMul, &pinned.bundle)];
        let mut config = configuration(&self.provider, &kernels, None);
        match policy {
            Some(policy) => config.kernel_revocation_in_flight = policy,
            // Every pin then comes from a swap.
            None => config.kernel_pins.clear(),
        }
        (self.load)(config)
    }
}

fn swap_under_load(bench: &Bench<'_>) {
    let n = bench.candidate("n");
    let next = bench.candidate("n+1");
    let mut model = bench.model(&n, None);
    let operator = Fixture::SiluMul.operator();

    // 1. The built-in kernel.
    let reference = sessions(&mut model, bench);
    let (whole, pinned) = generate(&mut model, bench, bench.tokens);
    assert!(pinned.is_empty(), "{pinned:?}");
    let (short, _) = generate(&mut model, bench, bench.short);
    println!(
        "[swap] reference: {} interleaved sessions of {} tokens on the built-in kernel: \
         {reference:?}",
        reference.len(),
        reference[0].len()
    );

    // 2. N+1 is prepared and promoted while four requests decode on N.
    let first = bench.deliver(&mut model, &n);
    pin(&mut model, &first);
    let on_n = served_by(&mut model, bench, &first, &whole);
    let mut running = start_all(&mut model, bench);
    advance(&mut model, &mut running, bench.tokens / 4);
    let started = Instant::now();
    let second = bench.deliver(&mut model, &next);
    let preparation = millis(started.elapsed());
    assert_ne!(first.kernel.name, second.kernel.name);
    let report = model.kernel_swap_report();
    assert_eq!(state(&report, &first), KernelSwapState::Pinned);
    assert_eq!(state(&report, &second), KernelSwapState::Prepared);
    advance(&mut model, &mut running, bench.tokens / 4 + 1);
    pin(&mut model, &second);
    assert_eq!(
        model.end_kernel_rollback(&operator).as_ref(),
        Some(first.record.identity())
    );
    // A prefill and a decode plan each.
    let draining = |holders| KernelSwapState::Draining { holders };
    let draining_holders = holders(&model.kernel_swap_report(), &first);
    assert_eq!(draining_holders, 8);
    // The dispatches of the requests begun before the promotion, so far.
    let at_promotion: Vec<usize> = running
        .iter()
        .map(|one| {
            one.session
                .pinned_kernel_dispatches()
                .get(&first.kernel)
                .copied()
                .unwrap_or(0)
        })
        .collect();
    advance(&mut model, &mut running, bench.tokens);
    let on_next = served_by(&mut model, bench, &second, &whole);
    // A request begun after the promotion dispatches the new kernel only.
    let mut fresh = vec![start(&mut model, &bench.prompts[0], bench.tokens)];
    advance(&mut model, &mut fresh, bench.tokens);
    assert_dispatches_only(
        fresh[0].session.pinned_kernel_dispatches(),
        &second,
        "a request begun after the swap",
    );
    finish(&mut model, fresh.remove(0));
    assert_eq!(
        sessions(&mut model, bench),
        reference,
        "new requests on N+1"
    );
    let open = running.len();
    for (index, one) in running.into_iter().enumerate() {
        // Begun before the promotion: the steps after the swap still dispatch
        // the old kernel, and never the new one.
        let counts = one.session.pinned_kernel_dispatches();
        assert_dispatches_only(
            counts,
            &first,
            &format!("session {index}, begun before the swap"),
        );
        // A replayed capture dispatches none, so the steps after the swap are
        // counted only where the Provider runs them (not on captures).
        if !bench.captures {
            assert!(
                counts[&first.kernel] > at_promotion[index],
                "session {index}: no dispatch of the old kernel after the swap"
            );
        }
        let report = model.kernel_swap_report();
        assert_eq!(state(&report, &first), draining(2 * (open - index)));
        assert_eq!(report.releases, 0);
        assert_eq!(one.tokens, reference[index], "session {index}");
        finish(&mut model, one);
    }
    let report = model.kernel_swap_report();
    assert_eq!(state(&report, &first), KernelSwapState::Released);
    assert_eq!(counters(&model), (2, 0, 1));
    println!(
        "[swap] promote: N+1 prepared in {preparation:.2} ms under {} sessions; their {} tokens \
         unchanged; N draining with {draining_holders} holders, released by the last finish \
         (releases {}); dispatches of N {on_n}, of N+1 {on_next}",
        open,
        reference[0].len(),
        report.releases
    );

    // 3. Back to the previous kernel within the window.
    let first = bench.deliver(&mut model, &n);
    let previous = model
        .swap_kernel_pin(&operator, Some(first.record.identity()), "test")
        .expect("pins")
        .expect("N+1 was pinned");
    assert_eq!(&previous, second.record.identity());
    assert_eq!(
        state(&model.kernel_swap_report(), &second),
        KernelSwapState::KeptForRollback
    );
    served_by(&mut model, bench, &first, &whole);
    model
        .swap_kernel_pin(&operator, Some(&previous), "test")
        .expect("rolls back");
    let report = model.kernel_swap_report();
    assert_eq!(state(&report, &second), KernelSwapState::Pinned);
    assert_eq!(state(&report, &first), KernelSwapState::KeptForRollback);
    assert_eq!(counters(&model), (4, 1, 1));
    served_by(&mut model, bench, &second, &whole);
    assert_eq!(sessions(&mut model, bench), reference, "after the rollback");
    let (swaps, rollbacks, releases) = counters(&model);
    println!(
        "[swap] rollback: swaps {swaps}, rollbacks {rollbacks}, releases {releases}; same \
         tokens before and after ({} sessions of {} tokens)",
        reference.len(),
        reference[0].len()
    );

    // 4. Two requests cancelled while the replaced kernel drains.
    let mut running = start_all(&mut model, bench);
    advance(&mut model, &mut running, bench.tokens / 4);
    pin(&mut model, &first);
    model.end_kernel_rollback(&operator);
    let before_cancel = holders(&model.kernel_swap_report(), &second);
    assert_eq!(before_cancel, 8);
    advance(&mut model, &mut running, bench.tokens / 2);
    let mut seen = vec![before_cancel];
    for (index, holders_asserted) in [(2, 6), (0, 4)] {
        let mut one = running.remove(index);
        model.step_cancel(&mut one.session).expect("cancels");
        let report = model.kernel_swap_report();
        let now = holders(&report, &second);
        assert_eq!(now, holders_asserted);
        seen.push(now);
        assert_eq!(report.releases, 1);
    }
    advance(&mut model, &mut running, bench.tokens);
    let others = running.len();
    for (one, index) in running.into_iter().zip([1, 3]) {
        assert_eq!(model.kernel_swap_report().releases, 1);
        assert_eq!(one.tokens, reference[index], "session {index}");
        finish(&mut model, one);
    }
    assert_eq!(
        state(&model.kernel_swap_report(), &second),
        KernelSwapState::Released
    );
    assert_eq!(counters(&model), (5, 2, 2));
    served_by(&mut model, bench, &first, &whole);
    println!(
        "[swap] cancel mid-drain: {} of {} sessions cancelled, holders {seen:?}; released after \
         the {} others finished with the reference tokens ({} tokens each)",
        seen.len() - 1,
        reference.len(),
        others,
        reference[0].len()
    );

    // 6. Churn between two kernels, then a new identity each time.
    let second = bench.deliver(&mut model, &next);
    let mut free_early = None;
    let mut captures_early = None;
    let mut modules_early = None;
    let (swaps0, rollbacks0, releases0) = counters(&model);
    let started = Instant::now();
    for cycle in 1..=CYCLES {
        for kernel in [&second, &first] {
            pin(&mut model, kernel);
            served_by(&mut model, bench, kernel, &short);
        }
        assert_eq!(model.kernel_swap_report().old_pin_sets, 0, "cycle {cycle}");
        if cycle == 10 {
            free_early = (bench.free_memory)();
            captures_early = (bench.held_captures)();
            modules_early = (bench.prepared_modules)();
        }
    }
    assert_eq!((bench.held_captures)(), captures_early, "captures leak");
    assert_eq!(
        (bench.prepared_modules)(),
        modules_early,
        "modules leak: the Provider's prepared kernels after {CYCLES} cycles"
    );
    let cycles_s = started.elapsed().as_secs_f64();
    let free_late = (bench.free_memory)();
    // Every swap but the first went back to the kernel kept.
    let (swaps, rollbacks, releases) = counters(&model);
    assert_eq!(
        (swaps, rollbacks, releases),
        (205, 201, 2),
        "after {CYCLES} cycles"
    );
    let old_pin_sets = model.kernel_swap_report().old_pin_sets;
    let memory = |early: Option<u64>, late: Option<u64>| {
        let (Some(early), Some(late)) = (early, late) else {
            return "free memory not reported".to_owned();
        };
        assert!(
            early.abs_diff(late) <= MEMORY_BOUND,
            "free Device memory went from {early} to {late} bytes"
        );
        format!(
            "free memory {:.1} MiB, then {:.1} MiB",
            early as f64 / 1_048_576.0,
            late as f64 / 1_048_576.0
        )
    };
    println!(
        "[swap] {CYCLES} cycles in {cycles_s:.1} s: swaps +{}, rollbacks +{}, releases +{}, \
         {old_pin_sets} old pin sets; after cycles 10 and {CYCLES}: {}",
        swaps - swaps0,
        rollbacks - rollbacks0,
        releases - releases0,
        memory(free_early, free_late)
    );

    let started = Instant::now();
    let mut last = first.clone();
    let mut candidate = None;
    for index in 0..NEW_IDENTITIES {
        let candidate = candidate.insert(bench.candidate(&format!("cycle-{index}")));
        last = bench.deliver(&mut model, candidate);
        pin(&mut model, &last);
        served_by(&mut model, bench, &last, &short);
        // The first swap keeps N and lets N+1 go.
        assert_eq!(model.kernel_swap_report().releases, 3 + index as u64);
    }
    model.end_kernel_rollback(&operator);
    assert_eq!(counters(&model), (225, 201, 23));
    let report = model.kernel_swap_report();
    let releases = report.releases;
    assert_eq!(report.kernels.len(), 2 + NEW_IDENTITIES);
    let held: Vec<_> = report
        .kernels
        .iter()
        .filter(|status| status.state != KernelSwapState::Released)
        .collect();
    assert_eq!(held.len(), 1, "{held:?}");
    assert_eq!(state(&report, &last), KernelSwapState::Pinned);
    assert_eq!(report.old_pin_sets, 0);
    println!(
        "[swap] {NEW_IDENTITIES} new identities in {:.1} s: {releases} releases, {} kernels \
         still held; {}",
        started.elapsed().as_secs_f64(),
        held.len(),
        memory(free_late, (bench.free_memory)())
    );
    model.unload().expect("unloads");

    // 7. The Provider prepares a bundle once: a model that goes, unloaded or
    // dropped, gives back the kernel it still pins.
    let candidate = candidate.expect("a candidate");
    let models = [true, false, true];
    let modules_before = (bench.prepared_modules)();
    let mut dispatched = Vec::new();
    for unload in models {
        let mut model = bench.model(&candidate, None);
        let again = bench.deliver(&mut model, &candidate);
        pin(&mut model, &again);
        dispatched.push(served_by(&mut model, bench, &again, &short));
        if unload {
            model.unload().expect("unloads");
        } else {
            drop(model);
        }
        let left = (bench.held_captures)();
        assert!(left.is_none_or(|left| left == 0), "{left:?} captures left");
        let modules = (bench.prepared_modules)();
        assert_eq!(
            modules, modules_before,
            "prepared kernels left once a model goes (unloaded: {unload})"
        );
    }
    println!(
        "[swap] the pinned kernel is delivered again to the {} models loaded next, dispatched \
         {dispatched:?} times",
        dispatched.len()
    );

    // 5. Revocation in the middle of a session, under each policy.
    for policy in [
        RevocationInFlightPolicy::AllowToComplete,
        RevocationInFlightPolicy::CancelIfSafe,
        RevocationInFlightPolicy::FailClosed,
        RevocationInFlightPolicy::ProviderSpecific,
    ] {
        revoke_in_flight(bench, &n, policy, &reference[0], &whole);
    }
}

fn revoke_in_flight(
    bench: &Bench<'_>,
    n: &Candidate,
    policy: RevocationInFlightPolicy,
    reference: &[u32],
    whole: &[u32],
) {
    let mut model = bench.model(n, Some(policy));
    let kernel = bench.deliver(&mut model, n);
    // Two requests, so that a capturing Provider has recorded the steps.
    served_by(&mut model, bench, &kernel, whole);
    assert_eq!(generate(&mut model, bench, bench.tokens).0, whole);
    let mut running = [start(&mut model, &bench.prompts[0], bench.tokens)];
    advance(&mut model, &mut running, bench.tokens / 2);
    let [mut one] = running;

    let revoked = trust(&n.bundle).revoke_key(n.bundle.signature.key_id.clone());
    let revocations = model.revoke_delivered_kernels(&revoked);
    assert_eq!(revocations.len(), 1, "one delivered kernel");
    let held = match &revocations[0].release_error {
        Some(KernelPreparationError::InUse) => true,
        None => false,
        Some(error) => panic!("{policy:?}: release failed: {error:?}"),
    };
    assert_eq!(held, bench.captures, "{policy:?}: held by a capture");

    let outcome = if policy == RevocationInFlightPolicy::AllowToComplete {
        advance(&mut model, std::slice::from_mut(&mut one), bench.tokens);
        assert_eq!(one.tokens, reference);
        let outcome = format!("completed with the reference's {} tokens", one.tokens.len());
        finish(&mut model, one);
        outcome
    } else {
        let error = model
            .step_decode(&mut one.session)
            .expect_err("the next step is refused");
        match policy {
            RevocationInFlightPolicy::CancelIfSafe => {
                assert_eq!(error, InferenceApiError::GenerationCancelled);
            }
            _ => assert_eq!(
                error,
                InferenceApiError::KernelRevoked {
                    kernel: kernel.kernel.stable_key()
                }
            ),
        }
        assert_eq!(one.tokens, reference[..one.tokens.len()]);
        format!("next step refused: {error}")
    };

    let report = model.kernel_swap_report();
    assert_eq!(state(&report, &kernel), KernelSwapState::Released);
    assert!(report.kernels[0].revoked);
    assert_eq!((report.revocations, report.releases), (1, 1), "{policy:?}");
    let (tokens, pinned) = generate(&mut model, bench, bench.tokens);
    assert_eq!(tokens, whole, "{policy:?}: the built-in kernel serves");
    assert!(pinned.is_empty(), "{policy:?}: {pinned:?}");
    println!(
        "[swap] revoke {policy:?}: {outcome}; held by a capture at revocation: {held}; {:?}",
        state(&report, &kernel)
    );
    model.unload().expect("unloads");
}

/// Runs `scenario` on the first CUDA Device with the real checkpoint.
pub(super) fn on_a_device(scenario: impl FnOnce(&Bench<'_>)) {
    let cuda = Arc::new(CudaProvider::new());
    assert!(cuda.is_available(), "no CUDA Device");
    let device = cuda.devices()[0].id().clone();
    let target = cuda
        .kernel_preparation_api()
        .expect("the CUDA Provider prepares precompiled kernels")
        .capability()
        .targets
        .into_iter()
        .find(|target| target.device == DeviceBinding::new(device.clone()))
        .expect("the first Device takes precompiled kernels");
    let checkpoint = load_real_checkpoint(NEW_TOKENS);
    let fixture = production_model_fixture(
        checkpoint.ingested.manifest.clone(),
        checkpoint.tokenizer_metadata,
        checkpoint.tokenizer,
    )
    .expect("the checkpoint's fixture");
    let width = fixture.config.architecture.intermediate_size;
    let key = ephemeral_key();
    let image = compile_cubin(Fixture::SiluMul.source(), &target.architecture)
        .unwrap_or_else(|error| panic!("{error}"));
    let outcome = qualify(
        cuda.as_ref(),
        &ReferenceCpuProvider::new(),
        Fixture::SiluMul,
        &image,
        &target,
        [1, width],
        &key,
    )
    .outcome;
    let load = |config| {
        load_configured(config, || {
            ProductionLoadedModel::load_with_component(
                fixture.clone(),
                checkpoint.ingested.payload_source.as_ref(),
                checkpoint.trust_store.clone(),
                Arc::new(WithoutGatedMatmul(cuda.clone())),
                Some(checkpoint.component.clone()),
            )
        })
    };
    let free_memory = || {
        Some(
            cuda.free_memory_bytes(&device)
                .expect("CUDA reports free memory"),
        )
    };
    let text = |prompt: &str| PromptInput::PlainText(prompt.into());
    scenario(&Bench {
        provider: cuda.metadata().name,
        version: cuda.metadata().version,
        device: device.clone(),
        architecture: &target.architecture,
        image: &image,
        outcome,
        key,
        width,
        prompts: [
            text(REAL_PROMPT),
            text("Water boils at"),
            text("def add(a, b):"),
            text("Once upon a time,"),
        ],
        tokens: NEW_TOKENS,
        short: 8,
        load: &load,
        free_memory: &free_memory,
        captures: true,
        held_captures: &|| None,
        prepared_modules: &|| None,
    });
}

/// Runs `scenario` on a tiny model whose prepared kernels `cpu` executes.
pub(super) fn without_a_device(cpu: impl Provider + 'static, scenario: impl FnOnce(&Bench<'_>)) {
    let provider = prepares_kernels(cpu);
    let load = tiny_model(provider.clone());
    let ids = |ids: &[u32]| PromptInput::TokenIds(ids.to_vec());
    scenario(&Bench {
        provider: provider.metadata().name,
        version: provider.metadata().version,
        device: provider.devices()[0].id().clone(),
        architecture: "sm_86",
        image: b"stands in for a CUBIN",
        outcome: DifferentialOutcome::matching(),
        key: ephemeral_key(),
        width: INTERMEDIATE_SIZE,
        prompts: [
            ids(&[2, 9, 4, 7]),
            ids(&[3, 5]),
            ids(&[6, 8, 10]),
            ids(&[11, 12, 13]),
        ],
        tokens: 8,
        short: 4,
        load: &load,
        free_memory: &|| None,
        captures: provider
            .execution_api()
            .expect("the CPU Provider executes")
            .supports_step_capture(),
        held_captures: &|| Some(provider.step_captures()),
        prepared_modules: &|| Some(provider.prepared_modules()),
    });
}

#[test]
#[ignore = "needs a CUDA Device, NVRTC and the real checkpoint"]
fn a_real_kernel_is_swapped_while_requests_run() {
    on_a_device(swap_under_load);
}

#[test]
fn a_kernel_is_swapped_while_requests_run_without_a_device() {
    without_a_device(ReferenceCpuProvider::new(), swap_under_load);
}

/// The same with steps captured and replayed, as on a Device.
#[test]
fn a_kernel_is_swapped_while_the_optimized_cpu_replays_its_captures() {
    let executor = NativeCpuExecutor::with_settings(true, false, 2);
    assert!(executor.supports_step_capture());
    without_a_device(NativeCpuProvider::with_executor(executor), swap_under_load);
}
