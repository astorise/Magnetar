Status: **In progress (RFC lot 2).** Tasks 1.1 to 1.4, 3.3 to 3.5, 4.1 to 4.3 and 5.1 to 5.4 are done. Requires lots 0 and 1.

## 1. WIT and host

- [x] 1.1 `magnetar-runtime/wit/kernel-source.wit` (design D1). WIT validation; old/new linking tests showing every existing Component still links.
  - `quality / wit` validates the file and checks that the checked-in fixture conforms to its world, and `magnetar-engine` loads and calls that fixture. No other package changed. The existing tests of `magnetar-engine` and `magnetar-runtime` link and run every other checked-in Component, except `olmo-real.component.wasm`, which `integration-tests/production-loading` runs (`tests_olmo3_logits.rs`).
- [x] 1.2 `magnetar-engine`: instantiate a kernel-package Component with an empty linker, `StoreLimits`, per-call fuel and epoch deadline, after Component trust verification.
- [x] 1.3 A `ComponentServedSource` implementing the lot 0 `KernelArtifactSource` over `list-bundles` and `read-chunk`.
- [x] 1.4 Resolution of `resolvable` descriptors by manifest digest from operator-configured sources (`kernel_sources`). Delivery refuses a local directory that no configured source names, through `ArtifactSourceAuthority`. With no configured source, no request is made and no source is read.
  - Note: `Runtime::resolve_kernel_bundle`, tested in `magnetar-runtime/src/kernel_bundle_directory/tests.rs` and `tests_external_kernel.rs` (`the_runtime_accepts_a_fixture_bundle_with_the_bench_evidence`). The only sources are local directories: there is no OCI client.
  - Note (2026-12-28): an OCI image layout is now a source too (`magnetar-runtime/src/kernel_bundle_layout.rs`). It is a local directory. There is still no registry client.
- [ ] 1.5 `components/kernel-package-fixture` (test-only): embeds the lot 1 bundles and lists one resolvable bundle.
  - Note: there is no checked-in Component of the lot 1 bundles. `tools/kernel-bundle-fixture` writes one at run time (`component::kernel_package`) from bundles compiled on the machine; the Device test embeds `silu-mul` and names `rmsnorm` (run 51790115513: a Component of 10,392 bytes, loaded in 6.0 ms, its bundle read in 0.05 ms). The checked-in fixture (`tools/component-fixtures/kernel-package`) embeds a small signed test bundle.

## 2. Generation leases and swap

- [ ] 2.1 `GenerationRef` leases held by Ready Plans and in-flight request plans; released on drop, release, completion or cancellation. Step captures hold no lease: a recording is dropped before the kernel it launches.
- [ ] 2.2 Drain: a retired generation is destroyed, and its module released, only at zero leases and per its rollback window.
- [ ] 2.3 Capture keys (CUDA pooled decode and prefill captures, CPU captures) include the generation set. A step resolved to another generation records a new capture.
- [ ] 2.4 Promotion publishes a revision without mutating plans. Rollback re-promotes within the window. Revocation follows `RevocationInFlightPolicy`.
- [ ] 2.5 Observability: lease counts per generation, draining generations, promotions, rollbacks and revocations, with bundle identities and no payload data.
  - Note (2.1 to 2.5 stay unticked): `magnetar-runtime/src/kernel_generation_leases.rs`, removed since (note of 2026-12-28), was a pure model of the leases, drain, capture keys, promotion, rollback, revocation and counters. Nothing live went through it. What is live is in the notes below.
  - Note (2026-12-25, 2.3): the Runtime's pooled decode, bucketed prefill and per-request recordings and its decode programs are bound to the plan's pin set, so a step under another pin set records again. This covers external kernels chosen by a pin, not generations of one `KernelId`, and Provider capture keys are unchanged. Not run on CUDA or on the optimized CPU Provider.
  - Note (2026-12-25, 2.1 and 2.2): live in `ProductionLoadedModel`: a request's plans hold their pin set, and a replaced or revoked delivered kernel is released once no set in use contains it, after the recordings of unused sets and outside the rollback window of one bundle per operator. Missing: `GenerationRef` leases, leases by captures (a capture is dropped instead), and any of this for a host driving a `Runtime` alone or for generations of one `KernelId`. Tested with a scripted Provider, not run on CUDA.
  - Note (2026-12-25, 2.4): a change of pin is the live promotion and swapping back the rollback, within the window. A revocation reaches a step session at its next step under `RuntimeConfig::kernel_revocation_in_flight`: it completes without the kernel, is cancelled or fails; `ProviderSpecific` fails closed. Missing: promotion of a prepared generation. Tested with a scripted Provider, not run on CUDA.
  - Note (2026-12-25, 2.4): an accepted promotion (task 3.4) now swaps the pin of a delivered bundle. Still missing: promotion of generations of one `KernelId`.
  - Note (2026-12-25, 2.5): `kernel_swap_report` lists each delivered kernel with its bundle, operator, state and the plans holding it while it drains, and counts swaps, rollbacks, revocations and releases. Missing: promotions, and counts per generation of one `KernelId`.
  - Note (2026-12-25, 2.5): `kernel_promotion_report` gives an operator's promotion decisions, rollbacks and barred bundles. Still missing: counts per generation of one `KernelId`.
  - Note (2026-12-28): `kernel_generation_leases.rs` and its tests, cited above, are removed (design D3). Where its rules are tested on the live path, in `magnetar-runtime/src/first_native_runtime/`:
    - a kernel is released only once nothing holds it, at a request's end, cancellation or drop: `kernel_release_tests.rs` (`a_replaced_kernel_waits_for_every_request_that_holds_it`, `an_abandoned_session_holds_no_kernel`);
    - a cached recording does not keep a kernel, and is not replayed under other kernels: `recordings_of_a_replaced_set_stay_until_it_has_no_holder` there, `a_pooled_recording_is_replayed_only_under_its_pins` and `a_requests_capture_is_not_replayed_under_other_pins` in `kernel_delivery_tests.rs`;
    - a promotion changes no running plan, and a rollback works within its window only: `a_swap_leaves_each_request_on_its_generation` there, `an_operator_can_roll_back_within_the_rollback_window` and `the_end_of_the_rollback_window_releases_the_replaced_kernel` in `kernel_promotion_tests.rs`;
    - each revocation policy at a step boundary: `session_steps/tests/revocation_tests.rs`;
    - a hundred swaps leave nothing behind: `repeated_swaps_leave_nothing_behind` in `kernel_release_tests.rs`;
    - a revoked kernel cannot be pinned again: `a_revoked_pin_returns_selection_to_the_built_in` in `magnetar-kernel/src/kernel_measured_selection/tests.rs`.

    The other removed tests have no live counterpart by name: releasing a lease twice, acquiring all of a set or none, step and window arithmetic, refused phases, a rollback without a previous generation, revoking twice, the expected target of a promotion or a rollback, a capture replayed under a policy that lets work complete, and the model's counters.

## 3. Promotion policy (design D6)

- [ ] 3.1 Hardware target identity (Provider, Device architecture or CPU model with features, driver or runtime major version); evidence and promotions keyed on it.
  - Note: `HardwareTarget` in `magnetar-runtime/src/tuning_promotion.rs`; `decide_promotion` and `TargetPromotionController` refuse evidence for another target. Not wired: no Provider reports its target from a real device, so the task stays unticked.
  - Note (2026-12-25): `Runtime::start_kernel_promotions` checks the target's Provider and architecture against what is registered. Missing: no Provider reports its driver version or a CPU's features, so those are the caller's word, and a pin is per operator, not per target.
  - Note (2026-12-28): `Provider::hardware_identity` reports a Device's architecture (or CPU model with features) and its driver's major version, `Runtime::hardware_target` makes the target of it, and `start_kernel_promotions` refuses any other. A Provider that reports nothing still leaves the caller's word. Missing: a pinned Provider that reports.
- [ ] 3.2 Interleaved A/B comparison on a qualified workload, off the token path:
  - a policy minimum of 10 runs per generation;
  - a bootstrap 95% interval of the relative gain on the primary latency metric;
  - guarded metrics (TTFT, TPOT, p95, peak memory, error rate) with a 2% default tolerance;
  - correctness checks.
  - Note (2026-12-20): `compare_interleaved` in `magnetar-runtime/src/ab_comparison.rs` takes the alternating runs of both arms and returns the `AbEvidence` that `decide_promotion` consumes. It computes the gain and its 95 percent interval (a percentile bootstrap with a seeded SplitMix64 generator, the seed and resample count recorded in the result, rounding toward the conservative side), a regression and significance per guarded metric (error rate as an absolute increase), and it refuses unbalanced or non-alternating runs, runs below the policy minimum, a failed correctness check, a zero baseline and non-finite samples. The minimum is the policy's (5 by owner decision A6 by default; 10 is a deployment tightening, see 3.3). Not wired: no workload produces interleaved runs and no Provider reports them, so the task stays unticked.
  - Note (2026-12-25): `Runtime::submit_kernel_evidence` takes the result and swaps the pin. Missing: nothing runs a workload or measures it; the caller does.
  - Note (2026-12-26): `ProductionLoadedModel::begin_kernel_trial` and `step_kernel_trial` (`magnetar-runtime/src/first_native_runtime/kernel_trial.rs`) run the workload on both arms, one run a step when the caller asks, and give the `AbComparison`. Tested with a scripted Provider, clock and free memory. Missing: no GPU run; nothing decides when to measure or checks that a workload is a qualified one; the free memory at load is the caller's word.
  - Note (2026-12-26): `a_loaded_model_measures_real_kernels` (`integration-tests/production-loading/src/tests_external_kernel/trial.rs`, group `external-kernel` of the GPU smoke test) compares `silu-mul` with the built-in kernel on Qwen2.5-0.5B, then one image with itself under two identities. The same scenario passes without a Device on a tiny model.
  - Note (2026-12-28): it passed on an RTX 3060 (run 52244288748, 10 runs an arm of two short prompts of 32 tokens, a request of the host between every two steps). `silu-mul` against the built-in kernel: median TPOT 4.272 against 4.252 ms, gain 0.6 % (95 % interval -0.8 to 3.0 %), rejected for a TTFT regression of 7.0 %. One image under two identities: gain 0.9 % (-0.6 to 3.6 %), rejected as not significant.
  - The TTFT is not a fair comparison, so this stays unticked. The candidate's median TTFT is 1.7 ms above the incumbent's in both, the second with the same image. The cause is not known. It is not the plans: each arm prepares them again once a step, as each change of pins gives the registry a new revision. That is in the TTFT of both arms, 27 to 30 ms against 11 ms for a request whose plans are cached. One difference is left: the host's request before each step runs under the incumbent's pins.
  - Note (2026-12-28): a measured run now runs the workload twice and times the second pass, so both arms start from prepared plans whatever the host ran before. On the same card (run 52253968554, the same workload), `silu-mul` against the built-in kernel: median TPOT 4.268 against 4.267 ms, median TTFT 11.32 against 11.47 ms, gain -0.4 % (95 % interval -1.0 to 0.1 %). One image under two identities: 4.284 against 4.270 ms, 11.58 against 11.68 ms, gain -0.3 % (-0.7 to 0.2 %). Both are rejected as not significant, and no guarded metric regresses. Why the untimed pass took longer in the candidate's arm was not isolated. Missing: nothing decides when to measure, and nothing checks that a workload is a qualified one, so this stays unticked.
- [x] 3.3 Bands: automatic promotion at 10% or more; manual promotion offered from 5% to below 10%; none below 5%; each decision recorded with its evidence.
  - Note: `decide_promotion` in `tuning_promotion.rs`, integer permille, exact boundaries; `PromotionRecord` keeps the evidence. The gain and its 95% lower bound are inputs: `compare_interleaved` (task 3.2) computes them. Minimum runs are 5 per owner decision A6, the floor this policy enforces; 10 is a valid deployment tightening.
- [x] 3.4 Automatic rollback within the observation and rollback windows, recorded with its reason, and a bar on automatic re-promotion until new evidence.
  - Note: `TargetPromotionController` (tick counter, no wall clock) rolls back inside the observation window, records the reason, and bars the generation until a new evidence id.
  - Note (2026-12-25): `kernel_delivery/promotion.rs` drives the live pin from the controller: a regression swaps the previous bundle back (the built-in kernels if it can no longer be pinned), the regressed kernel drains and is released, and the end of the rollback window releases the kernel replaced. The caller observes and advances the ticks, and the bar lasts as long as the Runtime. Tested with a scripted Provider, not run on CUDA.
- [x] 3.5 Tests with scripted measurements:
  - 11% significant (automatic); 12% not significant (refused); 7% (manual only); 3% (refused);
  - 12% with a significant 8% memory regression (refused);
  - evidence from another target (refused);
  - a regression after promotion (rolled back and barred).
  - Note (2026-12-25): `magnetar-runtime/src/first_native_runtime/kernel_promotion_tests.rs`: the measurements go through `compare_interleaved` and `submit_kernel_evidence` on a production model with a scripted Provider, and check which kernel serves.

## 4. Adversarial and concurrency tests

- [x] 4.1 Sources: corrupt archive, wrong digest, a size lie, an oversized chunk, a Component that traps, loops or imports; a resolvable bundle without a configured source; the same bundle embedded and from OCI.
  - Note: all covered for a Component source except the OCI case; one bundle identity is checked between a Component and a local-path source.
  - Note (2026-12-28): the OCI case is `the_same_bundle_embedded_and_from_an_oci_layout_has_one_identity` (`magnetar-runtime/src/kernel_component_source/tests.rs`), with an OCI image layout on disk (design D2). `magnetar-runtime/src/kernel_bundle_layout/tests.rs` covers altered bytes, a wrong name, wrong sizes, bounds and links. `tools/release-publish/tests/kernel_source.rs` has the Runtime read a layout the release tool wrote. No bundle was pulled from a registry.
- [x] 4.2 Trust: a trusted Component serving an unsigned bundle, a revoked key, a wrong architecture (`sm_90` on `sm_86`).
  - Note (2026-12-25): `magnetar-runtime/src/kernel_component_source/tests.rs`, with the checked-in fixture and a scripted Provider: each is refused before the Provider is asked.
- [x] 4.3 Swap, on the GPU runner:
  - prepare N+1 while 4 concurrent requests decode on N;
  - promote; check in-flight tokens are unchanged and the next requests use N+1;
  - roll back; revoke under each in-flight policy;
  - cancel requests mid-drain;
  - check modules are released at zero leases and nothing leaks after 100 promote and rollback cycles.
  - Note: `a_real_kernel_is_swapped_while_requests_run` (`integration-tests/production-loading/src/tests_external_kernel/swap.rs`, the `external-kernel` group of the GPU smoke test) is this scenario. It passed on an RTX 3060 with Qwen2.5-0.5B-Instruct on 2026-12-26 (run 52023600057, commit 74874513). The job is marked failed: the tests ended at 23:50:01Z with `2 passed`, and the runner did not report the end of the step before its 30-minute limit. Figures: N+1 prepared in 0.60 ms with 4 sessions open and their tokens unchanged; N released by the last of them; after 10 and after 100 cycles, 10,506.1 MiB of free Device memory both times; the 20 bundles of 20 more swaps each released. N+1 is prepared between two decode steps, because a delivery blocks its caller. `a_kernel_is_swapped_while_requests_run_without_a_device` (a plain `#[test]`, not `#[ignore]`, so an ordinary `cargo test` of production-loading runs it) runs the same scenario on the Reference CPU, through a `RunsPreparedKernels` wrapper over the Reference CPU. It asserts the Runtime's kernel release counts, but measures no Device memory (`free_memory` returns `None`) and exercises no step captures, since the Reference CPU has no capture support.
- [x] 4.4 The same swap tests on the optimized CPU Provider's captures (lot 3 kernels, or a test-only prepared kernel).
  - Note (2026-12-28): `a_kernel_is_swapped_while_the_optimized_cpu_replays_its_captures` (`integration-tests/production-loading/src/tests_external_kernel/swap.rs`, a plain `#[test]`) runs the scenario of 4.3 on `NativeCpuProvider` with a test-only prepared kernel. A step capture keeps the prepared kernels it launched, so a release answers in use while one is held, as on CUDA. It checks that a capture holds the revoked kernel under each in-flight policy, that the kernel is released all the same, that as many captures are held after 100 cycles as after 10, and that none is left once a model is unloaded or dropped. Free memory is not checked: this Provider does not report it. It fails if the Runtime keeps the captures of a replaced set of pins, or those of a model that goes; the test on the Reference CPU, which captures nothing, passes in both cases. The kernel's code is the built-in one's: the test shows the swap, not a precompiled CPU kernel.
- [ ] 4.5 `cargo fmt`, `clippy -D warnings`, tests of both workspaces, and the Providers' tests.

## 5. Documentation

- [x] 5.1 `docs/architecture/kernel-artifact-sources.md`: the kernel-package world, embedded and resolvable bundles, leases, promotion boundary, drain, rollback.
- [x] 5.2 `docs/architecture/component-runtime.md`: the kernel-package role and its empty import set.
- [x] 5.3 RFC acceptance criteria 1, 2 and 3 (section 13), checked against the tests.
  - Note (2026-12-25): 1, 2 and 3 are met and ticked in the RFC, with the tests that show them. Criteria 6, 7 and 8 are not ticked: they are open on a GPU (RFC section 13 unticks them, and its follow-up of lot 2 says why). Task 4.3's GPU run is cited for the swap, but its job was marked failed, and its note covers neither CUDA Graphs captures, nor rollback, nor revocation.
- [x] 5.4 `docs/architecture/kernel-artifact-sources.md`: the promotion policy (bands, significance, guarded metrics, per-target scope, automatic rollback) and its parameters.
  - Note (2026-12-25): the "Promotion" section covers them for the live path.
