## Context

- The engine hosts Components with Wasmtime under `StoreLimits`, fuel and epoch interruption (`magnetar-engine/src/component_wasmtime.rs`). Component Artifacts are verified against `ComponentTrustStore` (digest pins, Ed25519 publisher keys).
- The registry models prepared generations, atomic promotion, rollback with a retention window, and revocation with an in-flight policy (`kernel_registry.rs`). Ready Plans avoid repeated registry resolution (`Ready Plan Avoids Repeated Full Registry Resolution`, `Registry Change Does Not Mutate Existing Plan`).
- Step captures exist on both Providers:
  - the CUDA Provider: CUDA graphs, keyed by the decode graph fingerprint and pooled KV store set;
  - the optimized CPU Provider: recorded invocations.

  A capture key does not yet include which prepared kernel generations the capture launched.

## Goals / Non-Goals

**Goals:**

- Serve bytes from a Component with no authority beyond returning bytes.
- Promote, roll back and revoke without a restart, without mutating running work, and without releasing a module still referenced.

**Non-Goals:**

- Streaming WIT, Component-driven selection, cross-process isolation of kernels.

## Decisions

### D1. The WIT contract

```wit
package magnetar:kernel-source@0.1.0;

interface source {
  enum availability {
    /// The Component serves the bytes through `read-chunk`.
    embedded,
    /// The Runtime may resolve the manifest digest from an operator-authorized source.
    resolvable,
  }

  record bundle-descriptor {
    /// A label for diagnostics; never an identity.
    label: string,
    /// "sha256:<hex>" of the canonical kernel.manifest.json.
    manifest-digest: string,
    /// Declared size of the bundle archive in bytes: a claim the Runtime bounds.
    size: u64,
    availability: availability,
  }

  variant read-error {
    unknown-bundle,
    out-of-range,
    unavailable(string),
  }

  list-bundles: func() -> list<bundle-descriptor>;

  read-chunk: func(manifest-digest: string, offset: u64, max-bytes: u32)
    -> result<list<u8>, read-error>;
}

world kernel-package {
  export source;
}
```

- The bytes are the archive of a Kernel Exchange Bundle (the `application/vnd.magnetar.kernel-bundle.v1+tar+gzip` format). The existing extractor, path safety and validation apply unchanged.
- `manifest-digest` names the manifest only. The bundle identity is established after extraction (lot 0, D1).
- Chunked, synchronous reads are the MVP. An asynchronous or stream resource can come in `0.2.0` without changing `0.1.0`.

### D2. The host

- Verify the Component Artifact as any Component. Instantiate it with an empty linker, so any import fails linking.
- Apply `StoreLimits` (linear memory cap), fuel per call and an epoch deadline per call. A trap or exhaustion is a source failure for that transaction only.
- Drive `list-bundles` and `read-chunk` through the lot 0 gateway. Each Component call is one bounded chunk.
- A `resolvable` descriptor is resolved by the Runtime from operator-configured sources through `ArtifactSourceAuthority`, looking up the manifest digest. The Component supplies nothing else: no URL, no credentials.
- Decision (2026-12-27, Magnetar#665 box 4, taken under the owner's delegation, not ratified): `Runtime::resolve_kernel_bundle` serves any digest held by an operator-configured absolute directory, not only the digests a Component named. The function takes no Component input, and the operator's directory is the trust boundary: a Component's list is a bounded claim with no authority, and delivery still checks the blob digest, the extractor, the manifest and the trust of the bytes. Filtering on Component-named digests is deferred: it needs per-source state and an API change, and no production caller needs it (the callers today are tests). Revisit it if a kernel directory can ever be written by a less trusted party, or if a Component becomes the only source of names.
- Decision (2026-12-28, taken under the owner's delegation, not ratified): an OCI source is a local OCI image layout, a directory the operator configures and fills with a registry client. The Runtime gets no registry client. A client would bring TLS, authentication, redirects and credentials into the process that serves requests, to do what `oras cp --to-oci-layout` does outside it. The layout is what `release-publish` already writes, so publication and reading are tested against each other. A bundle is found by an annotation of its image manifest that names the kernel manifest digest. Without it, a lookup would have to open every bundle. The annotation is a claim, and delivery still checks the bundle's own manifest. Revisit it if a deployment needs the Runtime to fetch a bundle by itself.
- The observed source is `ComponentServed { component_digest }` for embedded bytes, and the authorized OCI locator for resolved ones.

### D3. Who holds a kernel

Each delivered bundle gets its own `KernelId`, at generation 1, so a generation is one delivered kernel.

- A lease is not counted per generation. A plan holds the `KernelPinSet` it was prepared under, and the set is in use while a plan refers to it (the count of its shared reference, less the registry's own). There is no bookkeeping per token.
- A cached plan is not a holder: the drain drops the cached plans of every set not in force before it counts. A running request owns a copy of its plan. A closed step session and a registered prefix give their set up.
- A recording or decode program is not a holder. It is keyed on the set's id, and is dropped once the set has no holder, before the kernel is released. Set ids are never reused, except that of the empty set, which is dropped like the others.
- A kernel is to be released once it was pinned, is not pinned now and is not kept for rollback, or is revoked. A replaced kernel is released when no set in use contains it. A revoked one is released at once (D5). A refused release is tried again when no set in use contains the kernel.
- The registry then forgets a released, unrevoked kernel, so that the bundle can be delivered again.
- `ProductionLoadedModel` does this; a host driving a `Runtime` alone releases only on revocation.
- A leak shows up in the report as a draining kernel whose holders never reach zero.
- Decision (2026-12-28, taken under the owner's delegation, not ratified): the model of several generations of one `KernelId` (`kernel_generation_leases.rs`, removed by PR 745, never wired) is removed. A bundle always gets its own `KernelId`, so nothing could have given it a second generation. Each of the model's 30 tests is classified below. A rule that belonged to the lease object, or to a second generation of one `KernelId`, is MOOT. Every other rule is COVERED by a named live test. No rule is left as a GAP. Two live tests were added under issue 752 for rules that had none: `revoking_twice_finds_nothing_the_second_time` (`kernel_release_tests.rs`) and `evidence_for_the_generation_already_in_force_promotes_nothing` (`kernel_promotion_tests.rs`). Each was shown to fail when its rule is reverted.
  - Verdicts of the 30 removed tests. Paths are under `magnetar-runtime/src/`; `KRT` is `first_native_runtime/kernel_release_tests.rs`, `KPT` is `first_native_runtime/kernel_promotion_tests.rs`, `KDT` is `first_native_runtime/kernel_delivery_tests.rs`, `RT` is `first_native_runtime/session_steps/tests/revocation_tests.rs`, `TPT` is `tests/tuning_promotion_tests.rs`, `KD` is `kernel_delivery/tests.rs`.
  - `lease_is_released_on_drop`: COVERED by KRT `an_abandoned_session_holds_no_kernel`.
  - `explicit_release_is_idempotent_and_releases_one_lease`: COVERED by KRT `repeated_swaps_leave_nothing_behind` (100 releases, the Provider's count equals the kernels still held, so a double release would show). There is no explicit release call live; release comes from the drain in `kernel_delivery/release.rs`.
  - `completion_and_cancellation_release_leases`: COVERED by KRT `a_replaced_kernel_is_released_after_the_request_that_holds_it` (finish, cancel, failed step).
  - `acquire_is_all_or_nothing`: MOOT for a set of generations. A request takes one `KernelPinSet` snapshot (`magnetar-kernel/src/kernel_registry.rs`, around line 512), so there is no per-kernel acquire that can fail half way. The single-swap form is COVERED by KD `a_refused_swap_changes_nothing`.
  - `revoked_generation_grants_no_new_lease`: COVERED by KPT `a_held_kernel_that_is_revoked_stops_serving_new_work`; a cached plan naming a revoked kernel is not reused (`engine/graph_cache.rs`, `prepared_plan_bindings_current`).
  - `capture_holds_a_lease_until_released`: COVERED in its live form by KRT `recordings_of_a_replaced_set_stay_until_it_has_no_holder`. Recordings are held by their pin set, not by a lease.
  - `retired_generation_is_destroyed_only_at_zero_leases`: COVERED by KRT `a_replaced_kernel_waits_for_every_request_that_holds_it`.
  - `retired_generation_is_held_until_its_window_closes`: COVERED by KRT `the_replaced_kernel_is_kept_until_the_next_swap` and KPT `the_end_of_the_rollback_window_releases_the_replaced_kernel`.
  - `superseded_generation_drains_after_promotion`: COVERED by KRT `a_replaced_kernel_waits_for_every_request_that_holds_it`.
  - `step_counter_and_window_arithmetic_are_checked`: COVERED by TPT `tick_arithmetic_is_checked`, `an_observation_window_that_cannot_end_in_range_is_an_error` and `request_rollback_is_refused_after_the_rollback_window`.
  - `promote_and_retire_reject_phases_they_cannot_take`: promote is COVERED by KPT `evidence_for_the_generation_already_in_force_promotes_nothing` (added under 752), and hold, resume and rollback out of turn by KPT `a_hold_resume_or_rollback_out_of_turn_is_refused`. Retire is MOOT: the live model has no retire phase. A replaced bundle is kept by `record_swap` and released by the drain.
  - `capture_key_includes_the_generation_set`: COVERED by KDT `a_requests_capture_is_not_replayed_under_other_pins` and `a_pooled_recording_is_replayed_only_under_its_pins`. The plan cache key carries the pin set (`engine/graph_cache.rs`, `FirstNativePlanCacheKey`).
  - `step_resolved_to_another_generation_records_a_new_capture`: COVERED by KDT `a_requests_capture_is_not_replayed_under_other_pins`, which checks that the step after a repin records and launches the new kernel.
  - `promotion_publishes_a_revision_without_mutating_plans`: COVERED by KDT `a_swap_leaves_each_request_on_its_generation`.
  - `rollback_re_promotes_inside_the_window`: COVERED by KPT `an_operator_can_roll_back_within_the_rollback_window`.
  - `rollback_outside_the_window_fails_with_a_structured_error`: COVERED by TPT `request_rollback_is_refused_after_the_rollback_window` (`RollbackWindowExpired`).
  - `rollback_without_leases_fails_once_the_window_has_closed`: COVERED by KPT `the_end_of_the_rollback_window_releases_the_replaced_kernel`.
  - `rollback_without_a_previous_generation_fails`: COVERED by TPT `rollback_without_a_promotion_is_refused` (`NothingToRollBack`) and KPT `an_explicit_swap_ends_the_promotion`, where a swap leaves nothing to roll back to.
  - `allow_to_complete_lets_in_flight_work_finish_on_the_revoked_generation`: COVERED by RT `a_running_session_follows_the_revocation_policy`, the `AllowToComplete` arm.
  - `cancel_if_safe_interrupts_in_flight_work_at_the_step_boundary`: COVERED by RT `a_running_session_follows_the_revocation_policy` (`GenerationCancelled`).
  - `fail_closed_fails_in_flight_work_at_the_step_boundary`: COVERED by RT `a_running_session_follows_the_revocation_policy` (`KernelRevoked`).
  - `provider_specific_policy_is_left_to_the_provider`: COVERED in its live form by RT `a_running_session_follows_the_revocation_policy`, where `ProviderSpecific` fails closed as `FailClosed` does. The "provider decides" outcome is MOOT: the `InFlightInterruption` enum belonged to the lease object.
  - `revocation_never_frees_a_leased_generation`: COVERED by RT `a_running_session_follows_the_revocation_policy` (nothing released while the session runs) and KRT `a_revocation_releases_under_a_running_request`.
  - `revoking_twice_is_rejected`: COVERED in changed form. There is no error live; a second revocation returns nothing and changes no count. Test: KRT `revoking_twice_finds_nothing_the_second_time`.
  - `metrics_count_leases_drains_and_lifecycle_events`: COVERED for swaps, rollbacks, releases, drains and revocations by KRT `repeated_swaps_leave_nothing_behind` and `a_revoked_pinned_kernel_is_the_last_change_of_its_operator`. Counts per lease are MOOT: there are no leases.
  - `hundred_promote_cycles_with_in_flight_holders_leave_nothing_behind`: COVERED by KRT `repeated_swaps_leave_nothing_behind`.
  - `a_cached_capture_is_not_replayed_after_a_policy_that_interrupts`: COVERED by RT `a_running_session_follows_the_revocation_policy` (no submission, no replay, session closed, no KV state kept).
  - `a_cached_capture_is_still_replayed_when_the_policy_lets_work_complete`: COVERED in inverted form. A cached plan naming a revoked kernel is not reused under any policy (`prepared_plan_bindings_current`). Under `AllowToComplete` the running session finishes, and the test asserts that no capture launches the revoked kernel.
  - `rollback_to_applies_only_to_the_expected_target`: MOOT for rollback. The live rollback takes the retained generation under the same `&mut` borrow, so there is no caller-supplied target to go stale. When something else puts a generation in force, `continue_from` clears the retained one (`tuning_promotion.rs`), and TPT `a_generation_put_in_force_elsewhere_ends_the_promotion` covers that.
  - `promote_over_applies_only_over_the_expected_incumbent`: COVERED by TPT `evidence_measured_against_another_generation_is_refused` (`IncumbentMismatch`) and `tests/tuning_campaign_tests.rs`.

### D4. Promotion boundary

- A change of pin is the live promotion. The safe boundary is the plan: a plan prepared before it keeps its kernels, and the next plan picks the new ones.
- A request that is mid-decode keeps its plan, hence its kernels, to completion. This matches `Plan Switch Occurs At Safe Generation Boundary` and `Dynamic Tuning Publication Preserves In-Flight Execution`.
- The Runtime's recording keys carry the plan's pin set id; Provider capture keys are unchanged. A step under another set records again.
- Promotion of another generation of one `KernelId` is not live.

### D5. Rollback and revocation

- **Rollback** swaps back to the bundle the operator's last swap replaced. The window holds that one bundle, until the operator's next swap or until the host ends it. A released bundle is refused (`Released`) and must be delivered again.
- **Revocation** removes the kernel from selection immediately and asks the Provider to release it at once, whatever requests hold it: a running request selects again at its next step, so none dispatches the kernel again. The Provider refuses (`InUse`) while a capture or a launch needs the kernel, and the release is retried once no request holds it.
- `RevocationInFlightPolicy`, set by the deployment, applies to a step session whose pins hold the revoked kernel:
  - `AllowToComplete` (default): it completes, never on the revoked kernel;
  - `CancelIfSafe`: it is cancelled at the next step boundary;
  - `FailClosed` and `ProviderSpecific`: it fails there with a structured error, as no Provider has a policy of its own.
- The check also runs between a step and its commit: a revocation that lands after a step ran refuses its token under the policy, so the token is not committed.
- A refused session is closed by the model, so the kernel is released without waiting for the host.
- Revocation survives re-import (`Revocation Survives Re-Import`).

### D6. Promotion policy (RFC Q9, decided)

The decision is per hardware target: the Provider identity, the Device architecture or CPU model with its feature set, and the driver or runtime major version.

- **Evidence.** The candidate generation and the active one are run interleaved on the same host, on a qualified workload. Model, weights, prompts, precision, batch and memory policy are identical (RFC section 11). Each generation gets at least the policy's minimum of measured runs: 5 by default (owner decision A6), more if the deployment asks.
- **Qualified workload** (2026-12-28). The deployment qualifies a workload by naming it in its promotion policy. Evidence from any other is rejected, whether the Runtime measured it or a signed campaign result brought it, and a trial of another does not begin. In a campaign, a round of such evidence counts as an evaluation and ends that candidate's evaluation, like any other rejected round. The default policy names none, so it promotes nothing. The name is the deployment's word: the Runtime does not compare what is run under it.
- **Gain.** The relative reduction of the workload's primary latency metric (end-to-end request latency, or TTFT or TPOT when the workload profile names it). Its 95% confidence interval comes from a bootstrap over the runs, and the gain counts only when that interval excludes zero.
- **No significant regression.** TTFT, TPOT, p95 request latency, peak memory and error rate are guarded. A significant degradation beyond the tolerance (2% by default, a policy parameter) blocks promotion, as does any correctness failure.
- **Bands:**

  | Significant gain | Outcome |
  | --- | --- |
  | 10% or more | automatic promotion on that target |
  | from 5% to below 10% | manual promotion by an operator possible |
  | below 5% | no promotion |

- **Automatic rollback.** After any promotion, the guarded metrics are watched on that target during an observation window. A significant regression against the pre-promotion baseline, a correctness check failure or an error triggers a rollback within the rollback window (D5). The generation is then barred from automatic re-promotion on that target until a new comparison.
- **Evidence from elsewhere** (another target, published evidence from lot 5) informs, but never promotes.
- **Pins.** The explicit pin of lot 1 stays an experiment control, recorded as a pin, not a promotion.

### D7. Answers to RFC questions

- **Q2, the WIT interface:** chunked reads for the MVP, a stream resource later, and manifest identity only in WIT (D1).
- **Q5, the activation boundary:** the plan, with capture keys carrying generations (D4).
- **Q9, benchmarks and thresholds:** D6.

## Risks / Trade-offs

- **Recapture after promotion costs one warm step per pooled store set.** That cost is paid once per promotion, not per token.
- **Lease accounting across the CUDA executor adds bookkeeping** to capture creation and release. These are not per-token paths, because a replay reuses the lease taken at capture.
- **A kernel-package Component could serve a bundle larger than useful.** The gateway quota bounds it whatever the Component does.
- **A comparison costs benchmark time on the target**: at least 5 runs per generation, interleaved. It runs off the token path, as a cold-path campaign, and only for ready generations.
- **The 2% tolerance on guarded metrics is a default.** Each deployment sets it in its policy, like the minimum number of runs.

## Open Questions

- Whether kernel-package Components are discovered from a configured directory or named explicitly in deployment configuration. Proposed: explicit configuration, like Model Artifacts.
