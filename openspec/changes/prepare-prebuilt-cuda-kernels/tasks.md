Status: **In progress (RFC lot 1).** The cold-path contracts are additive.
Runtime activation requires lot 0. No Provider enables external loading.

## 1. Contracts

- [x] 1.1 `magnetar-kernel`: `KernelPreparationCapability`, `KernelPreparationRequest`, `PreparedKernelHandle`, `KernelPreparationError` (incompatible target, missing symbol, invalid launch descriptor, resource limit, in use, Provider failure).
- [x] 1.2 `magnetar-provider-api`: `Provider::kernel_preparation_api()` defaulting to `None`; `ProviderKernelPreparationApi` (`capability`, `prepare`, `release`).
- [x] 1.3 `magnetar:cuda-launch@1`: parsing into `LaunchDescriptor` and validation against the semantic binding, the specialization and Device limits (design D2), with structured errors.

## 2. Runtime

- [ ] 2.1 After lot 0 eligibility, request preparation on the Runtime-selected Device. Register the returned advertisement under Provider authority, bound to the bundle identity, as generation 1. Record the stages prepared and ready.
  Open: the Runtime does not choose the Device, and nothing records ready, which needs the benchmark evidence of lot 2. What is done is 2.4.
- [x] 2.2 The explicit pin `(operator, bundle identity)` from policy configuration: refused when ineligible, recorded in dispatch observations.
  Tests: `only_a_pin_changes_what_dispatches`, `a_pin_to_a_refused_bundle_records_why`, `re_evaluation_revokes_a_kernel_the_store_no_longer_trusts`. A refused pin is listed by `Runtime::kernel_pin_refusals`.
- [x] 2.3 Preparation and release stay off the token path (asserted by a test that runs a decode while preparation is pending).
  Test: `a_turn_decodes_while_a_preparation_is_blocked`, with a scripted Provider.
- [x] 2.4 The part of 2.1 that lot 1 delivers: after lot 0 eligibility, request preparation on the Device that the delivery request names, checked against the Runtime's registry. Register the returned advertisement under Provider authority, bound to the bundle identity, as generation 1. Record the stage prepared.
  Tests: `an_eligible_bundle_is_prepared_and_registered_beside_the_built_in`, `the_device_the_request_names_is_the_one_served`, `an_advertisement_claiming_something_else_is_released`.

## 3. CUDA Provider

- [ ] 3.1 `nvidia:cubin` preparation: architecture check against the compute capability, in-memory module load, entry resolution, launch-descriptor checks against Device limits.
- [ ] 3.2 Generic launch from a descriptor on the Provider stream, with device-resident inputs and outputs.
- [ ] 3.3 Step capture references to prepared kernels; `release` returns in use while referenced; modules unloaded on release or shutdown.
- [ ] 3.4 Built-in advertisements unchanged; a revoked or failed prepared kernel leaves the built-in one selected.

## 4. Fixture and CI

- [ ] 4.1 `tools/kernel-bundle-fixture`: compile checked-in `silu_mul.cu` and `rmsnorm.cu` with NVRTC to an `sm_86` CUBIN; write a Kernel Exchange Bundle with the launch extension; sign the manifest digest with an ephemeral job key.
- [ ] 4.2 A GPU job (`gpu-runner-smoke.yml`):
  - build the fixtures;
  - configure a test trust store and permission set limited to the job key and `nvidia:cubin` on the CUDA Provider;
  - ingest, qualify, prepare, pin, run.

## 5. Tests and qualification

- [ ] 5.1 Contract tests: no capability; ineligible artifact; missing symbol; an unknown parameter kind; an index past the binding; a block over the limit; a mismatched architecture; release while captured.
  Open. The Runtime side is tested in magnetar-runtime/src/kernel_delivery/tests.rs with a scripted Provider. The CUDA Provider's own refusals, release while captured among them, are not covered here.
- [ ] 5.2 Differential qualification on the GPU against the Reference CPU kernel, over the specialization's shapes with tails, before preparation is offered to selection.
- [ ] 5.3 Real checkpoint (Qwen2.5-0.5B, CUDA Provider, greedy):
  - built-in versus pinned external `silu-mul`, then `rmsnorm`, on the same job;
  - identical tokens;
  - TTFT, TPOT, p50/p95, peak device memory, preparation time and the first launch recorded in this file.
- [ ] 5.4 `cargo fmt`, `clippy -D warnings`, tests of both workspaces and the CUDA Provider's.

## 6. Documentation

- [ ] 6.1 `docs/architecture/kernel-artifact-sources.md`: preparation, the launch descriptor, the experiment's evidence.
- [x] 6.2 The CUDA Provider README: precompiled kernel preparation, its limits (CUBIN only, declarative launches) and the execution permission it requires. See [CUDA Provider PR 93](https://github.com/astorise/Magnetar-provider-CUDA/pull/93).
- [ ] 6.3 RFC acceptance criteria 4, 5 and 9 (section 13), checked against the recorded evidence.

## 7. Inherited items

- [ ] 7.1 The absorbed latent decode's TPOT at least the expanded form's after a short prompt (inherited from `cache-latent-attention-history` 5.3, closed there on 2026-11-25 with the gap accepted). Run 44195880740: 13.02 ms with the f32 latent history and 13.45 ms with the tq4 one, against 12.25 ms expanded; of the 13 ms per step, the replay takes 7.1 ms and the logits' materialization 4.9 ms. A candidate workload for the first kernel this change prepares: measure it before and after on the GPU runner.
