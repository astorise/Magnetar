# measured-kernel-selection Specification

## Purpose
This specification defines how recorded measurements may change which registered kernel is selected, and which controls a deployment has over the kernels that serve. Two paths use measurements. The first serves requests: a delivered kernel is compared with the one in force, and the evidence moves its pin, as `kernel-promotion-policy` states. The second is the registry's measured selection, defined here. It is off by default, and nothing in the Runtime calls it.

It comes from the change `select-kernels-from-measured-context`, archived on 2026-12-29 with tasks 2.1, 3.1, 4.1, 4.2 and 5.1 to 5.7 open. The requirements below state what the code does, not the whole of those tasks.

## Requirements

### Requirement: C01 Measured benchmark to selection pipeline

The registry's measured selection (`KernelRegistry::select_with_measured_evidence`) SHALL run the registry's own selection first. When it is not enabled, which is the default, it SHALL return that result unchanged. Enabled, it SHALL rank by mean latency only candidates that the registry found compatible and that are trusted, qualified and prepared. A candidate whose trust is not given SHALL count as untrusted. The registry's own choice is not checked for trust here. The fastest candidate SHALL replace the registry's choice only if both were measured in the same context and its mean latency is at least 10% lower. Every other outcome SHALL keep the registry's choice and give the reason. A pinned kernel SHALL be kept whatever was measured.

A measurement SHALL be refused if it has too few samples (5 by default), no valid latency or spread, or no Provider and driver version, or if the store holds one of a newer benchmark profile for the same candidate and context. A measurement that is stale, or of another Provider or driver version than the current one, SHALL NOT be ranked.

- **Status:** the Runtime gives it no measurement and does not call it (task 2.1). It uses the eligibility check of `KernelSelectionPolicy`, and neither that policy's ranking nor `KernelPerformanceModel`. Its tests use made-up measurements. It compares two means without an interval, so its rule is not that of the kernel promotions.

#### Scenario: C01 Qualified execution

- **WHEN** it is enabled, two eligible candidates were measured in the context asked for, and the one the registry did not choose is 20% faster
- **THEN** that one is selected, and the result lists both with their mean latency and standard error

#### Scenario: C01 Ineligible or failed execution

- **WHEN** a faster candidate is untrusted, not prepared, of another Provider than the request is bound to, or without the workspace it needs
- **THEN** it is excluded before the ranking, whatever was measured

### Requirement: C05 Context specialized kernel selection

A measurement SHALL be filed under its context: prefill or decode, batch size, context length, memory pressure and hardware architecture. Batch sizes and context lengths are grouped in classes (up to 1, 4, 16 and 32 sequences and beyond; up to 512, 4,096 and 16,384 tokens and beyond). Only a measurement of the exact context SHALL be ranked. For a candidate that has none, the nearest measured context of the same phase and architecture SHALL be reported as extrapolated, and SHALL NOT be ranked. A candidate whose mean latency is over the caller's budget SHALL NOT be ranked.

- **Status:** no kernel that serves a request is chosen by its context, since nothing in the Runtime names one (task 3.1). `select_measured_kernel` reports the extrapolated contexts and falls back to the candidate its caller declares conservative. The registry's measured selection, which rests on it, keeps the registry's choice instead. When no candidate can be ranked, it gives the reason without those contexts.

#### Scenario: C05 Qualified execution

- **WHEN** the same candidates are asked for in prefill and then in decode, and each phase has its own measurements
- **THEN** each selection uses the measurements of its phase

#### Scenario: C05 Ineligible or failed execution

- **WHEN** the context asked for was not measured, or every measured candidate is over the latency budget
- **THEN** no candidate is ranked, and the conservative candidate or the registry's choice is used

### Requirement: C09 Pinned execution and rollback controls

A deployment SHALL be able to pin a delivered kernel for an Operator, hold the promotions of an Operator and resume them, roll back a promotion within its rollback window, and disable graph fusion (`fusion`) or adaptive retuning (`adaptive_retuning`). Each of these acts SHALL take a reason; a pin set in the configuration of the Runtime has none. A blank reason or an unknown name SHALL be refused, and a refusal SHALL change nothing. The disables SHALL be checked when the Runtime is built.

No measurement SHALL change a pin before promotions are started for its Operator, nor while they are held by the deployment or by the disable of `adaptive_retuning`. The Runtime SHALL report the last change of each Operator's pin with its cause, the holds and the decisions. A pin set in the configuration is not reported as a change. A rollback SHALL act on the requests that start after it, and SHALL NOT bring back a revoked or released kernel: the built-in kernels then serve.

- **Status:** the controls are methods and configuration of the Rust API; no command line or service in this repository exposes them. A plan cannot be pinned, only the delivered kernels it uses. A pin does not hold the promotions of its Operator: later evidence can promote over it. A rollback checks that the kernel is not revoked and is still prepared, not that memory is free. Pins and swaps ran on an RTX 3060 (run 52384234284). The holds and the disables were tested without a Device.

#### Scenario: C09 Qualified execution

- **WHEN** evidence that would promote another kernel arrives while the promotions of its Operator are held
- **THEN** it is refused, the pin does not change, and the next request runs the same kernel

#### Scenario: C09 Ineligible or failed execution

- **WHEN** a pinned kernel is revoked and a rollback is asked for
- **THEN** new requests do not run it, and the rollback does not bring it back

### Requirement: measured-kernel-selection promotion gate

This profile SHALL NOT be reported as production-validated until its qualification passes on a real checkpoint and real target hardware. A delivered kernel SHALL be trusted, permitted, qualified and prepared before a measurement of it counts. Components SHALL NOT select native implementations or receive native handles, and the controls above SHALL NOT grant ambient external authority. The registry's measured selection and the kernel promotions SHALL be off unless they are asked for.

- **Status:** the kernels compared on a Device so far are the built-in ones and one delivered image, under two identities, on one RTX 3060, with one small model and two short prompts (run 52253968554). The qualification is carried by astorise/Magnetar-server (`qualify-magnetar-runtime-through-service`).

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a faster kernel is untrusted, revoked, or of another Provider or Device than the request is bound to
- **THEN** its measured speed does not get it selected
