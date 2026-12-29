# kernel-promotion-policy Specification

## Purpose
This specification defines when measurements replace the kernel that serves an operator: the evidence a promotion needs, the gain and the regressions that decide it, the bands, and the rollback of a promoted kernel that regresses.

It comes from the change `serve-kernel-bundles-and-swap-generations`, archived on 2026-12-29 with tasks 1.5, 2.1 to 2.5, 3.1, 3.2 and 3.6 open. The requirements below state what the code does, not the whole of those tasks. The bands, the tolerance and the minimum of runs are decisions A3 and A6 of `docs/owner-decisions.md`, taken under the owner's delegation. The names of the policy and of its parameters are in `docs/architecture/kernel-artifact-sources.md`.

## Requirements

### Requirement: Promotion Evidence Per Hardware Target

The Runtime SHALL decide the promotions of an operator on the one hardware target they were started on, from A/B comparisons against the generation in force. A hardware target is the Provider identity, the Device architecture or CPU model with its feature set, and the driver or runtime major version. Where the Provider reports what a Device is, promotions SHALL NOT start on a target it does not report. Evidence for another target, including published evidence, SHALL NOT promote a generation. A qualified workload is one the deployment's promotion policy names. Evidence from any other workload SHALL NOT promote a generation, and a policy that names none SHALL promote nothing.

A kernel trial SHALL run both generations on the same loaded model with the same requests, alternating them. Evidence whose runs do not alternate SHALL NOT promote a generation.

- **Status:** the target scopes the evidence, not the pin. A pin is per operator, so a promotion changes what serves that operator on every Device of the Runtime. The CUDA Provider reports its architecture and driver version (seen on an RTX 3060, run 52384234284). No CPU Provider reports its model and features: they are the caller's word. So is what ran in the runs a caller supplies, or behind a workload's id; in a signed result it is the signer's.

#### Scenario: Evidence from another architecture

- **WHEN** a generation shows a 15% gain on `sm_90` and the operator's promotions were started on the local `sm_86`
- **THEN** that evidence does not promote it

#### Scenario: Evidence from a workload that is not qualified

- **WHEN** a generation shows a significant 15% gain on a workload the policy does not name
- **THEN** it is not promoted, and the decision names the reason

### Requirement: Gain And Significance

The Runtime SHALL measure the gain as the relative reduction of the mean primary latency. The primary latency is the one the workload names: end-to-end request latency, TTFT or TPOT. It SHALL estimate the gain from at least the policy's minimum of runs per generation (5 by default, and never fewer), with a 95% confidence interval. A gain SHALL count only when the lower bound of that interval is above zero.

- **Status:** a signed result states its own gain and interval. The Runtime decides on them and does not compute them again.

#### Scenario: A large but noisy gain

- **WHEN** the gain is 12% but its 95% interval includes zero
- **THEN** the gain does not count, and the generation is not promoted

### Requirement: No Significant Regression

The Runtime SHALL refuse any promotion when a guarded metric regresses significantly, beyond the policy tolerance (2% by default, and never more). The guarded metrics are TTFT, TPOT, p95 request latency, peak memory and error rate. The regression of the error rate is its absolute increase. It SHALL also refuse it on a correctness failure: in a kernel trial, a greedy token that differs from the incumbent's; in the runs a caller supplies or a signed result, one marked incorrect.

#### Scenario: Faster decode, more memory

- **WHEN** a generation cuts the primary latency by 12% and raises peak device memory by 8%, significantly
- **THEN** it is not promoted, and the decision names the memory regression

### Requirement: Promotion Bands

When evidence is submitted and no other rule refuses it, the Runtime SHALL promote the generation without an operator's approval if its significant gain is at least 10%. From 5% to below 10% it SHALL record an offer, and SHALL promote only with an operator's approval. Below 5% it SHALL NOT promote. Each decision SHALL be kept with its evidence (target, gain, lower bound of the interval and guarded metrics), its outcome and whether it promoted.

- **Status:** the other rules are the regressions above, the policy's budgets for peak memory and p95 latency, the free-memory rule (a candidate may add at most 90% of the free Device memory), a comparison against another generation than the one in force, the bar after a rollback, a hold, and a candidate that cannot be pinned. A submission refused before a decision, as under a hold, is not recorded. Decisions live in memory, as long as the Runtime. No gain has promoted a kernel on a Device yet: the two comparisons of run 52384234284 were rejected as not significant.

#### Scenario: Automatic promotion

- **WHEN** evidence for the local target shows a significant 11% gain with no significant regression
- **THEN** the generation is promoted without an approval: the next request uses it, and a running one keeps its own

#### Scenario: Manual band

- **WHEN** the significant gain is 7%
- **THEN** the decision is recorded as an offer, and the generation stays inactive until the evidence is submitted with an operator's approval

#### Scenario: Below the bands

- **WHEN** the significant gain is 3%
- **THEN** the generation is not promoted, with or without an operator's approval

### Requirement: Automatic Rollback

After a promotion, automatic or manual, the Runtime SHALL judge the guarded metrics that the host reports of the promoted kernel during the observation window, which is counted in ticks the host advances. When a report shows a failed correctness check, or a guarded metric, error rate included, that regressed significantly and beyond the tolerance, the Runtime SHALL pin the previous generation again, or let the built-in kernels serve if that one can no longer be pinned. It SHALL record the reason, and SHALL NOT promote the regressed generation again for that operator on evidence it was already given.

- **Status:** the Runtime measures nothing after a promotion and has no clock. If the host reports nothing, nothing is rolled back. While an operator's promotions are held, a report is refused and rolls nothing back.

#### Scenario: A regression after promotion

- **WHEN** the host reports a p95 request latency 6% worse, significantly, during the observation window after an automatic promotion
- **THEN** the previous generation is pinned again, the regressed one drains, and it is not promoted again without new evidence

### Requirement: Comparison Runs Do Not Change What Serves

The Runtime SHALL be able to measure a candidate against the active generation on a loaded model, one run at a time when the caller asks, off the token path. A measuring run SHALL NOT change what serves, record a swap or release a kernel. The Runtime SHALL refuse to go on when what serves changed or the candidate was revoked, and SHALL NOT report a figure that was not measured.

#### Scenario: The host serves between two runs

- **WHEN** a request arrives between two runs of a comparison
- **THEN** it is served by the active generation, and the swap and promotion records are unchanged

#### Scenario: A candidate that is never dispatched

- **WHEN** the workload never dispatches the candidate's kernel
- **THEN** the comparison stops with an error and gives no evidence

#### Scenario: A Provider that reports no free memory

- **WHEN** the Provider does not report the Device's free memory
- **THEN** the comparison is refused, and no peak memory figure is made up
