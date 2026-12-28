## ADDED Requirements

### Requirement: Promotion Evidence Per Hardware Target

The Runtime SHALL decide a kernel generation's promotion per hardware target, from an A/B comparison against the active generation measured on that target. A hardware target is the Provider identity, the Device architecture or CPU model with its feature set, and the driver or runtime major version. The comparison SHALL run on a qualified workload with the same model, weights, prompts, precision, batch and memory policy, interleaving the two generations on the same host. Evidence from another target, including published evidence, SHALL NOT promote a generation. A qualified workload is one the deployment's promotion policy names. Evidence from any other workload SHALL NOT promote a generation, and a policy that names none SHALL promote nothing.

#### Scenario: Evidence from another architecture

- **WHEN** a generation shows a 15% gain on `sm_90` and has no comparison on the local `sm_86`
- **THEN** it is not promoted on `sm_86`

#### Scenario: Evidence from a workload that is not qualified

- **WHEN** a generation shows a significant 15% gain on a workload the policy does not name
- **THEN** it is not promoted, and the decision names the reason

#### Scenario: Promotion is scoped to its target

- **WHEN** a generation is promoted on one target
- **THEN** other targets keep their active generation until their own comparison decides

### Requirement: Gain And Significance

The Runtime SHALL measure the gain as the relative reduction of the workload's primary latency metric (end-to-end request latency unless the workload profile names TTFT or TPOT). It SHALL estimate the gain from interleaved runs, at least the policy's minimum per generation (5 by default), with a 95% confidence interval. A gain SHALL count only when that interval excludes zero.

#### Scenario: A large but noisy gain

- **WHEN** the median gain is 12% but its 95% interval includes zero
- **THEN** the gain does not count, and the generation is not promoted

### Requirement: No Significant Regression

The Runtime SHALL refuse any promotion when a guarded metric regresses significantly, beyond the policy tolerance (2% by default). The guarded metrics are TTFT, TPOT, p95 request latency, peak memory and error rate. It SHALL also refuse it on any correctness failure: generated tokens or outputs outside the qualification policy.

#### Scenario: Faster decode, more memory

- **WHEN** a generation cuts TPOT by 12% and raises peak device memory by 8%, significantly
- **THEN** it is not promoted, and the decision names the memory regression

### Requirement: Promotion Bands

With a significant gain and no significant regression, the Runtime SHALL promote a generation automatically when the gain is at least 10%. It SHALL offer it for manual promotion by an operator when the gain is at least 5% and below 10%, and SHALL NOT promote it below 5%. Every decision SHALL be recorded with its target, evidence, gain, interval, guarded metrics and band.

#### Scenario: Automatic promotion

- **WHEN** a generation shows a significant 11% gain on the local target with no significant regression
- **THEN** it is promoted automatically on that target, at the next plan boundary

#### Scenario: Manual band

- **WHEN** the significant gain is 7%
- **THEN** the generation is ready and offered for manual promotion, and stays inactive until an operator promotes it

#### Scenario: Below the bands

- **WHEN** the significant gain is 3%
- **THEN** the generation is not promoted, automatically or manually

### Requirement: Automatic Rollback

After any promotion, automatic or manual, the Runtime SHALL watch the guarded metrics on that target for the policy's observation window. It SHALL roll back to the previous generation automatically, within the rollback window, when a guarded metric regresses significantly against the pre-promotion baseline or a correctness check or error occurs. It SHALL record the reason, and SHALL bar that generation from automatic re-promotion on that target until new evidence is measured.

#### Scenario: A regression after promotion

- **WHEN** p95 request latency regresses by 6%, significantly, during the observation window after an automatic promotion
- **THEN** the previous generation is promoted back, the regressed one drains, and it is not promoted again automatically on that target without a new comparison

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
