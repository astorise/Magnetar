# operational-optimization-campaigns Specification

## Purpose
This specification defines two ways to bring evidence to the kernel promotions of an Operator without touching the decode path: a tuning campaign, which the host runs step by step on a loaded model, and a campaign result, a signed document measured elsewhere. Neither decides what serves: the promotion does, by the rules of `kernel-promotion-policy`.

It comes from the change `run-bounded-external-autotuning`, archived on 2026-12-29 with tasks 2.1, 3.1 and 4.1 to 4.7 open. The requirements below state what the code does, not the whole of those tasks.

## Requirements

### Requirement: C06 Bounded off path autotuning

A tuning campaign SHALL start only when the host asks for it, for an Operator whose promotions are started and not held. Its candidates SHALL be bundles already delivered for that Operator on the Provider and architecture of the promotions, and neither revoked, released, barred by an earlier rollback nor in force. It SHALL have explicit budgets for evidence rounds, compute, memory and ticks, each at least 1 and none with a default. A campaign over a budget SHALL end at its next step and promote nothing more.

For each candidate in turn, the campaign SHALL ask for the configured number of consecutive qualifying rounds of evidence, then for the configured number of canary windows. A round that does not qualify SHALL drop the candidate. A canary window whose p95 latency is beyond the policy's tolerance SHALL stop the campaign. Only then SHALL it submit its evidence to the promotion, which decides and moves the pin. A campaign with several candidates SHALL have a cool-down longer than the rollback window. None SHALL start while a delivered kernel that a promotion replaced is still kept for a rollback. A campaign SHALL stop when something else changes what serves, or when its candidate is revoked or released.

A step of a `KernelTuner` SHALL run at most one step of one arm of a kernel trial, and never inside a request.

- **Status:** nothing in this repository runs a campaign by itself (task 2.1): the host starts it, advances its ticks and asks for each step while it is idle. A request that arrives during a step waits for its end: on an RTX 3060, with a request every 50 ms and no idle delay, requests of 50 ms took 92 ms at the median and 198 ms at most (run 52537032025). The tuner charges the time of its steps and the rise of the Device memory in use; a host that measures by itself charges what it says it spent. A charge is checked at the next step, so one step can go over a budget. The rollback after a promotion is that of `kernel-promotion-policy`. On an RTX 3060, a campaign ran in two jobs (runs 52244288748 and 52253968554), on one image under two identities: it ended after its first trial and promoted nothing, as it should. A campaign that promotes was tested with a scripted Provider only.

#### Scenario: C06 Qualified execution

- **WHEN** a candidate has its qualifying rounds and every canary window passes while a session decodes
- **THEN** the promotion pins it for the requests that start later, and the session keeps its own kernel

#### Scenario: C06 Ineligible or failed execution

- **WHEN** the p95 latency regresses in the canary, or a budget is exceeded
- **THEN** the campaign ends without a promotion, what served still serves, and a session that decodes goes on

### Requirement: C08 External optimization campaign boundary

A tool outside the Runtime MAY hand it a campaign result: a signed JSON document (`magnetar.kernel-campaign-result.v1`) with a candidate's digest and what was measured of it, and no kernel. The Runtime SHALL decide on its figures as on its own evidence, and only after it checked the document. It SHALL refuse a document that is malformed or unsigned, signed by an unauthorized or revoked key, already promoted in this Runtime, or that asks for any execution privilege. It SHALL refuse one measured on another hardware target than the promotions, or against another bundle than the one in force. It SHALL refuse one whose candidate was not delivered to this Runtime or is revoked, and one for an Operator whose promotions are held or not started. A refusal SHALL change neither what serves nor the promotions.

- **Status:** the figures are the signer's word, and the Runtime does not measure again. The qualification checked is that of the candidate's delivery. The documents already promoted are remembered as long as the Runtime lives. This path ran on an RTX 3060 with a real checkpoint (run 52476525818), where the result showed no gain and was not promoted. A signed result promoted its candidate with a scripted Provider only, and none was carried to a second machine.

#### Scenario: C08 Qualified execution

- **WHEN** a signed campaign result shows a significant gain of 11% for a delivered candidate, on the target of the promotions and against the bundle in force, and meets every other rule of the promotion policy
- **THEN** the candidate is promoted, and the record keeps the figures of the document

#### Scenario: C08 Ineligible or failed execution

- **WHEN** a campaign result is unsigned, was measured against a bundle no longer in force, names a revoked candidate or asks for an execution privilege
- **THEN** it is refused, and what serves does not change

### Requirement: operational-optimization-campaigns promotion gate

This profile SHALL NOT be reported as production-validated until its qualification passes on a real checkpoint and real target hardware. A candidate SHALL be trusted, permitted, qualified and prepared before it is measured. Components SHALL NOT start a campaign, select native implementations or receive native handles, and neither a campaign nor a campaign result SHALL grant ambient external authority. The disable of `adaptive_retuning` and the hold of an Operator SHALL refuse both.

- **Status:** a hold suspends a running campaign and does not end it: it takes no step, and can go on when the hold is lifted. Its ticks still count, so it can run out of them meanwhile, and a swap or a revocation stops it as usual. A hold of the tuning policy is never lifted. The qualification is carried by astorise/Magnetar-server (`qualify-magnetar-runtime-through-service`).

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a faster candidate is revoked, or was not delivered for the Operator
- **THEN** no campaign and no campaign result promotes it, whatever its measured speed

### Requirement: Campaign Results Come From A Finished Trial

A finished kernel trial SHALL give its campaign result: the figures of its own comparison, its hardware target, and the manifest digests of its candidate and of what served. The result SHALL ask for no execution privilege and SHALL leave out the free memory of the measuring machine. An unfinished trial, one whose arms are not comparable, and one whose candidate is the built-in kernels SHALL give none. The document written for a result SHALL be read back unchanged by the parser of the Runtime that decides it.

- **Status:** no program of this repository runs a trial for an operator: a host does, through the library.

#### Scenario: A measurement promotes a kernel on another Runtime

- **WHEN** a trial finds a candidate 11% faster, and its signed result is submitted to a second Runtime that holds the same bundles and serves the same one
- **THEN** the second Runtime decides on the figures that the trial measured, and promotes the candidate

#### Scenario: The built-in kernels have no document

- **WHEN** a trial measured the built-in kernels as its candidate
- **THEN** it gives no campaign result, and says why

### Requirement: Campaign Results Are Signed Outside The Runtime

A separate program SHALL sign a campaign result with the private key of whoever measured it. The Runtime and its Components SHALL read no private key. The program SHALL sign only a document that the Runtime's parser accepts and that asks for no execution privilege. It SHALL write the signature beside the document, which it SHALL leave unchanged, and SHALL overwrite no file. It SHALL also check a signature against the trust store of an operator, by the rules of the Runtime.

- **Status:** `tools/campaign-result`. It reads an Ed25519 key in PKCS#8 PEM, unencrypted, and makes no key. Its check says nothing of what depends on the Runtime that decides: a document already promoted, the target, the bundle in force, the delivery, the promotions.

#### Scenario: A signed document is altered

- **WHEN** one byte of a document changes after its signature
- **THEN** both the program's check and the Runtime refuse it

#### Scenario: Something else is given to sign

- **WHEN** the program is given a kernel manifest, or a campaign result that asks for a privilege
- **THEN** it signs nothing
