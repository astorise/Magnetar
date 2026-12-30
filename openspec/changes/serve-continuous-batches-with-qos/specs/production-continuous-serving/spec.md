## ADDED Requirements

### Requirement: E01 Production continuous batching loop

Runtime SHALL admit real production sessions into mixed decode steps with isolated KV, stop conditions, token commits and stream attribution through existing batching contracts.

#### Scenario: E01 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** requests enter and leave a running batch
- **THEN** each result matches its per-session reference and released slots are reused only after completion

#### Scenario: E01 Ineligible or failed execution

- **WHEN** one session cancels or errors during a submitted step
- **THEN** only its future work stops and other sessions retain their correct state and outputs

### Requirement: Sessions Join And Leave A Running Serving

Runtime SHALL let a host add a session to those already running on a loaded model, and end one, between any two steps. A session SHALL get the tokens, the text and the finish reason that the generation loop gives its request alone, whatever runs beside it. A setting a served session does not carry SHALL be refused when the session is added, by name. A prompt SHALL be split only where its chunks give the result of one pass. A session whose prefill finds no memory beside others SHALL wait, with nothing of it kept and without being passed by a session that came later, until one of them ends.

#### Scenario: A session arrives while another decodes

- **GIVEN** a session that has emitted some of its tokens
- **WHEN** a host adds a second session
- **THEN** both advance in the next steps and each gets the tokens of its request alone

#### Scenario: Memory holds one session

- **GIVEN** two sessions that fit in memory one at a time
- **WHEN** both are added
- **THEN** the second begins once the first has ended, and both get their whole answers

#### Scenario: The Device is full

- **GIVEN** a session whose prefill the Memory Manager admitted
- **WHEN** the Provider reports that the Device has no memory left for it
- **THEN** the session waits as for a refusal of the Memory Manager, and any other failure of the Provider ends it at once

#### Scenario: A lone request on a full Device

- **GIVEN** a request that runs alone, served or not
- **WHEN** the Device has no memory left for its prefill
- **THEN** the stores kept for later requests are given back and the prefill runs once more, and the request ends with its answer or with the lack of memory as its error

#### Scenario: A decode step on a full Device

- **GIVEN** two sessions that have emitted tokens
- **WHEN** the Device has no memory left for a step of one of them
- **THEN** that session ends with the lack of memory as its error, and the other gets its whole answer

#### Scenario: A model with recurrent state

- **GIVEN** a model whose graph carries recurrent state
- **WHEN** a prompt longer than a chunk is added
- **THEN** the prompt runs in one step

### Requirement: E02 Fair chunked prefill

The scheduler SHALL split supported long prefills by token/time budgets while preserving absolute positions and fair access for active decode work.

#### Scenario: E02 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** long prompts arrive during decode traffic
- **THEN** bounded prefill chunks produce the reference logits and report TTFT/TPOT fairness

#### Scenario: E02 Ineligible or failed execution

- **WHEN** a chunk would exceed memory or the model does not support segmentation
- **THEN** admission defers or explicitly rejects chunking without publishing partial invalid KV

### Requirement: E05 Local cost aware request routing

Runtime SHALL route locally among eligible Model Instances using context length, occupied KV, FLOP quota, pressure and TTFT/TPOT objectives after affinity and admission validation.

#### Scenario: E05 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** several compatible local execution candidates are available
- **THEN** routing records its costs and preserves session-affine placement unless movement is explicitly authorized

#### Scenario: E05 Ineligible or failed execution

- **WHEN** the lowest-cost candidate conflicts with active KV affinity
- **THEN** it is excluded rather than causing implicit session migration

### Requirement: E06 Serving QoS and bounded streaming

Serving SHALL enforce profile-defined priority, deadlines, fairness, starvation protection, backpressure, per-session cancellation and request budgets.

#### Scenario: E06 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** sessions at concurrency 1, 4, 16 or 32 run when capacity permits
- **THEN** tail latency, starvation and cancellation behavior are measured under the declared policy

#### Scenario: E06 Ineligible or failed execution

- **WHEN** a slow stream consumer or expired deadline exhausts its budget
- **THEN** bounded buffering and policy-driven cancellation protect other sessions and preserve completion safety

### Requirement: production-continuous-serving promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed
