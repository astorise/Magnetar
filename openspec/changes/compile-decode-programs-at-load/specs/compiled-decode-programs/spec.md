## ADDED Requirements

### Requirement: Decode programs derived from the Component's graph

The Runtime SHALL derive a decode program from the decode graph a Component built, prepare it before the first request where the Provider allows it, key it by the graph fingerprint, the Model Instance and its mutation version, the Provider and the Kernel Registry revision, and revalidate it at every reuse. A Component SHALL NOT supply, select, inspect or receive a handle to a program, a fused node or a native implementation.

#### Scenario: A program is prepared while the model loads

- **GIVEN** a Model Instance whose Component built a decode graph and whose Provider advertises the Operators a pass needs
- **WHEN** the model loads
- **THEN** the Runtime prepares the program from the validated graph, the load reports the time the preparation added, and the Component is not asked to rebuild the graph for a step

#### Scenario: A program does not outlive what it was prepared against

- **WHEN** the instance's mutation version, the Provider or the Kernel Registry revision changes
- **THEN** the program is invalidated and the next step runs per node or against a freshly prepared program, never against the old one

### Requirement: Segmented capture with barrier invocations

A Provider SHALL be able to declare an Operator a barrier, an invocation that needs the host in the middle of its execution. A captured step SHALL be an ordered list of captured segments and barrier invocations; a replay SHALL run each segment as captured work and each barrier through its normal path with the advancing attributes increased by the replay offset. A Provider that declares no barrier SHALL keep one segment per step and its current behavior.

#### Scenario: A barrier in the middle of a step

- **GIVEN** a decode graph with an Operator declared a barrier between two captured segments
- **WHEN** the step is replayed at the next position
- **THEN** the outputs, the KV rows and the lifecycle effects equal those of the per-node step, and the barrier ran live with the advanced attributes

#### Scenario: A segment can no longer be replayed

- **WHEN** a resource a segment touched has changed storage, an expert arena slot it depended on was evicted, or the replay offset leaves a bound the capture recorded
- **THEN** replay fails as invalidated, runs nothing, and the step runs per node without reading a stale address

### Requirement: Recurrent state under replay

A replayed step SHALL give recurrent state the semantics it has on an unreplayed step: it reads the current state and writes the next, accepting the token commits the next state with the KV layers, and discarding the attempt leaves the committed state untouched. Replay SHALL NOT allocate a resource per step.

#### Scenario: Replayed steps equal unreplayed steps

- **GIVEN** a graph with recurrent state and a recorded decode step
- **WHEN** the steps of an accepted run are replayed
- **THEN** each step produces the logits and the committed state of the same step run per node, within the declared tolerance, with the same tokens

#### Scenario: A discarded attempt

- **WHEN** an attempt is discarded or a token is rejected after a replayed step
- **THEN** the committed state is the one before the attempt and the next step is correct

### Requirement: Disable control and per-node fallback

A decode program SHALL be selectable and disableable per Model Instance. When it is disabled, unsupported, invalidated or fails, the step SHALL run per node with the same inputs and the structured reason SHALL be observable. The per-node step SHALL stay the reference for equality.

#### Scenario: The program is disabled

- **WHEN** the disable control is set for a Model Instance
- **THEN** every step runs per node and no program or capture memory is held for the instance

#### Scenario: Memory admission refuses the program

- **WHEN** the Memory Manager cannot admit the graph memory a program needs
- **THEN** the program is refused, the request still runs per node, and the refusal is reported

### Requirement: Qualified fusion for recurrent and expert graphs

A fusion pass for the nodes of a recurrent or expert-routed graph SHALL fold a producer into its single consumer only when the Provider advertises the fused Operator, SHALL preserve outputs, KV writes, state writes and aliasing, and SHALL be kept only when a before/after measurement on the real checkpoint shows the step falls.

#### Scenario: A pass that changes a side effect

- **WHEN** a candidate pass would remove a KV write or a state write, or change aliasing
- **THEN** validation rejects the candidate and publishes no partial optimized graph

#### Scenario: A pass that does not shorten the step

- **WHEN** a bit-identical pass removes launches but the measured step does not fall
- **THEN** the pass is not enabled and its numbers are recorded with the reason

### Requirement: compiled-decode-programs promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed
