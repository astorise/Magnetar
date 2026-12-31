## ADDED Requirements

### Requirement: One Pass Decodes Several Sessions

Runtime SHALL be able to run the next decode step of several sessions of one loaded model in one pass, each session at its own position and over its own KV history. A session SHALL get from the pass the logits its own step would give it, whatever sessions run beside it, and its token SHALL be selected, committed and streamed as after a step of its own. Where a Provider's Kernels round a row differently among others than alone, that Provider SHALL document it. Sessions SHALL share a pass only under the same pinned Kernels and the same adapter set.

#### Scenario: Sessions at different positions

- **GIVEN** three sessions of one model that have decoded different numbers of tokens
- **WHEN** one pass runs their next step
- **THEN** each gets the logits its own step gives, bit for bit on the Reference CPU, and only its own history grows

#### Scenario: A session leaves and another joins

- **GIVEN** sessions that decode in one pass
- **WHEN** one of them ends and another completes its prompt
- **THEN** the next pass runs the sessions then decoding, and each still gets the tokens of its request alone

#### Scenario: Sessions under different pins or adapters

- **GIVEN** sessions of one model under two adapter sets
- **WHEN** they decode at the same step
- **THEN** no pass holds sessions of both sets

### Requirement: A Recorded Pass Serves Its Own Sessions

Where a Provider captures steps, Runtime SHALL replay the pass of a group of sessions that decode together again and again. A recording SHALL be replayed only for the stores it was captured on, under the same pinned Kernels, and with every session as far ahead of the others as it was then. A replayed pass SHALL give each session the logits of its own step. The recordings held SHALL be bounded in number and in memory, and each SHALL be released no later than the stores it fills. A pass that fails or panics SHALL leave no capture open.

#### Scenario: The same sessions decode together

- **GIVEN** two sessions whose shared pass was captured
- **WHEN** they decode together again, in either order
- **THEN** the pass is replayed, and each session gets the logits its own step gives

#### Scenario: One session ran a step alone

- **GIVEN** two sessions whose shared pass was captured
- **WHEN** one of them runs a step alone and they then decode together
- **THEN** the recording is not replayed, and each session gets the logits its own step gives

#### Scenario: The sessions end

- **GIVEN** sessions with stores of their own whose shared pass was captured
- **WHEN** one of them ends
- **THEN** the recording and the resources of the pass are released

#### Scenario: The recordings hold more memory than they may

- **GIVEN** recorded groups whose passes hold all the memory that recordings may hold together
- **WHEN** another group runs its first pass
- **THEN** the oldest group's recording is released, and that of the latest group is kept

#### Scenario: A captured pass panics

- **GIVEN** a group whose pass is being captured
- **WHEN** a Kernel submission panics
- **THEN** the Provider's capture is discarded, and each session's next step gives the logits its own step gives

### Requirement: Sessions That Cannot Share A Pass Decode Alone

Runtime SHALL decode sessions one after the other wherever a shared pass is not known to give each its own result: a Provider that does not implement the operators, a graph holding an operator not known to compute each row by itself, recurrent state, a history that is not kept in f32 stores in place, a model spread over several Devices, or a session older than a Kernel revocation. A model SHALL answer the same requests whether or not its sessions can share a pass.

#### Scenario: A Provider without the operators

- **GIVEN** a Provider that does not advertise the by-row operators
- **WHEN** two sessions decode at the same step
- **THEN** each runs its own step and gets the tokens of its request alone

#### Scenario: A Kernel is revoked

- **GIVEN** two sessions that decode in one pass and hold a Kernel
- **WHEN** that Kernel is revoked
- **THEN** neither joins another pass, and the next step of each follows the revocation policy

### Requirement: A Failed Pass Leaves Its Sessions Unchanged

A pass that fails SHALL leave every session at the position it had committed, with the resources of the pass released. Each session SHALL then be able to run the same step alone, with the result it would have had. A repeated failure SHALL NOT cost every step a failed pass.

#### Scenario: A pass fails after some layers have run

- **GIVEN** a pass whose last layer fails
- **WHEN** the sessions then run their steps alone
- **THEN** each gets the logits of a session no pass was tried for
