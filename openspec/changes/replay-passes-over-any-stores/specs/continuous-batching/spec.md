## RENAMED Requirements

- FROM: `### Requirement: A Recorded Pass Serves Its Own Sessions`
- TO: `### Requirement: A Recorded Pass Serves Any Sessions It Fits`

## MODIFIED Requirements

### Requirement: A Recorded Pass Serves Any Sessions It Fits

Where a Provider captures steps and replays them over other stores, Runtime SHALL replay the recorded pass of several sessions for any group of as many sessions under the same pinned Kernels and the same adapters, each at its own position, when no session's store holds more rows than the captured one in its place. When a store holds more, Runtime SHALL have the pass captured again over the stores of that group. A replayed pass SHALL give each session the logits of its own step. The recordings held SHALL be bounded in number and in memory, the last one that served aside, and Runtime SHALL release those of several sessions when the Provider runs short of memory for a prompt. A pass that fails or panics SHALL leave no capture open.

#### Scenario: Other sessions decode together

- **GIVEN** a recorded pass of two sessions
- **WHEN** two others, or one of them and another, decode together at positions of their own, in stores that are no larger
- **THEN** the pass is replayed over their stores, and each session gets the logits its own step gives

#### Scenario: One session ran a step alone

- **GIVEN** two sessions whose shared pass was captured
- **WHEN** one of them runs a step alone and they then decode together
- **THEN** the pass is replayed, and each session gets the logits its own step gives

#### Scenario: A session has a larger store

- **GIVEN** a recorded pass of two sessions
- **WHEN** a session with a larger store than the captured ones decodes with another
- **THEN** the pass is captured again without a pass node by node, and the new recording serves both groups from then on

#### Scenario: The sessions end

- **GIVEN** a recorded pass of several sessions
- **WHEN** they all end and others decode together
- **THEN** the pass is replayed over the stores of the new ones

#### Scenario: The recordings hold more memory than they may

- **GIVEN** recorded passes that hold all the memory that recordings may hold together
- **WHEN** a pass of another kind runs for the first time
- **THEN** the recording that has not served for longest is released, and that of the latest pass is kept

#### Scenario: A captured pass panics

- **GIVEN** a pass that is being captured
- **WHEN** a Kernel submission panics
- **THEN** the Provider's capture is discarded, and each session's next step gives the logits its own step gives

#### Scenario: A Provider keeps to the captured stores

- **GIVEN** a Provider that captures steps and does not replay them over other stores
- **WHEN** several sessions decode together
- **THEN** their pass runs node by node, and nothing is captured for it

## ADDED Requirements

### Requirement: A Replay Over Other Stores Is Checked First

Before it replays a captured pass over other stores, a Provider SHALL check that each store exists, has the captured width, no more rows than the captured one and room for a row at its session's position, and that no store serves two rows. A Provider SHALL refuse a replay that fails the check without writing to any store. A replay SHALL leave the captured stores it does not use as they were.

#### Scenario: A store does not fit

- **WHEN** a replay names a store that is larger than the captured one, is full at its row's position, or is named for two rows
- **THEN** the replay is refused, and every store keeps its content

#### Scenario: The captured stores are gone

- **GIVEN** a captured pass whose own stores were released
- **WHEN** it is replayed over other stores that fit
- **THEN** each row gets the result of its session's own step
