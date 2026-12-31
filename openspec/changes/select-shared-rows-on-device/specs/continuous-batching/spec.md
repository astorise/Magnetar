## ADDED Requirements

### Requirement: A Shared Pass Selects Where Its Logits Are

When a pass of several sessions is replayed and each session's token can be selected without its logits, Runtime SHALL ask the Provider to select each row's token, or its candidates, under the rules of the session the row belongs to. It SHALL read the logits of every row to the host when the Provider does not settle every row, and SHALL count them all as read. Each session SHALL get the token it gets from its own logits.

- **Status:** tested on a test Provider that replays over the Reference CPU. The Providers pinned by the repository run no shared pass (`design.md`, D4).

#### Scenario: Every row is settled

- **GIVEN** sessions that select under different rules and decode together again
- **WHEN** the Provider settles every row of their replayed pass
- **THEN** each session gets the token it gets alone, and no logits are read to the host

#### Scenario: A row is not settled

- **WHEN** the Provider does not settle one of the rows
- **THEN** that row and those after it are selected on the host from the pass's logits, and each session gets the token it gets alone

#### Scenario: A session needs its logits

- **WHEN** one session of the pass has a constraint, or a draw that no top-k or top-p bounds
- **THEN** the Provider is asked for none of the rows, and every token is selected on the host

#### Scenario: Selection on the Device is off

- **WHEN** `MAGNETAR_DEVICE_SELECTION=0` is set
- **THEN** the Provider is asked for none of the rows

### Requirement: A Replayed Pass Needs A Ready Model

Before it runs or replays a pass over several rows, Runtime SHALL refuse it if the Model Instance is not ready to generate. A refused pass SHALL commit nothing.

#### Scenario: The model is gone

- **GIVEN** a recorded pass of several sessions, or a recorded verification pass
- **WHEN** the Model Instance is no longer ready
- **THEN** the pass is refused, nothing is replayed, and the sessions keep the rows they had
