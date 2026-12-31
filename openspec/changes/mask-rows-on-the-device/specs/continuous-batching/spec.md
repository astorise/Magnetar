## MODIFIED Requirements

### Requirement: A Shared Pass Selects Where Its Logits Are

When a pass of several sessions is replayed and each session's token can be selected without its logits, Runtime SHALL ask the Provider to select each row's token, or its candidates, under the rules of the session the row belongs to. The tokens that an output constraint allows SHALL be among those rules. Runtime SHALL read the logits to the host when the Provider does not settle every row. Each session SHALL get the token it gets from its own logits.

#### Scenario: Every row is settled

- **GIVEN** sessions that select under different rules and decode together again
- **WHEN** the Provider settles every row of their replayed pass
- **THEN** each session gets the token it gets alone, and no logits are read to the host

#### Scenario: A constrained session beside others

- **GIVEN** a session whose output follows a schema, and others without a constraint
- **WHEN** their pass is replayed
- **THEN** each session gets the token it gets alone, and no logits are read to the host

#### Scenario: A row is not settled

- **WHEN** the Provider does not settle one of the rows
- **THEN** that row and those after it are selected on the host from the pass's logits, and each session gets the token it gets alone

#### Scenario: A session needs its logits

- **WHEN** one session of the pass draws among more than a few tokens without a top-k or top-p
- **THEN** the Provider is asked for none of the rows, and every token is selected on the host

#### Scenario: Selection on the Device is off

- **WHEN** `MAGNETAR_DEVICE_SELECTION=0` is set
- **THEN** the Provider is asked for none of the rows
