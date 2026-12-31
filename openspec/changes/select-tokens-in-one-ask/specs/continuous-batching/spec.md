## ADDED Requirements

### Requirement: The Rows Of A Pass Are Asked For Together

When Runtime asks a Provider to select the tokens of a replayed pass, it SHALL ask for all its rows in one call, each with the rules of the session it belongs to. The Provider SHALL answer each row as it answers that row asked for alone, in the order of the call, and SHALL end its answer at the first row that it does not settle. A Provider that does not implement the call SHALL be asked for one row after the other.

#### Scenario: Rows with different rules

- **GIVEN** a replayed pass of a greedy session and of a session that draws
- **WHEN** Runtime asks for their tokens
- **THEN** the Provider is called once, and each session gets the token it gets alone

#### Scenario: A row in the middle is not settled

- **GIVEN** a call for three rows
- **WHEN** the Provider's answer for the second one is missing or breaks its contract
- **THEN** the first row keeps its token, and the two others are selected on the host from the pass's logits
