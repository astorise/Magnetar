## ADDED Requirements

### Requirement: The Next Pass May Begin Before The Last One Is Reported

Where a Provider replays recorded passes behind the caller, Runtime SHALL give the Device the next pass of the same sessions once all their tokens are known, and before it commits and reports them, when the last pass was a replay, every open session was in it, none ended with its token and no prompt was read in that step. Runtime SHALL use the results of a pass that was begun only for the step that asks for the same recording over the same stores with the same tokens and positions. The tokens of a session SHALL be the same whether its passes begin early or in their turn. A caller SHALL be able to turn the early beginning off.

#### Scenario: Sessions go on

- **GIVEN** sessions whose shared pass is replayed
- **WHEN** each of them gets a token that does not end it
- **THEN** the Device is given their next pass before the tokens are committed, and the next step reads its results

#### Scenario: A session ends

- **WHEN** a session of the pass gets its last token
- **THEN** no pass begins early, and the next one is a pass of the other sessions

#### Scenario: A session alone

- **GIVEN** a session that is served alone and does not guess its next tokens
- **WHEN** it decodes
- **THEN** it does so in recorded passes of one row, each begun early after the first replay

#### Scenario: A Provider runs a replay while it is asked for

- **WHEN** the Provider does not say that its replays run behind the caller
- **THEN** each pass begins in its turn

### Requirement: What Follows A Pass That Was Begun Waits For It

Until a pass that was begun has ended, Runtime SHALL NOT run anything else on the model, and SHALL NOT release a store, an input or a recording that the pass uses. When its results are not those that the next step needs, Runtime SHALL wait for it and run the pass that is needed. When the Provider refuses to begin a pass early, Runtime SHALL ask for it in its turn.

#### Scenario: A prompt arrives

- **GIVEN** a pass that was begun
- **WHEN** the next step holds a prompt to read
- **THEN** the results of the pass are read before the prompt runs

#### Scenario: A session is cancelled

- **GIVEN** a pass that was begun
- **WHEN** one of its sessions is cancelled
- **THEN** its stores are released after the pass has ended, and the other sessions get the answers they get without it

#### Scenario: Serving stops

- **GIVEN** a pass that was begun
- **WHEN** the caller stops serving
- **THEN** the pass has ended before the sessions' stores are released
