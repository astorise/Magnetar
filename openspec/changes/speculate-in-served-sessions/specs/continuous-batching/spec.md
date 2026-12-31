## ADDED Requirements

### Requirement: A Served Session May Speculate

Runtime SHALL accept a served request that asks for speculation, and SHALL give it the tokens, the text and the finish reason it gets without speculation. A session SHALL verify its drafts only at a step where no other session decodes, or where the sessions of the model cannot share a pass. The tokens a pass verified SHALL be delivered in order, one per step of the session. Its result SHALL count the drafts proposed and accepted.

#### Scenario: One session is served

- **GIVEN** a served session whose request asks for speculation, and no other session
- **WHEN** its answer repeats text of its prompt
- **THEN** passes verify several tokens, and the answer and its stream are those of the same request without speculation

#### Scenario: Several sessions decode

- **GIVEN** two sessions that ask for speculation, on a model whose sessions share passes
- **WHEN** both decode
- **THEN** they share their passes and neither verifies drafts, until one is left alone

#### Scenario: A stop sequence ends inside a pass

- **GIVEN** a served session with a stop sequence
- **WHEN** a pass verifies tokens after the end of that sequence
- **THEN** the answer ends with the sequence, and the later tokens are neither delivered nor counted

### Requirement: Speculation Costs No Served Answer

A verification pass that fails SHALL leave the session at its committed tokens, and the session SHALL go on without drafts and report why. An error in the selection or in the commit of a token SHALL end the session, as it does without speculation. A model that verifies no drafts, a recurrent one among them, SHALL serve the request without them and report it. Tokens verified and not delivered yet SHALL be refused by a Kernel revocation as a token awaiting its commit is, and SHALL be left out of the result of a cancelled session.

#### Scenario: A pass fails

- **GIVEN** a served session that speculates
- **WHEN** its verification pass fails
- **THEN** its answer is the one it gives without speculation, and its result carries a diagnostic

#### Scenario: A recurrent model is asked to speculate

- **GIVEN** a model that keeps recurrent state
- **WHEN** a served request asks for speculation
- **THEN** its answer is the one it gives without speculation, and its result carries a diagnostic

#### Scenario: A session is cancelled with tokens ahead

- **GIVEN** a session that has delivered one of the four tokens a pass verified
- **WHEN** it is cancelled
- **THEN** its result holds the tokens delivered so far, and its memory is released
