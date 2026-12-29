## MODIFIED Requirements

### Requirement: Production Generation Delivers Ordered Incremental Stream Events

A production generation entry point SHALL be able to deliver each produced token to a caller-supplied callback as it is produced, in production order, rather than only after the entire generation completes. Each token event SHALL carry the produced token id and an incremental, tokenizer-decoded text delta. A character that the produced tokens leave incomplete SHALL NOT be delivered until the token that completes it, whose delta SHALL carry it whole. The terminal event SHALL carry the end of the text that no token's delta carried.

#### Scenario: Multi-token CPU generation delivers ordered events before completion

- **WHEN** a streaming production generation request produces more than one token on Reference CPU
- **THEN** the caller's callback receives one `Token` event per produced token, in the exact order the tokens were produced, before the terminal `Finished` event

#### Scenario: Streamed text reconstructs the non-streaming result exactly

- **WHEN** the text deltas from every `Token` event delivered during a streaming generation, and that of its `Finished` event, are concatenated in delivery order
- **THEN** the result is exactly equal to the same request's non-streaming decoded output text, with no duplicated or missing text

#### Scenario: A character spans several tokens

- **WHEN** two or more consecutive tokens are needed to decode one character
- **THEN** the events of the tokens before the last one carry nothing of that character
- **AND** the event of the last one carries it whole

#### Scenario: The text ends with U+FFFD

- **WHEN** the generation ends before the token that would complete a character, or its last character is U+FFFD
- **THEN** no `Token` event carries that end of the text
- **AND** the `Finished` event carries it
