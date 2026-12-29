## ADDED Requirements

### Requirement: A model holding half-precision and packed weights is exercised on a real Provider path

The Runtime's quality suites SHALL include a model that holds at least one weight in half precision and at least one in a packed quantized format, executed by a real Provider, not by a test double that answers by fiat. The Provider that exercises the packed weight SHALL be named, because the Reference CPU declines packed weights.

Status: proposed. This requirement states what the evidence must show; the suites that show it are tasks 2.1 to 2.3 of the change.

#### Scenario: Mixed storage generates

- **GIVEN** a model with a half-precision weight and a packed weight, and a Provider that executes both
- **WHEN** the model generates greedy tokens for a text
- **THEN** the tokens and logits match the reference within the tolerance of the suite, and the report says which weight was held in which format

#### Scenario: A declined format is reported

- **WHEN** the Provider declines the packed format of a weight
- **THEN** the report names the weight and the format the Provider fell back to, and the run does not count as exercising the packed path

### Requirement: The packed-activation default is qualified per checkpoint and length

A default for the activations of matmuls over packed weights SHALL be reported, for each checkpoint and context length of the suite, as the number of texts whose greedy tokens match the reference, the perplexity change, the logit error and the time per token, with the texts that differ and the position of their first differing token.

Status: proposed. The default itself is decision J2; this requirement does not change it.

#### Scenario: The default keeps every token

- **WHEN** the default path runs a checkpoint and length of the suite
- **THEN** the report shows the same greedy tokens as the reference on every text, or lists the texts that differ

#### Scenario: A checkpoint that does not fit dequantized

- **WHEN** a checkpoint's weights do not fit the card dequantized
- **THEN** the report names the reference used instead and says that "same tokens" is relative to it

### Requirement: The q4_0 V-history decode fails a test when it is broken

The `q4_0` V-history decode SHALL be covered by a test, in Magnetar or in the Provider repository, that fails when the decode is broken, and the report SHALL cite the check that shows it fails.

Status: proposed.

#### Scenario: A broken decode is caught

- **WHEN** the V decode is changed to return wrong values
- **THEN** the cited test fails

#### Scenario: A q4_0 history on a GPU run

- **WHEN** a GPU run compares a `q4_0` V history with an `f32` history on a named checkpoint
- **THEN** the report gives the perplexity change and whether the greedy tokens are identical, with the run cited
