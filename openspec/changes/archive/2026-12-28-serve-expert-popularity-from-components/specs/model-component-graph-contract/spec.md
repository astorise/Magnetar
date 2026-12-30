## ADDED Requirements

### Requirement: A Component May Serve Advisory Expert Priors

A Model Component MAY export `expert-priors`, which returns for the active Model Instance a ranking of the `(layer, expert)` pairs of its mixture of experts, the most routed first, together with the layer count, the routed experts per layer and a source description. A ranking MAY leave pairs out: they rank after every pair it holds. The ranking SHALL be advisory: no token a Model Instance computes SHALL depend on whether it was exported, validated, handed to a Provider or used.

#### Scenario: A Component does not export expert priors

- **WHEN** a Component compiled against an earlier contract version, or one that returns `none`, is loaded
- **THEN** the Model Instance loads and runs exactly as before
- **AND** a Provider receives no ranking

#### Scenario: A ranking is used

- **WHEN** a Component returns a valid ranking and a Provider seeds its expert cache from it
- **THEN** the tokens computed are the same as without the ranking
- **AND** only which experts are resident first differs

### Requirement: The Runtime Validates Expert Priors Before Handing Them On

The Runtime SHALL treat a returned ranking as untrusted data. It SHALL check that its layer count and routed experts per layer equal the Model Instance's `model-config`, that every pair is within those counts and appears once, and that the list and its source description are within the bounds the Runtime declares, and it SHALL hand a Provider only a ranking that passes, and only a Provider that declares it can use one. A ranking that fails SHALL be dropped whole with a diagnostic and SHALL NOT fail the load or the inference. An error or a panic of the Provider that is offered the ranking SHALL cost the hint alone.

#### Scenario: A ranking has the wrong shape

- **WHEN** a ranking declares a layer count or a routed experts per layer different from the Model Instance's
- **THEN** it is dropped with a diagnostic and no Provider receives it
- **AND** the Model Instance loads and runs without a ranking

#### Scenario: A ranking holds an invalid pair

- **WHEN** a ranking contains a pair outside the declared layers and experts, or the same pair twice
- **THEN** it is dropped with a diagnostic and no Provider receives it

#### Scenario: A Provider refuses the ranking

- **WHEN** a Provider answers the offer of a valid ranking with an error, or panics
- **THEN** the Runtime keeps the refusal with the Model Instance
- **AND** the load completes and the Model Instance runs without a ranking

### Requirement: Expert Priors Are Requested Once Per Model Instance

The Runtime SHALL invoke `expert-priors` at most once for a Model Instance, after its `model-config` is bound, and SHALL keep the validated result for the instance's lifetime. It SHALL NOT invoke it per step, per request or per Device.

#### Scenario: A Model Instance serves many requests

- **WHEN** a Model Instance serves several prompts
- **THEN** `expert-priors` was invoked once
- **AND** its Provider was offered the validated ranking once, after its host-memory quota was applied and the weights were written, and before the first request
