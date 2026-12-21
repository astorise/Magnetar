## ADDED Requirements

### Requirement: A Trace-Built Ranking Declares Its Prompts and Provenance

A ranking built from Magnetar's own routing traces SHALL declare, in the `source` string the `expert-priors` export carries, the builder and its version, the identity of the prompts manifest it was built from (the questions, their template and lengths, and the checkpoint identity), and the digests of the traces read. The declaration SHALL be display-only: no token a Model Instance computes SHALL depend on it, and no Provider SHALL treat a declared ranking as representative of any prompt distribution other than the one its manifest declares.

#### Scenario: A trace-built ranking is served

- **WHEN** a Component serves a ranking whose `source` declares a prompts manifest and trace digests
- **THEN** the Runtime validates the ranking exactly as it validates any ranking (shape, pairs, bounds)
- **AND** the declaration is carried through to display and diagnostics unchanged

#### Scenario: A ranking makes no provenance claim

- **WHEN** a ranking's `source` declares no prompts manifest (Strata's bundled files, a hand-written ranking)
- **THEN** it is served and validated exactly as before
- **AND** nothing in the Runtime or a Provider infers representativeness from its absence

#### Scenario: A ranking is used outside its declared prompts

- **WHEN** a Provider seeds its expert cache from a trace-built ranking and a request's prompts fall outside the declared manifest
- **THEN** the tokens computed are the same as without the ranking
- **AND** only which experts are resident first may differ, within the Provider's quota
