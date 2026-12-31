## ADDED Requirements

### Requirement: A Row Names The Tokens It Allows

When a request allows some tokens only, by its output constraint, its mask or its list of allowed tokens, Runtime SHALL tell the Provider which columns of the row are allowed when it asks for the row's token or candidates. It SHALL use no column of the answer that is not allowed. When it asks for every allowed column, it SHALL settle the step from their scores under any of the request's rules, and SHALL read the row when one is missing.

#### Scenario: A constrained step is settled on the Device

- **GIVEN** a request whose output constraint allows some tokens, on a Provider that reads the list
- **WHEN** the Provider answers its step
- **THEN** the token is the one that the masked row gives on the host, the constraint moves on with it, and the row is not read

#### Scenario: A few allowed tokens settle an unbounded draw

- **GIVEN** a request that draws without top-k or top-p, and allows a few tokens
- **WHEN** the Provider returns the score of each of them
- **THEN** the token and the random state are, bit for bit, those that the masked row gives

#### Scenario: An answer that breaks the list

- **WHEN** a Provider's answer holds a column that is not allowed
- **THEN** the answer is not used, and the step is selected on the host

#### Scenario: A Provider that does not read the list

- **WHEN** a Provider does not implement the call for several rows
- **THEN** a row that allows some tokens only is read to the host, and gets the same token
