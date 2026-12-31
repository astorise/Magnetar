## ADDED Requirements

### Requirement: The CUDA Provider Launches Shared Rows Together

The CUDA Provider SHALL run `rope-by-row` and `attention-by-row` in a number of launches that does not depend on the number of rows, for up to the rows that `attention-by-row` takes. Each row SHALL have the bits that its session's own rotation, cache write and attention give, and each store SHALL hold what they leave. A captured pass SHALL replay with each row at its session's position and over its session's stores.

#### Scenario: Sessions with stores of different sizes

- **GIVEN** sessions at different positions whose stores have different capacities
- **WHEN** `attention-by-row` runs their next rows
- **THEN** each row and each store equals, bit for bit, what the session's own write and attention give

#### Scenario: A captured pass serves other sessions

- **GIVEN** a captured pass of several sessions
- **WHEN** it is replayed over the stores of others, at positions of their own
- **THEN** each row and each store equals, bit for bit, what a pass that is not captured gives
