## ADDED Requirements

### Requirement: By-Row Decode Operators

The catalog SHALL define `rope-by-row` and `attention-by-row`, the forms of `rope` and `attention` whose rows belong to as many sessions. A tensor of `[B]` positions SHALL give each row's position, which is also the number of rows its session holds. `attention-by-row` SHALL write row `b` of K and of V into the stores of session `b` after the rows it holds, and SHALL let row `b` of Q attend to those rows of session `b` alone. It SHALL check every shape, every position and the room in every store before it writes, and SHALL refuse two rows that name the same store.

#### Scenario: Each row attends to its own session

- **GIVEN** two sessions whose stores hold a different number of rows
- **WHEN** `attention-by-row` runs their next rows
- **THEN** each output row equals the attention of that session alone, and each store has one more row

#### Scenario: A store has no room

- **GIVEN** a row whose session's stores are full
- **WHEN** `attention-by-row` runs
- **THEN** it fails, and no store of any session has changed

### Requirement: By-Row Operators Come From The Runtime

Only Runtime SHALL emit `rope-by-row` and `attention-by-row`, over stores it holds. A Component graph that holds either SHALL be refused before it runs.

#### Scenario: A Component emits the operator

- **GIVEN** a Component whose graph holds `attention-by-row` over a weight
- **WHEN** Runtime validates the graph
- **THEN** the graph is refused, and the operator is named
