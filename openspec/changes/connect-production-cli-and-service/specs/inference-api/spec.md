## MODIFIED Requirements

### Requirement: Generation Result

Generation result SHALL include stable output, finish reason, usage, diagnostics, and error metadata without raw internal handles. For a request made in a session, including one that the Runtime opened for that request alone, it SHALL name that session.

#### Scenario: Generation stopped

Given stop condition is reached

When result is returned

Then finish reason and usage metadata are included.

#### Scenario: Generation cancelled by its caller

- **WHEN** a caller stops a streaming generation for which the Runtime opened a session
- **THEN** the result names that session
