## ADDED Requirements

### Requirement: Generation Leases

A prepared plan of a running request SHALL hold every prepared kernel it can launch. A cached plan, a closed session and a recording SHALL NOT hold one. A recording or decode program that launches a kernel SHALL be dropped before the kernel is released.

#### Scenario: A recording does not keep a kernel

- **WHEN** a pooled decode capture launches a replaced kernel and no request holds that kernel
- **THEN** the capture is released first, and the kernel after it

### Requirement: Drain Before Release

The Runtime of a loaded model SHALL release a replaced kernel, letting the Provider release its native module, once no running request holds it. A replaced kernel SHALL NOT be released while it is kept for rollback: each operator keeps the one its last swap replaced, until its next swap or until the host ends the window. A revoked kernel SHALL NOT wait for the requests that hold it, since none dispatches it again: the Runtime SHALL ask the Provider to release it at once. The Provider SHALL refuse while a capture or a launch still needs the kernel, and the Runtime SHALL then ask again once no request holds it.

#### Scenario: A swap while requests run

- **WHEN** kernel N is replaced and its rollback window ended while a request still decodes on it
- **THEN** N stays loaded until that request completes, and is released afterwards

#### Scenario: A revocation while a request runs

- **WHEN** kernel N is revoked between two steps of a request that runs on it, and no capture launches N
- **THEN** N is released at once, and the request, if it goes on, runs its next step on another eligible kernel

#### Scenario: A revocation while a capture launches the kernel

- **WHEN** kernel N is revoked while a capture of a running request launches it
- **THEN** the Provider refuses the release, and N is released once that request no longer holds it

### Requirement: Promotion At Plan Boundaries

Promoting a generation SHALL publish a new registry revision without mutating any existing plan, capture or in-flight request. Plans resolved after the revision SHALL use the promoted generation. Step capture keys SHALL include the generations a capture launches, so a step resolved to a new generation records a new capture instead of replaying the old one.

#### Scenario: Promotion during decode

- **WHEN** N+1 is promoted while a request is mid-decode on N
- **THEN** that request finishes on N with its captures, and the next request's plan and captures use N+1

#### Scenario: A stale capture is not replayed

- **WHEN** a decode step resolves to N+1 and a capture keyed on N exists for the same store set
- **THEN** the step records a new capture keyed on N+1

### Requirement: Rollback And Revocation Without Restart

The Runtime SHALL roll back by pinning again the bundle kept for rollback, and SHALL refuse a released bundle with a structured reason until it is delivered again. Revocation SHALL remove a generation from selection at once. In-flight work SHALL follow the configured `RevocationInFlightPolicy` (allow to complete, cancel if safe, fail closed). A request allowed to complete SHALL NOT dispatch the revoked generation again. A revoked generation the Provider still holds SHALL be released by a later attempt.

#### Scenario: Rollback after a regression

- **WHEN** N+1 is swapped back to N within the window
- **THEN** new plans use N again, and N+1 is released after the next swap or the end of the window, once no request holds it

#### Scenario: Revocation with fail-closed policy

- **WHEN** N+1 is revoked under `FailClosed` while requests run on it
- **THEN** those requests fail at the next step boundary with a structured error, and new requests select another eligible generation

### Requirement: No Leaked Native Handles

A replaced or revoked kernel SHALL have its Provider module released, at the latest once no request holds it. A Runtime that is dropped SHALL release every kernel it still holds. A refused release SHALL be tried again. A draining kernel whose holders never reach zero SHALL be observable.

#### Scenario: Cancellation releases a kernel

- **WHEN** the only request holding a replaced kernel is cancelled
- **THEN** the kernel is released

#### Scenario: A model is loaded again on the same Provider

- **WHEN** a model that pins a delivered kernel is unloaded and another is loaded on the same Provider
- **THEN** the same bundle is delivered to it
