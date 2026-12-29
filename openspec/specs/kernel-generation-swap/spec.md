# kernel-generation-swap Specification

## Purpose
This specification defines how a running Runtime replaces a delivered kernel without a restart: what holds a kernel, when it is released, when a change takes effect, rollback and revocation. A generation is one delivered bundle: each has a `KernelId` of its own, and what serves an operator is the bundle pinned for it, or the built-in kernels.

It comes from the change `serve-kernel-bundles-and-swap-generations`, archived on 2026-12-29 with tasks 1.5, 2.1 to 2.5, 3.1, 3.2 and 3.6 open. The requirements below state what the code does, not the whole of those tasks. Tasks 2.1 to 2.5 name counted leases, which its design D3 replaced by the set of pins that a request's plans hold.

## Requirements

### Requirement: Running Requests Hold Their Kernels

A prepared plan of a running request SHALL hold every delivered kernel it can launch. A closed session and a recording SHALL NOT hold one. Before it counts what holds a kernel, a loaded model SHALL discard the cached plans of pins no longer in force. Before it releases a replaced kernel, it SHALL drop the recordings and decode programs made under the pins that named it. After a revocation, it SHALL drop every recording and decode program before it runs another step.

#### Scenario: A recording does not keep a kernel

- **WHEN** a pooled decode capture launches a replaced kernel, the kernel's rollback window has ended and no request holds the kernel
- **THEN** the capture is released first, and the kernel after it

### Requirement: Drain Before Release

A loaded model SHALL release a replaced kernel, letting the Provider release its native module, once no running request holds it. It SHALL look for such kernels when a request ends and after a delivery, a swap or a revocation. A replaced kernel SHALL NOT be released while it is kept for rollback: each operator keeps the one its last swap replaced, until its next swap or until the window ends.

A revoked kernel SHALL NOT wait for the requests that hold it, since none dispatches it again: the Runtime SHALL ask the Provider to release it at once. The Provider SHALL refuse while a capture or a launch still needs the kernel, and a loaded model SHALL then ask again once no request holds it.

- **Status:** checked with CUDA Graphs captures on an RTX 3060 (run 52384234284). A host that drives a `Runtime` without a loaded model gets less: a replaced kernel stays until the Runtime is dropped, and a refused release of a revoked one is asked again when the host asks for the revocation again or when the Runtime is dropped.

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

Changing the delivered kernel pinned for an operator SHALL publish a new registry revision, and SHALL NOT change any existing plan, recording or running request. Plans resolved after the change SHALL use the pinned kernel wherever it is compatible: on its Provider and its Device, for the shapes it was built for. The Runtime's recordings and decode programs SHALL be bound to the set of pins of the plan they were made under, so a step under another set does not replay them.

#### Scenario: Promotion during decode

- **WHEN** N+1 is pinned while a request is mid-decode on N
- **THEN** that request finishes on N with its recordings, and the next request's plan and recordings use N+1

#### Scenario: A stale recording is not replayed

- **WHEN** a decode step runs under a plan that pins N+1, and a recording made under N's pins exists for the same store set
- **THEN** the step does not replay it, and the Runtime records again under the new pins

### Requirement: Rollback And Revocation Without Restart

The Runtime SHALL roll back by pinning again the bundle kept for rollback, and SHALL refuse to pin a released bundle, with a structured reason, until it is delivered again. A revocation SHALL remove a kernel from selection at once and end its pin: the built-in kernels then serve its operator. A step session whose pins contain a revoked kernel SHALL follow the configured `RevocationInFlightPolicy` at its next step or commit. It completes without that kernel (`AllowToComplete`), is cancelled (`CancelIfSafe`), or is refused with an error that names the kernel (`FailClosed`, and `ProviderSpecific`, since no Provider has a policy of its own). A session that completes SHALL NOT dispatch the revoked kernel again.

- **Status:** the Runtime does not watch the trust store: the deployment asks it to evaluate its delivered kernels again. `generate` and `generate_streaming` hold the model until they end, so no revocation reaches them on the way.

#### Scenario: Rollback after a regression

- **WHEN** N+1 is swapped back to N within the window
- **THEN** new plans use N again, and N+1 is released after the next swap or the end of the window, once no request holds it

#### Scenario: Revocation with fail-closed policy

- **WHEN** N+1 is revoked under `FailClosed` while step sessions run on it
- **THEN** each is refused at its next step or commit with an error that names the kernel, and new requests run on the built-in kernels

### Requirement: No Leaked Native Handles

A loaded model SHALL release a revoked kernel, and a replaced kernel no longer kept for rollback, at the latest when it next looks for kernels to release after no request holds them. It SHALL try a release the Provider refused again the next time. A Runtime that is dropped SHALL ask the Provider to release every kernel it still holds, and SHALL report each refusal; a loaded model SHALL drop its recordings first. A draining kernel SHALL be observable, with the number of plans that hold it.

- **Status:** nothing retries a release refused while the Runtime is dropped: it is reported on the standard error output, and the kernel stays with the Provider. The release at the drop is tested with a loaded model; no test drops a Runtime without one.

#### Scenario: Cancellation releases a kernel

- **WHEN** the only request holding a replaced kernel, no longer kept for rollback, is cancelled
- **THEN** the kernel is released

#### Scenario: A model is loaded again on the same Provider

- **WHEN** a model that pins a delivered kernel is unloaded and another is loaded on the same Provider
- **THEN** the same bundle is delivered to it
