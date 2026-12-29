# multi-device-placement Specification

## Purpose
Defines Magnetar's local multi-Device placement contract: Runtime-owned placement decisions, explicit placement plans, eligibility-before-ranking, explicit cross-Device movement, and heterogeneous-Device support -- plus the real, hardware-verified facts this repository has actually confirmed about it: concurrent multi-Provider Runtime registration, the Kernel Registry's candidate selection, which lists the kernels of every Provider and selects only from the Provider a request is bound to, a `MultiDevicePlacementPlan` buildable as an explicit record from a real execution's own data (`add-multi-device-cpu-cuda-execution-proof`, CPU+CUDA), and a real chained computation genuinely executing across two physically distinct real GPUs in one Runtime (`add-real-second-gpu-cuda-provider`, verified on `arc-gpu-magnetar`'s CI node). `add-real-peer-to-peer-gpu-movement` closed the peer-access gap: a real, explicit `cuDeviceCanAccessPeer` query and `cuCtxEnablePeerAccess` enable step, and a real cross-GPU device-to-device copy that never touches host memory, verified genuinely executing on two real, physically distinct, peer-capable GPUs. `add-real-per-device-memory-feasibility-ranking` drove the existing `PlacementCandidate`/`select_lowest_cost_eligible` eligibility-and-ranking logic with a real Device's real memory capacity for the first time, verified genuinely on the CI node's real GPU. `add-real-device-loss-degraded-replan-state-machine` exercised the existing `MultiDevicePlacementState` invalidation state machine against a real, two-real-GPU-derived Plan for the first time -- honestly not a hardware-failure-injection test (no safe mechanism exists to force a real GPU to disappear on shared CI infrastructure), but a real Plan and the real, unmodified state-machine code, verified genuinely on the CI node. `add-real-multi-device-model-instance-placement` closed the last of these gaps: production `ModelInstance`-level placement across two real GPUs, achieved via two separate, ordinary `ModelInstance`s (each bound to its own real Provider/Device and materializing only its own real decoder-layer range's weights) and an explicit boundary-tensor hand-off between them -- `ModelInstancePlacement` itself still structurally binds one Provider/Device per instance, deliberately untouched by that design. Verified in three real, increasingly deep steps: bit-for-bit on Reference CPU against a synthetic fixture, on two real physically distinct GPUs for prefill, and on two real GPUs running real multi-step greedy decode against the real, public Qwen2.5-0.5B-Instruct checkpoint, matching the real full, unsegmented graph on one real GPU exactly. `add-real-peer-to-peer-segment-boundary-movement` then closed that remaining follow-up: the segment boundary hidden-state tensor can now move via a real, zero-Host-round-trip `CudaExecutor::copy_tensor_from_peer_admitted` Device-to-Device copy, in addition to the pre-existing Host-staged path, verified genuinely executing (no skip) on two real, physically distinct, peer-capable GPUs, matching the real full, unsegmented graph within tolerance. Memory-feasibility ranking against a genuinely heterogeneous real budget and real hardware-failure-injection for Device loss remain the two permanent, honestly-documented limitations (only identical GPUs are available, and no safe way exists to force a real Device failure).
## Requirements
### Requirement: Runtime Owns Multi Device Placement

Runtime SHALL own concrete Provider/Device placement decisions.

#### Scenario: Model spans two GPUs

Given Model Component describes portable Transformer graph

When Runtime determines model does not fit optimally on one Device

Then Runtime may place graph segments on GPU0 and GPU1.

### Requirement: Model Component Cannot Select Device

Model Component SHALL NOT authoritatively name concrete Device for execution.

#### Scenario: Portable block

Given Model Component emits block 12

When graph is constructed

Then block semantics do not require `gpu-1`.

### Requirement: Placement Plan Is Explicit

Multi-Device execution SHALL be represented through a
MultiDevicePlacementPlan or equivalent explicit Runtime contract.

#### Scenario: Two-stage pipeline

Given blocks 0..15 execute on GPU0

And blocks 16..31 execute on GPU1

When Plan is inspected

Then both bindings and movement boundary are explicit.

### Requirement: Placement Eligibility Precedes Ranking

Runtime SHALL reject incompatible Device placements before performance ranking.

#### Scenario: Fast Device lacks Kernel

Given GPU1 benchmarks faster

But required Kernel is unavailable

When placement is evaluated

Then GPU1 is excluded for that segment.

### Requirement: Cross Device Movement Is Explicit

A Tensor crossing Device placement boundary SHALL use explicit Resource
movement or explicit peer-access path.

#### Scenario: GPU0 stage feeds GPU1 stage

Given output resides on GPU0

When GPU1 consumes it

Then Runtime represents movement/access dependency explicitly.

### Requirement: Host Staging Policy Survives Multi Device Placement

Multi-Device placement SHALL respect existing host-staging policy.

#### Scenario: Only staged route available

Given GPU0 to GPU1 requires host temporary

And host staging is forbidden

When placement is validated

Then Plan is rejected or another placement is chosen.

### Requirement: Peer Capability Is Explicit

Runtime SHALL not infer peer access from Device similarity.

#### Scenario: Same vendor GPUs

Given two GPUs have no usable peer path

When direct peer access is evaluated

Then zero-copy peer placement is rejected.

### Requirement: Per Device Memory Feasibility

Every Device binding SHALL satisfy its own Memory Manager capacity policy.

#### Scenario: Equal layer split exceeds GPU1 memory

Given GPU0 has 24 GiB and GPU1 has 8 GiB

When placement is planned

Then Runtime does not assume a 50/50 split is feasible.

### Requirement: Heterogeneous Devices Are Supported

MultiDevicePlacementPlan SHALL be able to contain Devices with different capabilities.

#### Scenario: Different GPU generations

Given GPU0 and GPU1 support different Kernel specializations

When Plan is built

Then each stage uses compatible Kernel/Device bindings.

### Requirement: Placement Change Uses New Plan Generation

Concrete placement SHALL not silently mutate under in-flight execution.

#### Scenario: GPU1 becomes preferable

Given active Plan uses GPU0

When Runtime re-places work

Then replacement Plan generation is prepared and safely published.

### Requirement: Device Loss Invalidates Dependent Placement

Hard Device loss SHALL invalidate placement bindings requiring that Device.

#### Scenario: GPU1 reset

Given active Plan requires GPU1

When Device is lost

Then no new work uses that Plan.

### Requirement: Degraded Placement Requires Valid Plan

Runtime SHALL not assume remaining Devices can execute model after Device loss.

#### Scenario: Two-GPU model loses one GPU

Given no validated one-GPU fallback exists

When GPU1 fails

Then Runtime returns structured degraded-plan-unavailable state.

### Requirement: Local Multi Device Scope

Baseline contract SHALL remain local to one Runtime/host.

#### Scenario: Remote node offered

Given Device resides on another host

When this contract evaluates placement

Then remote execution is outside its scope.

### Requirement: Runtime Supports Concurrent Multi-Provider Registration

Runtime SHALL support registering more than one Provider simultaneously, with every registered Provider's Kernels present in one shared Kernel Registry.

#### Scenario: Two heterogeneous Providers registered together

- **GIVEN** a Reference CPU Provider and a CUDA Provider, each exposing its own real Device
- **WHEN** both are registered into the same Runtime
- **THEN** Runtime construction succeeds
- **AND** both Providers' Kernels are present in that Runtime's Kernel Registry

### Requirement: Kernel Candidate Enumeration Is Distinct From Affinity Safe Selection

The Kernel Registry MAY list the kernels of every Provider for an Operator, each with the reason it is rejected, if it is. Listing SHALL NOT authorize execution. Before it ranks, selection SHALL exclude a revoked or inactive kernel, a delivered kernel that no pin names, a kernel of another Provider or Device than the request is bound to, and one that does not fit the request's Operator version, data types, layouts, shapes or memory classes. A caller SHALL NOT have to repair the choice. A request bound to a Provider that has no kernel for the Operator, while another Provider has one, SHALL be refused, and SHALL NOT be served by that other Provider. A request bound to no Provider SHALL rank the kernels of every Provider, except delivered ones: these serve only a request bound to their Provider.

- **Status:** the refusal gives the reason of the first kernel in the list. For a Provider without a kernel that is `ResourceAffinityConflict`, unless that first kernel is revoked or inactive. Of the memory constraints, selection filters the memory class only; it does not compare what a kernel needs with the memory that is free. Nothing moves a tensor to make a kernel eligible: a caller that moves one asks again with its new affinity. To refuse rather than to use another Provider is the tech lead's decision under the owner's delegation, not ratified by the owner (astorise/Magnetar#763).

#### Scenario: Faster foreign Provider conflicts with live residency

- **GIVEN** a request bound to Provider A and a better ranked kernel of Provider B
- **WHEN** the registry selects a kernel
- **THEN** B's kernel is excluded before the ranking, and A's is selected

#### Scenario: Bound Provider without a kernel for the operator

- **GIVEN** a request bound to Provider C, and active kernels of Providers A and B only for its Operator
- **WHEN** the registry selects a kernel
- **THEN** the request is refused with `ResourceAffinityConflict`, and no kernel of A or B is selected

#### Scenario: Diagnostic enumeration across Providers

- **WHEN** a tool asks for the candidates of a request
- **THEN** the kernels of every Provider are listed with the reason of each rejection, and the list dispatches nothing

### Requirement: A Multi-Device Placement Plan Can Be Built From a Real Execution's Own Data

`MultiDevicePlacementPlan`, `DeviceSet`, `PipelineStage`, and `StageMovementEdge` SHALL be constructible from the real `DeviceMetadata`, `DeviceAvailability`, and `TensorResourceId`s of an execution that has already run, as an explicit, structurally-validated record of that execution's real cross-Device stages and movement.

#### Scenario: Two real Devices, two real stages

- **GIVEN** two real Devices from two real Providers, and a real two-stage computation that has already executed successfully across both
- **WHEN** a `DeviceSet` is built from both Devices' own real metadata/availability, and a `MultiDevicePlacementPlan` is built with one `PipelineStage` per real stage and one `StageMovementEdge` for the real cross-Device movement between them
- **THEN** the Plan reaches `Ready` via `mark_ready`
- **AND** its fingerprint is real and stable

### Requirement: Multi-Device Placement Plan Does Not Yet Gate Execution

A `MultiDevicePlacementPlan` SHALL be permitted to exist purely as a descriptive record: no execution path in this Runtime is required to consult or be gated by one until a future change wires it in as an enforced contract.

#### Scenario: Execution proceeds without consulting a Plan

- **GIVEN** a real cross-Device execution driven directly through `KernelSelectionRequest`/`KernelDispatchPlan`/`KernelDispatcher`
- **WHEN** a `MultiDevicePlacementPlan` is built afterward to describe what happened
- **THEN** the execution's own success or failure did not depend on that Plan's existence, content, or state

### Requirement: A Real Chained Computation Can Execute Across Two Physically Distinct Real GPUs

Given two available, distinctly-named CUDA Provider instances bound to two different real GPU ordinals registered into one Runtime, a caller SHALL be able to dispatch a multi-stage computation across both real Devices, with each stage's output explicitly, physically movable to the other Device via an explicit host round trip.

#### Scenario: Two-stage computation across two real GPUs

- **GIVEN** two real, physically distinct GPUs, each with its own registered CUDA Provider instance
- **WHEN** stage one executes on the first real GPU, its result is read back to the host, and admitted fresh into the second real GPU's memory domain for stage two
- **THEN** stage two's real, GPU-computed result matches the expected value for the full chained computation

#### Scenario: Homogeneous real Devices are still tracked as distinct

- **GIVEN** two real GPUs of the identical model and identical memory capacity
- **WHEN** a `DeviceSet` is built from both Devices' own real metadata
- **THEN** the two Devices are recognized as distinct members, not deduplicated by shared architecture/vendor/capacity

### Requirement: Real Peer Access, Once Confirmed Available, Can Genuinely Move a Resource Without Host Staging

When two real Devices report genuine peer-access capability, a caller SHALL be able to move a Tensor Resource between them without host staging, and this movement SHALL be representable with `HostStagingPolicy::Forbid` truthfully -- distinct from a host-staged crossing, which SHALL be represented with `HostStagingPolicy::Permit`.

#### Scenario: A real peer movement is represented as Forbid

- **GIVEN** a real cross-Device movement that used direct peer-to-peer device memory access, never touching host memory
- **WHEN** a `StageMovementEdge` is built to describe it
- **THEN** its `host_staging_policy` is `Forbid`, honestly reflecting that no host staging occurred

#### Scenario: Peer capability absent falls back to explicit host staging

- **GIVEN** two real Devices whose peer-capability query returns false
- **WHEN** a caller needs to move a resource between them
- **THEN** the caller uses an explicit host-staged crossing instead, represented with `HostStagingPolicy::Permit`, never a silent assumption of peer access

### Requirement: Per-Device Memory Feasibility Ranking Is Verified Against Real Device Capacity

The existing `PlacementCandidate`/`select_lowest_cost_eligible` eligibility-and-ranking logic SHALL be exercised with at least one real Device's own real, discovered memory capacity, not only synthetic fixture values, and SHALL correctly reject a candidate whose required bytes exceed its available budget regardless of that candidate's own ranking cost.

#### Scenario: A real feasible candidate is selected over a cheaper infeasible one

- **GIVEN** two placement candidates for the same required byte size -- one backed by a real Device's real, sufficient memory capacity, one backed by an insufficient budget -- where the insufficient candidate has a lower ranking cost
- **WHEN** the candidates are evaluated
- **THEN** the real, sufficient candidate is selected
- **AND** the insufficient candidate is rejected specifically for memory infeasibility, not any other reason

### Requirement: Device-Loss Invalidation Is Verified Against a Real, Device-Derived Plan

The existing `MultiDevicePlacementPlan` state machine's `Ready` -> `Invalidated` transition, and its refusal to revert an `Invalidated` Plan back to `Ready`, SHALL be exercised against a Plan built from at least one real Device's own real metadata, not only synthetic fixtures. This requirement does not itself require real hardware-failure detection -- the invalidating transition MAY be caller-driven.

#### Scenario: A real, Device-derived Plan is invalidated and cannot silently revert

- **GIVEN** a `Ready` `MultiDevicePlacementPlan` built from real Device metadata
- **WHEN** it is transitioned to `Invalidated`
- **THEN** it no longer accepts new work
- **AND** a subsequent attempt to transition it back to `Ready` is rejected, leaving its state unchanged

### Requirement: Production Model Instance Placement Across Two Real Devices Is Achieved Via Two Separate Instances And Explicit Movement

A production Qwen `ModelInstance`'s real decoder stack SHALL be placeable across two real, distinct Devices by loading two separate, ordinary `ModelInstance`s -- each bound to its own real Provider/Device and each materializing only its own real decoder-layer range's weights -- and moving the boundary hidden-state tensor between them explicitly, either via an explicit Host round trip or via a real, zero-Host-round-trip Device-to-Device peer copy. This requirement does not itself restructure `ModelInstancePlacement`, which remains structurally single-Device per instance.

#### Scenario: A real forward pass splits bit-for-bit identically across two segment Model Instances

- **GIVEN** a real Qwen forward pass and a chosen decoder-layer split point `mid`
- **WHEN** the same prompt is run once through the one, full, unsegmented graph, and separately through two segment `ModelInstance`s (layers `[0, mid)` then `[mid, num_hidden_layers)`), the boundary hidden state handed explicitly from the first into the second
- **THEN** the segmented result matches the full-graph result bit-for-bit

#### Scenario: The same split executes correctly across two real, physically distinct GPUs

- **GIVEN** two real GPUs, one segment Model Instance loaded and executed on each
- **WHEN** the boundary hidden-state tensor is moved between them via an explicit Host round trip
- **THEN** the two-real-GPU segmented result matches the real full graph dispatched on one real GPU alone, within numeric tolerance

#### Scenario: The same split executes correctly across two real GPUs via a real peer-to-peer copy, without Host staging

- **GIVEN** two real, peer-capable, physically distinct GPUs, one segment Model Instance loaded on each
- **WHEN** the boundary hidden-state tensor is moved between them via a real `CudaExecutor::copy_tensor_from_peer_admitted` Device-to-Device copy, never touching host memory
- **THEN** the two-real-GPU segmented result matches the real full graph dispatched on one real GPU alone, within numeric tolerance

#### Scenario: A real, multi-step decode generation splits correctly across two real GPUs against a real, public checkpoint

- **GIVEN** the real, public Qwen2.5-0.5B-Instruct checkpoint, split by real decoder-layer range across two real GPUs, each segment Model Instance loaded once and streaming only its own weights from the real checkpoint file
- **WHEN** a real multi-step greedy generation runs (one real prefill step, then several real decode steps), each segment's own per-layer KV state threaded forward from its own prior step
- **THEN** the generated token ids exactly match the real full, unsegmented graph's own generation on one real GPU alone, for the identical prompt

### Requirement: Layers Sharing K/V Stay With Their Source Layer

The Runtime's multi-Device layer placement SHALL place every layer that reuses an earlier layer's K/V in the same segment as that source layer, so that no segment boundary falls between them.

#### Scenario: A balanced split between shared-KV layers
- **WHEN** a balanced placement would start a segment at a layer between a source layer and a layer reusing its K/V
- **THEN** the segment grows past those layers, and the source and every layer reusing it are on one Device

#### Scenario: A Device too small for the source and its readers
- **WHEN** a Device's budget ends inside a source layer's group
- **THEN** that Device's segment ends before the source layer, and the next Device holds the whole group
