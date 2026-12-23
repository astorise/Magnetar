# inference-state-transfer Specification

## Purpose
Define what a snapshot of a session's inference state contains, how it is exported in a versioned envelope without native handles, and when a destination may restore it or must refuse it. Transport, authentication and encryption between nodes belong to the adapter that carries the envelope.
## Requirements
### Requirement: D10 Versioned inference state snapshot

Local serialization SHALL capture a consistent committed token boundary and model/component/tokenizer/adapter identities, KV or recurrent state, RNG, positions, dtype/layout, version and checksums without native handles.

#### Scenario: D10 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** a compatible snapshot is restored into newly admitted resources
- **THEN** subsequent generation follows its declared numerical and RNG continuity profile

#### Scenario: D10 Ineligible or failed execution

- **WHEN** the snapshot is truncated, incompatible, untrusted or exceeds destination quotas
- **THEN** restore rejects before publishing session state and releases only safely completed allocations

### Requirement: Recurrent state in a snapshot

A snapshot of a model that keeps recurrent state SHALL carry every recurrent slot its decode graph declares, each with its layer, slot name, dtype, shape and content digest, at the committed position of its K/V, and SHALL declare the layers that keep no K/V. The destination SHALL derive the slots and those layers from its own graph and configuration and SHALL refuse a snapshot that differs. A state with a pending step SHALL NOT be captured, and a snapshot SHALL NOT be restored at another position than its own.

#### Scenario: A hybrid session is restored

- **WHEN** a session of a hybrid model is exported at a committed token boundary and restored on a compatible destination
- **THEN** its next steps give the logits, bit for bit on the same Provider, and the tokens of the session that was never exported

#### Scenario: A layer has no K/V

- **WHEN** a K or V blob of the snapshot is empty for a layer the snapshot does not list, or has bytes for a layer it lists
- **THEN** the snapshot is refused

#### Scenario: A restore fails half-way

- **WHEN** the copy of one slot fails or exceeds the memory quota
- **THEN** nothing is published, and every K/V store and slot admitted so far is released

#### Scenario: The recurrent state cannot be described

- **WHEN** the model copies its K/V history, quantizes its K/V or runs on several Devices
- **THEN** export and restore refuse, and the reason names the cause

### Requirement: G07 Authorized portable state export import

InferenceStateExport/Import SHALL define a versioned bounded envelope with model digests, dtype/layout, positions, component/adapter/tokenizer and state identities, integrity and explicit source/destination authorization; native handles SHALL NOT cross nodes.

#### Scenario: G07 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** an authorized destination imports a compatible snapshot
- **THEN** it validates trust and capacity and binds fresh local resources before atomically exposing the resumed session

#### Scenario: G07 Ineligible or failed execution

- **WHEN** the envelope is replayed outside its authorization, corrupted or incompatible
- **THEN** import rejects it without state publication and reports a redacted compatibility reason

### Requirement: inference-state-transfer promotion gate

This profile SHALL remain proposed, contract-only or experimental until all covered action gates pass on an appropriate real checkpoint and real target hardware. Runtime SHALL preserve trust, authoritative ResourceAffinity and MemoryManager admission before optimization ranking. Components SHALL NOT select native implementations or receive native handles. New paths SHALL have a disable control and a qualified fallback or explicit Unsupported outcome, and SHALL NOT grant ambient external authority.

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a proposed faster path violates trust, affinity, memory admission or Component authority
- **THEN** it is rejected before dispatch regardless of measured speed

