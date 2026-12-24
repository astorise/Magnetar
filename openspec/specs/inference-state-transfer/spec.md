# inference-state-transfer Specification

## Purpose
Define what a snapshot of a session's inference state contains, how it is exported in a versioned envelope without native handles, and when a destination may restore it or must refuse it. Transport, authentication and encryption between nodes belong to the adapter that carries the envelope.
## Requirements
### Requirement: D10 Versioned inference state snapshot

The supported profile is the Reference CPU Provider, one Device, and dense in-place unquantized Float32 K/V. On it, local serialization SHALL capture a consistent committed token boundary and model/component/tokenizer/adapter identities, KV or recurrent state, RNG, positions, dtype/layout, version and checksums without native handles. This specification claims no other Provider, Device count or K/V form.

#### Scenario: D10 Qualified execution

- **GIVEN** a step session of the supported profile at a committed token boundary
- **WHEN** its snapshot is restored into newly admitted resources
- **THEN** the greedy tokens that follow, or the seeded sampled tokens of a model without recurrent state, are those of the session that was never exported

#### Scenario: D10 Ineligible or failed execution

- **WHEN** the snapshot is truncated, incompatible, untrusted or exceeds destination quotas
- **THEN** restore rejects before publishing session state and releases only safely completed allocations

### Requirement: Recurrent state in a snapshot

On the supported profile, a snapshot of a model that keeps recurrent state SHALL carry every recurrent slot its decode graph declares, each with its layer, slot name, dtype, shape and content digest, at the committed position of its K/V, and SHALL declare the layers that keep no K/V. A step session destination SHALL derive the slots and those layers from its own graph and configuration, a Runtime import SHALL take them from its caller, and both SHALL refuse a snapshot that differs. A state with a pending step SHALL NOT be captured, and a step session SHALL NOT restore a snapshot at another position than its own.

The built scope is the Reference CPU Provider, one Device, and in-place unquantized Float32 K/V. Within it, continuation is verified for greedy steps on the hybrid model; seeded sampling is verified only on a model without recurrent state. A model with recurrent state whose K/V is copied or quantized, or whose plans span several Devices, SHALL be refused on export and on restore.

#### Scenario: A hybrid session is restored

- **WHEN** a step session of a hybrid model is exported at a committed token boundary and restored on a compatible destination on the Reference CPU
- **THEN** its next greedy steps give the logits, bit for bit, and the tokens of the session that was never exported

#### Scenario: A layer has no K/V

- **WHEN** a K or V blob of the snapshot is empty for a layer the snapshot does not list, or has bytes for a layer it lists
- **THEN** the snapshot is refused

#### Scenario: A restore fails half-way

- **WHEN** the copy of one slot fails or exceeds the memory quota
- **THEN** nothing is published, and every K/V store and slot admitted so far is released

#### Scenario: The recurrent state cannot be described

- **WHEN** a step session of a model with recurrent state copies its K/V history, quantizes its K/V or runs on several Devices
- **THEN** its export and restore refuse, and the reason names the cause

#### Scenario: A snapshot is restored at another position

- **WHEN** the snapshot's position does not start at zero, or its committed rows differ from those of the committed tokens the restore is given
- **THEN** the step session restore refuses it, and nothing is admitted or bound

### Requirement: G07 Authorized portable state export import

State export and import SHALL use a versioned bounded envelope with model digests, dtype/layout, positions, component/adapter/tokenizer and state identities, integrity and explicit source/destination authorization; native handles SHALL NOT cross nodes. Source and destination are identifiers in the envelope: carrying it between nodes is not part of this specification. The Runtime export and import entry points SHALL be refused until they are enabled. An envelope that allows a single restore SHALL be spent only by an import that exposes its session.

#### Scenario: G07 Qualified execution

- **GIVEN** a destination the envelope authorizes, on the supported profile
- **WHEN** it imports a compatible snapshot
- **THEN** it validates trust and capacity and binds fresh local resources before atomically exposing the resumed session

#### Scenario: G07 Ineligible or failed execution

- **WHEN** the envelope is replayed outside its authorization, corrupted or incompatible
- **THEN** import rejects it without state publication and reports a redacted compatibility reason

#### Scenario: A single-use envelope is refused while its state is bound

- **WHEN** the memory quota refuses a K/V store or a recurrent slot after the envelope was admitted
- **THEN** every allocation made so far is released, and the same envelope restores once the destination has room
