## MODIFIED Requirements

### Requirement: Pooled KV stores

The Runtime SHALL keep the KV stores of a released bucketed request in a per-Model-Instance pool keyed by capacity bucket. The pool SHALL remain admitted in the Memory Manager under a pool owner, SHALL be bounded by a configured byte budget and, for each capacity bucket, by the number of sessions one pass can serve, and its free sets SHALL be released before a generation step refused admission is given up. Releasing a set SHALL release every resource that only its recordings use. A pooled store set SHALL be used by at most one live request, and its valid row count SHALL be reset before reuse.

#### Scenario: Store reuse

- **WHEN** two sequential requests fall in the same capacity bucket
- **THEN** the second request's KV stores have the same Device addresses as the first's

#### Scenario: Memory pressure

- **WHEN** a generation step is refused Memory Manager admission while the pool holds free store sets
- **THEN** the free sets are released and the step runs once more before the refusal is returned

#### Scenario: A full pass comes back

- **WHEN** as many sessions as one pass serves end, their stores fit the byte budget, and as many sessions of the same capacity bucket follow
- **THEN** the later sessions take the stores of the first, and no recording over them was released

### Requirement: Prefill capture and replay

For a key (Model Instance, graph fingerprint, prompt bucket, capacity bucket, store set), the Runtime SHALL record a bucketed prefill through the existing step capture contract, after one per-node prefill of that key. It SHALL replay that recording with offset 0 for later prefills of the same key, writing only the token ids and the logits row index. Running or capturing a prefill SHALL NOT invalidate the recordings of the same prompt bucket over other store sets. A failed capture or an invalidated replay SHALL fall back to the per-node prefill without failing the request.

#### Scenario: Third same-shape request replays

- **WHEN** three sequential short requests share a key on a Provider that supports step capture
- **THEN** the first prefill runs per node, the second is captured, and the third is replayed

#### Scenario: Invalidated recording

- **WHEN** a pooled store set was released and reallocated at different addresses
- **THEN** its recording is not replayed, and the prefill runs per node

#### Scenario: Prompts over several store sets

- **WHEN** prefills of one prompt bucket were recorded over several store sets, one after the other
- **THEN** a later prefill over any of these sets is replayed
