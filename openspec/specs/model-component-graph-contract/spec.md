# model-component-graph-contract Specification

## Purpose
Defines the Capability a Model Component uses to export prefill/decode graph semantics to the Runtime instead of the Runtime synthesizing model-family-specific graphs internally: portable node/Operator identity, Runtime-owned Tensor descriptors and weight references, and KV logical resources the Runtime issues. `add-real-multi-device-model-instance-placement` extended it (`model-component-graph.wit` `1.2.0` -> `1.3.0`, purely additive) with `build-prefill-graph-segment`/`build-decode-graph-segment`: building a graph for one real decoder-layer range instead of always the whole stack, the capability real per-Device pipeline placement for a production `ModelInstance` is built on.
## Requirements
### Requirement: Model Component Graph Contract

A Model Component SHALL export prefill and decode graph semantics to the
Runtime through the `model-component-graph-contract` Capability instead of
the Runtime synthesizing model-family-specific graphs internally.

This Capability is the concrete mechanism that satisfies `model-component`'s
existing `Graph Production` requirement; it does not replace or relax that
requirement.

#### Scenario: Component builds a graph through the contract

Given a Model Component that imports the `model-component-graph-contract`
Capability

When the Runtime requests a prefill or decode graph for that Component

Then the Runtime obtains an `ExecutionGraph` produced through calls the
Component made against this Capability, not through Runtime-internal,
model-family-specific graph construction code.

---

### Requirement: Graph Contract Is a Runtime-Owned Builder, Not a Serialized Descriptor

The Runtime SHALL expose graph construction as a Capability whose operations
the Component invokes to incrementally describe the graph (a builder), and
the Runtime SHALL own the resulting `ExecutionGraph` value and its
validation types.

The contract SHALL NOT require the Component to serialize a complete graph
descriptor (for example as an opaque JSON or CBOR blob) for the Runtime to
parse.

#### Scenario: Component describes a graph incrementally

Given a Component producing a decode graph

When the Component calls the graph-builder Capability's operations to add
nodes, edges, and outputs

Then the Runtime constructs the `ExecutionGraph` directly from those calls

And no intermediate serialized graph document exists that the Runtime must
independently parse.

---

### Requirement: Graph Builder Covers Prefill and Decode Phases

The graph-builder Capability SHALL support producing both prefill-phase and
decode-phase graphs, matching `execution-graph`'s `Prefill And Decode
Graphs` requirement.

#### Scenario: Decode-only request rejected without prefill support

Given a Component that only implements prefill-graph production

When the Runtime requests a decode graph

Then the Runtime treats decode-graph absence as a structured capability gap,
not as an implicit fallback to a Runtime-synthesized decode graph.

---

### Requirement: Graph Builder Node and Operator Identity

Every node the Component adds through the graph-builder Capability SHALL
carry a stable node identity and reference a portable Operator identity and
version, consistent with `execution-graph`'s `Execution Graph Identity` and
`model-component`'s `Operator Requirements`.

The Component SHALL NOT reference Provider-specific Kernel names as
authoritative through this Capability.

#### Scenario: Component references a Provider-specific kernel name

Given a Component attempts to add a node whose declared requirement is a
Provider-specific Kernel identifier (for example `cuda.flash_attention_v2`)

When the Runtime validates the node

Then the Runtime rejects the node or treats the Provider-specific identifier
as non-authoritative, per `model-component`'s existing `Operator
Requirements` scenario for invalid kernel requirements.

---

### Requirement: Graph Builder Tensor Descriptors and Weight References

The graph-builder Capability SHALL require every input, output, and
weight/constant reference the Component supplies to use portable `Tensor
Descriptor` values and Runtime-recognized weight/constant reference
identities; the Component SHALL NOT supply raw native buffers or
process-local pointers.

#### Scenario: Component references a weight not present in the loaded artifact

Given a Component adds a node whose weight reference does not resolve
against the `Model Artifact` bytes validated by `Model Loading`

When the Runtime validates the produced graph

Then the Runtime rejects the graph before planning, and no Kernel is
dispatched for it.

---

### Requirement: Graph Builder KV Logical Resources

Where a node participates in incremental decode, the Component SHALL
describe its KV involvement using Runtime-owned KV logical resource
identities exposed by the graph-builder Capability, consistent with
`kv-cache`'s `Execution Graphs Represent KV Cache Use` requirement.

#### Scenario: Component attempts to name a private KV layout

Given a Component attempts to describe KV usage using a Component-invented
naming convention instead of the Runtime-issued KV logical resource identity

When the Runtime validates the graph

Then the Runtime rejects the KV reference as unrecognized.

---

### Requirement: Graph Builder Does Not Grant Provider or Device Authority

The graph-builder Capability SHALL NOT allow a Component to select or pin a
Provider or Device for any node it describes, consistent with
`model-component`'s `Provider Boundary` requirement and this repository's
architectural invariant that Components request Capabilities, not Providers
or Devices.

#### Scenario: Component requests a specific Provider

Given a Component attempts to request execution on a named Provider through
the graph-builder Capability

When the Runtime processes the request

Then the Runtime rejects the request; Provider and Device selection remain
exclusively Runtime-owned through Resolution Policy and Resource Affinity.

---

### Requirement: Component-Produced Graphs Remain Untrusted Until Validated

A graph produced through the graph-builder Capability SHALL be treated as
untrusted Component output until the Runtime validates it, consistent with
`model-component`'s `Component-Produced Graphs Are Untrusted Until
Validated` requirement.

#### Scenario: Structurally valid but semantically wrong graph

Given two Components produce graphs with the same node count but different
Operator sequences for the same requested phase

When the Runtime validates each graph

Then the Runtime treats them as distinct graphs with distinct fingerprints,
and neither is accepted as equivalent to a Runtime-expected reference graph
by node count alone.

#### Scenario: Same operators, different attributes

Given a Component produces a graph using the expected Operators but with
different Operator attributes than a prior graph from the same Component

When the Runtime validates and executes the graph

Then the resulting `ExecutionGraph` reflects the Component-supplied
attributes exactly

And no Runtime-internal fallback substitutes different attribute values.

---

### Requirement: Graph Contract Version

The graph-builder Capability SHALL be versioned independently of any single
Component, consistent with `capability`'s `Capability Versioning`
requirement.

#### Scenario: Component requires unsupported contract version

Given a Component requires a graph-builder Capability version the Runtime
does not implement

When the Runtime attempts to link the Component

Then the Runtime fails linking with a structured
capability-version-mismatch error before any graph production is attempted.

---

### Requirement: Strict First-Native Requires Contract-Produced Graphs

Under the strict first-native profile, the Runtime SHALL require every
executed graph to originate from a Component's use of the
`model-component-graph-contract` Capability.

The Runtime SHALL NOT substitute a Runtime-internal, model-family-specific
graph builder in the strict profile, consistent with
`first-native-execution-profile`'s `Simplification Is Allowed But Bypass Is
Not` requirement.

#### Scenario: Component or Engine unavailable under strict profile

Given strict first-native execution is requested and no Component Engine
capable of producing a graph through this Capability is available

When the Runtime attempts to build the execution graph

Then the Runtime fails with a structured `component-engine-unavailable` (or
equivalent) error

And no Rust-synthesized graph is substituted for the missing Component
output.

### Requirement: Graph Contract Exposes Runtime-Authorized Model Configuration

The versioned Model Component graph contract SHALL provide a Runtime-owned Capability through which a Component can obtain normalized model-architecture configuration required to produce portable graphs.

The Capability SHALL expose only Runtime-authorized logical configuration and SHALL NOT expose raw config files, arbitrary filesystem paths, raw model-weight bytes, Provider/Device identities, Runtime native handles, or unrestricted process-local state.

#### Scenario: Qwen Component requests hidden size
- **WHEN** the active Model Instance was loaded from a validated Qwen artifact
- **AND** the Qwen Component requests its normalized hidden size through the configuration Capability
- **THEN** Runtime returns the value bound to that loaded Model Artifact/Instance.

#### Scenario: Component requests Provider identity through config
- **WHEN** a Component attempts to obtain Provider or Device selection through the model-configuration Capability
- **THEN** the capability does not expose such a value and Provider/Device resolution remains Runtime-owned.

---

### Requirement: Model Configuration Is Bound To The Active Validated Artifact

Configuration values exposed to a Model Component SHALL be derived from the Runtime-authorized normalized metadata of the active loaded artifact/Model Instance.

#### Scenario: Config from another model
- **WHEN** a Component instance is producing a graph for Model Instance A
- **THEN** it cannot obtain architecture configuration from Model Instance B or caller-invented metadata.

---

### Requirement: Production Tensor Descriptors Are Not Fixed To Fixture Float32 Assumptions

The production-capable graph contract SHALL represent the portable tensor descriptor information required to validate graphs for supported production model configurations rather than hard-coding the fixture's contiguous-Float32 assumption.

#### Scenario: Production model metadata differs from fixture dimensions
- **WHEN** a compatible loaded Qwen artifact has different hidden size, layer count, vocabulary size, or head configuration from the baseline fixture
- **THEN** the Component can produce a valid graph whose tensor shapes are derived from that model configuration
- **AND** the Runtime validates those descriptors through normal graph validation.

### Requirement: Multiple Registered Components May Coexist Under Caller-Supplied Trust

The Runtime SHALL provide a registration mechanism through which an embedder can register an arbitrary Component artifact for graph production, keyed by that artifact's own real content digest (computed from the artifact's actual bytes, never a value the caller merely asserts) and evaluated against a trust decision the embedder itself supplies -- never a single hardcoded digest baked into the Runtime. Registering a second, distinct artifact SHALL NOT replace, invalidate, or require re-registering any artifact already registered: any number of distinct, real-digest-keyed Components SHALL remain simultaneously usable for graph production within one process.

Graph production for a registered artifact SHALL follow the same `model-component-graph-contract` Capability semantics (`graph-builder`/`model-config` host imports, `build-prefill-graph`/`build-decode-graph` exports) as any other Component-produced graph under this contract -- registration identity is orthogonal to graph-production semantics, which remain identical regardless of which registered artifact produced the graph.

#### Scenario: An artifact trusted by nothing is rejected

- **GIVEN** a well-formed Component artifact and an embedder-supplied trust decision that trusts nothing
- **WHEN** the embedder attempts to register the artifact
- **THEN** registration fails and no Component runtime is cached for it

#### Scenario: An artifact trusted by its own real digest registers and produces graphs

- **GIVEN** a well-formed Component artifact and an embedder-supplied trust decision that trusts that artifact's own real content digest
- **WHEN** the embedder registers the artifact and later requests prefill/decode graph production against the returned digest
- **THEN** registration succeeds, and the produced graphs are identical (in content, not merely well-formed) to graphs produced from the same underlying Component bytes through any other registration path

#### Scenario: Graph production against an unregistered digest fails closed

- **GIVEN** a content digest that was never registered
- **WHEN** graph production is requested against it
- **THEN** the request fails with a structured error, and no fallback graph source is substituted

#### Scenario: Two structurally distinct, simultaneously registered Components remain independently usable

- **GIVEN** two Component artifacts implementing the same contract but producing structurally different graphs, both registered under their own real digests and each trusted by the embedder
- **WHEN** graph production is requested against each registered digest, in either order
- **THEN** each produces its own distinct graphs (different node counts and operator-sequence hashes from the other), and requesting graphs from one registered Component does not alter, evict, or otherwise disturb the other's continued correct behavior

#### Scenario: A genuine second real architecture family registers and coexists with Qwen

- **GIVEN** the real, independently-compiled Llama Model Component registered under its own real digest, alongside the real Qwen Model Component already registered
- **WHEN** graph production is requested against the Llama digest
- **THEN** it succeeds, produces graphs consistent with the same generic contract, and does not disturb the Qwen Component's own continued correct behavior -- the registry's multiplicity holds for a real second production architecture family, not only a caller-supplied digest that always resolves back to Qwen or a synthetic fixture

### Requirement: Model Component Graph Contract Supports Per-Segment Graph Building

A Model Component implementing `model-component-graph-producer` SHALL be able to build a graph for one decoder-layer range `[start_layer, end_layer)` instead of always the whole stack, through `build-prefill-graph-segment`/`build-decode-graph-segment` (`model-component-graph.wit` `1.3.0`, purely additive over `1.2.0`). A segment whose `start_layer` is `0` SHALL begin from the same `token_ids`-plus-embedding input a full graph's own first segment uses; a segment whose `start_layer` is not `0` SHALL instead begin from a declared `hidden_states_in` input. A segment whose `end_layer` equals the real `num_hidden_layers` SHALL end with the real final-norm/lm-head projection, exactly as a full graph does; otherwise it SHALL end with the raw post-layer hidden state as the graph's own declared output.

#### Scenario: A segment starting at layer zero produces the same embedding lookup as a full graph

- **GIVEN** a segment graph built with `start_layer == 0`
- **WHEN** it is compared to the corresponding prefix of a full graph built for the same prompt
- **THEN** both declare the same `token_ids` input and produce the token embedding through the same real embedding lookup

#### Scenario: A segment ending at the real final layer produces the same real logits as a full graph

- **GIVEN** a segment graph built with `end_layer == num_hidden_layers`
- **WHEN** it is dispatched with the correct upstream hidden state as its own input
- **THEN** its output matches the full graph's own final logits for the equivalent computation

#### Scenario: An internal segment's output is a raw hidden state, not logits

- **GIVEN** a segment graph built with `end_layer != num_hidden_layers`
- **WHEN** its declared output edge is inspected
- **THEN** it carries a raw post-layer hidden state of shape `[sequence_length, hidden_size]`, not a vocabulary-sized logits tensor

### Requirement: Model Components Can Validate Declared Activation

`model-component-graph` version `1.8.0` SHALL provide an optional
`hidden-activation` through `model-config`. The value SHALL preserve the
normalized checkpoint activation when it is known. Components that support
only a fixed activation SHALL check the value and refuse missing or different
values instead of silently producing an incompatible graph. Every Component
SHALL read this capability, including when the value is unknown; a Component
with no configurable activation may explicitly ignore the result. The Runtime
SHALL reject a graph from an older Component that cannot read this capability.

#### Scenario: A fixed-SiLU Component receives an incompatible activation

- **GIVEN** a Component that implements only SiLU feed-forward activation
- **WHEN** `hidden-activation` is absent or names a different activation
- **THEN** graph production fails before inference

### Requirement: Components Receive Per-Layer Rotary Selection

`model-component-graph` version `1.9.0` SHALL expose an optional per-layer
RoPE selection through `model-config`. A present list SHALL contain one value
per decoder layer: true rotates Q/K and false keeps them position-independent.
An older Component that does not read a declared list SHALL be refused.
Segments SHALL use the original layer indices, and a NoPE layer SHALL cache
the unrotated key for both prefill and cached decode.

#### Scenario: A declared NoPE layer reaches an older Component

- **GIVEN** a model configuration with a per-layer RoPE selection
- **WHEN** graph production uses a Component that never reads that selection
- **THEN** the Runtime refuses the graph rather than assuming all layers rotate

### Requirement: Components Receive Expert Normalization Semantics

`model-component-graph` version `1.10.0` SHALL expose an optional expert
normalization mode through `model-config`. The modes distinguish no
normalization, normalization only when multiple experts are selected, and
normalization even for top-1. The Runtime SHALL refuse a graph built without
reading a declared mode. The mode SHALL agree with the checkpoint's declared
top-k normalization setting.

#### Scenario: A declared top-1 mode reaches an older Component

- **GIVEN** a checkpoint whose expert normalization mode is explicit
- **WHEN** a Component builds a graph without reading that mode
- **THEN** the Runtime refuses the graph rather than guessing its top-1 behavior

The same version SHALL expose a separately declared latent bottleneck
normalization epsilon. When present, Components SHALL read and apply it for
query and key/value latent norms instead of assuming the decoder-wide epsilon.

### Requirement: Production Graph Weights Come From The Artifact Inventory

The Runtime SHALL validate a production Component's requested weight edges
against the loaded artifact's tensor names and declared shapes, without
inventing decoder-specific tensor names or substituting inferred shapes.
A tied output projection MAY be represented as an alias of the artifact's
declared token embedding. The completed graph SHALL pass portable Operator
shape validation before execution.

#### Scenario: A Component asks for an absent or incompatible weight

- **GIVEN** a loaded artifact whose inventory is missing a requested weight or declares an incompatible shape
- **WHEN** its Component builds a production graph
- **THEN** graph construction or validation fails before the graph executes

### Requirement: Model configuration exposes a per-layer layout

`model-config@1.6.0` SHALL expose `layer-layout`, which returns one `layer-spec` per decoder layer when the active artifact's layers differ, or `none` when `architecture-config` describes every layer. It SHALL also expose `options`, carrying `final-logit-softcapping` and `per-layer-input-size`.

The Runtime SHALL derive these values from the artifact's normalized configuration. It SHALL refuse a layout whose entry count differs from the layer count, whose widths are zero, whose KV heads do not divide the attention heads, or whose `kv-source-layer` is not an earlier layer that computes its own K/V with the same head width and KV head count.

#### Scenario: Uniform checkpoint
- **WHEN** a Component bound to a checkpoint with uniform layers calls `layer-layout` and `options`
- **THEN** it gets `none` and an `architecture-options` record whose fields are both `none`

#### Scenario: Layered checkpoint
- **WHEN** the bound configuration carries a layout and options
- **THEN** `layer-layout` returns one record per layer with the bound values, and `options` returns the bound softcap and per-layer input width

#### Scenario: Inconsistent layout
- **WHEN** a configuration's layout names a later layer as a KV source
- **THEN** validation fails before any Component is invoked

### Requirement: Earlier contract versions keep linking

The Runtime SHALL provide `graph-builder` and `model-config` at `1.6.0` and at every earlier supported version, `1.2.0` to `1.5.0`.

#### Scenario: Component compiled against 1.5.0
- **WHEN** a Component whose manifest declares `1.5.0` is linked after this change
- **THEN** it links and builds graphs as before

### Requirement: The graph-builder offers every tensor of the loaded artifact

For a loaded Model Artifact, the graph-builder SHALL offer each tensor of the artifact's inventory as a weight a Component may request:
- a tensor the architecture configuration derives SHALL keep its derived shape;
- any other tensor SHALL have the shape the inventory declares.

#### Scenario: Per-head norm weights
- **WHEN** a Component requests `layers.0.self_attn.q_norm` and the loaded artifact carries that tensor
- **THEN** the graph-builder binds it with the artifact's shape, and the graph is built

### Requirement: Model configuration for latent attention, mixed expert layers and expert routing

`model-config` `1.7.0` SHALL add, without changing any earlier function or record: `multi-head-latent-attention` (`option<mla-config>`), `mixture-of-experts-layers` (`option<list<bool>>`, one entry per layer), `expert-routing` (`option<expert-routing-config>`), and a `yarn` case of `rope-frequency-scaling`. The host SHALL keep serving `1.2.0` to `1.6.0`, and SHALL encode each value against the calling Component's own types, so that a Component compiled against an earlier version fails its call instead of receiving a case it cannot represent.

#### Scenario: The values cross the real component boundary
- **WHEN** a Component compiled against `1.7.0` reads the four functions for a checkpoint declaring latent attention, three layers of which two are MoE, sigmoid routing in four groups and YaRN
- **THEN** it reads back every field the Runtime bound, and reads `none` from each for a checkpoint declaring none of them

#### Scenario: A Component predating YaRN
- **WHEN** a Component compiled against `1.4.0` calls `rope-scaling` for a YaRN checkpoint
- **THEN** the call fails

### Requirement: Declared features a graph does not show must be read

When the bound configuration declares latent attention, mixed expert layers or expert routing, the Runtime SHALL refuse a graph built by a Component that did not call the function carrying that feature since the configuration was bound. Every `rope` node SHALL declare exactly the configuration's frequency scaling, YaRN included.

#### Scenario: A Component that predates the feature
- **WHEN** the Qwen Component compiled against `1.5.0` builds graphs for a checkpoint declaring mixed expert layers or expert routing
- **THEN** the Runtime refuses the graphs and names the unread function

#### Scenario: A YaRN checkpoint without YaRN nodes
- **WHEN** a graph for a YaRN checkpoint has a `rope` node without the YaRN attributes, or with other values
- **THEN** the Runtime refuses the graph

### Requirement: A Component May Serve Advisory Expert Priors

A Model Component MAY export `expert-priors`, which returns for the active Model Instance a ranking of the `(layer, expert)` pairs of its mixture of experts, the most routed first, together with the layer count, the routed experts per layer and a source description. A ranking MAY leave pairs out: they rank after every pair it holds. A ranking that names a pair twice, or a pair outside the declared layers and experts, is refused whole: the Runtime does not skip the bad pair and keeps none of the ranking. The ranking SHALL be advisory: no token a Model Instance computes SHALL depend on whether it was exported, validated, handed to a Provider or used.

#### Scenario: A Component does not export expert priors

- **WHEN** a Component compiled against an earlier contract version, or one that returns `none`, is loaded
- **THEN** the Model Instance loads and runs exactly as before
- **AND** a Provider receives no ranking

#### Scenario: A ranking is used

- **WHEN** a Component returns a valid ranking and a Provider seeds its expert cache from it
- **THEN** the tokens computed are the same as without the ranking
- **AND** only which experts are resident first differs

### Requirement: The Runtime Validates Expert Priors Before Handing Them On

The Runtime SHALL treat a returned ranking as untrusted data. It SHALL check that its layer count and routed experts per layer equal the Model Instance's `model-config`, that every pair is within those counts and appears once, and that the list and its source description are within the bounds the Runtime declares, and it SHALL hand a Provider only a ranking that passes, and only a Provider that declares it can use one. A ranking that fails SHALL be dropped whole with a diagnostic and SHALL NOT fail the load or the inference. An error or a panic of the Provider that is offered the ranking SHALL cost the hint alone.

#### Scenario: A ranking has the wrong shape

- **WHEN** a ranking declares a layer count or a routed experts per layer different from the Model Instance's
- **THEN** it is dropped with a diagnostic and no Provider receives it
- **AND** the Model Instance loads and runs without a ranking

#### Scenario: A ranking holds an invalid pair

- **WHEN** a ranking contains a pair outside the declared layers and experts, or the same pair twice
- **THEN** it is dropped with a diagnostic and no Provider receives it

#### Scenario: A Provider refuses the ranking

- **WHEN** a Provider answers the offer of a valid ranking with an error, or panics
- **THEN** the Runtime keeps the refusal with the Model Instance
- **AND** the load completes and the Model Instance runs without a ranking

### Requirement: Expert Priors Are Requested Once Per Model Instance

The Runtime SHALL invoke `expert-priors` at most once for a Model Instance, after its `model-config` is bound, and SHALL keep the validated result for the instance's lifetime. It SHALL NOT invoke it per step, per request or per Device.

#### Scenario: A Model Instance serves many requests

- **WHEN** a Model Instance serves several prompts
- **THEN** `expert-priors` was invoked once
- **AND** its Provider was offered the validated ranking once, after its host-memory quota was applied and the weights were written, and before the first request
