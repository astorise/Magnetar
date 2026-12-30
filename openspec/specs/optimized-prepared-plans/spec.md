# optimized-prepared-plans Specification

## Purpose
This specification defines what the Runtime may reuse and rewrite between a Component's graph and its execution: the cache of prepared plans and what each reuse checks again, and the gate every rewritten graph passes before it replaces the original. The plan cache and the four pattern fusions (`matmul-bias`, `matmul-residual`, `silu-mul`, `gated-matmul`) run by default, a fusion only where the Provider offers its Operator. Constant folding and dead computation removal are off by default.

It comes from the change `cache-and-optimize-prepared-graphs`, archived on 2026-12-28 with tasks 2.3, 3.1 and 4.1 to 4.7 open: a driver change and an allocation generation are not covered by the plan cache, attention, the mixers and some other Operators have no propagation rule, no Component graph gives constant folding anything to fold, and the qualification on real checkpoints moved to astorise/Magnetar-server. The requirements below state what the code does, not the whole of those tasks. The invalidation of a plan was tested with simulated registry, Device-state and lifetime changes, not with a real driver or Device loss.
## Requirements
### Requirement: C02 Revalidated prepared plan cache

Prepared plans SHALL be cached with graph, shape, dtype, layout, model, Provider, Device and version fingerprints, bounded storage and validation at every reuse. A cached plan SHALL be keyed by the content of its graphs, the prompt length, the Model Instance and its mutation version, the Provider, the states of the Provider's Devices, the Kernel Registry revision and the set of kernel pins it was selected under. Every reuse SHALL check again that each Prepared Kernel the plan names is still active at the same generation, is not revoked and is on the same Provider and Device, that the plan passes its guards against the live state of its Devices and of the memory, and that the memory admits the workspace the plan declares.

- **Status:** the Runtime's own plans declare no workspace, so for them the memory check is that the memory is not saturated. The driver's version is not part of the key: a plan is held in memory and does not outlive the process that prepared it. The ResourceAffinity of a node is checked when its kernel is selected, not again at a reuse.

#### Scenario: C02 Qualified execution

- **GIVEN** a cached plan prepared under the key of the request
- **WHEN** the request reuses the plan
- **THEN** the reuse has first checked that each Prepared Kernel the plan names is active at the same generation, on the same Provider and Device, and not revoked, that the plan's Devices accept work, that the memory is not saturated, and that it admits the workspace the plan declares

#### Scenario: C02 Ineligible or failed execution

- **WHEN** the Model Instance is mutated, the state of one of the Provider's Devices changes, the Kernel Registry changes (a revocation included), or a check of the reuse fails
- **THEN** the cached plan is not reused, and the plans are prepared again before anything is submitted
- **AND** a state in which a Device is still not ready or the memory is still saturated fails the preparation, and nothing is cached

### Requirement: C03 Validated graph optimization passes

The Runtime SHALL publish a graph rewritten by a pattern fusion, constant folding or dead computation removal only after a gate has compared the whole candidate with the original. The gate SHALL refuse a candidate that is not a valid Execution Graph; that drops or changes an in-place write; that changes KV, prefix, recurrent or aliasing metadata, or leaves an edge carrying it unproduced; that drops an output or a root; that changes the descriptor of a surviving edge; or in which a node's declared output dtype, layout or shape disagrees with what its Operator's propagation rule states from its inputs, unless the node computes what the original graph computes for that output. A refused candidate SHALL leave the graph as it was, and the refusal SHALL be reported and counted. Optimization SHALL NOT change what a Component is allowed to author: it works on the graph the Component returned, inside the Runtime.

Attention, the mixers and the other Operators without a propagation rule SHALL be left unchecked by the propagation part of the gate, and not refused.

Constant folding and dead computation removal SHALL run only when they are asked for (`MAGNETAR_GRAPH_PASSES=1`). They SHALL be rooted at the `logits` edge, and a graph that produces no `logits` SHALL keep every edge no node reads. The Runtime gives constant folding neither constants nor an evaluator, so it folds nothing in a Component's graph today.

#### Scenario: C03 Qualified execution

- **GIVEN** an explicitly selected profile with its required dependencies and authorized resources
- **WHEN** an optimized graph passes semantic validation
- **THEN** it produces equivalent logits and lifecycle effects through the existing PreparedExecutionPlan path

#### Scenario: C03 Ineligible or failed execution

- **WHEN** a pass removes a required KV write or changes aliasing
- **THEN** validation rejects the candidate and publishes no partial optimized graph

#### Scenario: A rewrite declares an output its inputs do not give

- **WHEN** a fusion or a pass leaves a node whose Operator has a propagation rule with an output dtype, layout or shape that disagrees with its inputs, and the original graph did not compute that output there
- **THEN** the gate refuses the candidate, the original graph is executed, and the refusal is reported and counted

#### Scenario: An Operator has no propagation rule

- **WHEN** a candidate holds an attention or a mixer node, for which no propagation rule exists
- **THEN** the gate applies its other checks to the candidate and does not refuse it for that node's outputs

#### Scenario: A branch nobody reads

- **GIVEN** the graph passes are on
- **WHEN** a cached graph holds a branch that neither `logits` nor a side effect needs
- **THEN** the branch is removed and the tokens are the same

### Requirement: optimized-prepared-plans promotion gate

This profile SHALL NOT be reported as production-validated until its qualification passes on a real checkpoint and real target hardware. When a plan is prepared, the selection of a node's kernel SHALL exclude a revoked or inactive kernel, and a kernel of another Provider or Device than the node's ResourceAffinity binds it to, before it ranks the kernels that remain. Components SHALL NOT select native implementations or receive native handles, and the plan cache, the fusions and the passes SHALL NOT grant ambient external authority.

The fusions SHALL be turned off by the tuning policy (`fusion`) or by `ProductionLoadedModel::set_graph_fusion(false)`, and the graph passes SHALL be off unless they are asked for.

- **Status:** the plan cache has no switch of its own: a cached plan that fails a check is prepared again, which is its fallback. The memory's admission is a check of a prepared plan, not a filter of the kernel ranking. The qualification is carried by astorise/Magnetar-server (`qualify-magnetar-runtime-through-service`).

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: Performance conflicts with eligibility

- **WHEN** a kernel that ranks better is revoked, or belongs to another Provider or Device than the node is bound to
- **THEN** the selection lists it as rejected and does not select it, whatever its measured speed
