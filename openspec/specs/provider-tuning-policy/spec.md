# provider-tuning-policy Specification

## Purpose
This specification defines the tuning policy of a Provider: each value it can be tuned with is declared with a type, a unit, a default, bounds and a class, and is resolved from explicit configuration, then its environment override, then its default. It also defines one budget of pinned host memory for the node, owned by the Runtime and split into a share for each Device, that a Provider draws from before it page-locks anything; that introducing the policy changes no default; and that a Provider reports at load the values in force and the quota it received. It comes from the change `govern-provider-tuning-and-host-memory`, archived on 2026-12-20.
## Requirements
### Requirement: Provider tuning values are declared, typed and bounded

A Provider's tuning values SHALL each be declared with a name, a type, a unit, a default, bounds and a class (size, count or switch), and SHALL be resolved in this order: explicit configuration, then the legacy environment override, then the default. A value outside its bounds or of the wrong type SHALL be rejected at load, and the rejection SHALL name the value and the source it came from. Diagnostics SHALL NOT be tuning values.

#### Scenario: A value outside its bounds

- **WHEN** a configuration, or an environment override, sets a tuning value outside its declared bounds
- **THEN** loading fails before the Provider allocates, with an error that names the value and its source
- **AND** no value is silently clamped

#### Scenario: Two sources set the same value

- **WHEN** both an explicit configuration and an environment override set one value
- **THEN** the explicit configuration is the value in force

#### Scenario: A diagnostic is switched on

- **WHEN** a diagnostic such as a trace or a timing output is switched on by its environment variable
- **THEN** it takes effect without any configuration being declared

### Requirement: Pinned host memory is one budget owned by the Runtime

The Runtime SHALL own one bound of pinned host memory for the node, expressed as a share of the container's memory limit that leaves the page cache its part, and SHALL hand each Provider a share for each of its Devices before the Provider pins any memory. The shares SHALL sum to no more than the bound, validated at load. A Provider SHALL draw every pinned allocation it makes from its Device's share and SHALL NOT exceed it.

#### Scenario: Shares exceed the bound

- **WHEN** the shares of the Devices sum to more than the node bound
- **THEN** loading fails before any pinned allocation, and the error names the bound and the sum

#### Scenario: A request exceeds a Device's share

- **WHEN** a Provider needs more pinned memory than its Device's share leaves
- **THEN** it refuses the request with an error that names the exhausted class, or shrinks an optional tier, and it does not allocate beyond the share
- **AND** the process is not left to the kernel's out-of-memory killer

#### Scenario: Two Devices each ask for a tier

- **WHEN** two Devices of one Provider each ask for a host tier whose sizes sum to more than the node bound
- **THEN** each tier is cut to its share, so that the tiers together stay within the bound

#### Scenario: A Provider that pins nothing

- **WHEN** a Provider does not page-lock host memory
- **THEN** it ignores the quota and its behavior is unchanged

### Requirement: Introducing the policy does not change a default

With no configuration declared, every tuning value in force and every size a Provider computes SHALL equal what it was before the policy existed, with one exception: the share of the container's memory that capped each host tier SHALL become the node bound that the Devices' tiers share. For a single Device the limit SHALL be the same as before.

#### Scenario: Nothing is configured

- **WHEN** a Provider loads with no explicit configuration and no environment override
- **THEN** each tuning value is its previous default and each size equals the previous size

#### Scenario: An environment override that existed before

- **WHEN** a legacy environment variable is set
- **THEN** it keeps its name and its meaning, and the value in force is the one it sets, unless an explicit configuration sets that value

#### Scenario: One Device

- **WHEN** a Provider has one Device and asks for a host tier
- **THEN** the limit is the same share of the container's memory limit as before the policy

### Requirement: The effective values are observable

A Provider SHALL report, at load, the tuning values in force and the quota it received, so that a run's report states what ran.

#### Scenario: A Provider loads

- **WHEN** a Provider finishes loading
- **THEN** it reports each tuning value in force with the source that set it, and the pinned-memory share of each Device

