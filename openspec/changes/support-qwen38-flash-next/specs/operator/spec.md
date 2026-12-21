## ADDED Requirements

### Requirement: Zero-centered RMSNorm weight and per-head split

The `rmsnorm` Operator SHALL accept an optional finite `weight_offset` float. With it, the normalized row SHALL be multiplied by `weight_offset + weight`, and a node without a weight input SHALL be refused. The `split` Operator SHALL accept an optional positive `head_count` integer that divides its last dimension into `head_count` equal blocks, each of an even width. With it, the first output SHALL hold the first half of every block in order, and the second output the second halves. A node using either form SHALL require the `rmsnorm-weight-offset` or `split-per-head` Kernel feature. A Runtime SHALL send such a node only to a Kernel advertising that feature, and SHALL pass the attribute to it.

#### Scenario: Qwen3.5's gated attention block

- **WHEN** a graph splits a `[T, H * 2D]` query projection per head, normalizes the query and key per head with `weight_offset` 1, rotates them, attends, and multiplies by the sigmoid of the gate
- **THEN** its output equals the pinned upstream `Qwen3_5Attention` output for the same synthetic weights within 2e-6 plus 1e-5 of the value

#### Scenario: A zero offset

- **WHEN** `weight_offset` is 0 or absent and `head_count` is 1 or absent
- **THEN** the node needs no added Kernel feature and computes the baseline form

#### Scenario: Invalid forms

- **WHEN** `weight_offset` is not finite, or `head_count` is not positive or does not divide the last dimension into even blocks
- **THEN** graph validation refuses the node

### Requirement: Optional gated-delta token mask

The `gated-delta-mixer` Operator SHALL accept twelve inputs, without the trailing 0/1 token mask, and treat every token as valid. With the mask, it SHALL keep its thirteen-input behaviour.

#### Scenario: Valid tokens without a mask

- **WHEN** the mixer runs on tokens whose mask is all ones, once with the mask and once without it
- **THEN** its output and both states are identical

### Requirement: Gated-delta value head order

The `gated-delta-mixer` Operator SHALL accept an optional string attribute `value_head_order`, `grouped` (the default) or `tiled`, and refuse any other value. With `grouped`, value head `v` SHALL read key head `v / (value_heads / key_heads)`; with `tiled`, key head `v % key_heads`. Every per-head input is indexed by the value head in the order the checkpoint wrote it, and the output's value heads are in that order. A Kernel SHALL declare the feature `gated-delta-tiled-value-heads` to receive a node whose order is `tiled`, and the Runtime SHALL NOT send it to a Provider that does not.

#### Scenario: A tiled checkpoint is a permuted grouped one

- **WHEN** a grouped checkpoint's value heads are permuted into the tiled order in every per-head input and the output matrix's columns, and the mixer reads them with `tiled`
- **THEN** its activation equals the grouped result, and its states are the grouped states permuted the same way

#### Scenario: A Provider without the feature

- **WHEN** a Provider does not declare `gated-delta-tiled-value-heads`
- **THEN** the Runtime does not dispatch a node with `value_head_order = "tiled"` to it

### Requirement: N-gram embedding gathered rows

The `ngram-embedding` operator SHALL accept an optional boolean attribute `gathered_rows`. When it is `true`, the third input SHALL be the table rows the step reads, `[T * heads, head_dim]` in (token, head) order, and the operator SHALL return them as `[T, heads * head_dim]` with the next context, without a lookup. A Kernel SHALL declare the feature `ngram-embedding-gathered-rows` to receive such a node, and the Runtime SHALL NOT send it to a Provider that does not. The rows named by the dense form and by the gathered form SHALL be the same, and the two forms SHALL return the same values.

#### Scenario: Dense and gathered forms agree

- **WHEN** the rows a step reads from a table are gathered in (token, head) order and given to a node with `gathered_rows` set
- **THEN** its outputs equal those of the dense node over the whole table, bit for bit

#### Scenario: A Provider without the feature

- **WHEN** a Provider does not declare `ngram-embedding-gathered-rows`
- **THEN** the Runtime does not dispatch a gathered node to it

