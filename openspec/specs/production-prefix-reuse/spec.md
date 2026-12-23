# production-prefix-reuse Specification

## Purpose
Define when the production generation and batch paths may reuse the prefill of a registered prefix: what its key must bind, when a lookup is a safe miss, and how the avoided prefill work is reported. It does not decide which prefixes are registered.
## Requirements
### Requirement: D07 Operational compatible prefix cache

Prefix reuse SHALL be keyed by a versioned fingerprint of the prefix's tokens that includes the model, tokenizer, template, adapter, position, attention configuration, KV dtype and layout, and sharing scope. The sharing scope is the caller's own text: the Runtime has no tenant field, so a caller that serves several tenants names the tenant in it.

#### Scenario: D07 Reuse of a registered prefix

- **GIVEN** a prefix registered under a sharing scope
- **WHEN** a request of the same loaded model names that scope, its compatibility agrees and its prompt strictly extends the prefix
- **THEN** only the tokens after the prefix are prefilled, the generated tokens equal those of the uncached run, and the registration keeps its own KV rows

#### Scenario: D07 Ineligible or failed execution

- **WHEN** tokens match but adapter, sharing scope or model identity differs
- **THEN** the lookup is a safe miss and no cross-session state is exposed

#### Scenario: D07 History that is not kept in place

- **WHEN** the prefix or the request keeps its KV history by copy, takes it as graph inputs, or keeps it in another precision than f32
- **THEN** the reuse is a safe miss, not an error, and the whole prompt is prefilled with the same generated tokens

#### Scenario: D07 Template carried by the tokens

- **WHEN** the fingerprint is taken over token ids a template already rendered, and two templates render the same messages to different tokens
- **THEN** a prefix registered under one template is never reused under the other, without a separate template name in the key

### Requirement: E07 Measured prefix savings in batches

Batch scheduling SHALL integrate compatible prefix reuse and report the prefill tokens it avoided separately from lookup hits and misses.

#### Scenario: E07 Batch with a common prefix

- **WHEN** a batch contains requests that name a scope under which their common prefix is registered
- **THEN** results match uncached generation and the avoided prefill rows are reported

#### Scenario: E07 Ineligible or failed execution

- **WHEN** memory pressure is high or the prefix belongs to another sharing scope
- **THEN** admission uses a safe miss and no avoided prefill is reported for it
