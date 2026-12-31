## ADDED Requirements

### Requirement: Served Prompts Run Passes Of Shared Lengths

While sessions are served, Runtime SHALL run each pass of a prompt with the graph of a length that requests share: the shortest prompt bucket that holds its rows, else the next multiple of 32 rows, and never more than the longest pass of the serving policy. It SHALL prepare no graph for the exact length of a prompt, unless the prompt may not be padded. Padding rows SHALL lie beyond the prompt's rows, no row of the prompt SHALL read them, and the answer SHALL be the one the prompt gets without padding, on a Provider whose Kernels compute a row alike in passes of any length.

Without prompt buckets no length is shared but the longest pass: a prompt that fits one pass SHALL run at its exact length, and every pass of a longer one SHALL have the longest length, its last one padded.

- **Status:** verified on the Reference CPU. Prompt buckets are off with `MAGNETAR_PREFILL_REPLAY=0`. A prompt may not be padded with recurrent state, with a history given as inputs, or under tensor parallelism: it then runs in one pass, whatever its length.

#### Scenario: Prompts of many lengths

- **GIVEN** a service whose longest pass is 256 rows
- **WHEN** it serves prompts of 130, 150 and 700 tokens
- **THEN** the graphs that run have 160, 192 and 256 rows, and none has 130, 150, 188 or 700

#### Scenario: A few rows are left

- **GIVEN** a prompt of 258 tokens in passes of at most 256 rows
- **WHEN** its last two rows run
- **THEN** their pass runs the graph of 8 rows

#### Scenario: Padding is off

- **GIVEN** a model whose prompts may not be padded
- **WHEN** a prompt that fits one pass is served
- **THEN** it runs at its exact length

#### Scenario: No bucket is configured

- **GIVEN** a model without prompt buckets, in passes of at most 256 rows
- **WHEN** a prompt of 300 tokens is served
- **THEN** both passes run the graph of 256 rows

### Requirement: Padding Beyond The Buckets Keeps No Device Memory

A served prompt padded to a length that is no prompt bucket SHALL use KV stores of its own and SHALL NOT be recorded, so that its intermediates are released as those of an unpadded prompt are.

#### Scenario: A prompt longer than the largest bucket

- **GIVEN** a prompt of 150 tokens, when the largest bucket is 128
- **WHEN** it is served and its session ends
- **THEN** the pool of KV stores holds nothing of it, and no recording of its pass exists
