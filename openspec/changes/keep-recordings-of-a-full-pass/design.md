## Decisions

### D1. The pool keeps a full pass's stores

The count per capacity is the largest number of rows of a by-row operator (`ATTENTION_BY_ROW_MAX_ROWS`), the bound of a shared pass. Sessions beyond it share no pass with the first ones, and their stores come and go as before.

The budget in bytes stays the bound of the memory (`MAGNETAR_KV_POOL_BYTES`, 1 GiB). A free set is still released before a step is refused memory.

### D2. A recorded prompt has its own inputs

The token ids and the logits row of a recorded prompt are resources named after its store set. They are written when it is captured, and overwritten in place by each replay. They are released with the set. So is the token of its lone decode steps, which stayed admitted: the Memory Manager lists no tensor for an input, and the release went by that list. A prompt that runs node by node writes the inputs of the length's namespace, which no recording reads.

They take 4 bytes for each row and 4 for the logits row, for each length and set. The intermediates stay shared by all sets of a length: a pass writes them in place.

## Alternatives

- **Overwrite an input in place whenever its shape has not changed.** It would be a rule for every Provider, and other callers of the write rely on a new buffer: the CUDA Provider tests that one ends the replay.
- **Bound the pool by bytes only.** A service that receives a burst would keep the stores of all its sessions, up to the budget, for recordings that a later pass of 16 cannot use together.

## Measurement

MEASURE

## Risks

- A model with wide stores holds more memory between requests, within the same budget: 16 sets of 256 rows take 96 MiB for `Qwen2.5-0.5B` and 256 MiB for `Llama 3.2 1B`, against 24 and 64 with four.
