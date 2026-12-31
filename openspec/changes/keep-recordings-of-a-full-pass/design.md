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

[Run 52911972176](https://github.com/astorise/Magnetar/actions/runs/52911972176), one RTX 3060, `Qwen2.5-0.5B-Instruct` in f32, the server's own binary, each client asking one question after the other for 25 s. The two versions ran twice, in the order before, after, after, before. Tokens per second:

| Clients | Before | After | Change |
|---|---|---|---|
| 1 | 211.0, 210.2 | 211.1, 211.2 | +0.3 % |
| 2 | 328.2, 327.6 | 335.0, 334.6 | +2.1 % |
| 4 | 529.0, 528.6 | 543.2, 541.9 | +2.6 % |
| 8 | 582.8, 578.7 | 602.9, 603.9 | +3.9 % |

With 8 clients, 118 of the 144 prompts of 64 rows were replayed, against 15 of 144, over both turns. The time lost to passes that were not replayed fell from 6.4 % to 5.3 and 5.1 %. What is left there is the shared passes of 7 and 8 rows, captured 65 to 68 times in a turn, as before.

The 24 greedy answers are the same in both versions, both times.

The measured server also had the by-row operators in one launch, and the passes begun early turned off (`MAGNETAR_LAUNCH_AHEAD=0`), which come after this change.

## Risks

- A model with wide stores holds more memory between requests, within the same budget: 16 sets of 256 rows take 96 MiB for `Qwen2.5-0.5B` and 256 MiB for `Llama 3.2 1B`, against 24 and 64 with four.
