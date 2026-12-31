## Context

A product on the Tensor Cores is computed by blocks: the outputs of some rows and columns, 16 inners at a time. A block of 128 rows by 64 columns suits a long prompt, where there are more blocks than the card holds at once. An RTX 3060 has 28 multiprocessors. For 64 rows by 896 columns it got 14 blocks, each half empty.

Every figure below comes from that card. The first timing compared 20 blocks ([run 52884420780](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52884420780)). The second compared ways to add, with their errors ([run 52888242629](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52888242629)). The third covered the blocks kept ([run 52891820462](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52891820462)); its times are in `block-times.csv`. The program of the three is on the Provider's branch `claude/measure-prompt-passes`.

## Decisions

### D1. Few rows get small blocks with more warps for each output

A warp computes 32 x 32 outputs. When a product makes few small blocks, two or four groups of warps share its inners, called slices here, and add their sums at the end. A product of 32 rows by 896 columns makes 28 blocks of 32 x 32, one for each multiprocessor, and each runs four warps.

Four blocks are kept: 32 x 32 with four slices, 32 x 64 with four, 32 x 64 with two and 64 x 64 with one. The rule compares the number of blocks with the number of multiprocessors, so it follows the card. It was checked on the products of a layer at the widths of `Qwen2.5-0.5B` and `Llama 3.2 1B`, from 24 to 2,048 rows. The products it picks blocks for take at most 9 % more than with the fastest block for each.

128 x 64 was timed again with the new sums. It is the fastest for none of these products.

### D2. The sums round

The Tensor Cores add products to an F32 value they are given, and truncate. Each addition takes a little off, always towards zero, so the error grows with the inner length. A tile of 16 inners now starts from zero, and an F32 addition that rounds takes it into the sum. The 64 x 64 block does so every fourth tile, which the times favour slightly and the errors do not show.

Largest error, in parts of the largest output, over activations of both signs and of one sign:

| Inners | CUDA cores | Tensor Cores, before | Two terms, after | Three terms, after |
| --- | --- | --- | --- | --- |
| 896 | 2.4e-7 | 5.6e-6 | 2.5e-6 | 2.4e-7 |
| 4,864 | 3.6e-7 | 5.0e-5 | 2.2e-6 | 5.5e-7 |
| 10,240 | 5.3e-7 | 1.2e-4 | 2.6e-6 | 6.7e-7 |

What is left with two terms is the activation's own rounding to 16 bits.

A product whose inner length or column count is not a multiple of 8 takes the Kernels without a pipeline, which this change leaves alone. They still truncate, so the Provider's test holds them to 5e-5 where it holds the others to 4e-6.

The gated residual of Qwen4-Exp projects 10,240 inners. It took a slower Kernel because of the truncation. It takes this one now: a call for 4,032 tokens takes 12.1 ms over compact weights and 14.8 over F32 ones, and the two results are at most 4.9e-7 apart ([run 52895061776](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52895061776)).

### D3. Three terms below 64 rows

Prompts of fewer than 64 rows had F32 activations on the CUDA cores. Two BF16 terms keep 16 bits of them, three keep all 24. Two would be faster: at 32 rows, the products of a layer take 202 µs in place of 277. But a default keeps the precision it had (decision A3), and the table above shows that three terms do. From 64 rows, two terms were already the rule.

### D4. Passes of 16 rows or fewer stay on the CUDA cores

Such a pass may hold a row for each of several sessions, or the drafts of one. Each row must then hold the bits of a one-row step, which the CUDA-core Kernels give at any number of rows. The Tensor Core Kernels add in another order. The Provider does not know what a pass is for, so the number of rows decides.

A prompt of 16 rows therefore takes 9.1 ms, more than one of 32.

### D5. One design for the matmul and the gated matmul

The blocks are instances of one template, with one weight or two. They replace both Kernels of 128 x 64. Two weights leave no room in shared memory for four slices, so the gated matmul has two blocks.

## Measurement

None of these figures is of the Provider that `repositories.lock` pins, which does not have these Kernels. The Kernels measured are those of [astorise/Magnetar-provider-CUDA#159](https://github.com/astorise/Magnetar-provider-CUDA/pull/159) at 636802b. Its later commits change only tests. The Kernels before are those of its base, 5d6ca52.

- The prompt passes were timed on the branch `claude/measure-prompt-passes`. It holds these Kernels and a program that times them.
- The service and the quality were measured with 2cb531c before and de259bb after: the same two sets of Kernels, each with the Provider's part of `replay-passes-over-any-stores`.
- The quality test and the Runtime are those of this branch at 7b51c5c0. The service ran on a Runtime with counters of time.

Matmuls, attention, rotary embedding, cache writes and norms of the 24 layers of `Qwen2.5-0.5B`, over BF16 weights:

| Rows | Before ([run 52872471387](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52872471387)) | After ([run 52895061776](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52895061776)) |
| --- | --- | --- |
| 16 | 9.14 ms | 9.14 ms |
| 32 | 16.54 ms | 7.27 ms |
| 63 | 32.29 ms | 11.59 ms |
| 64 | 21.82 ms | 8.21 ms |
| 128 | 22.96 ms | 13.39 ms |
| 256 | 27.09 ms | 21.45 ms |
| 512 | 47.15 ms | 43.46 ms |
| 2,048 | 194.08 ms | 193.12 ms |

A service then answered short chats for 40 s with each number of clients, before and after in turn, twice ([run 52897828553](https://github.com/astorise/Magnetar/actions/runs/52897828553)). Both builds hold `replay-passes-over-any-stores`:

| Clients | Before (tokens/s) | After (tokens/s) | Gain | A prompt pass of 64 rows | of 256 rows |
| --- | --- | --- | --- | --- | --- |
| 1 | 208.4, 208.0 | 213.2, 213.7 | 2.5 % | 23.2 → 12.6 ms | 32.6 → 26.5 ms |
| 2 | 304.3, 304.5 | 317.1, 317.1 | 4.2 % | 22.7 → 12.4 ms | 32.6 → 26.1 ms |
| 4 | 444.4, 444.5 | 466.2, 465.5 | 4.8 % | 23.4 → 12.9 ms | 32.8 → 26.3 ms |

The passes of 64 rows are replays and include the host's part.

Decision A3 allows a default that gives the reference's tokens and moves the perplexity by 0.5 % at most. The reference here is the same Provider with its Tensor Cores off (`MAGNETAR_CUDA_TENSOR_CORES=0`). Each of 48 texts was cut to a number of tokens and continued with 128 greedy tokens; the logits and the perplexity are those of the 128 tokens that follow it in the text ([run 52901036838](https://github.com/astorise/Magnetar/actions/runs/52901036838), `Qwen2.5-0.5B-Instruct`):

| Prompt | Kernels | Same 128 tokens | Perplexity, change | Largest logit difference | First token, CUDA cores → Tensor Cores |
| --- | --- | --- | --- | --- | --- |
| 64 | before | 48 of 48 | under 0.0001 % | 2.2e-3 | 24.6 → 22.1 ms |
| 512 | before | 48 of 48 | under 0.0001 % | 2.2e-3 | 184.6 → 53.7 ms |
| 24 | after | 48 of 48 | 0.0001 % | 1.5e-3 | 15.4 → 9.1 ms |
| 40 | after | 48 of 48 | 0.0001 % | 1.4e-3 | 22.4 → 12.1 ms |
| 63 | after | 48 of 48 | 0.0001 % | 1.2e-3 | 24.7 → 10.5 ms |
| 64 | after | 48 of 48 | under 0.0001 % | 1.2e-3 | 24.6 → 10.5 ms |
| 512 | after | 48 of 48 | under 0.0001 % | 1.3e-3 | 184.5 → 49.1 ms |

A3 allows them as a default at every length. From 64 tokens, where the Kernels before already used the Tensor Cores, the logits are now closer to the reference.

## Risks

- The bounds of the rule come from one card. On another, a product may get a block that is not the fastest. It stays correct.
- Rows of 17 to 63-row prompts no longer hold the bits of the same rows in a shorter pass. Those of longer prompts never did.
- Nine Kernels take the place of two in the module that the card's driver compiles when the Provider starts.
