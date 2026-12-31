## Why

The CUDA Provider runs the matmuls of a long prompt on Tensor Cores, and those of a prompt of fewer than 64 rows on the CUDA cores. The Tensor Core Kernels computed blocks of 128 rows by 64 columns. A pass of 64 rows left half of each block empty and gave most of the card nothing to do.

On an RTX 3060, the 24 layers of `Qwen2.5-0.5B` took 16.5 ms for 32 rows, 32.3 ms for 63 and 21.8 ms for 64, when 256 rows took 27.1 ms ([run 52872471387](https://github.com/astorise/Magnetar-provider-CUDA/actions/runs/52872471387)). A chat asks for such passes all the time: short questions, and the last part of longer prompts.

The same Kernels had a flaw in their sums. The Tensor Cores add with a truncation, so a sum of thousands of products of one sign came out low: by 1.2 parts in 10,000 over 10,240 inners, against 5 in 10 million on the CUDA cores.

## What Changes

- Products of 17 rows or more run on Tensor Cores when the weight's two dimensions are multiples of 8. Others keep their limit of 64 rows.
- The Kernels compute smaller blocks when a product makes few of them, and the smallest blocks share their inners between several groups of warps. The Provider picks the block from the shape and the card's multiprocessors.
- A rounding addition takes the products into their sum at least every 64 inners.
- Below 64 rows an activation enters as three BF16 terms, which keep all of its F32 bits. It enters as two from there, as before.

## Capabilities

### Modified Capabilities

- `native-half-precision-execution`: which products take the Tensor Cores, and the precision of their sums.

## Impact

- The CUDA Provider, in its own repository. Nothing changes in this one but the requirement and, once it is pinned, `repositories.lock`.

## Dependencies

- `decode-sessions-in-one-pass`: passes of up to 16 rows may belong to several sessions, and they stay on the CUDA cores.

## Compatibility and authority

A prompt of 17 to 63 rows gets results within F32 accumulation order of those it had, not the same bits. Longer ones get results closer to the exact ones. `MAGNETAR_CUDA_TENSOR_CORES=0` turns all of it off, as before.

## Non-goals

- Packed weights: their long prompts have Tensor Core Kernels of their own, and their short ones run on the packed Kernels.
- F16 and F32 weights.
- Passes of 16 rows or fewer.
