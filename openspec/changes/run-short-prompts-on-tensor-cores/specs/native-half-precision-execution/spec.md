## MODIFIED Requirements

### Requirement: B02 CUDA Tensor Core matrix execution

The CUDA Provider SHALL run a dense matmul on Tensor Cores when its weight is stored as BF16, neither operand is transposed, the Device has compute capability 8.0 or later, and the product is long enough: 17 rows or more when its inner length and its column count are multiples of 8, and 64 rows or more otherwise. This covers `matmul`, `matmul-bias`, `matmul-residual` and `gated-matmul`. A product whose inner length or column count is not a multiple of 8 SHALL take the Tensor Core Kernels without a pipeline. Every other dense matmul, an F16 weight included, SHALL run on the CUDA-core Kernels. So SHALL every product of 16 rows or fewer: several sessions may share such a pass, and each of its rows holds the bits of a one-row step.

Each F32 activation SHALL enter as two BF16 terms, or as three in a product of fewer than 64 rows, and the sums SHALL be F32. In the pipelined Kernels, an addition that rounds to nearest SHALL take the products into their sum at least every 64 inners, so that the error of a sum does not grow with the inner length as the truncation of the Tensor Cores' accumulator makes it.

- **Status:** the Provider makes this choice itself. The Runtime's Kernel eligibility and policy take no part in it, and no Tensor Core Kernel reads an F16 weight (decision I8, ratified by the owner on 2026-12-29). This rule is that of [astorise/Magnetar-provider-CUDA#159](https://github.com/astorise/Magnetar-provider-CUDA/pull/159), which `repositories.lock` does not pin yet. The tests are the Provider's, and its CI runs them on an RTX 3060: `tensor_core_matmul_keeps_f32_activation_precision` and `prompt_matmuls_match_the_reference_cpu_aligned_or_not` for the first two scenarios, `a_product_takes_the_block_that_fills_the_device` for the Kernel that each shape takes. The third scenario and the weight, the transposition and the row count of the last one are tested there too. For the compute capability and the control, the test checks the choice and runs no product. The packed weights have Tensor Core paths of their own, which this requirement does not cover.

#### Scenario: B02 Qualified execution

- **GIVEN** a Device of compute capability 8.0 or later
- **WHEN** aligned matrices with a BF16 weight and 17 rows or more, or tail-shaped ones with 64 rows or more, are multiplied
- **THEN** each result is within the declared tolerance of the CPU Provider's
- **AND** the Tensor Core Kernels computed it

#### Scenario: B02 Long inner length

- **WHEN** a pipelined product sums 10,240 products of one sign
- **THEN** each result is within 4 millionths of the exact sum

#### Scenario: B02 Pass of several sessions

- **WHEN** a product has 16 rows or fewer
- **THEN** each row equals, bit for bit, the product of that row alone

#### Scenario: B02 Ineligible or failed execution

- **WHEN** the Device has a lower compute capability, the weight is F32 or F16, an operand is transposed, the product has too few rows, or `MAGNETAR_CUDA_TENSOR_CORES=0`
- **THEN** the matmul runs on the CUDA-core Kernels
