# packed-prefill-tensor-cores Specification

## Purpose
This specification defines how prefills multiply packed quantized weights on Tensor Cores, and the agreement they keep with the decode kernels.
## Requirements
### Requirement: Packed Prefill On Tensor Cores

The CUDA Provider SHALL by default run a matmul against a packed weight with more rows than its packed row Kernels take on Tensor Cores where the Device has them, with the dequantized weight and the activations each split into three bfloat16 terms and every product of terms down to 2^-24 of the whole accumulated in f32, as precise as its f32 Kernels.

#### Scenario: Same values as the f32 matmul
- **WHEN** 200 rows multiply a packed `Q4_K` weight
- **THEN** the output is within 1e-5 of the largest output of the Reference CPU matmul of the dequantized weight

#### Scenario: Products that cancel
- **WHEN** a gated matmul over packed `Q8_0` weights runs 70 rows whose products cancel
- **THEN** it stays within the f32 Kernels' conformance tolerance

#### Scenario: Unaligned or without Tensor Cores
- **WHEN** the inner or output dimension is not a multiple of 8, or the Device has no Tensor Cores
- **THEN** the matmul runs against the dequantized f32 weight on the CUDA cores, as before

### Requirement: Faster Packed Prefills Are Options

The CUDA Provider SHALL offer less precise products for the matmuls of the packed prefill only when they are asked for, two bfloat16 terms of each operand or int8 products of the weight's codes, and SHALL keep three terms when precise projections are asked for, whatever else is.

#### Scenario: Nothing asked for
- **WHEN** neither option is set and 200 rows multiply a packed `Q4_K` weight
- **THEN** the output equals the three-term output bit for bit

#### Scenario: Two terms asked for
- **WHEN** two terms are asked for and 200 rows multiply a packed `Q8_0`, `Q4_K` or `Q6_K` weight
- **THEN** each output is within 3 x 2^-16 of the sum of the absolute products it adds up, plus the three-term tolerance, of the Reference CPU matmul of the dequantized weight

#### Scenario: Int8 asked for on a weight without int8 codes
- **WHEN** int8 products are asked for and the weight's format is not one they read
- **THEN** the matmul runs with bfloat16 terms, as it would without the option

#### Scenario: Precise projections win
- **WHEN** an option is set together with precise projections
- **THEN** the matmul runs with three terms
