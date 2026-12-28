# native-half-precision-execution Specification

## Purpose
This specification defines how dense half-precision weights are stored and read: two bytes a value where nothing is lost, F32 for every activation and sum, and Tensor Core matmuls over BF16 weights in the CUDA Provider.

It comes from the change `execute-native-half-precision`, archived on 2026-12-28 with tasks 2.1, 2.4, 3.1, 3.2, 3.3 and 4.1 to 4.7 open. The requirements below state what the code does, not the whole of those tasks. The scope, weights and KV history but not activations, is decision I8 of `docs/owner-decisions.md`, taken under the owner's delegation and not ratified by the owner.
## Requirements
### Requirement: B01 End to end native half precision

A Provider that stores half-precision weights SHALL store a dense weight matrix of at least 65,536 values in two bytes a value when every value is exactly a BF16 value, or else when every value is exactly an F16 value, and SHALL store any other dense weight as F32, so that no value changes. The CUDA and CPU Providers do so; the Reference CPU stores every weight as F32. A weight SHALL stay an F32 tensor to the graph, the Operators, the WIT and the Memory Manager's accounting, whatever form it is stored in.

A half-precision value SHALL become F32 inside the Kernel that reads it, or, when an operand has no Kernel for its form, before that operand reads it. In that second case the CUDA Provider SHALL keep the weight as F32 for good and report its new size, and the CPU Provider SHALL make a copy for that use alone. Activations, intermediates and accumulations over these weights SHALL be F32. The KV history SHALL be F32 unless another precision is asked for, as `quantized-kv-history` states.

- **Status:** proven end to end for a BF16 checkpoint (Qwen2.5-0.5B, run 51750784736). F16 storage is tested in the CUDA and CPU Providers; no F16 checkpoint has been run.

#### Scenario: B01 Qualified execution

- **GIVEN** a BF16 checkpoint and the CUDA Provider with compact weights on
- **WHEN** it generates multiple tokens
- **THEN** every weight matrix of at least 65,536 values is held in two bytes a value after the load and after the tokens
- **AND** the bytes uploaded by the load are those the weights are held in, not their F32 size

#### Scenario: A weight is read by an operand without a Kernel for its form

- **GIVEN** the CUDA Provider
- **WHEN** an operand that only reads F32 reads a weight stored in two bytes a value
- **THEN** the result is that of the same weight stored as F32
- **AND** the Provider reports four bytes a value for that weight from then on

#### Scenario: B01 Ineligible or failed execution

- **WHEN** a graph gives a required Operator an F16 or BF16 operand and the Provider's Kernels advertise F32 only
- **THEN** the preparation of its plans is refused as Unsupported, before any invocation, allocation or tensor write
- **AND** no conversion is made in its place

### Requirement: B02 CUDA Tensor Core matrix execution

The CUDA Provider SHALL run a dense matmul on Tensor Cores when its weight is stored as BF16, neither operand is transposed, it has 64 rows or more, and the Device has compute capability 8.0 or later. This covers `matmul`, `matmul-bias`, `matmul-residual` and `gated-matmul`. Each F32 activation SHALL enter as two BF16 terms, and the sums SHALL be F32. A product whose inner length or column count is not a multiple of 8 SHALL take the Tensor Core Kernels without a pipeline. Every other dense matmul, an F16 weight included, SHALL run on the CUDA-core Kernels.

- **Status:** the Provider makes this choice itself. The Runtime's Kernel eligibility and policy take no part in it, and no Tensor Core Kernel reads an F16 weight (decision I8, taken under the owner's delegation and not ratified by the owner). The first scenario is tested on an RTX 3060 (run 52304815407 of the CUDA Provider), and so is the second for the weight, the transposition and the row count. For the compute capability and the control, the test checks the choice and runs no product. The packed weights have Tensor Core paths of their own, which this requirement does not cover.

#### Scenario: B02 Qualified execution

- **GIVEN** a Device of compute capability 8.0 or later
- **WHEN** aligned and tail-shaped matrices with a BF16 weight and 64 rows or more are multiplied
- **THEN** each result is within the declared tolerance of the CPU Provider's
- **AND** the Tensor Core Kernels computed it

#### Scenario: B02 Ineligible or failed execution

- **WHEN** the Device has a lower compute capability, the weight is F32 or F16, an operand is transposed, the product has fewer than 64 rows, or `MAGNETAR_CUDA_TENSOR_CORES=0`
- **THEN** the matmul runs on the CUDA-core Kernels

### Requirement: native-half-precision-execution promotion gate

This profile SHALL NOT be reported as production-validated until its qualification passes on a real checkpoint and real target hardware. Components SHALL NOT select native implementations or receive native handles, and these paths SHALL NOT grant ambient external authority. Two-byte storage SHALL be turned off by `MAGNETAR_CUDA_COMPACT_WEIGHTS=0` and `MAGNETAR_CPU_COMPACT_WEIGHTS=0`, and the Tensor Cores by `MAGNETAR_CUDA_TENSOR_CORES=0`; the F32 weights and the CUDA-core Kernels then serve.

- **Status:** the qualification is carried by astorise/Magnetar-server (`qualify-magnetar-runtime-through-service`).

#### Scenario: Evidence is incomplete

- **WHEN** only a contract, fixture, simulated Device, discovery result or hardware skip is available
- **THEN** the support matrix does not label this profile production-validated or claim a measured end-to-end speedup

#### Scenario: A path is turned off

- **WHEN** two-byte storage or the Tensor Cores are turned off by their control
- **THEN** every dense weight is stored as F32, or every dense matmul runs on the CUDA-core Kernels, and no request is refused for it
