# Magnetar

[![Quality](https://github.com/astorise/Magnetar/actions/workflows/quality.yml/badge.svg)](https://github.com/astorise/Magnetar/actions/workflows/quality.yml)
[![GPU Runner Smoke Test](https://github.com/astorise/Magnetar/actions/workflows/gpu-runner-smoke.yml/badge.svg)](https://github.com/astorise/Magnetar/actions/workflows/gpu-runner-smoke.yml)

Magnetar is a Rust runtime for portable local AI execution.

The current implementation is a v1.0 local-runtime baseline with real
Provider-backed first-native execution. The repository contains the
`magnetar-runtime` and `magnetar-cli` crates, executable contract and
integration tests, and the OpenSpec history that defines the architecture as
it grows.

Reference CPU execution is implemented, and an external CUDA Provider is now
integrated and validated through real-hardware first-native end-to-end tests.
Production Qwen model artifact loading -- real `config.json` +
Safetensors/tokenizer inputs, not only the built-in `qwen-test` path -- is
implemented and verified end to end, including against a real, publicly
downloaded Qwen2.5-0.5B-Instruct checkpoint on both Reference CPU and real
CUDA hardware. Magnetar is **still not a general production model runtime**:
see the "Qwen production loading" subsection below for the precise profile
this covers and what it does not yet.

## Architecture

The canonical architecture is:

```text
Component
    |
    | imports Capability
    v
Runtime
    |
    | Resolution Policy plus Resource Affinity
    v
Provider
    |
    v
Device
```

- **Runtime** owns local-node orchestration, Capability resolution, Provider
  registration, Device discovery coordination, scheduling, planning,
  observability, and recovery policy.
- **Component** is portable WebAssembly Component Model code. Components use
  WIT contracts and do not receive native handles, raw pointers, queues,
  streams, Provider handles, or Device handles.
- **Capability** is a portable WIT contract describing an ability available to
  Components.
- **Provider** is a trusted native Runtime extension that implements one or
  more Capabilities and owns native implementation details.
- **Device** is a physical or logical execution target exposed by a Provider.
- **Resource Affinity** records authoritative bindings for live resources,
  artifacts, execution contexts, Providers, Devices, and future model state.
- **Resolution Policy** selects among compatible execution candidates after
  mandatory compatibility and affinity constraints have been applied.

Vendor-specific execution belongs in Providers, not in `magnetar-runtime`.
For example, CUDA allocation, kernels, streams, device buffers, and other CUDA
backend details live in the external CUDA Provider; the Runtime deals only in
generic Provider, Device, Kernel, Tensor Resource, placement, and affinity
contracts.

The canonical conceptual entry point is
[docs/architecture/overview.md](docs/architecture/overview.md).

Detailed architecture notes:

- [Capability taxonomy](docs/architecture/capability-taxonomy.md)
- [Resource affinity](docs/architecture/resource-affinity.md)
- [Resolution policy](docs/architecture/resolution-policy.md)
- [Provider health](docs/architecture/provider-health.md)
- [Compute graph submission](docs/architecture/compute-graph-submission.md)
- [Compute execution planning](docs/architecture/compute-execution-planning.md)
- [Memory planning](docs/architecture/memory-planning.md)
- [Scheduler](docs/architecture/scheduler.md)
- [Runtime observability](docs/architecture/runtime-observability.md)

## Repositories

Magnetar is the Runtime: the core crates, their tests, the tooling and the release pipeline. Model families, hardware, checkpoint loading and formats live in repositories of their own, pinned here by commit in [`repositories.lock`](repositories.lock) (the two shared crates are git dependencies of the Components, pinned by commit too).

| Path | Repository | Role |
| --- | --- | --- |
| `components/deepseek` | [Magnetar-component-DeepSeek](https://github.com/astorise/Magnetar-component-DeepSeek) | Model Component: DeepSeek (MLA, mixture of experts) |
| `components/gemma` | [Magnetar-component-Gemma](https://github.com/astorise/Magnetar-component-Gemma) | Model Component: Gemma 4 |
| `components/glm` | [Magnetar-component-GLM](https://github.com/astorise/Magnetar-component-GLM) | Model Component: GLM |
| `components/kev` | [Magnetar-component-Kev](https://github.com/astorise/Magnetar-component-Kev) | Model Component: Kev |
| `components/kimi` | [Magnetar-component-Kimi](https://github.com/astorise/Magnetar-component-Kimi) | Model Component: Kimi |
| `components/laya` | [Magnetar-component-Laya](https://github.com/astorise/Magnetar-component-Laya) | Model Component: Laya |
| `components/llama` | [Magnetar-component-Llama](https://github.com/astorise/Magnetar-component-Llama) | Model Component: Llama |
| `components/mistral` | [Magnetar-component-Mistral](https://github.com/astorise/Magnetar-component-Mistral) | Model Component: Mistral |
| `components/modernbert` | [Magnetar-component-ModernBERT](https://github.com/astorise/Magnetar-component-ModernBERT) | Model Component: ModernBERT (encoder) |
| `components/nemotron` | [Magnetar-component-Nemotron](https://github.com/astorise/Magnetar-component-Nemotron) | Model Component: Nemotron |
| `components/olala` | [Magnetar-component-Olala](https://github.com/astorise/Magnetar-component-Olala) | Model Component: Olala |
| `components/olmo` | [Magnetar-component-OLMo](https://github.com/astorise/Magnetar-component-OLMo) | Model Component: OLMo 3 |
| `components/qwen` | [Magnetar-component-Qwen](https://github.com/astorise/Magnetar-component-Qwen) | Model Component: Qwen |
| `components/smollm` | [Magnetar-component-SmolLM](https://github.com/astorise/Magnetar-component-SmolLM) | Model Component: SmolLM |
| `providers/cpu` | [Magnetar-provider-CPU](https://github.com/astorise/Magnetar-provider-CPU) | Provider: CPU (optimized native kernels, packed weights) |
| `providers/cuda` | [Magnetar-provider-CUDA](https://github.com/astorise/Magnetar-provider-CUDA) | Provider: NVIDIA CUDA |
| `providers/metal` | [Magnetar-provider-Metal](https://github.com/astorise/Magnetar-provider-Metal) | Provider: Apple Metal |
| `providers/openvino` | [Magnetar-provider-OpenVINO](https://github.com/astorise/Magnetar-provider-OpenVINO) | Provider: OpenVINO and NPU (formerly Magnetar-provider-NPU) |
| `providers/qnn` | [Magnetar-provider-qnn](https://github.com/astorise/Magnetar-provider-qnn) | Provider: Qualcomm QNN |
| `providers/rocm` | [Magnetar-provider-ROCm](https://github.com/astorise/Magnetar-provider-ROCm) | Provider: AMD ROCm |
| `providers/tpu` | [Magnetar-provider-TPU](https://github.com/astorise/Magnetar-provider-TPU) | Provider: TPU |
| `providers/wgpu` | [Magnetar-provider-WGPU](https://github.com/astorise/Magnetar-provider-WGPU) | Provider: WGPU (Vulkan, Metal, DX12) |
| `loaders/gguf` | [Magnetar-loader-GGUF](https://github.com/astorise/Magnetar-loader-GGUF) | Loader: GGUF checkpoints |
| `loaders/huggingface` | [Magnetar-loader-HuggingFace](https://github.com/astorise/Magnetar-loader-HuggingFace) | Loader: Hugging Face checkpoints |
| `formats/gguf` | [Magnetar-format-GGUF](https://github.com/astorise/Magnetar-format-GGUF) | Format: GGUF |
| `formats/safetensors` | [Magnetar-format-safetensors](https://github.com/astorise/Magnetar-format-safetensors) | Format: safetensors |
| - | [magnetar-component-sdk](https://github.com/astorise/magnetar-component-sdk) | Shared crate for Model Components: the graph description, the sink and its adapter (git dependency of the Components, pinned by commit) |
| - | [magnetar-component-api](https://github.com/astorise/magnetar-component-api) | The Model Component contract: every released version of `magnetar:model-component-graph` and its guest bindings (git dependency of the Components, pinned by commit) |

To work on the whole tree, put every pinned repository at its path with

```bash
tools/repositories.sh fetch
```

(or `fetch components/qwen providers/cpu` for some of them). Each one is a normal clone, at exactly the commit the lock file names; `tools/repositories.sh status` says whether they still are, `tools/repositories.sh bump <path> <commit>` moves a pin, and a checkout with local changes is never overwritten. CI uses the same tool, so a Magnetar revision names the exact code it was tested with.

Each repository has its own `openspec/` directory with the specifications and changes that belong to it, and the agent folders (`.agent`, `.claude`, `.codex/skills`, `.gemini`, `.opencode`) that drive them. A change that also reaches the core is coordinated by a change of the same name in `openspec/changes/` here, which links to its companion in the other repository.

## Current Status

Implemented today:

- `magnetar-runtime`, built from six layer crates that it re-exports:
  `magnetar-core` (core types), `magnetar-graph` (execution graph and Memory
  Manager), `magnetar-model` (model data and identities), `magnetar-kernel`
  (kernel pipeline), `magnetar-provider-api` (what Providers implement and
  call) and `magnetar-engine` (Component engine). Applications depend on
  `magnetar-runtime`; Providers can depend on `magnetar-provider-api` alone; every path it exposed before the split still resolves.
  The layers and their allowed dependencies are in
  [quality/layers.toml](quality/layers.toml).
- `magnetar-cli`
- Runtime lifecycle
- Runtime configuration
- Capability, Provider, Device, Resource Affinity, and Resolution Policy models
- WebAssembly Component registration, contract validation, fail-closed import
  authorization, lifecycle management, and a feature-gated Wasmtime Component
  Engine adapter
- Memory planning and Tensor Resource contracts
- Operator, Kernel, Kernel Registry, Kernel Dispatch, and generic Provider
  execution contracts
- Reference CPU Provider execution
- External CUDA Provider baseline, with CUDA implementation details kept out of
  `magnetar-runtime`
- External WGPU Provider baseline (`providers/wgpu`): real, hardware-verified
  cross-platform GPU device discovery and one real compute Kernel (`add`) via
  `wgpu` (Vulkan/Metal/DX12) -- Magnetar's real path to Apple GPU support
  today, verified on real Vulkan-backed hardware, not yet wired into the
  `ProviderExecutionApi`/Kernel Registry dispatch contract. External ROCm
  Provider (`providers/rocm`): real device discovery only, via dynamic HIP
  runtime loading, gracefully unavailable everywhere this repository's
  tooling can verify (no AMD hardware). External Metal Provider
  (`providers/metal`): an honest, unconditionally-unavailable placeholder --
  no macOS environment exists in this repository's tooling to implement or
  verify real Metal FFI, and `simdgroup_matrix`/AMX/MPS access `wgpu` cannot
  reach remains real future work there specifically for compute-bound
  (prefill) kernels; contributors with real Apple Silicon hardware welcome.
  External OpenVINO repository (`providers/openvino`): NPU device discovery
  only, via Intel's oneAPI Level Zero API (`ZE_INIT_FLAG_VPU_ONLY`), gracefully
  unavailable everywhere this repository's tooling can verify (no Intel NPU
  hardware); OpenVINO execution is not implemented. External TPU Provider
  (`providers/tpu`): real device
  discovery only, via Google Coral's `libedgetpu` API, targeting the real
  local Edge TPU accelerator (not Google Cloud TPU, a cloud service with
  no local device), gracefully unavailable everywhere this repository's
  tooling can verify (no Coral hardware). External Qualcomm Provider
  (`providers/qnn`): backend discovery only, via run-time loading of
  Qualcomm AI Runtime (QNN) libraries for Hexagon HTP, Adreno GPU and CPU
  from explicitly configured directories, one Device per backend found,
  gracefully unavailable everywhere this repository's tooling can verify
  (no QAIRT SDK, no Qualcomm hardware); no compute Kernels yet.
- Model Artifact, Model Loading, Model Instance, Tokenizer, Generation,
  Sampling, Session, KV Cache, Prefix Cache, Continuous Batching, Runtime
  Inference API, and E2E conformance contract surfaces
- First-native Qwen graph execution driven by the compiled Qwen Component,
  `ExecutionGraph`, real `ModelInstance` placement, and published
  `PreparedExecutionPlan` bindings
- Provider-resolved weight materialization, Runtime-owned Tensor residency and
  Resource Affinity, and transactional KV/resource lifecycle
- Device-resident CUDA first-native chaining for supported kernels, including
  MatMul, RMSNorm, and multi-head/GQA-aware RoPE, without introducing CUDA code
  into the Runtime Core
- Real-hardware CUDA integration tests that execute the actual first-native
  dispatch path through a real `CudaProvider`, verify Device residency/no
  Reference CPU fallback, and compare results against the Reference CPU
  Provider; GQA-shaped RoPE with distinct Q/K head counts is also covered
- `magnetar chat` executing every turn of a chat session through one
  persistent Runtime `InferenceSessionId`, with cancellation and close acting
  on that same session
- Production Qwen model artifact ingestion: an external, pinned ingestor
  (`loaders/huggingface`) parses real Hugging Face-style `config.json`,
  `tokenizer.json`/`tokenizer_config.json`, and single-file or sharded
  Safetensors bundles into the same generic `ModelManifest`/`ModelTensorMetadata`
  contracts Model Loading already used, with no concrete format dependency
  inside `magnetar-runtime` itself. `magnetar model load --file <path>` uses
  this path for local bundles instead of a fixture manifest.
- Caller-facing first-native Qwen generation for a production-ingested
  `ModelInstance`, not only the built-in `qwen-test` model reference, through
  the same real compiled Qwen Component graph production and generic Runtime
  Inference API every other first-native path uses. Verified end to end
  against real ingested bundles on both Reference CPU and real CUDA hardware
  (RTX 3070 Ti Laptop GPU); see the "Qwen production loading" subsection below
  for the profile this currently covers and what it does not yet.
- A real `tokenizer.json`-backed tokenizer implementation (via the
  `tokenizers` crate, kept entirely inside the external ingestor module, never
  a `magnetar-runtime` dependency), behind the same Tokenizer Contract the
  deterministic fixture tokenizer implements
- Quality gates documented in [docs/quality.md](docs/quality.md)

Implemented only as a baseline, fixture, or incomplete production surface:

- production model source/hub download flows (a caller supplies an
  already-authorized local bundle; Magnetar does not fetch one itself)
- production continuous batching, prefix-cache reuse, adapters, quantization,
  and multi-device inference
- complete Component host adapters and end-to-end WIT host-call coverage for
  every intended production capability
- `magnetar run`, `magnetar chat`, `magnetar model ...`, `magnetar providers`,
  `magnetar devices`, and `magnetar serve` as fully stabilized production
  service interfaces

Deferred or unsupported for v1.0:

- OpenVINO Provider, and QNN compute (`providers/qnn` covers discovery only)
- Native Metal FFI (`providers/metal` is an honest, unconditionally-
  unavailable placeholder -- no macOS environment exists in this
  repository's tooling to implement or verify it; `providers/wgpu`
  below is the real near-term path to Apple GPUs)
- ROCm compute Kernels (`providers/rocm` does real device discovery only
  -- no AMD hardware exists in this repository's tooling to implement or
  verify compute)
- NPU compute Kernels (`providers/openvino` does real device discovery only,
  via Intel's oneAPI Level Zero API -- no Intel NPU hardware exists in
  this repository's tooling to implement or verify compute)
- Qualcomm compute Kernels (`providers/qnn` does backend discovery
  only, verified against a mock and a fake library -- no QAIRT SDK or
  Qualcomm hardware exists in this repository's tooling)
- TPU compute Kernels (`providers/tpu` does real device discovery only,
  via Google Coral's `libedgetpu` API, targeting the real local Edge TPU
  accelerator, not Google Cloud TPU -- no Coral hardware exists in this
  repository's tooling to implement or verify compute)
- production server/API transport
- general model hub downloads
- agent and tool execution inside the Runtime
- concrete Component distribution protocol
- stable Provider ABI

### Important integration boundary

The existence of a working Provider-backed Qwen/CUDA path does **not** mean
Magnetar can already load every arbitrary production Qwen checkpoint supplied
by another application.

Integrators may use the real Runtime, Provider registry, Device discovery, and
Capability/affinity contracts today, but they should fail closed for model
formats or artifact-loading paths Magnetar does not yet support. Missing model
loading or inference functionality must be implemented in Magnetar rather than
recreated in the integrating application.

### Qwen production loading

See
[docs/production-model-loading-integration.md](docs/production-model-loading-integration.md)
for the minimal embedder integration recipe (Tachyon-Mesh or otherwise).

The first production Qwen profile currently supports, verified end to end
against real ingested bundle bytes on both Reference CPU and real CUDA
hardware:

- Single Qwen decoder architecture family (Hugging Face `Qwen2ForCausalLM`
  config shape), any layer/head/hidden/intermediate-size combination,
  including grouped-query (distinct attention/KV head counts) configurations
- Real `config.json` parsing and validation (rejects missing/zero/
  inconsistent architecture values structurally)
- Single-file and Hugging Face-style indexed sharded Safetensors, `F32`/`F16`/
  `BF16` storage (decoded and converted to `F32` for compute), real
  per-tensor Safetensors parsing (`formats/safetensors`, no second parser)
- Real `tokenizer.json` (via the `tokenizers` crate) plus
  `tokenizer_config.json`/`generation_config.json` normalization, including a
  tokenizer vocabulary smaller than the model's declared `vocab_size` (a real,
  common Hugging Face convention: the embedding table is padded to a
  hardware-friendly round number past the tokenizer's actual vocabulary)
- Tied-embedding (`tie_word_embeddings: true`) checkpoints: `lm_head` is
  derived from `token_embedding` at load time, driven by real config/tensor
  metadata (untied checkpoints, which declare their own `lm_head.weight`
  tensor, are unaffected)
- Real Qwen2/2.5 attention bias: `self_attn.{q,k,v}_proj` bias terms (an
  architectural default of the model class, not a `config.json` field) are
  ingested and applied via a broadcast add on both Reference CPU and CUDA;
  `o_proj` and every MLP/`lm_head` projection never carry one in this baseline
- An authorized local or Tachyon-sourced bundle (a caller-supplied,
  already-authorized source; Magnetar does not fetch or discover one itself)
- A real, publicly downloaded Qwen checkpoint
  ([`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
  pinned by revision and content digest), not only tiny synthetic-content
  bundles: verified loading and real decoded-text generation on Reference CPU,
  and a matching greedy 16-token decode (text and every generated token id)
  between Reference CPU and real CUDA hardware within an exact-match
  tolerance (see `integration-tests/production-loading`'s
  `tests_real_checkpoint_smoke.rs`, a manual/nightly-profile test given its
  ~1GB download)
- Real device-resident multi-step CUDA decode: a generation request needing
  more than one decode step now succeeds on CUDA, not just prefill.
  Historical KV concatenation across decode steps dispatches through a real,
  device-resident `concat` Kernel (a live Kernel Registry selection, since
  this Runtime-side bookkeeping is not itself a graph node with a Prepared
  Plan binding) instead of downloading the historical KV tensor to host, and
  the KV pending-write/commit lifecycle uses a new
  `ProviderExecutionApi::copy_tensor_admitted` primitive (a real
  device-to-device copy) instead of a download-then-reupload round trip --
  verified byte-for-byte identical against Reference CPU on both a synthetic
  bundle (8 tokens) and the real public Qwen2.5-0.5B-Instruct checkpoint (16
  tokens), on real CUDA hardware
  (`implement-device-resident-multi-step-cuda-decode`)
- A real, artifact-declared chat template: when the ingested bundle's
  `tokenizer_config.json` declares one, `loaders/huggingface`'s
  `HuggingFaceChatTemplateFormatter` renders `PromptInput::ChatMessages`
  through the real Jinja2 template (verified byte-exact against a real
  Qwen2.5-Instruct template, and separately against a real Phi-3-mini
  template's materially different markup) instead of a plain-text
  placeholder -- verified on the real public checkpoint: the same real
  weights produce the incoherent `" 1000000"` for an unformatted plain-text
  prompt but a coherent `"The capital of France, France."` once rendered
  through the checkpoint's own real template for the same question
- An explicit, checked-early `InferenceApiError::Unsupported` when a
  generation request needs more than one decode step against a Provider
  that declares (`Provider::supports_multi_step_decode`) it cannot supply
  host-readable KV history for it -- checked before any real execution
  work, not discovered as an internal residency error partway through a
  real prefill. CUDA itself now declares support (see above); this remains
  a real, generic mechanism for a future Provider that genuinely cannot
  support the shape
- Real measured `tokens_per_second`/`prefill_duration_millis`/
  `decode_duration_millis` generation usage metadata, for both Reference
  CPU and real CUDA hardware, from actual wall-clock timing (verified on
  both) rather than left unset
- Caller-supplied generation parameters and stop conditions on the production
  entry point: `run_production_qwen_generation_for_provider_with_request`
  accepts a `ProductionGenerationRequest` carrying real `GenerationParameters`
  (temperature, top_p, top_k, min_p, typical_p, penalties, seed, banned/
  allowed tokens) and `StopConditions` (token-id and text stop sequences,
  the latter prepared against the real tokenizer internally) and forwards
  them to the same sampling/stop-matching contract every other Runtime
  generation path already uses, plus an optional `max_new_tokens` override
  of the checkpoint manifest's own token budget. Every existing entry point
  (`run_production_qwen_generation`, `_for_provider`, `_for_provider_with_prompt`)
  is now a thin wrapper over this one, reproducing its exact prior greedy/
  default-stop/manifest-token-budget behavior, so no existing caller's
  behavior changes (`expose-production-generation-parameters`)
- Incremental production generation streaming:
  `run_production_qwen_generation_for_provider_streaming` delivers each
  produced token to a caller-supplied callback as it happens (an ordered
  `GenerationStreamEvent::Token { token_id, text_delta }` per token,
  followed by exactly one `Finished { finish_reason, usage }`), instead of
  only returning a final result after decode completes -- real
  time-to-first-token, not the entire generation chopped up after the fact.
  The callback can request clean cancellation
  (`std::ops::ControlFlow::Break`), which stops decode immediately and
  still runs the same session-close/instance-unload cleanup any other
  completion does. Text deltas are produced by re-decoding the accumulated
  token sequence each step and diffing against the previous step's text
  (not `Tokenizer::streaming_decode`/`StreamingDecodeState` -- see the next
  bullet), verified to reconstruct the non-streaming path's decoded text
  exactly (`stream-production-generation-events`)
- **Known gap surfaced while building the above**: `HuggingFaceTokenizer::decode`
  (`loaders/huggingface`, the tokenizer that actually backs every real
  production checkpoint) ignores `DecodeInput.streaming_state` entirely --
  it always returns `pending_partial_state: None` and decodes exactly the
  token slice it is given, regardless of `StreamingDecodeState`. Only
  `FixtureTokenizer`'s own non-delegating byte-fallback path genuinely
  implements the `Tokenizer` Contract's incremental-decode state. This
  does not affect the streaming entry point above (which does not rely on
  `streaming_state`), but means `Tokenizer::streaming_decode` itself is
  not a working incremental-decode primitive for a real production
  tokenizer today -- a real, separate gap for a future `loaders/huggingface`
  change, not fixed here
- A real, external, pinned GGUF file ingestor (`loaders/gguf`), for
  `general.architecture: "qwen2"` and unquantized `F32`/`F16`/`BF16`
  tensors: real architecture-config extraction from GGUF key-value
  metadata, tensor renaming into the same canonical names
  `loaders/huggingface` produces, the same projection-weight transpose and
  tied-`lm_head` derivation `loaders/huggingface` implements for the
  equivalent Safetensors case, and a real byte-level-BPE tokenizer built
  from the GGUF file's own embedded vocabulary -- verified numerically
  identical to `loaders/huggingface`'s output for the same real weight
  values, and against the real public `Qwen2.5-0.5B-Instruct-GGUF`
  checkpoint (`wire-gguf-into-model-loading`)
- Real dequantization of GGUF's `Q8_0`/`Q4_K`/`Q5_K` block-quantized
  tensors to `F32` (ported bit-for-bit from `ggml-org/llama.cpp`'s real
  dequantization source, including the historically error-prone K-quant
  sub-block scale/min packing), exactly mirroring how `F16`/`BF16` storage
  is already converted explicitly: real at Model Loading time
  (`support-gguf-quantized-tensor-dequantization`) *and* reachable from a
  real quantized GGUF file end to end
  (`resolve-gguf-quantized-projection-transpose-sequencing`) --
  `loaders/gguf` dequantizes a quantized tensor before its own
  projection-weight transpose runs (that transpose assumes a flat
  per-element byte width, meaningless for block-quantized data, so
  sequencing dequantize-then-transpose is what makes this correct rather
  than silently corrupting the tensor). Verified against the real public
  `Qwen2.5-0.5B-Instruct-GGUF` checkpoint's actual `Q8_0` export: it loads
  and generates the exact same output as its unquantized F16 GGUF export
  and Safetensors counterpart, for the same prompt.
  `support-gptq-quantized-huggingface-ingestion` and
  `support-awq-and-bitsandbytes-quantized-huggingface-ingestion` together
  give `loaders/huggingface` real GPTQ, AWQ, and BitsAndBytes 4-bit
  dequantization (Hugging Face/Safetensors-shaped quantization schemes,
  unrelated to GGUF's block format) -- each scheme's real raw tensors
  dequantize to plain `F32` at ingestion time, each independently
  verified against real bytes downloaded from a real public checkpoint
  (`Qwen2.5-0.5B-Instruct-GPTQ-Int4`, `-AWQ`, and Unsloth's `-bnb-4bit`)
  compared element-by-element against the same weight's own unquantized
  counterpart -- not a full downloaded-checkpoint generation proof for
  any of the three, only dequantization correctness and ingestion-layer
  wiring. 4-bit GPTQ and AWQ projections have since been kept packed, and
  the others load only with `ProductionLoadOptions::allow_dequantized_weights`
  (`execute-direct-quantized-weights`). The original charter's
  quantization item is now closed in full
- Real native `F16`/`bfloat16` compute on `providers/cuda`, for elementwise
  `add`/`mul`: genuine 2-byte device-resident half-precision buffers, not
  `f32` promoted and labeled, computed via a real on-device kernel and
  verified against an exact reference conversion model (not a tolerance
  band) on real RTX 3070 Ti hardware. Selectable and dispatchable through
  the same Kernel Registry/dispatch contract every other Kernel uses -- a
  `Float16`/`BrainFloat16` `KernelSelectionRequest` selects it in
  preference to the `f32`-only `add`/`mul`, not merely a directly-callable
  Provider primitive anymore (`add-native-cuda-half-precision-compute`,
  `enable-native-cuda-half-precision-elementwise-compute`,
  `wire-cuda-half-precision-into-kernel-registry-dispatch`). Still not
  reachable from any production graph -- nothing requests `Float16`/
  `BrainFloat16` compute for a real generation step -- a half-precision
  resource is not device-resident between separate Kernel invocations the
  way `f32` resources are, and this is not extended beyond `add`/`mul` to
  `matmul`/`rmsnorm`/`rope`/`attention`

Explicitly not yet supported by this profile:

- A full, real, downloaded-checkpoint end-to-end generation proof for
  GPTQ/AWQ/BitsAndBytes (see above -- dequantization correctness and
  ingestion-layer wiring are verified for all three now, GGUF's own
  `Q8_0`/`Q4_K`/`Q5_K` support already had a full generation proof)
- Native CUDA `F16`/`bfloat16` compute exists for elementwise `add`/`mul`
  only (see above, now genuinely dispatchable through the Kernel Registry,
  but not device-resident between calls and not requested by any
  production graph); `matmul`/`rmsnorm`/`rope`/`attention` still promote
  `F16`/`BF16` weight storage to `F32` at Model Loading time and compute
  there
- LoRA adapters and non-Qwen architecture families
- Remote model hub download, OCI distribution, and credential/retry handling
- Wiring `magnetar-cli` to run generation against a production-loaded
  instance at all: `magnetar model load --file` proves real ingestion and
  loading, but no CLI command then generates from that instance -- `magnetar
  run`/`magnetar chat` remain bound to the separate `qwen-test` Component
  fixture. A real, separate CLI feature, not attempted by
  `close-tachyon-scope-audit-gaps` (see that change's proposal Non-Goals)

## Magnetar and Tachyon

Magnetar owns local AI execution. Tachyon, when used, owns distributed service
orchestration: cluster membership, routing, deployment, GitOps, node selection,
and transport-level concerns.

The dependency direction is:

```text
Tachyon
   |
   v
Magnetar
```

Magnetar must remain usable without Tachyon. Tachyon may distribute
Magnetar-compatible Components and model artifacts, but Magnetar validates
Components, controls Capability linking, manages Tensor resources and
residency, selects/uses Providers and Devices, and performs local execution.

Tachyon should consume Provider/Device identities and capabilities reported by
Magnetar rather than fabricating parallel `TensorId`, `PreparedKernelId`,
CUDA-device, memory-capacity, or dtype-support models of its own. If a local
inference capability needed by Tachyon is missing, the capability belongs in
Magnetar.

**Qwen production loading cutover criterion**: `implement-production-qwen-model-loading`
task group 12 (Reference CPU and CUDA prefill proofs, the real public
checkpoint smoke test, CPU/CUDA output comparison, and release-gate
hardening) is now closed, so Tachyon may remove any fail-closed placeholder
standing in for real Qwen model loading and route through the public
production loading/generation surface (`load_production_qwen_instance`/
`run_production_qwen_generation` and their Provider-generic variants,
`ProductionModelArtifactIngestor`, and the `loaders/huggingface` external
ingestor) instead. Tachyon should keep parsing no model formats and managing no weight
resources itself either way (see "Public embedder / Tachyon loading surface"
in that change's proposal); this criterion is about when its fallback path
becomes safe to delete, not about which side does the parsing.

**Tachyon scope charter reconciliation**: reconciling the shipped code against
a Tachyon-authored Magnetar scope charter found the large majority of it
already real and verified. `close-tachyon-scope-audit-gaps` closed two
concrete gaps that reconciliation found (real chat template rendering; an
explicit `Unsupported` signal for a decode shape a Provider cannot perform,
plus real `tokens_per_second` measurement), and
`implement-device-resident-multi-step-cuda-decode` closed the third
(device-resident multi-step CUDA decode itself, see "Qwen production
loading" above). A follow-up Tachyon-authored review of the OpenAI-compatible
integration surface (not the original charter) found two further P1 gaps in
the production generation entry point specifically: it accepted no caller-
supplied generation parameters or stop conditions, and returned only a final
result rather than incremental streaming events.
`expose-production-generation-parameters` closed the first and
`stream-production-generation-events` closed the second (see "Qwen
production loading" above) -- both P1s from that follow-up review are now
closed. Of the original charter's future-work items, two have since been
substantially addressed: `wire-gguf-into-model-loading` wired
`formats/gguf` into Model Loading for real, `support-gguf-quantized-
tensor-dequantization` made GGUF's `Q8_0`/`Q4_K`/`Q5_K` quantization real
at the Model Loading layer, and `resolve-gguf-quantized-projection-
transpose-sequencing` closed the remaining loader-side gap -- a real,
genuinely quantized public GGUF checkpoint now loads and generates end to
end (see above).
`support-gptq-quantized-huggingface-ingestion` and
`support-awq-and-bitsandbytes-quantized-huggingface-ingestion` then gave
`loaders/huggingface` real GPTQ, AWQ, and BitsAndBytes 4-bit
dequantization -- Hugging Face/Safetensors-shaped schemes entirely
unrelated to GGUF's block format -- each independently verified against
real bytes from a real public checkpoint (`Qwen2.5-0.5B-Instruct-GPTQ-
Int4`, `-AWQ`, and Unsloth's `-bnb-4bit`) compared element-by-element
against the same weight's own unquantized counterpart (dequantization
correctness and ingestion-layer wiring for all three, not yet a full
downloaded-checkpoint generation proof for any of them). The original
charter's "quantization support" item is now closed in full: GGUF,
GPTQ, AWQ, and BitsAndBytes are all real. Native CUDA `F16`/`BF16`
compute has
also progressed through three phases: `add-native-cuda-half-precision-
compute` landed the conversion primitives,
`enable-native-cuda-half-precision-elementwise-compute` landed a real,
hardware-verified on-device `F16`/`bfloat16` `add`/`mul` kernel pair, and
`wire-cuda-half-precision-into-kernel-registry-dispatch` made that pair
selectable and dispatchable through the real Kernel Registry contract --
but this remains a narrow slice, not the charter's full "native CUDA
F16/BF16 compute" item: `matmul`/`rmsnorm`/`rope`/`attention` still
compute in `F32` only, a half-precision resource does not stay
device-resident between separate Kernel invocations the way `f32`
resources do, and no production graph requests half-precision compute for
any real generation step. `add-real-llama-model-component` closed one
more: `components/llama` -- an empty template since early in this
repository's history -- now implements the real
`model-component-graph-contract`, with graph-building logic structurally
identical to `components/qwen`'s own (Llama and Qwen2 are both real
instances of the same pre-norm/RoPE/grouped-query-attention/SwiGLU
decoder block). Verified against the real Qwen Component: for the same
`architecture-config` the two independently-compiled binaries produce
byte-identical graphs, and the same Llama binary produces a genuinely
different graph for a bias-bearing config, driven entirely by
`model-config`. Real end-to-end Llama checkpoint ingestion (a real
downloaded checkpoint actually generating text) is not yet proven --
`loaders/huggingface` should already accept a Llama-shaped bundle
unmodified, but that has not been verified against a real one.
`support-gptq-quantized-huggingface-ingestion` and
`support-awq-and-bitsandbytes-quantized-huggingface-ingestion` closed the
quantization item in full (see above).
`add-rocm-metal-provider-skeletons-and-real-wgpu-provider` closed the
additional-Providers item as far as this repository's own hardware allows:
this repository's tooling has exactly one real GPU (an NVIDIA laptop GPU)
and no Apple Silicon, AMD, NPU, or TPU hardware anywhere, so "verify on real
hardware" the way `providers/cpu`/`providers/cuda` were could not be
followed literally for Metal or ROCm. `providers/wgpu` is real and
hardware-verified (device discovery plus one compute Kernel, on this
repository's real GPU via the real Vulkan backend); `providers/rocm` is a
real device-discovery skeleton, gracefully unavailable everywhere this
repository can test; `providers/metal` is an honest, unconditionally-
unavailable placeholder, kept alive as real future work for the
`simdgroup_matrix`/AMX/MPS-reliant compute-bound (prefill) kernels `wgpu`
structurally cannot reach on Apple Silicon, with a call for contributors on
real hardware. `add-npu-and-tpu-provider-skeletons` closed the remaining
two additional-Providers items the same honest way: `providers/openvino` is a
real device-discovery skeleton via Intel's oneAPI Level Zero API
(`ZE_INIT_FLAG_VPU_ONLY` scopes discovery to NPU/VPU-class devices
specifically), and `providers/tpu` is a real device-discovery skeleton via
Google Coral's `libedgetpu` API, targeting the real local Edge TPU
accelerator rather than Google Cloud TPU (a cloud service with no local
device to discover) -- both gracefully unavailable everywhere this
repository's tooling can verify, with every FFI declaration transcribed
directly from each API's real, public header rather than guessed.
`add-multi-device-cpu-cuda-execution-proof` closed the multi-device
execution item as far as this repository's own hardware allows: a real,
hardware-verified foundational proof (`integration-tests/multi-device-
cpu-cuda`) that a single Runtime can register two heterogeneous real
Providers (Reference CPU and CUDA) simultaneously and dispatch one
logical computation across both real Devices, with explicit host-staged
cross-Device movement between stages, verified both in regular CI
(gracefully skipping without a GPU) and on the real self-hosted GPU
runner. It also found and documented a real Kernel Registry behavior no
single-Provider test could have surfaced: candidate selection ranks
every compatible candidate across every registered Provider by cost --
it does not filter by the requesting Provider, so a caller wanting a
specific Provider must select it explicitly. `magnetar-runtime`'s
existing `multi_device_placement` data-model types were tied to a real
execution's own data for the first time, though full production
`ModelInstance`-level placement across more than one real GPU remains
unimplemented -- `ModelInstancePlacement` still structurally binds one
Provider/Device per instance.

`add-real-second-gpu-cuda-provider` corrected that "only one real GPU"
premise for CI specifically: the user identified that `arc-gpu-magnetar`'s
CI node genuinely has two real GPUs, and the reason they were not both
visible turned out to be a real, isolated infrastructure gap -- its
per-job Kubernetes pod resource request (`nvidia.com/gpu`, in the separate
`talos` cluster-config repository, outside this repository's own git
history) asked for only 1, while sibling job hooks on the same cluster
already asked for 2. Raised and applied directly to the live cluster,
re-verified via a real `gpu-runner-smoke.yml` dispatch showing both GPUs
in `nvidia-smi`'s own output. `providers/cuda` gained
`CudaProvider::for_device(ordinal, provider_name)`, binding to a specific
real GPU ordinal under a distinct Provider name -- required because
`Runtime`'s `ProviderLoader` rejects a second `register_provider` call
under an already-registered name outright, so two `CudaProvider`s bound
to two different real GPUs could not coexist in one Runtime before this;
`new()` remains exactly `for_device(0, CUDA_PROVIDER_NAME)`, verified
unchanged. `integration-tests/multi-device-cpu-cuda` gained a real
two-GPU test genuinely executing a chained computation across two
physically distinct real GPUs (verified on `arc-gpu-magnetar`, gracefully
skipping on this repository's own single-GPU development workstation and
most other hosts).

`add-real-peer-to-peer-gpu-movement` closed the peer-access gap the same
way: `providers/cuda` gained a real `peer` module wrapping the real
`cuDeviceCanAccessPeer`/`cuCtxEnablePeerAccess` driver entry points
directly (`cudarc` itself has no safe wrapper for either), and
`CudaExecutor::copy_tensor_from_peer_admitted`, a real cross-GPU
device-to-device copy (`cuMemcpyPeerAsync`) that never touches host
memory -- structurally distinct from every other cross-Device movement in
this repository, which all explicitly stage through the host. Verified
genuinely executing (not skipped) on the real two-GPU CI node: the real
peer-capability query returned true, real peer access was enabled, and
the real cross-GPU copy produced a byte-identical result.

`add-real-per-device-memory-feasibility-ranking` drove
`magnetar-runtime`'s existing `PlacementCandidate`/`select_lowest_cost_
eligible` eligibility-and-ranking logic (real since before this session,
but only ever exercised by its own synthetic unit-test fixtures) with a
real GPU's real, full memory capacity for the first time, verified
genuinely on the CI node's real hardware -- also proving eligibility is
checked before cost ranking, using real candidate data.

`add-real-device-loss-degraded-replan-state-machine` closed the fourth
and last of these follow-up items: a real, two-real-GPU-derived
`MultiDevicePlacementPlan` is transitioned to `Invalidated` and the real,
unmodified state machine is confirmed to refuse reverting it back to
`Ready` in place, verified genuinely on the CI node. Honestly, explicitly
**not** a hardware-failure-injection test -- this repository's tooling has
no safe way to force a real GPU to disappear on shared CI infrastructure,
so the "loss" event itself is a real, caller-driven transition, not a
hardware-detected one; what is real is the Plan's own Device-derived data
and the state-machine code itself.

`add-real-multi-device-model-instance-placement` then closed the one
item every prior sub-chantier above had deliberately deferred: real
production `ModelInstance`-level placement across more than one real
GPU. `ModelInstancePlacement` itself remains structurally single-Device
per instance, untouched -- the "safe" design chosen over invasively
generalizing `ctx.provider` at 30+ dispatch call sites is two separate,
ordinary `ModelInstance`s, each bound to its own real Provider/Device
and materializing only its own real decoder-layer range's weights, with
the boundary hidden-state tensor moved between them via an explicit
Host round trip (later replaced -- see below -- by a real zero-Host-
round-trip peer-to-peer copy). `model-component-graph.wit` gained `1.3.0`'s
`build-prefill-graph-segment`/`build-decode-graph-segment` (purely
additive) so the real Qwen Component can build a graph for one layer
range instead of always the whole stack. Verified in three real,
increasingly deep steps, each building on the last: bit-for-bit
identical to the full graph on Reference CPU against a synthetic
fixture; on two real, physically distinct GPUs for a real prefill;
and, finally, on two real GPUs running a real multi-step greedy
generation loop against the real, public Qwen2.5-0.5B-Instruct
checkpoint (`tests_real_checkpoint_smoke.rs`'s own checkpoint),
producing exactly the same generated token ids as the real full,
unsegmented graph dispatched on one real GPU alone. Along the way, real
hardware testing caught and fixed two real bugs: a Component-side tied-
embeddings alias failure for a segment reaching the lm-head without
owning the embedding lookup, and a `magnetar-runtime` per-layer KV-state
bug (a `Vec`'s position silently stopped meaning "real layer number"
the moment a graph could touch an arbitrary layer range, not just
`0..N`) -- both fixed before any real-hardware dispatch was attempted
against them. The explicit Host round trip for the boundary tensor has
since been replaced with the already-proven zero-Host-round-trip
`CudaExecutor::copy_tensor_from_peer_admitted` primitive: a new
`QwenSegmentBoundaryInput::Resident` path lets a segment's
`input.hidden_states_in` edge be satisfied by a real Device-resident
peer copy instead of a Host-staged write, with the pre-existing
Host-staged path (`QwenSegmentBoundaryInput::Host`) kept unchanged
for every other caller. Verified on two real, physically distinct
GPUs -- genuine peer-to-peer, no skip -- producing logits identical
to the unsegmented full-graph reference.

Memory-feasibility ranking against a *genuinely heterogeneous* real
budget (the two real GPUs available are identical, so the infeasibility
case uses one deliberately, honestly constrained artificial budget
instead) and real hardware-failure-injection for Device loss (no safe
mechanism exists) remain unverified -- both are permanent limitations of
this repository's current hardware/tooling, not open chantiers. Mistral/
Gemma Model Components remain future work.

**Tachyon integration audit** (`docs/audits/audit-magnetar-integration-
tachyon-2026-09-13.md`, a separate review from the scope-charter
reconciliation above, of the `inference-components` crate a
`codex/tachyon-component-boundary` branch introduced): found that crate's
generically-named `LoadedInferenceComponent` facade was Qwen/HuggingFace-
specific in behavior despite its generic name (MAG-01), that the
Component WASM artifact it received was registered but never the real
execution authority for generation (MAG-02), and that Component trust was
conflated with Model Artifact trust (MAG-03). MAG-04 (the branch had
diverged from `main`) closed via reconciliation (merge commit `3f101ae`).
`wire-generic-inference-component-runtime` then landed a real, digest-
keyed Component registry in `magnetar-runtime`
(`register_inference_component_artifact`), and
`wire-inference-component-to-generic-registry` wired
`inference-components` to it: `ArtifactTrustPolicy` now separates
Component trust from Model Artifact trust for real (closing MAG-03), and
a caller-registered Component genuinely drives generation end to end via
`ProductionQwenLoadedModel::load_with_component` (closing MAG-02),
verified by a test asserting identical generated tokens between the new
path and the pre-existing hardcoded-singleton path.
`enable-pluggable-model-ingestion-in-inference-components` then closed
MAG-01: `inference-components` selects between `GgufIngestor` and
`HuggingFaceIngestor` (both already implementing the same format-neutral
`ProductionModelArtifactIngestor` contract) by inspecting the bundle it
was given, instead of hardcoding Hugging Face as the only reachable
format -- chat-template rendering needed no format-specific code at all,
since `loaders/gguf`'s own chat-template loader already returns raw text
for the same generic formatter Hugging Face's path already used.
`document-inference-component-concurrency-model` then closed MAG-06:
investigating first (rather than picking a policy from scratch) found
`ProductionQwenLoadedModel::generate`/`generate_streaming` already take
`&mut self`, so one generation in flight per resident instance was
already compiler-enforced, not an open design question -- this change
states that explicitly at `LoadedInferenceComponent`'s own API surface,
changing zero non-comment lines.
`add-second-component-fixture-for-registry-multiplicity-proof` then
closed MAG-07: a second real Component (`synthetic-minimal.component.wasm`,
built through the same real toolchain as the production Qwen Component
but with a deliberately degenerate, decoder-layer-free graph) is
registered alongside the real Qwen Component in the same test, proving
the registry serves two structurally distinct Components at once --
different graphs, neither disturbing the other -- rather than merely
accepting a caller-supplied digest that always resolves back to one
hardcoded singleton. MAG-05 (CI on the consumed commit) is structurally
already satisfied -- every commit pushed to `main`, including this one,
runs the full Quality CI matrix, verified green before and after every
chantier in this list -- what remains outside this repository's scope is
Tachyon actually consuming a post-reconciliation `main` commit, which is
an action on Tachyon's side, not a further Magnetar fix. The Tachyon
audit's full scope (MAG-01 through MAG-07) is closed.
`add-inference-components-integration-test-and-ci-coverage` then closed
the one remaining note left on record: a real, completely-specified
Hugging Face-shaped bundle now drives `LoadedInferenceComponent::load`
through a real generation end to end, proving this crate's own
orchestration (format selection, tokenizer construction, Component
registration, trust evaluation, `load_with_component` wiring) rather than
only the `magnetar-runtime` layer underneath it. Writing that test
surfaced a separate, more serious finding: `inference-components` is its
own `[workspace]` (like `magnetar-cli`, moved out of the root workspace
for the same submodule-dependency reason) but, unlike `magnetar-cli`, was
wired into no CI job at all -- the crate the audit reviewed most closely
had never been built or tested in CI. Fixed by adding it to
`submodule-integration`, with the same format/clippy steps `magnetar-cli`
already has, verified green on the real Linux runner. Outstanding, noted
for the record: a GGUF-shaped equivalent of this end-to-end test inside
`inference-components` itself (format selection within that crate remains
covered separately by `loaders/gguf`'s own tests and the `magnetar-runtime`
singleton/named-component tests).

**Tachyon integration audit, round 2**
(`docs/audits/audit-magnetar-integration-tachyon-2026-09-22.md`, GO on the
SHA Tachyon consumes, one P1 noted -- MAG-INT-01, convergence with `main`):
found the previous round's closures held (no new architectural P0/P1 on the
consumed SHA, Quality CI fully green), and flagged that the crate's own
format selection (astorise/Magnetar#75, above) was still filesystem-
structure-based (checking for `model.gguf`'s presence) rather than
declared, and that a Model Component had no way to state which bundle
format(s) it actually supports. `#90` closed this: a production bundle now
declares its own on-disk format explicitly, via a
`magnetar-artifact-format.yaml` sidecar at the bundle root (symmetric to a
Component's own `.magnetar-component.yaml`); a Component manifest gains a
`compatibility.artifact_formats` list (identical semantics to
`architecture_families` above, including the version-bump and
explicit-empty-list-is-rejected rules); and
`ProductionLoadedModel::load_with_component` rejects a Component/Artifact
format mismatch the same way it already rejects a family mismatch. The old
filesystem heuristic survives only as an explicit,
separately-invoked legacy-migration helper -- never an automatic runtime
fallback. `#91` closed a coverage-ratchet regression `#90` introduced (the
new sidecar-reading function was exercised only through
`inference-components`, outside the root-workspace coverage ratchet's own
scope). See `docs/artifact-format-declaration.md` for the integrator-facing
recipe and minimal examples this audit round asked for.

**Tachyon integration audit, round 3**
(`docs/audits/audit-magnetar-integration-tachyon-2026-09-23.md`,
functional GO on the SHA Tachyon consumes, minor architectural cleanup
noted -- MAG-01/MAG-02): found every prior round's closures held (no new
architectural P0/P1, Quality fully green on both the consumed SHA and
`main`), and flagged that `register_inference_component_artifact` --
the generic, digest-keyed Component registry every caller registers
through, Qwen or otherwise -- still called a helper literally named
`qwen_component_runtime_limits`, even though its values (memory/
deadline/concurrency/fuel budget) depend on nothing Qwen-specific and a
real Llama Component runs under the exact same limits with no
per-family branch (MAG-01). It also found that
`tools/check_generic_facade_family_isolation.py`'s guard, which already
covers `ProductionLoadedModel`, `production_model_fixture`,
`build_first_native_graphs_from_named_component`, and
`LoadedInferenceComponent::load`, had no visibility into
`register_inference_component_artifact`'s own body at all -- exactly
why the misleadingly-named helper could sit there without ever failing
the check (MAG-02). Both closed together: the helper is renamed to
`inference_component_runtime_limits` (reused unchanged by both the
hardcoded-singleton Qwen path and the generic registry), and the guard
now scans `register_inference_component_artifact`'s body too.

**Tachyon integration audit, closure**
(`docs/audits/audit-magnetar-integration-tachyon-2026-09-23-closure.md`,
GO on the Magnetar side): audited exactly the commit Tachyon vendors
(`9db481d`, the merge of round 3's MAG-01/MAG-02 fix and the round 2
convergence docs, `#95`/`#96`) and found every prior finding across all
three audit rounds closed, no pin divergence between Magnetar `main` and
Tachyon's vendored copy, and Quality fully green on the audited SHA. No
new Magnetar-side finding. The integration's only remaining open items are
on Tachyon's own side (Provider-detail exposure and internal
`generate`/`prompt` vocabulary in its own surface) -- outside this
repository's scope.

**Magnetar security/governance/production audit**
(`docs/audits/audit-magnetar-2026-09-24-revision-publication.md`, GO on
architecture and code quality, conditional GO on production/governance --
a broader-scope audit with its own MAG-01 through MAG-06 IDs, distinct
from the earlier architecture-focused rounds' identically-numbered
findings above): found no new architectural P0/P1, and flagged this
round's MAG-04 -- `inference-components` still publicly exported
`ComponentProviderAdvertisement`/`ProviderDeviceClass`/
`LoadedInferenceComponent::provider()`, a Provider/Device identity mirror
Tachyon deliberately stopped consuming (its own
`validate_ai_component_boundary.sh` guard forbids reintroducing it) and no
other caller in this repository or Tachyon-Mesh ever referenced. Closed by
making both types and the accessor crate-private -- the field itself stays
for this crate's own `Debug` output, nothing behavioral changed. This
round's MAG-01 (protect `main`), MAG-02 (implement the designed-but-
unimplemented Ed25519 Component/Model Artifact signatures), and MAG-06
(the newly decided official publication chain -- `magnetar-runtime` on
crates.io, release artifacts/SBOM/provenance via GitHub Releases,
Components/Kernel Exchange Bundles via OCI/GHCR) remain open by explicit
choice: each is a real repository-governance or multi-week release-
engineering initiative, not a same-session code fix, and needs its own
scoping before work starts.

**MAG-06 follow-up (`openspec/changes/implement-release-publication-automation/`)**:
proposed and then implemented in full, in two stages. First, the
credential-free tooling -- a new `tools/release-publish` crate computing
real `ArtifactChecksum`s, `SbomManifest`s from `cargo metadata`,
`ReleaseProvenance` from this checkout's own git/rustc/content state, and
local OCI Image Manifest/Layout construction for Component Artifacts and
Kernel Exchange Bundles, all network- and credential-free. Second,
`.github/workflows/release-publication.yml` and
`.github/workflows/component-artifact-distribution.yml`, wiring that
tooling into a real pipeline: a `dry-run-publish` job that stays green
with zero secrets configured; `gate-evaluation`, which reads the tagged
commit's own real check-run conclusions from the GitHub Checks API and
evaluates `release_may_publish_stable`/`evaluate_release_security_blocking`
for real; `github-release`, creating a real GitHub Release with checksums/
SBOM/provenance; a credential-gated `cargo publish` real-publish path that
asserts `CARGO_REGISTRY_TOKEN` is configured and fails closed with an
explicit error otherwise; and a GHCR push (via `oras`) that authenticates
with the workflow's own `GITHUB_TOKEN` under `permissions: packages: write`
instead of a separately provisioned secret. Neither real-publish path ever
runs except on an explicit manual `workflow_dispatch`. `gate-evaluation`
today correctly fails with `ReleaseGateMissing` for `CliBoundaryTests` --
no CI job runs `magnetar-cli`'s own tests yet, since it is deliberately
outside the root workspace -- which is the required fail-closed behavior
making a real, previously-invisible release-readiness gap visible, not a
defect (see `docs/release-publication.md`). Remaining before a human can
cut a real release: configure `CARGO_REGISTRY_TOKEN` as a secret on a
`release` GitHub Environment, add a CI job for `magnetar-cli`'s own tests
so `CliBoundaryTests` can pass, and trigger each workflow manually once to
confirm it end to end. MAG-02 (cryptographic signatures) remains explicitly
out of scope, deferred as its own follow-on chantier; digest pinning is
this pipeline's trust mechanism until it lands.

## Terminology

`Backend`, `Plugin`, and `Host` are not primary Magnetar architectural concepts.
Use Provider for trusted native implementations and Component for portable WASM
extensions. Historical OpenSpec archives may retain older terminology, but
current specifications and architecture documents take precedence.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-targets
```

The Rust toolchain is pinned in `rust-toolchain.toml` and installed
automatically by rustup. The full set of quality gates, including dependency
and coverage checks, is documented in [docs/quality.md](docs/quality.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change, and
[SECURITY.md](SECURITY.md) for the threat model and known gaps.

APIs are unstable until the first stable release.

## License

MIT. See [LICENSE](LICENSE).
