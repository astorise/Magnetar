# Owner decisions (December 2026)

The owner delegated the open OpenSpec decisions to the engineering assistant, with one
goal: the most performant inference possible on constrained infrastructure, inside a
modular architecture. This file records each decision with its reason. It is the
authority for the open questions in `openspec/changes/*/design.md` until a later decision
replaces it. Decisions are reversible unless marked otherwise: a change of mind is a new
entry here, not an edit of history.

Decision IDs (A1, B1, ...) match the extraction of open questions made from the
`design.md` and `tasks.md` files.

## Principles that settle ties

1. **Throughput under a memory budget first.** Capacity (KV bytes per token, resident
   weights) and decode bandwidth decide a default before peak benchmark speed does.
2. **Quality is a hard gate, not a trade.** A default must not change greedy output on the
   qualification set. Anything that does is opt-in and labelled.
3. **Modularity.** The Runtime owns policy, budgets and trust. Providers, Components and
   Loaders own mechanism. No decision couples the Runtime Core to another repository.
4. **Fail closed.** An unsupported or unverified target is `skipped` or refused, never
   `passed`.
5. **Measured, not assumed.** A number that no run has produced is a criterion to
   qualify, not a result.

## A. Hardware profile, access and thresholds

**A1 Initial supported profile.** Two profiles, in this order:

1. Reference CPU, f32: the conformance baseline. It never gets removed or slowed.
2. One consumer CUDA GPU (the 12 GB class of the `arc-gpu-magnetar` runner) with the
   Qwen component, dense and Qwen1.5-MoE checkpoints, bf16 weights, KV in f32, bf16 or
   q8_0.

Every other backend (ROCm, Metal, WGPU, OpenVINO, QNN, TPU) stays `skipped` until its own
repository qualifies against the same suites. *Why:* one profile that can really be
measured beats five that cannot.

**A2 Access and authorizations.** The CI GPU runner is the only qualification hardware.
Checkpoints are limited to those whose licence allows publishing derived measurements.
Upstream gates (A02/D06 style) are recorded as dependencies in the change, and their
absence leaves the dependent task open instead of weakening it.

**A3 Quality, performance and resource thresholds.**

| Gate | Default rule |
| --- | --- |
| Default format or kernel | Greedy tokens identical on the whole qualification set (128 new tokens, every prompt), and pinned-perplexity delta at most 0.5 % relative |
| Opt-in format | Perplexity delta at most 2 % relative, documented as a quality cost |
| Speed regression | Promotion blocked on more than 5 % TPOT or TTFT regression at p50 and p95 against the baseline |
| Speed gain | A candidate is promoted only when it gains at least 10 % on the targeted metric, as in the lot 2 bands |
| Memory | A model plus KV plus workspace may take at most 90 % of the free device memory at load; the other 10 % stays reserved |
| Runs | 5 hot runs; 1, 4, 16 and 32 sessions; 512, 4096 and 16384 tokens, inside each model's limits |

Token identity alone never qualifies a numeric change; logits are compared per dtype too.

**A4 KV promotion thresholds.** The A3 rule for a default format, applied per Provider
and per profile, plus: maximum and mean logit error against f32, greedy agreement over
128 tokens, VRAM per token, and the maximum context that fits.

**A5 Numeric quality measure.** Pinned perplexity on a fixed, licence-safe text slice is
the gate. Task and conformance datasets are reported next to it and do not gate. *Why:* a
single scalar with a fixed corpus is reproducible on every runner and cannot be argued
away.

**A6 Deployment tolerance.** Keep the 10 % and 5 % promotion bands. The guarded-metric
tolerance is 2 % by default and the minimum run count is 5; both are policy parameters a
deployment may tighten, never loosen below these values.

### A4 detail: logit limits per KV format (qualification thresholds)

**Status: thresholds to confirm on a real checkpoint, not results.** The numbers below are
measured by the qualification bench (`magnetar-runtime/src/first_native_runtime/kv_qualification.rs`)
on the synthetic Qwen fixture, not on a real checkpoint. They are the limits the logit gate
compares against. Confirming them is task 4.1 of `quantize-kv-history`, and each limit is
re-derived there before any promotion.

*Setup of the measurement.* The `wide_model` fixture of the bench tests: 2 layers, 2 KV heads
of 32 values, a 32-position context, Reference CPU. Reference is the f32 history on the same
text. Two fixed texts (21 and 24 tokens, BOS included), teacher-forced, K and V in the same
precision. The reference logits reach 8.1 to 8.5 in absolute value. Each column shows the
worst of the two texts, taken per column (the largest max, the largest mean, the largest
perplexity change), so the table is conservative.

*Limit rule.* Limit = worst measured value x 2, rounded up to a round value of one or two
significant digits. The
factor 2 covers rounding differences between runs and platforms, not a codec regression.

| Precision (K = V) | Max abs logit error | Mean abs logit error | **Limit max** | **Limit mean** | Pinned-perplexity change | Greedy, 8 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| f32 (reference) | 0 | 0 | 0 | 0 | 0 | identical |
| bf16 | 0.086 | 0.0092 | **0.18** | **0.02** | 0.37 % | 8 of 8 |
| q8_0 | 0.39 | 0.035 | **0.8** | **0.07** | 1.34 % | 5 of 8 |
| q4_0 | 5.3 | 0.63 | **11** | **1.3** | 49.7 % | 2 of 8 |
| q2_0 | 12.2 | 1.69 | **25** | **3.4** | 40.9 % | 0 of 8 |
| tq4 | 4.6 | 0.76 | **10** | **1.6** | 17.3 % | 2 of 8 |
| tq3 | 8.1 | 1.07 | **17** | **2.2** | 28.1 % | 1 of 8 |

Mixed pair K `q8_0`, V `q4_0` (informational, not a separate limit): max 4.2, mean 0.37,
pinned-perplexity change 12.5 %, greedy 2 of 8. A pair is held to the looser of its two
roles' limits (`logit_limit_for_pair`), so this pair uses the `q4_0` limit. Its measured
values are inside that limit, but it is not a promoted pair.

*What the numbers say against the thresholds already written above.*

- Default tier (greedy identical on 128 tokens, perplexity change at most 0.5 %): only `bf16`
  meets the perplexity bound on this fixture (0.37 %). `q8_0` gives 1.34 %, above 0.5 % and
  inside the 2 % opt-in bound. Its greedy output differs from f32 on 3 of 8 tokens.
- **Finding against B1.** B1 states that `q8_0` keeps greedy output on the synthetic
  fixtures. On this fixture it does not (5 of 8 tokens agree). B1 stays as written until a
  checkpoint run decides it; this measurement is the reason to check it there first.
- `q4_0`, `q2_0`, `tq4` and `tq3` exceed the 2 % opt-in perplexity bound by an order of
  magnitude on this fixture. They are not candidates for any tier here. `q2_0` remains
  never a default (B1).
- `q4_0` for K is never proposed as a default (B2). Its limit is listed only so that the gate
  can report it.

*Scope of the measurement, and what is still open.*

- The fixture is synthetic, with a 32-position context. The bench refuses longer teacher-forced
  texts, so error growth with context (512 to 16,384 tokens) is not measured.
- Greedy agreement is measured over 8 tokens, not the 128 the default rule requires.
- The logit limits gate only the logit comparison. Greedy, perplexity and speed gates are
  unchanged.
- No promotion follows from these numbers. The default stays `f32`.

**Selection option (B1).** `select_kv_default` takes a `KvDefaultSelection` read from
`MAGNETAR_KV_DEFAULT_SELECTION` (`disabled` or `opt_in`). Unset means `disabled`, so the
effective default stays `f32` unless an operator opts in. No production path reads it yet;
it is consumed by the qualification bench only.

## B. Quantization and KV formats

**B1 KV default.** `f32` stays the default until a real-checkpoint campaign passes.
*Revised after the synthetic-fixture measurement above.* The promotion order is now:
**`bf16` first** (the only format that meets the default gate on the fixture, 0.37 %),
then **`q8_0` for K and V** as the capacity candidate (3.8 times the capacity of f32).
`q8_0` becomes a default only on a profile where the real-checkpoint campaign shows
identical greedy tokens on 128 tokens and a perplexity change of at most 0.5 %; until
then it is an opt-in at the 2 % bound. `q2_0` is never a default. *Why:* on constrained
memory the capacity gain is what raises batch size and context, but the fixture shows
`q8_0` does not keep greedy output, and a quality regression is worse than a smaller
batch. The original wording (`q8_0` first, `bf16` as fallback) is superseded.

**B2 K and V defaults.** Independent. K and V both start at `q8_0`. `q4_0` for V is the
first opt-in extension, because V tolerates more error than K. `q4_0` for K is never
proposed as a default.

**B3 q4_0 scheme.** Symmetric blocks, which match the GGUF block layout and keep one
codec. An asymmetric per-channel K scheme is an optional later experiment.

## C. Contracts, WIT and ABI

**C1 WIT rule.** Reuse the current WIT first. Anything new is an additive, versioned
extension with negotiation, an `Unsupported` path and a migration test, written before
implementation. Native types never cross the boundary.

**C2 Cross-node state envelope.** It stays a local Rust type of the Runtime and is not
visible in WIT until the Tachyon integration has passed its independent audit (C5).

**C3 Placement and kernel contract migration.** Replace the "plan does not gate
execution" requirement only for the qualified profile and only as an opt-in. Keep the f32
single-device baseline untouched and test both the old and the new requirement.

**C4 Kernel revocations.** One revocation mechanism: kernels share the file and format
used for Components and Models. *Why:* one verifier, one audit surface.

**C5 Tachyon.** No inter-repository Tachyon API until the independent repository audit and
an explicit owner agreement. Magnetar stays fully autonomous without it.

**C6 Compiled-graph signatures.** A segment signature includes the version of the
Runtime's fusion passes. A pass change then invalidates compiled graphs, which fails
closed instead of running a graph built for another fusion.

**C7 Kernel package discovery.** Explicit configuration, as for Model Artifacts. No
directory scanning.

**C8 Expert popularity hint.** An optional Provider capability with a no-op default, not
part of the core Provider API. A ranking is bounded to 24 576 pairs (98 304 bytes as u32).

**C9 Ranking weights.** Rank only, as Strata stores it. The file format reserves a field
for a per-pair weight.

**C10 Fused node names.** A closed list owned by the Runtime. A Provider-announced pattern
would couple Components to Providers.

## D. Security and trust

**D1 Trust model for delivered programs.** Safe by construction: every delivered program
goes through a mandatory verifier that fails closed and is fuzzed. A Component signed by
its owner is **not** trusted to deliver native CUDA C on its own. Owner-signed CUDA C is
deferred until the verifier has a track record.

**D2 Accelerator library repository.** Yes in principle, but last: lot 5 starts only after
lots 0 to 4 land. The repository itself is created by the owner, since this assistant does
not create repositories on its own.

## E. CI hardware

**E1 Peer-to-peer on the shared runner.** Stay on host-memory reductions. The firmware and
kernel-module changes it would take (Resizable BAR, patched modules, `iommu=pt`) reduce
DMA isolation on a shared runner and NVIDIA does not support them. Revisit on a dedicated
machine.

**E2 gpu-unlock on CI.** No on the shared runner. It does not give peer access and
decoding is bandwidth bound.

## F. Execution and fallback policy

**F1 Draft model stream.** The draft shares the target's Provider stream, the simplest
design. A parallel Device is a later experiment with its own memory measurement.

**F2 MTP family.** The first qualification uses the Qwen-Next family, for which a
Component repository exists.

**F3 Speculation defaults.** k = 4 and n-gram length 3 until the first campaign, with a
hard cap of k = 7. A profile may lower k, never raise it past the cap.

**F4 Decode program shape.** One program per model when the shape attributes are equal,
otherwise one per prompt length. Two executables per state-touching segment first, with no
new Device selector semantics; revisit with capture-memory and replay-time measurements.

**F5 Barrier and segment boundary.** Barrier launches stay on the CUDA Provider's roadmap
so that repository owns its mechanism. A program is cut at a Device segment boundary and
that boundary is a barrier.

**F6 Checkpoint and resume ownership.** Magnetar owns resume authority and the fencing of
the previous producer. A Tachyon adapter can request, not decide. After an uncertain
state the Runtime resumes from a verified boundary or fails explicitly. By default already
emitted output is never replayed.

**F7 Pooling experiment.** Off by default. A go decision needs a measured topology, bounded
quotas and a transfer faster than the simpler re-prefill.

**F8 Pinned host memory.** The Provider allocates, applies and reports pinning; the
Runtime owns the budget.

**F9 Policy configuration.** A typed `RuntimeConfig` field. A Component manifest may carry
a default that the field overrides.

**F10 `MAGNETAR_*` variables.** Variables that set a memory or performance budget become
policy fields. Diagnostics stay environment variables. The variable-by-variable table is
done in task 1.3 with this rule.

**F11 Expert tier quota.** The existing shared prefetch quota (D11). No new quota class.

**F12 Policy optimizer.** Its own change, outside `run-bounded-external-autotuning`, and
no language model in it.

**F13 CPU accumulation.** A fixed accumulation order by default, for determinism. A
tolerance mode is opt-in.

**F14 Cache policy.** Native to the Runtime. A Component may declare hints only, so it
never carries native code behind the cache.

**F15 Track B.** Not justified now. Track A (policy object, per-Provider host-memory quota,
bound on the sum of Devices) goes first. Track B reopens only if spikes S1 and S2 show a
portability or performance gap that Track A cannot close.

**F16 Track A.** Start it independently of the gate.

## G. Target components

**G1 Initial vision profile.** A small Qwen vision-language model, as a Qwen Component
exists. Preprocessing stays on the host and is declared separately from compute.

**G2 Expert rankings.** Magnetar builds them from its own routing traces over a fixed
prompt set, and the Component's repository owner declares the ranking representative.

**G3 Expert placement and interconnect.** No placement or duplication work until the
interconnect capacity is measured. Per-Device budgets use the 90 % rule of A3.

## H. Miscellaneous

**H1 Early prefill refusal.** Yes. Query free memory per Device and estimate the peak per
segment before the first prefill, so that a request is refused before the first layer.
This is a Magnetar-only task and it matters most on constrained memory.

**H2 Coverage index.** Not a decision. It follows the implementation gates.

## I. Decisions taken on the open questions (second pass)

**I1 `EosOutputPolicy::Exclude`.** Honour the documented default. Today the generation loop
(`run_generation_loop`, `finish_reason`) stops on an EOS token but leaves it in the generated
token list, so `Include` and `Exclude` give the same output while the default says
`Exclude`. Decision: `Exclude` removes the trailing EOS token from the returned token ids,
the text and the stream events; the EOS token is still counted as a sampled and committed step and still sets
`FinishReason::EosToken`. (Correction found at implementation: the KV row of the EOS token
itself is never written, in either policy, because it would be written by a decode step that
never runs; the loop commits one step per sampled token, EOS included, so the commit count is
returned tokens plus one, not the KV row count.) `Include` keeps today's output. The
step path (`reuse.rs`) and the loop must stay identical, so the change is made in one shared
place and covered by a test on both. It changes default output by one trailing token, so it
lands as its own change with its own test, after the current wave has merged, never mixed
with a refactor. *Why:* a client reading text does not want the end-of-sequence marker, and
a policy that is declared but ignored is a defect.

**I2 The 90 % free-memory rule (H1).** Accepted, stricter than the task wording on purpose.
On constrained infrastructure the failure to avoid is an out-of-memory in the middle of a
request, and the 10 % reserve absorbs allocator fragmentation and the activation peak that
the estimate misses. The ratio is a named constant, not a literal, so a profile can tighten
or relax it after a measurement. No code change is needed beyond keeping it a constant.

**I3 `signature_material`.** No format change. The field is a `KernelBlobDigest` (algorithm
plus value): it names the detached signature blob by content digest, it does not embed the
signature. An Ed25519 signature (64 bytes) lives in that blob and is verified by the
`kernel_execution_trust` verifier over `signed_digest`. The 32-byte worry came from reading
the field as the signature itself. Consequence: the verifier must resolve the blob by digest
and refuse when it is missing, wrong-sized or fails verification (fail closed, D1).

**I4 QoS profiles (serve-continuous-batches-with-qos 5.1).** Two profiles, expressed in
planning steps first and in wall-clock time only once measured on real hardware:
- `interactive` (default for sessions that stream): highest priority class, prefill split
  into chunks so that a decoding session emits one token per step beside a long prefill,
  and a time-to-first-token target counted in steps (`ceil(prompt / chunk)` plus queueing).
- `batch` (sessions that do not stream): lower priority class, larger chunks, may be
  deferred under memory pressure, and never starves: priority aging raises it after a
  bounded number of steps.
Both profiles share the same admission rule: a session is admitted only if its full KV fits
the budget (no partial KV is published), and an unsegmentable prompt is never prefilled in
part. Wall-clock TTFT/TPOT targets are not set here: they need a measured campaign
(task 6.4) and stay a qualification criterion, not a number. The default profile is
`interactive`, so existing behaviour does not change.

**I5 Scope of compiled decode programs (2026-12-23; replaces F4, keeps F5).** Taken by the
engineering assistant under the delegation at the top of this file; the owner has not
ratified it separately, and it is reversible like the others.
`compile-decode-programs-at-load` keeps the host replay of a request's own steps and closes
without captured segments, paired state buffers or preparation at load. Reason: the host
replay left the Runtime 2.9 to 4.1 ms of a replayed `qwen4_exp` step (nine configurations of
three runs), against 47.5 ms for a protocol step on two GPUs, so even a free capture would
gain less than the 10 % of A3, and the step is bound by the Device and the misses' transfers.
The one measured mechanism that keeps the host out of a layer (the routed decode mode) lost
3 ms on two GPUs. Reopen when a profile shows more than 10 % of a step in the Runtime's
replay or the Provider's launches that the Device does not hide. New fusion passes stay with
`qualify-fusion-and-optimized-attention`. The tasks it takes out of the change stay unticked,
marked as descoped, and so does task 1.8 of `support-qwen38-flash-next` (paired state
buffers), which nothing delivers.

**I6 Weights a loader dequantized are refused by default (2026-12-24).** Taken by the
engineering assistant under the same delegation; reversible like the others. A checkpoint
whose loader could only serve `f32` values of its quantized weights (AWQ, BitsAndBytes, GPTQ
with zero points of its own) no longer loads unless the caller sets
`ProductionLoadOptions::allow_dequantized_weights`. Reason: principle 1 (these weights take
about eight times the memory of their 4-bit codes, which a constrained machine finds out by
running out of it) and principle 4 (fail closed). It breaks callers that load such a
checkpoint today: the error names the option. The other way, a warning, was rejected: nothing
reads it. FP8 checkpoints are not covered, because their loader does not declare that it
converts them. AWQ, and GPTQ with zero points of its own, have since got a packed format
(`Q4Zp`) and load without the option; only their projections whose groups are not whole
blocks of 32 inputs still need it.

**I7 B10 exception for drawn steps.** The scenario of `keep-sampling-on-device` keeps its
exception "except for a step its candidates do not settle". Reason: a candidate set cannot
always settle a drawn step (the nucleus is not closed, or fewer than `k` columns are above
the cut), and reading the row then is what keeps the result bit-identical to the whole-row
sampler. Measured share: about 3 to 15 % of the steps of the three drawn requests in run
51589936510 (one RTX 3060, Qwen2.5-0.5B-Instruct in `f32`). Greedy requests read no row in
decode. Fallback: the whole row, bit-identical. Not covered: quality against the reference
profile for drawn steps, which is not tested; task 2.2 stays unticked until a test of it runs
on the head, or until this decision is ratified as putting drawn steps out of scope of B10.
Taken by the tech lead under the owner's delegation, 2026-12-24.

**I8 Half precision covers weights and the KV history, not activations (2026-12-24).** Taken
by the engineering assistant under the delegation at the top of this file; the owner has not
ratified it separately, and it is reversible like the others. The profile of
`execute-native-half-precision` stores dense half-precision weights in two bytes and lets the
KV history be `bf16`; activations, intermediates and sums stay `f32`, declared as such.
Reasons:
- Speed: feeding the Tensor Core matmuls `bf16` activations was measured twice on one RTX
  3060 (Qwen2.5-0.5B). It gained nothing at first (run 41918957621: 106.2 against 106.5 ms to
  the first token at 512 prompt tokens, 1020 against 1038 ms at 4,096), then 5 % and 8 % once
  the Kernels were pipelined (run 42054671809: 56.0 against 59.0 ms, 425.3 against 464.5 ms).
  A3 asks for 10 %. A decode step reads one row of activations against whole weights, so it
  has less still to gain.
- Quality: a `bf16` activation keeps about 8 significant bits. Principle 2 asks a default not
  to change greedy output; those runs gave the same tokens, on one model and three prompts,
  which does not qualify one.
- Memory: activations live for a step, so weights and KV decide what fits (principle 1).

Reopen when a profile shows activations bounding a phase, or a Device whose Kernels only take
half-precision operands.

Confirmed by the tech lead on 2026-12-28, when asked whether it holds, for the reasons above and
without new evidence. Still not ratified by the owner.

**Ratified by the owner on 2026-12-29**, as written above and without new evidence. The two
reasons to reopen it stand.

**I9 In a shared pass, one unsettled row brings all rows to the host (2026-12-31).** Taken by
the engineering assistant under the delegation at the top of this file; the owner has not
ratified it separately, and it is reversible like the others. I7 lets a drawn step that its
candidates do not settle read its own row. When several sessions share a pass, their logits are
one tensor and a Provider reads a tensor whole: the settled steps of that pass have their rows
read too. Each session still gets the token it gets alone. What it costs is time: the pass is as
slow as before its rows were selected on the Device. The share of such passes is not measured.
A read of one row by the Provider would remove it.

**I10 An activation enters a Tensor Core product as BF16 terms (2026-12-31).** Taken by the
engineering assistant under the delegation at the top of this file; the owner has not ratified it
separately, and it is reversible like the others. I8 says that activations stay `f32`, and they are
stored and summed so. The Tensor Cores multiply `bf16` values only, so a dense matmul that runs on
them cuts each activation into terms. From 64 rows it takes two, which keep 16 of its 24
significant bits: the Provider did so before I8, which does not say it. For 17 to 63 rows, which
ran on the CUDA cores before `run-short-prompts-on-tensor-cores`, it takes three, which keep all
24. So no shape keeps fewer bits than it did when I8 was ratified.
- Quality: A3 holds at 24, 40, 63, 64 and 512 tokens against the CUDA cores, on 48 texts of one
  checkpoint (`Qwen2.5-0.5B-Instruct`, run 52901036838): the same 128 greedy tokens everywhere,
  and a perplexity within 0.0001 %.
- Speed: a third term from 64 rows on would cost time that has not been measured on a whole prompt.

Reopen when a checkpoint fails A3 with two terms.

## J. Packed GGUF weights on CUDA (2026-12-25)

**J1 `f32` activations by default for packed weights on CUDA (2026-12-25).** Taken by the tech
lead under the owner's delegation, 2026-12-25. **Not yet ratified by the owner**; it is
reversible like the others and stays open until the owner ratifies it. Today the decode-step
matmuls over packed weights round their activations to int8 by default. Run 51680853135
(`openspec/changes/qualify-real-checkpoint-performance/design.md`, "Evidence: GGUF weights
read packed"; one RTX 3060; Qwen2.5 0.5B `Q8_0`, 1.5B `Q4_K_M` and 1.5B `Q5_K_M`; 48 texts of
512 tokens, 128 greedy tokens each) gives:
- Texts with the same 128 greedy tokens: 48 of 48 with `f32` activations, against 30, 26 and 20
  of 48 with int8.
- Perplexity change against the dequantized weights: 0.0000 % with `f32` activations, against
  +0.05 to +0.16 % with int8.
- Time per token: 3.41 to 12.47 ms with `f32` activations, against 3.28 to 7.38 ms with int8.

Decision: `f32` is the default for the formats that have an `f32`-activation Kernel, and int8
stays an explicit option (`MAGNETAR_CUDA_INT8_ACTIVATIONS=1`).

*Exception, once CUDA#131 is pinned:* `Q2_K`, `Q3_K`, IQ2, IQ3 and the expert arena have no
`f32`-activation Kernel and keep int8 activations, the default included. They are not measured
in run 51680853135, so this record does not qualify them. They need their own measurement,
or a separate exception to A3 with its reason, before they change.

*Why:* principle 2 (quality is a hard gate, not a trade). Int8 changes greedy output on 18 to
28 texts of 48, so it is an option, not the default; the speed it buys is kept for those who
set it.

**J2 `f32` by default is confirmed, int8 stays an option (2026-12-25).** Taken by the tech lead
under the owner's delegation: the owner did not ratify J1 and left the decision to the tech lead.
**Not ratified by the owner as a decision of their own**; it is reversible like the others and stays
open until they ratify or change it. The rule is A3's: the default gives the same greedy tokens as
the dequantized weights, and int8 activations are an explicit option.
- *More checkpoints* (run 51728366714, 64 tokens). The default gives the tokens of the
  dequantized weights on Qwen2.5-0.5B in `Q8_0`, GPTQ and AWQ. On Mistral-7B the time per token
  goes from 25.9 to 28.1 ms in `Q8_0`, from 17.2 to 24.3 ms in `Q4_K_M` and from 18.2 to 34.8 ms
  in `IQ4_XS` (the last int8 figure is from run 51557147530). `Q4_0`, `Q4Zp`, `IQ4_NL` and
  `IQ4_XS` got their `f32` Kernels after J1, so their cost was not among its figures.
- *Exception to A3*, taken under the owner's delegation: `Q2_K`, `Q3_K`, IQ2, IQ3 and the expert
  arena keep int8 activations by default. The Provider has no other Kernel that reads them
  packed, and dequantizing them takes the memory that principle 1 protects. What int8 costs them
  in quality is not measured (task 7.5 of `qualify-real-checkpoint-performance`).
  `MAGNETAR_CUDA_INT8_ACTIVATIONS=0` turns it off for them too.
- *Not covered:* the optimized CPU Provider, which has its own switch
  (`MAGNETAR_CPU_INT8_ACTIVATIONS`), still rounds by default and has not been measured against A3.

**Ratified by the owner on 2026-12-29**, with its exception to A3 and what it does not cover, as
written above and without new evidence. J2 confirms J1's rule, which is settled with it.

## K. Bounded weight streaming (2026-12-25)

**K1 Reference CPU is the first explicit asynchronous streaming profile (2026-12-25).** Taken
by the tech lead under the owner's delegation, 2026-12-25. **Not ratified by the owner**; it is
reversible like the others and stays open until the owner ratifies or changes it. Nothing in the
PR shows an owner authorization for this increment: the choice was between the Reference CPU
provider and a CUDA CI run, and Reference CPU was selected under the delegation. The opt-in path uses exact authorized payload identities and
ranges, bounded MemoryManager admissions, asynchronous prefetch and explicit Provider
write/read-back/release movement. It is a correctness and accounting baseline only: no CUDA,
performance or production-qualification claim follows. CUDA remains skipped until its own
runner CI evidence qualifies it, and the promotion gates in A2/A3 remain open.

**Ratified by the owner on 2026-12-29**, as written above and without new evidence. What it leaves
open stays open.

## What this unblocks

- Ready to implement in this repository: B1/B2 qualification harness, H1, the Track A
  policy object (F9, F16), C4 and C7 in `define-kernel-artifact-sources` and
  `serve-kernel-bundles-and-swap-generations`, C6 in `prepare-compiled-graph-artifacts`,
  F3, F4 and F8 once their changes start.
- Still waiting on a measurement or another repository: every threshold in A3 needs a
  real-checkpoint run, and the CUDA kernels of the new KV formats live in the CUDA
  Provider repository.
