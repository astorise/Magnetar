# Audit of merged PRs #432–#454 against their OpenSpec changes

Date: 2026-12-22. Scope: the 21 PRs merged on `main` after astorise/Magnetar#433, excluding #433 and the Renovate PR #435.

## How this audit was made, and its limits

- **Read-only.** Four reviewers each read the merge diffs (`git diff <merge>^1 <merge>`), the tests and the OpenSpec change files, and checked cited line numbers with grep against `origin/main`.
- **Nothing was executed.** No `cargo` command, no `openspec validate`, no mutation campaign was re-run. Every statement of the form "N tests pass" or "N mutants killed" in a PR description is **not verified** here.
- **Rechecked by hand** (grep on `origin/main`): finding 2 (#446 consumer), finding 4 (Q8_0 doc comment in #438), the stated disposition of finding 1 (#439 test name and comment) and the absence of `MAGNETAR_QWEN_120_COMPONENT` in `.github` (finding 3). Everything else is a reviewer's reading and may be wrong.
- **Not accessible:** the `Magnetar-component-Kev` repository (HTTP 403), so the claim in #437 about its dependencies is unchecked.
- **Standard applied:** a task may be ticked `- [x]` only if code and a test that would fail if the behaviour broke prove it, as the spec's SHALL/scenario wording states it. A tick that is literally true but leaves the spec's behaviour unreachable counts as PARTIAL.

You are invited to disagree. For each finding, the "Question for the author" says what evidence would settle it.

## Summary

| PR | Change / task | Verdict |
| --- | --- | --- |
| #432 | qualify real checkpoints (Gemma 4 E2B, DeepSeek V2-Lite) | PARTIAL |
| #434 | `serve-expert-popularity-from-components` 3.2 ticked | PARTIAL |
| #436 | `build-expert-rankings-from-routing-traces` proposal, 5.1 | OK |
| #437 | `define-kernel-artifact-sources` 3.5 | OK (one claim unchecked) |
| #438 | `execute-direct-quantized-weights` 2.3 note | OK (stale doc comment) |
| #439 | `define-kernel-artifact-sources` 3.1 ticked | PARTIAL |
| #440 | `execute-native-half-precision` 2.3 left open | OK |
| #441 | six stale-note corrections | OK |
| #442 | `quantize-kv-history` 1.2 ticked | PARTIAL |
| #443 | `select-kernels-from-measured-context` 4.1 left open | PARTIAL (unreachable feature) |
| #444 | `enforce-precompiled-output-constraints` dedupe | OK |
| #445 | `prepare-compiled-graph-artifacts` 4.4 | OK |
| #446 | `define-kernel-artifact-sources` 2.2 ticked | PARTIAL |
| #447 | `multiplex-models-and-lora-adapters` scope re-check | OK |
| #448 | `verify-speculative-and-mtp-generation` 2.5 note | OK (indirect evidence) |
| #449 | `publish-accelerator-packages` 1.1/1.2 left open | OK (honest partial slice) |
| #450 | `serve-continuous-batches-with-qos` 4.1 left open | OK |
| #451 | E10 EBNF wiring | OK |
| #452 | `kernel-evidence-format` | OK for the format slice |
| #453 | E10 reconciliation 1.1 | OK |
| #454 | E10 2.2/2.3 ticked | OK with caveats |

## Findings that affect a tick

### 1. #439 — `define-kernel-artifact-sources` 3.1: a test pins behaviour the spec forbids

- **Evidence:** `magnetar-kernel/src/kernel_artifact_manifest/tests.rs:873`, `kernel_exchange_archive_corrupt_tar_truncated_mid_entry_leaves_partial_extraction`, asserts that a truncated archive leaves the cut blob on disk with half its bytes (comment: "PARTIAL extraction left on disk"). Spec `kernel-artifact-source`: on cancellation "its staged bytes are discarded"; on a quota failure "nothing is staged".
- **Mitigation, in the author's favour:** bundle validation rejects the truncated blob against the manifest's size and digest, so the state is not silent.
- **Why it matters:** the tick rests on a test that locks in the opposite of the spec's discard semantics.
- **Question for the author:** is extraction at `extract_kernel_exchange_archive` outside the "ingestion transaction" the spec describes? If yes, say where the transaction starts and add the scenario there; if no, extraction should clean up on error and the test should assert absence.

### 2. #446 — `define-kernel-artifact-sources` 2.2: the permission policy has no consumer

- **Evidence:** `load_kernel_execution_policy` (`magnetar-runtime/src/kernel_execution_config.rs:67`) is called only by its own tests. `RuntimeConfig.kernel_execution` (`runtime.rs:132`) is a Rust field that defaults to empty; no file or environment source exists. The change's own note says the policy "has no consumer path either". Spec `kernel-execution-trust` requires a deployment-granted permission before preparation.
- **Minor:** `grant()` stores values untrimmed while only the emptiness check trims, so `" cuda"` is accepted and never matches.
- **Question for the author:** the tick is literal ("loaded from deployment configuration"). Is "loaded" meant as "a loader exists"? If so, re-word 2.2 to say so and keep the enforcement as a separate open task, so the box cannot be read as "denied by default is enforced".

### 3. #434 — `serve-expert-popularity-from-components` 3.2: the end-to-end test is vacuous in CI

- **Evidence:** the cited test `the_runtime_requests_and_validates_the_qwen_components_ranking` returns early when `MAGNETAR_QWEN_120_COMPONENT` is unset. No workflow under `.github` sets it (grep found no match). The PR text says CI runs it.
- **Reviewer note:** the reviewer cited `component_graphs/tests.rs:1337`, which does not exist on `origin/main` under that path when checked; locate the file by test name.
- **Wiring itself:** `production.rs:1988-1998` and `expert_ranking.rs` (`validate_expert_ranking`, 12 tests) were judged real.
- **Question for the author:** show the CI run that executed this test with the variable set, or move the tick's evidence to "local run only" and add the variable (and the component) to a workflow.

### 4. #432 — real-checkpoint qualification: tolerance set from the measurement

- **Evidence:** `cross_format_profile()` in `integration-tests/production-loading/src/tests_deepseek_v2_real_checkpoint.rs` uses `max_abs_logit_difference: 0.5`, just above the measured 3.806e-1 and about ten times the f32 profile (5e-2). `qualify-real-checkpoint-performance/design.md` says token identity alone is insufficient and requires downstream-quality and lifecycle checks. The real-checkpoint tests are `#[ignore]`, run only through manual `workflow_dispatch`.
- **In the author's favour:** `tiny-multigroup` is not ignored and asserts at 1e-3; `compare_logit_references_across_formats` has a real unit test.
- **Question for the author:** where does the 0.5 come from other than the measurement? Owner decisions A3–A6 fix thresholds; is 0.5 one of them, or an unrecorded loosening?

### 5. #442 — `quantize-kv-history` 1.2: the allocated size is not measured

- **Evidence:** `kv_pool/tests.rs` `a_compact_store_is_admitted_at_its_providers_reported_stored_size` proves admission uses the reported size, but the reported size comes from the same formula the Runtime uses (conceded in the PR), so a Provider whose layout diverges would pass.
- **Not verified:** the PR's statement of 12 pre-existing `magnetar-runtime` test failures on `main`.
- **Question for the author:** can the test read the real allocation from the Provider store? If not, say "reported size" in the task instead of "allocated".

## Findings about unreachable features (tasks correctly left open)

- **#443** (`select-kernels-from-measured-context` 4.1): `TuningPolicy::disabled_optimizations` is never filled from an environment variable or configuration, so an operator cannot trigger the targeted disable the note calls "operator-facing". The `production.rs` load validation and `set_graph_fusion` path are wasmtime-gated and untested.
- **#449** (`publish-accelerator-packages` 1.1/1.2): `write_oci_layout_no_overwrite` and `build_evidence_referrer_manifest` have no production caller; plain `write_oci_layout` still overwrites.
- **#450** (`serve-continuous-batches-with-qos` 4.1): injected FLOP/TTFT figures are fixtures and the default path does not route. Correctly left open.

## Findings about wording and evidence strength

- **#438:** the doc comment of `packed_weight_from_raw_bytes` (`magnetar-runtime/src/model_loading.rs:1427`) lists `Q8_0` among dtypes with no packed form, while `packed_weight_format` maps `Q8` to `PackedWeightFormat::Q8_0` and the new test depends on it. The test drives the loader directly, not `stream_stage_tensor`.
- **#454:** tests named `qwen_fixture_*_refused_before_decoding` overclaim: nothing dynamic proves no prefill ran; the "no decode-loop compilation" leg is code inspection (`inference_api.rs:1656-1660`), as the task text admits. The integer-object schema test validates only when the output ends on EOS.
- **#451:** `tasks.md` cites `tests/output_grammar_tests.rs`; the file is `magnetar-runtime/src/tests/output_grammar_tests.rs`.
- **#448:** the cancellation test shows later requests produce the loop's tokens; it does not inspect KV state, so "KV unchanged" is indirect.
- **#437:** the claim that pinned `components/kev` declares no `magnetar-kernel` dependency could not be checked.

## E10 (`enforce-precompiled-output-constraints`), asked specifically

- **2.2:** proven on the Qwen fixture (exact output for regex, boolean, EBNF; seeded random-walk tests with an independent oracle at `output_constraints/tests.rs:635-720`).
- **2.3:** proven for the structured error and absence of fallback (left recursion, source-byte budget, 66-rule budget, no-valid-token); the "without decode-loop compilation" leg rests on inspection.
- **2.1:** still missing the qualified Device (GPU) masking clause, which has no device evidence and an unresolved "when useful" wording; the 2.1 bullet is also stale (it still says the EBNF wiring is open although #451 delivered it).

## Requested response

For each finding 1–5: accept, or give the evidence (CI run, test name, spec clause) showing the tick is justified. Where accepted, either un-tick and re-word, or add the missing test or wiring. Nothing in this audit has been changed in the repository.
