## 1. Contract and operators

- [x] 1.1 Add `build-extend-graph(cached-token-count, sequence-length)` to `model-component-graph@1.21.0` (additive); validate old/new linking; export it from `components/qwen` and `components/llama`; rebuild and repin their fixtures.
- [x] 1.2 Check `attention` with `T` queries over `cached + T` keys (causal aligned to the last key) in Reference CPU, `providers/cpu` and `providers/cuda` against the reference; extend any Provider that lacks it.
- [x] 1.3 Report speculation Unsupported for instances whose Component lacks the export.

## 2. Verification and n-gram drafts (stage 1)

- [x] 2.1 Implement the verify step: extend graph over the last committed token plus `k` drafts, greedy acceptance, the target's correction, KV commit of accepted rows only.
- [x] 2.2 Implement the n-gram draft source over the request's prompt and generated tokens.
- [ ] 2.3 Add `GenerationParameters` speculation settings, the instance default, the disable control and drafted/accepted usage counts.
- [x] 2.4 Capture and replay verify steps for a small set of draft lengths; adaptive length within the bound; per-request fallback to target-only steps. (Note: adaptive length and per-request fallback now run on the production step path through `SpeculationController`; ~~capture and replay of verify steps is still open and needs a device~~ superseded 2026-12-30: they are captured and replayed, see the status section below.)
- [ ] 2.5 Tests: greedy identity with target-only generation (tiny bundle on Reference CPU, real checkpoint on CUDA); all-rejected and all-accepted steps; cancellation during verification leaves committed KV unchanged; no cross-request draft input.
- [ ] 2.6 Campaign: Qwen2.5 and Mistral 7B (`Q8_0`, `Q4_K_M`) on the RTX 3060, code and prose prompts: acceptance rate, tokens per step, TPOT with and without speculation.

## 3. Draft model (stage 2)

- [ ] 3.1 Implement the draft-model source: a second trust-verified Model Instance with tokenizer identity checked, its KV advanced or trimmed to the accepted prefix.
- [ ] 3.2 Implement stochastic acceptance (rejection sampling) once on-device sampling provides per-row distributions; until then stochastic requests stay target-only.
- [ ] 3.3 Tests: tokenizer mismatch rejected; greedy identity; a statistical test of the output distribution under stochastic sampling.
- [ ] 3.4 Campaign: Qwen2.5-0.5B drafting for a Qwen2.5 7B target (or the nearest available pair), including memory and the draft's own cost.
- [x] 3.5 Let requests that sample speculate with drafts that do not depend on their random stream: select each verified row with the request's own selector, in order, and stop at the first token that differs from its draft. Tests: the tokens of the request without speculation, under the same seed, with selection on the host and on the Device.

## 4. MTP heads (stage 3)

- [ ] 4.1 Add the additive MTP head declaration to the graph contract.
- [ ] 4.2 Read declared heads' candidates as a draft source; Unsupported for Components without heads.
- [ ] 4.3 Qualify on the first Component for a model family that ships MTP heads (DeepSeek-V3 / Qwen3-Next class), with the same identity tests and campaign.

## 5. Validation and documentation

- [ ] 5.1 cargo fmt/clippy/tests in the Runtime, affected Providers and Components; WIT validation; native and `wasm32` builds.
- [ ] 5.2 Document the controls, the exactness guarantee, the measured gains per prompt class and the limits (no prefill effect, acceptance-dependent).
- [x] 5.3 Update the roadmap coverage index (E08 for stages 1-2, F03 and E09 for stage 3) only with qualified evidence. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.27.1). Carried there, not verified in this repository.

## Implementation status (recorded verification passes, tasks 2.4 and 2.5, 2026-12-30)

Ticked: 2.4. This replaces what the sections below say of it and of 2.5.

- 2.4: passes of 1, 2, 4 and 7 drafts are captured and replayed, and a pass of another length runs as the next one up (`session_steps/recorded_pass.rs`, `verify.rs`). The adaptive length and the fallback were already there. `session_steps/tests/verify_replay_tests.rs` compares every row and every committed token, bit for bit, with a model that captures nothing. It runs on a test Provider that captures over the Reference CPU: ends of the stores and of the context, dropped pins, a revocation, other pins on the same stores, a failed capture, a recording the Provider refuses. No row was compared bit for bit on another Provider: there, only the tokens are.
- The steps without drafts read their logits back to the host, where the generation loop selects on the Device. They now select as the loop does.
- The CPU figures of the guide are those of [run 52923534998](https://github.com/astorise/Magnetar/actions/runs/52923534998), which builds `1a781eaf`, a commit of this branch, with the CPU Provider pinned here. Later commits change documents only. The counts of right drafts come from the same table, and what a pass of each length costs from `real_checkpoint_speculation_times_a_pass_of_each_length`.

- The recordings of a session's passes are bounded in number, and in memory with those of the groups of sessions (`decode-sessions-in-one-pass`, D8). `an_end_of_sequence_among_right_guesses_ends_the_answer` has the end of the answer among the guesses of a pass.

Not ticked, with reasons:
- 2.3: a Model Instance has no default.
- 2.5: its test on CUDA has not run on this code. A cancelled pass leaves the committed rows bit for bit: `a_cancelled_verify_pass_leaves_the_committed_rows_as_they_were`.
- 2.6: one model, in f32. Mistral 7B and the packed weights are not measured.
- 5.2: the guide holds the figures of one model, on a CPU.

Measured on an RTX 3060 with a CUDA Provider that this repository does not pin ([run 52790829591](https://github.com/astorise/Magnetar/actions/runs/52790829591)). The job builds the Runtime of `fad81d58`, a commit of this branch, and CUDA Provider `00ecfada`, which holds [astorise/Magnetar-provider-CUDA#157](https://github.com/astorise/Magnetar-provider-CUDA/pull/157). Since then the code here has gained the bound and the clean-up of the recordings, and it stops the captures of a Provider that never replays. `real_checkpoint_speculation_changes_no_token` found the same tokens in its 90 runs. Tokens per second, median and range of 5:

| Request | Selection | Without | Up to 4 guesses | Up to 7 guesses |
|---|---|---|---|---|
| Rewrite a Python class | greedy | 227 (226–231) | 300 (261–302) | 346 (292–351) |
| | sampled | 225 (223–227) | 246 (243–247) | 273 (273–276) |
| Turn a list into JSON | greedy | 235 (231–236) | 230 (220–233) | 228 (221–232) |
| | sampled | 235 (234–236) | 211 (210–212) | 215 (213–216) |
| Write a story | greedy | 235 (232–236) | 234 (223–234) | 231 (223–234) |
| | sampled | 231 (230–231) | 228 (227–229) | 226 (226–228) |

- `real_checkpoint_speculation_times_a_pass_of_each_length` gave there, in ms, 4.35 for a step, 9.80 for a pass with 1 draft, 10.21 with 2, 12.43 with 4 and 13.02 with 7. A CUDA Provider that does not replay these passes at a later position took 19.5 to 22.4 ([run 52785400283](https://github.com/astorise/Magnetar/actions/runs/52785400283)).

## Implementation status (drafts after three repeated tokens, 2026-12-30)

No task is ticked. The n-gram source drafts only when the last 3 tokens occurred earlier (`MIN_NGRAM_MATCH`). It drafted after a single repeated token, and most of those drafts were wrong.

- Chosen offline: `tools/draft_rule_replay.py` replays recorded answers under several rules. `answers-that-chose-the-draft-rule.jsonl` holds the 30 answers it was chosen on (`Qwen2.5-0.5B-Instruct`, 10 prompts, greedy and two seeds, up to 400 tokens), and `answers-that-check-the-draft-rule.jsonl` 30 answers to 10 other prompts, recorded after the choice. The tool finds the guessed and right counts that the Runtime reports.

  Speed relative to the same answer without guesses, up to 4 guesses, for three costs of a pass, in decode steps:

  | A pass costs | Guess after | Mean | Slowest answer | Answers slower by more than 3 % |
  |---|---|---|---|---|
  | 1.13 + 0.21 per guess | 1 to 3 tokens | 1.10 / 1.14 | 0.94 / 0.97 | 5 / 1 |
  | 1.13 + 0.21 per guess | 3 tokens | 1.18 / 1.20 | 0.98 / 0.98 | 0 / 0 |
  | 1.52 + 0.2 per guess | 1 to 3 tokens | 1.05 / 1.06 | 0.90 / 0.91 | 9 / 9 |
  | 1.52 + 0.2 per guess | 3 tokens | 1.11 / 1.13 | 0.96 / 0.96 | 2 / 3 |
  | 2.5 + 0.2 per guess | 1 to 3 tokens | 0.94 / 0.93 | 0.79 / 0.78 | 25 / 25 |
  | 2.5 + 0.2 per guess | 3 tokens | 0.96 / 0.98 | 0.77 / 0.84 | 20 / 22 |

  In each cell, the 30 answers that chose the rule, then the 30 that check it. The first cost fits the run below, the second an earlier run on another machine, and the third stands for a Device where a pass is dear. Three tokens have the better mean and fewer slow answers at each cost, on both sets. When a pass costs 2.5 steps, no rule gains.
- Measured on the three requests of [`docs/speculative-generation.md`](../../../docs/speculative-generation.md) ([this job](https://github.com/astorise/Magnetar/actions/runs/52841951763/job/163577580903) of run 52841951763, which builds `eba322d1`, whose Runtime differs from the one here by tests and comments only; up to 4 drafts, greedy): code 66.8 tokens per second against 31.7 without speculation, JSON 36.0 against 31.7, a story 31.9 against 32.1. The table of the guide now holds these figures. [Another job of that run](https://github.com/astorise/Magnetar/actions/runs/52841951763/job/163577581357) timed the change before this one, on another machine of the same kind: there the JSON lost 3 %, with 3 right drafts of 13, and gave up after 8 passes. It now has 43 right of 95. The 90 runs with speculation (3 requests, greedy and one seed, 2, 4 and 7 drafts, 5 repeats) each gave the tokens of the run without it.
- The tests of a whole request forced a source that drafts after one token. `the_default_source_gives_the_loops_tokens` uses the default one, with right and wrong drafts.
- What still costs is the pass itself, which runs node by node (2.4).

## Implementation status (sampled requests, task 3.5, 2026-12-30)

Ticked: 3.5, added for what was built. Requests that sample now speculate with every draft source of the repository: the n-gram source and the draft-model source both give drafts that do not depend on the request's random stream. The rows of a pass are on the host, where the request's own selector reads them (design, decision 1).

- Tokens are those of the request without speculation, under the same seed: `reuse/tests.rs`, with n-gram drafts and with drafts of which every third is wrong, over temperature, `top_k`, `top_p`, penalties, token lists, processors, a planned sampling, a reused prefix and an end of sequence inside a pass. They run on the Reference CPU with the real Qwen Component, where the host selects every token.
- A request without speculation may have its tokens selected on the Device (`StepSelector::for_device`), and one that speculates never does. `speculation_gives_the_tokens_that_the_device_selects` compares the two on a test Device that selects every token of the first: greedy, `top_p` and a repetition penalty. No Device of a real Provider has been compared yet.
- A step without a draft is the request's ordinary decode step. It ran node by node through the verification pass, which is slower. `a_step_without_drafts_is_a_recorded_decode_step` checks that it is captured once and then replayed between verification passes, with stores from the pool and with stores of its own.
- Measured on `Qwen2.5-0.5B-Instruct` with the optimized CPU Provider ([this job](https://github.com/astorise/Magnetar/actions/runs/52841951763/job/163577581357) of run 52841951763, which builds `58bbd24b`, the code before the section above): 1.8 times as many tokens per second when rewriting code, and 2 to 5 % fewer on prose and JSON. With the section above it is 2.1 times: the current table is in [`docs/speculative-generation.md`](../../../docs/speculative-generation.md), and the test that makes it is `real_checkpoint_speculation` of `integration-tests/production-loading`. Its 90 runs with speculation (3 requests, greedy and one seed, 2, 4 and 7 drafts, 5 repeats) each gave the tokens of the run without it.

Not ticked, with reasons:
- 3.2: it asks for rejection sampling against a distribution per row. `accept_stochastic` does that for a draft model that samples its own drafts, but no request calls it, and no Device gives those distributions.
- 2.4: verification passes are still not captured. The fallback is for good: on the JSON request it came after 8 passes, before the answer started to repeat its own structure (no longer the case since the section above).
- 2.6 and 3.4: no figure on a GPU.
- 3.3: no request uses a draft model, so its real-checkpoint identity is not tested. The distribution of the output has no statistical test on a model; equality of tokens under the same seed is what is tested.
- 5.2: the guide is written, for one CPU. The gains of the campaign on the RTX 3060 are missing.

## Implementation status (executable extend-graph runtime slice, 2026-12-24)

This current-status section supersedes the historical statements below that say `build-extend-graph` is not detected, invoked or consumed, and that old Components have no export check.

Ticked previously: 1.1 and 1.3. Ticked in this pass: 1.2 and 2.1.
- 1.1: PR #562 (merge `341a1c4c`) proves only the Runtime leg: detection of the export through the Engine-inspected executable contract, real Qwen 1.20/1.21 linking and export-detection tests, and validated extend-graph construction/invocation. It does not touch the WIT contract, the Qwen/Llama component exports, the fixtures or the pins: those were on `main` before #562 (`magnetar-runtime/wit/model-component-graph.wit`, `magnetar-runtime/fixtures/components/`), are recorded in the contract 1.21 pins/fixtures section below, and #562's evidence does not re-verify them. `generic_registry_links_real_1_20_and_1_21_components_and_rejects_1_22` passed, as did the focused `extend_` tests (4 passed). `build_first_native_graphs_from_named_component_serves_a_real_second_architecture_family` also passed and now asserts the real Llama 1.21.0 executable's extend export.
- 1.2: Runtime Reference CPU, external `providers/cpu` and real CUDA all executed the full-sequence extend comparison below. No Provider needed an extension: every logit row matched the Reference CPU oracle within 1e-2 and every layer's in-place KV rows advanced from 3 to 6.
- 1.3: a Component without the export returns structured `Unsupported` before KV access; production generation continues target-only with a diagnostic and zero proposer calls. `a_component_without_extend_graph_reports_unsupported_and_generates_target_only` passed. Quantized-KV fallback reports the same diagnostic instead of silently ignoring speculation.
- 2.1: the production verify step uses the executable extend graph over the pending token plus drafts, with greedy acceptance, the target's correction and accepted-rows-only KV commit. The focused Reference CPU identity/protocol tests pass, and the provider qualification required by 1.2 is now complete on Reference CPU, `providers/cpu` and CUDA.

Evidence executed on this slice:
- `cargo fmt --all -- --check` and the equivalent integration-crate check passed; `cargo clippy -p magnetar-runtime -p magnetar-engine --all-targets -- -D warnings` and integration `cargo clippy --all-targets --no-deps -- -D warnings` passed.
- `cargo test -p magnetar-runtime --lib extend_ -- --nocapture`: 4 passed, 0 failed, rerun at the current Provider pins on `13124d3a88dd4e06df4903b43c42a59d7f19f3e3`. `verify_rejects_execution_reported_kv_row_count_mismatch` passed (1 test), and the real Llama architecture-family test passed (1 test).
- Focused real-Component/production tests: 15 passed, covering real 1.20/1.21 linking, correct/wrong drafts, greedy identity for k = 1/2/4, scripted all-accepted/all-rejected steps, verify protocol, cancellation, bf16/q8 diagnostics and seven controller tests.
- `cargo check -p magnetar-runtime --lib --no-default-features && cargo check -p magnetar-runtime --lib --target wasm32-unknown-unknown --all-features`: both passed.
- `cargo test --manifest-path integration-tests/cuda-first-native/Cargo.toml real_qwen_extend_over_history_matches_the_full_sequence_reference_on_cpu_providers -- --nocapture`: 1 passed, 0 failed in 11.23s, rerun at the current Provider pins on `13124d3a88dd4e06df4903b43c42a59d7f19f3e3`. Every extend logit row from both Runtime Reference CPU and external `providers/cpu` matched the full-sequence Reference CPU oracle within the declared 1e-2 tolerance, and every layer's in-place KV row count advanced from 3 to 6.
- [GPU run 51671023952](https://github.com/astorise/Magnetar/actions/runs/51671023952) completed successfully on `1acc34ea8bf0260105c75f155353656bf51ed44a`; the later `408309350247debea041de7952b4d9fa4e2e1599` correction only removed WIT comments. Its job log records `MAGNETAR_REQUIRE_CUDA: 1`, `running 4 tests`, `real_qwen_extend_over_history_matches_the_full_sequence_reference_on_cuda ... ok`, and `test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 35.70s`. The CUDA extend logits matched the full-sequence Reference CPU oracle within 1e-2 and every layer's in-place KV rows advanced from 3 to 6.
- GPU-evidence provenance at `13124d3a88dd4e06df4903b43c42a59d7f19f3e3`: `git diff --name-only 1acc34ea8bf0260105c75f155353656bf51ed44a..13124d3a88dd4e06df4903b43c42a59d7f19f3e3 -- '*.rs'` is empty. The CPU Provider moved from `e45dea38d3fef30fa33f6d1870069b29428c9e7d` to `592d37bc35c448446e1cf29137af0eee538c6317`, but both commits have tree `58fac4da1e05b7039fac37c1c63b3e600d8d0ab7` and an empty diff. The CUDA Provider moved from `43596f16ae95711cba548e71b2c379141a9a8a85` to `03325f24b7accd5add88c552b00e0af731a3f053`, but both have tree `9b5934cb5819a8573b462beaec14e38c8c6ebe01` and an empty diff. The remaining root differences are WIT comments, OpenSpec/roadmap documentation and `repositories.lock`; the executed Rust and Provider trees are therefore identical.
- Graphs and prepared plans are cached by `sequence-length`; absolute position is supplied at execution. A length-cache miss builds an adjacent position and refuses nodes/edges that depend on `cached-token-count`. Plan reuse revalidates bindings and live guards on every pass.

Not ticked, with reasons:
- 2.4: adaptive length and per-request fallback were already on the production path; capture and replay of verify steps remains open.
- 2.5: the real-checkpoint CUDA identity leg and campaign evidence in 2.6 remain open. The extend qualification above is not a performance campaign and no speedup is claimed.

Known fail-closed limits recorded in design.md: Provider qualification is not yet an admission flag, so an unqualified Provider fails the request instead of falling back after pending writes; draft length is not yet clamped to remaining context positions; and adjacent-position qualification refuses `cached == 0 && length == max_positions` because no distinct valid adjacent graph exists. Execution-reported KV layers must match the committed layer set and their rows must equal `start + length`; neither is overwritten. `verify_rejects_execution_reported_kv_row_count_mismatch` covers nominal, divergent, copy-based, empty and omitted-layer state.

Non-blocking tech-lead follow-ups are tracked in [astorise/Magnetar#568](https://github.com/astorise/Magnetar/issues/568): the cache-hit context bound, one-adjacent-pair position qualification, a position-baked graph test through `verify_graphs`, the remaining real-checkpoint CUDA gate, and prefix-cache visibility of pending writes.

## Historical implementation status (runtime slice, Reference CPU not yet driven)

Ticked: 2.2 (n-gram source, earlier change). Changed without ticking: `GenerationUsage.speculation` is populated from `SpeculativeSession` stats via `SpeculativeOutput::usage` (2.3 part); the env disable mirror `MAGNETAR_DISABLE_SPECULATION` is applied in `SpeculativeSession::new`. The commit rule was reviewed: the spec and design now both state that the pending token and accepted drafts are committed by a step, and the correction becomes the next pending token (measured: the rule does not change verify passes per token).

Not ticked, with reasons:
- 2.1: the verify step over an extend graph is not implemented; `build-extend-graph` (1.1) and the multi-row attention check (1.2) are open.
- 2.3: the per-Model-Instance default is not added; no real generation path consumes it yet.
- 2.4, 2.5, 2.6: no adaptive captured lengths, no real-Component identity tests, no campaign.
- 3.x, 4.x, 5.x: not started.

## Implementation status (engine slice 2: variable commit and multi-row verify, Reference CPU)

Implemented on the step API, not on the generation loop: `step_verify` runs the Component's history-prefill graph over the pending token and drafts at length `k+1`, without the last-row logits gather, and returns every row's logits; `step_commit_verified` adopts the pending row and the accepted drafts' rows only (`j+1`), and the correction becomes the pending token; `ProductionVerifyTarget` drives `SpeculativeSession` through these passes. The design is recorded in design.md ("Engine design"). The `build-extend-graph` export (1.1) is out of scope for this slice, so the verify pass uses the existing history-prefill graph.

Verified on Reference CPU (real Qwen Component fixture): greedy identity with non-speculative generation for k in {1, 2, 4} on three prompts, one of them repetitive so the n-gram source drafts (`speculative_greedy_matches_generation_for_k_1_2_4`); scripted all-accepted and all-rejected verification steps for k in {1, 2, 4} (`scripted_all_accepted_and_all_rejected_verify_steps_match_generation`); verification protocol refusals (`verify_pass_commits_as_a_whole_and_refuses_out_of_order_calls`); cancellation of a pending pass (`cancelled_verify_pass_leaves_no_state_for_the_next_session`); bf16 stores are Unsupported (`verification_under_bf16_kv_is_unsupported_and_changes_nothing`); the commit contract on the toy target (`commit_receives_exactly_the_accepted_drafts_and_the_correction`).

Not ticked, with reasons:
- 2.1: the verify step exists, but it uses the history-prefill graph, not an extend graph export (1.1, out of scope here), and the real generation loop does not run it.
- 2.3: no `GenerationParameters` speculation setting and no per-instance default; no usage counts reach `GenerationUsage` from the production path.
- 2.4: ~~no captured verify lengths and no adaptive length on the production path.~~ Superseded 2026-12-21: adaptive length and per-request fallback run on the production path (`SpeculationController::for_request` attached in `run_speculative`, `first_native_runtime/reuse.rs:715`) — see the "production speculation controller slice" status section (line 92). Still open, keeping 2.4 unticked: capture and replay of verify steps, which needs a device and the `build-extend-graph` export of 1.1 (absent from the code as of 2026-12-21).
- 2.5: the Reference CPU identity, all-accepted, all-rejected and protocol tests exist. Missing: the real-checkpoint CUDA identity test, a test that committed KV is unchanged while a live session holds a pending pass (cancel closes the session), and a test that drafts never see another request's history.
- 1.3: speculation is not reported Unsupported for Components without the export (the step API has no export check).
- 2.6, 3.x, 4.x, 5.x: not started or need hardware and checkpoints.

## Implementation status (production path slice: settings and identity on the real generation call)

Wired: `GenerationParameters::speculation` now drives the production generation path. A request with speculation enabled runs through the step API (`magnetar-runtime/src/first_native_runtime/reuse.rs`): the first token comes from the step prefill, then `SpeculativeSession` verifies n-gram drafts through `ProductionVerifyTarget`. Usage reports the drafted and accepted counts (`GenerationUsage.speculation`). Refused, not run: stochastic selection (`GenerationParameters::validate`), and recurrent models (`prompt_graphs_recurrent`). Quantized KV stores (bf16, q8_0) keep the plain target-only loop on the step path, because verification is f32-only; no drafts are proposed there and the stats are absent. The env disable (`MAGNETAR_DISABLE_SPECULATION`) is honored. Verified on Reference CPU, real Qwen Component fixture: `greedy_tokens_are_identical_with_and_without_reuse_and_speculation_on_f32` (k = 1, 2, 4), `greedy_tokens_are_identical_under_bf16_and_q8_0_kv`, `speculation_accepts_correct_drafts_and_rejects_wrong_ones`, `streaming_with_reuse_and_speculation_delivers_the_loop_tokens`, `speculation_is_refused_for_stochastic_selection`. Mutation checks: each of drafts dropped, quantized guard removed, and stochastic refusal removed is caught by a failing test.

Ticked in this pass: none. Not ticked, with reasons:
- 2.1: the verify step runs on the production path, but over the history-prefill graph, not an extend graph export (1.1 is open).
- 2.3: the `GenerationParameters` settings, the disable control and usage counts exist; the per-Model-Instance default does not.
- 2.4: ~~no captured verify lengths and no adaptive length on the production path; the fallback is per-model (quantized stores), not per-request.~~ Superseded 2026-12-21: adaptive length and the per-request fallback run on the production path (`SpeculationController::for_request` in `run_speculative`, `first_native_runtime/reuse.rs:715`) — see the "production speculation controller slice" status section (line 92). Still open, keeping 2.4 unticked: capture and replay of verify steps (device + `build-extend-graph` export of 1.1, absent as of 2026-12-21).
- 2.5: missing the real-checkpoint CUDA identity test, a cancellation-during-verification test (cancellation is checked between steps only), and a test that drafts never see another request's history (the history is built per request, not tested).
- 1.3: no export check; speculation is not reported Unsupported for Components without the export.
- 2.6, 3.x, 4.x, 5.x: not started, or need hardware and checkpoints.

## Implementation status (speculation control and draft-source slice, pure logic)

New modules, no device and no generation-path change: `magnetar-runtime/src/speculation_control.rs` (acceptance window, draft-length ladder, per-request fallback state machine) and `magnetar-runtime/src/draft_source.rs` (`DraftSource` trait, `TokenizerIdentity` check, `DraftModelSource` over a `DraftDecoder` with KV rows counted in a ledger `KvPagePool`, trimmed to the accepted prefix with `KvPagePool::truncate`). Tests: `speculation_control_tests.rs` and `draft_source_tests.rs` (32 tests, deterministic toy models). Mutation checks: trim off by one row, family check removed, fallback at equality, ladder down at exactly half: each fails a test.

Ticked in this pass: none. Not ticked, with reasons:
- 2.4: the adaptive length (a ladder of 1, 2, 4 and the bound, one rung per step, never above the bound) and the per-request fallback to target-only exist as pure logic in `speculation_control.rs`, with unit tests. They are not wired into the production path: `SpeculativeSession::adapt` in `speculative_generation.rs` still keeps its own inline rule, and the session's `step` takes only the n-gram source. Wiring needs an edit to `speculative_generation.rs`, which was outside this change's file zone. Capture and replay of verify steps for lengths 1, 2, 4 is not done: it needs a device and the extend-graph export (1.1).
- 3.1: the source abstraction, the tokenizer identity check and the KV advance and trim are implemented and tested against a toy decoder. Missing: the second Model Instance itself (no loader path builds a draft `DraftDecoder` from a trust-verified instance; trust verification is not re-checked in this module), and no production caller uses `DraftModelSource`. Wiring needs the same `speculative_generation.rs` edit (a `step` that takes `&mut dyn DraftSource`), and a `DraftDecoder` implementation over a Model Instance.
- 3.3: the tokenizer mismatch rejection and greedy identity through `SpeculativeSession::step_with_drafts` with a draft-model source are tested on toy models. Not done: the real-checkpoint identity test, and the statistical test under stochastic sampling (3.2 is open).
- 2.5 and 2.3: unchanged; the cancellation-during-verification and per-request draft isolation tests remain open.

## Implementation status (wiring slice: controller and draft source inside SpeculativeSession, toy models)

Wired, opt-in, defaults unchanged: `SpeculativeSession::with_controller` hands the draft length and the target-only fallback to a `SpeculationController` and replaces the inline `adapt` rule; `SpeculativeSession::step_with_source` and `run_with_source` take any `&mut dyn DraftSource` (the n-gram drafter path through `step`/`run` is unchanged and still byte-identical); the source is told the accepted count after the target commits (`sync_after_verify`); a finished session proposes nothing. `SpeculationError::Draft` carries draft-source failures. Tests: `magnetar-runtime/src/tests/speculation_wiring_tests.rs` (11 tests: n-gram path equals the source path, all-accepted and all-rejected draft-model steps with KV checked after every step, mixed acceptance, usage counts from the steps and from `run_with_source`, controller ladder replaces the inline rule, controller fallback mid-request, finished session does not feed the source, failing source leaves the session unchanged, boxed `DraftModelSource` end to end with a mismatched tokenizer refused at construction, controller bound above the session bound refused). Mutation checks: source sync removed, controller ignored, fallback not applied, draft KV trim off by one: each makes a test fail. Gates: fmt, layering-check, clippy `-D warnings` (workspace, all targets), no-default-features check, wasm32 all-features check, `cargo test -p magnetar-runtime --lib` (1622 passed, 1 ignored).

Ticked in this pass: none. Not ticked, with reasons:
- 2.4: the adaptive ladder and the per-request fallback now run in `SpeculativeSession` (opt-in). Still open: capture and replay of verify steps for lengths 1, 2 and 4 (needs a device and the extend-graph export of 1.1), and ~~the production generation path (`first_native_runtime/reuse.rs`) does not attach a controller yet (that file is outside this change's zone)~~ — superseded 2026-12-21: `run_speculative` attaches `SpeculationController::for_request` (`first_native_runtime/reuse.rs:715`); see the "production speculation controller slice" status section (line 92).
- 3.1: `DraftModelSource` is used by `SpeculativeSession` end to end with the tokenizer identity enforced at construction. Still open from the task text: the draft decoder is not built from a trust-verified Model Instance (no loader path yields one; trust is not re-checked in `draft_source.rs`), and no production caller passes a draft model.
- 2.5, 2.3, 3.2, 3.3: unchanged. Cancellation during verification and per-request draft isolation remain untested; the stochastic acceptance test needs 3.2.
- Note on draft KV: after a step where every draft is accepted, the draft decoder's row for the last accepted draft is fed by the next proposal (lazy catch-up), so the draft KV is at most one row behind the committed prefix; it equals the committed prefix after any step with a rejected draft.
- Outside the file zone: one line `mod speculation_wiring_tests;` added to `magnetar-runtime/src/tests.rs` to register the new test module.

## Implementation status (production speculation controller slice, task 2.4)

Wired: `first_native_runtime/reuse.rs` (`run_speculative`) now builds a `SpeculationController` with `for_request` over the effective settings (kill switch applied) and greedy parameters. Each step draws its draft length from the controller and feeds the step's drafted and accepted counts back with `observe_step`. Adaptive length stays on the ladder within the bound, and after a low-acceptance window the request runs target-only steps (empty drafts) for the rest of its life. The controller attaches in `reuse.rs` rather than in `SpeculativeSession`: a `with_controller` constructor does not exist and `speculative_generation.rs` is outside this slice's file zone, so the session keeps its own inline adaptation, which the production path no longer reads. Tests: `first_native_runtime/reuse/speculation_controller_tests.rs` (5 tests on the Reference CPU Qwen fixture): greedy identity with usage counts for all-accepted and all-rejected drafts; draft length trajectory `4, 2, 1, ...` then zero after the window; low-acceptance fallback after eight drafted steps (11 steps, 3 target-only); kill-switch values keep every step target-only with no draft requested; unset or falsy values keep speculation on. Mutation checks: session length instead of controller, observations dropped, kill switch ignored; each fails a test.

Ticked in this pass: none. Not ticked, with reasons:
- 2.4: the adaptive length and per-request fallback are on the production path and tested. Capture and replay of verify steps for lengths 1, 2, 4 is not done: it needs a device and the extend-graph export (1.1).
- The kill switch is tested through its pure mapping (`speculation_for_request`), not by setting `MAGNETAR_DISABLE_SPECULATION` in the process: the test binary runs in parallel and the environment is shared, so the env read itself is covered only by code review.
- 2.5: the cancellation-during-verification test and the per-request draft isolation test remain open.

## Implementation status (production-path cancellation and draft-isolation tests, task 2.5, 2026-12-22)

Added to `first_native_runtime/reuse/speculation_controller_tests.rs` (real Qwen Component fixture over Reference CPU, production step path), in the style of the five controller tests already there:

- `cancellation_during_verification_leaves_the_committed_kv_unchanged`: on the production path a verify pass is atomic, so cancellation is observed between verify steps (`should_cancel`, the deadline check) and while a verified batch is delivered (a consumer break, whose remaining rows the pass already committed). Both cancelled runs return `FinishReason::Cancelled` with only the loop's prefix delivered, and a fresh request over the same prompt then generates the loop's tokens exactly, on the plain loop and on the speculative step path. That identical-token reproduction on a fresh request is indirect evidence that the cancelled sessions left the committed KV unchanged: no test inspects the KV state itself, so direct KV inspection remains unproven and task 2.5 stays open on that point. The step-API-level cancel of a pending pass stays covered by `cancelled_verify_pass_leaves_no_state_for_the_next_session` (`session_steps/tests/serving_tests.rs`).
- `draft_histories_are_built_per_request`: after request A generated to completion on the same model, every history the proposer is called with for request B (a different prompt) starts with B's prompt and continues only with B's own emitted tokens; the first proposal sees the prompt plus its first token only. The history is built per request in `run_speculative` (`first_native_runtime/reuse.rs`).

Gates run locally (worktree `Magnetar-spec-25`, branch `vibe/speculation-25-tests`, `CARGO_TARGET_DIR` local to the worktree, 2026-12-22): `cargo fmt -p magnetar-runtime` and `cargo fmt --check -p magnetar-runtime` clean (fmt changed nothing); `cargo test -p magnetar-runtime --lib speculation_controller_tests` (default features): 7 passed, 0 failed, 2166 filtered out, 252.48s — the 5 pre-existing controller tests plus the 2 new ones; `cargo test -p magnetar-runtime --lib --no-default-features speculation`: 38 passed, 0 failed (pure-logic speculation tests only). Note: `mod reuse` is gated on `feature = "wasmtime-component-engine"` (`first_native_runtime/mod.rs`), so the production-path tests are not compiled under `--no-default-features` and the `speculation_controller_tests` filter matches 0 tests there (verified: 0 ran, 1926 filtered out).

Ticked in this pass: none. Not ticked, with reasons:
- 2.5: the Reference CPU parts of the task text now have production-path tests (greedy identity with target-only generation, all-accepted and all-rejected steps, cancellation during verification, no cross-request draft input). Still open from the task text: the real-checkpoint CUDA identity test, which needs a GPU. The task text is therefore not entirely satisfied and the box stays unticked. Supersedes the "2.5 ... remain open" notes of the earlier status sections above.

## Implementation status (contract 1.21 pins and fixtures, 2026-12-23)

Changed without ticking: proposal.md, design.md and task 1.1 now name the actual `model-component-graph@1.21.0` instead of the stale 1.6.0 reference. `repositories.lock` pins Qwen `1e6a9b1621321b4188cc41347b5d3d2999dabef1` and Llama `cb44d5ca66337f5aa512219cb4e33dd1aafc6846`. Their real fixtures were rebuilt with Rust 1.100.1 for `wasm32-unknown-unknown` and validated with `wasm-tools`: Qwen is 492,840 bytes at sha256 `c5001a3f619849ef88e6d5ba2ffc63521a6bd48ce6a95b7abc37b1f13cee2b6b`; Llama is 64,798 bytes at sha256 `d16215aa0ab97bc570d93605af50686965ae8be43a12fbe9c6240d58557c2c25`. Both import `graph-builder`, `model-config` and types-only `expert-popularity` at 1.21.0 and export `build-extend-graph(cached-token-count, sequence-length)`. Manifests and `QWEN_REAL_COMPONENT_DIGEST` follow the actual bytes. The previous real binaries remain explicit `qwen-1.20.0` and `llama-1.8.0` compatibility fixtures, so legacy history-prefill and zero-ranking-invocation tests still execute the old contracts rather than silently moving to 1.21.0.

`generic_registry_links_real_1_20_and_1_21_components_and_rejects_1_22` uses non-executable custom sections for fresh digests, then proves real Wasmtime linking of both versions, identical prefill/decode node counts and operator-sequence hashes, a valid 24,576-pair 1.21.0 ranking with exactly one `expert-priors` invocation, and first-instantiate rejection of an unauthorized 1.22.0 relink. Local evidence on branch `vibe/extend-graph-pins-1-21` (rebased on `8ac49f6972d61c489c926aa2454987c289c05bb5`): that test 1 passed/0 failed (110.83s on the final rebased content); the Engine real-Qwen Wasmtime test 1 passed (12.73s); the Runtime ranking request/validation test 1 passed (44.99s); production-loading `tests_expert_ranking` 5 passed/0 failed (161.02s), including the retained-Llama zero-invocation case; Llama GGUF/Hugging Face identical-generation 1 passed (63.48s); and the retained-Qwen-1.20 dense history-prefill comparison 1 passed (29.20s), with zero relative difference in every chunk. Qwen Component tests: 11 passed, 1 ignored. Llama Component host tests pass after normalizing the disposable Windows checkout's golden files from CRLF to LF (`core.autocrlf=true` otherwise makes all 12 golden comparisons fail); the checkout was restored and no line-ending change is part of this work. All four current/legacy binaries pass `wasm-tools validate --features component-model` and their recorded digests.

Ticked in this pass: none. Tasks 1.1, 1.2 and 1.3 remain open: the Runtime authorizes the 1.21.0 imports but does not yet detect, invoke or consume `build-extend-graph`; multi-row attention evidence and Unsupported behavior for Components without the export are still missing. No GPU or performance result is claimed here; those legs require the CUDA GitHub Actions runner and the later Runtime dispatch work.

Retirement of the legacy fixtures: `qwen-1.20.0` and `llama-1.8.0` (about 0.56 MB of plain git blobs) can be deleted once no test or Component pin references contract 1.20 or llama 1.8.0; today they are still referenced by `QWEN_1_20_COMPONENT_*` in `magnetar-runtime/src/first_native_runtime/component_graphs.rs` and `component_graphs/tests.rs`, by `LLAMA_1_8_COMPONENT_*` in `magnetar-runtime/src/first_native_runtime/tests.rs`, and by `integration-tests/production-loading/src/tests_expert_ranking.rs`.
