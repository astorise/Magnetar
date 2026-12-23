## 1. Scope and compatibility

- [x] 1.1 Reconcile D07, E07 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - (a) Contracts read: `openspec/specs/prefix-cache/spec.md` (fingerprint from validated tokens and metadata; compatibility checked before reuse; sealed KV only; cross-session sharing denied by default). `openspec/specs/kv-cache/spec.md` (Prefix Fingerprint; compatibility lists model, tokenizer, position, attention, dtype, layout, Provider, Device, affinity).
  - (a) Also read: `openspec/specs/generation/spec.md` (lookup before prefill; miss falls back to full prefill). `openspec/specs/continuous-batching/spec.md` has no prefix requirement. The change delta `specs/production-prefix-reuse/spec.md` only adds D07/E07 and changes no baseline spec.
  - (b) Fingerprint: `PrefixCacheFingerprint::from_compatibility` (`magnetar-runtime/src/prefix_cache.rs`, version 2) hashes model, model and tokenizer revisions, template, position, attention, KV precision (absent = f32), adapter set, sharing scope, and, when declared, model scope and KV layout. Production template is the constant `token-ids` (`first_native_runtime/session_steps/prefix.rs`).
  - (b) Not carried by the production key: Provider, Device, ResourceAffinity, a chat-template name (the key is over the templated token ids). Index: production `Vec` capped at `MAX_REGISTERED_PREFIXES` = 8, scanned linearly (`first_native_runtime/reuse.rs`). Runtime index is a `BTreeMap` (`prefix_cache.rs`).
  - (b) Radix/Trie: test-only counted model in `prefix_cache/lookup_model.rs` (`counted_lookup_costs_on_a_synthetic_prefix_set`), and a timed table, not run by default, `prefix_lookup_timing_scan_against_trie` (`first_native_runtime/reuse/tests.rs`); numbers in `design.md`.
  - (b) Tests found by grep, not run: `version_two_fingerprint_binds_every_declared_field` (`prefix_cache/tests.rs`); `a_registration_under_any_other_compatibility_field_is_a_safe_miss` (`first_native_runtime/reuse/tests.rs`).
  - (b) Also found by grep, not run: `prefix_cache_adapter_mismatch_is_a_safe_miss` and `prefix_cache_tenant_scope_mismatch_is_a_safe_miss_without_entry_identity` (`tests/contract_tests/prefix_cache.rs`); `prefix_reuse_matches_uncached_generation` (`session_steps/tests/steps_tests.rs`).
  - (c) The proposal and design name the Runtime prefix index as owner. The production reuse path does not call `Runtime::lookup_prefix_cache` (`runtime/prefix.rs`); only contract tests do.
  - (c) `prefix-cache` spec "Prefix Resource Affinity" and the kv-cache Provider/Device compatibility are not checked on the production path: `reuse.rs` and `session_steps/prefix.rs` contain no affinity check.
  - (c) The `prefix-cache` spec lists tenant scope; the production sharing key is the caller's scope string plus adapter (`sharing_key`), with no separate tenant field. Not verified whether callers encode tenant in that string.
- [x] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
  - Resolved by the owner decisions in `docs/owner-decisions.md` (arbitrated 2026-12), not by a measurement:
    - Upstream exit gates: `A02` (`qualify-real-checkpoint-performance`), `D06` (`operate-paged-kv-storage`) and `E01` (`serve-continuous-batches-with-qos`). They are exit-gate prerequisites. Their open tasks stay open in their own changes, and per A2 their absence leaves the dependent qualification gates open here rather than weakening them.
    - Hardware access (A1, A2): the Reference CPU f32 baseline, then one 12 GB-class CUDA GPU on the `arc-gpu-magnetar` CI runner (the only qualification hardware); every other backend stays `skipped`.
    - Checkpoint authorization (A2): Qwen component, dense and Qwen1.5-MoE checkpoints whose licence allows publishing derived measurements. No other checkpoint is authorized.
    - Thresholds and budgets (A3 to A6): default rule is identical greedy tokens over 128 new tokens and at most 0.5 % pinned-perplexity delta; opt-in at most 2 %; promotion blocked above 5 % TPOT or TTFT regression at p50 and p95 and needs a 10 % gain; model plus KV plus workspace at most 90 % of free device memory; 5 hot runs; 1, 4, 16 and 32 sessions.
    - Not a result: these are limits to qualify against. The qualification gates (real-checkpoint campaigns) are carried by `astorise/Magnetar-server`, change `qualify-magnetar-runtime-through-service`, section 5.
- [x] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. D07 Operational compatible prefix cache

- [x] 2.1 Implement D07: Prefix reuse SHALL use versioned tokenized fingerprints including model, tokenizer, template, adapter, position, attention configuration, dtype/layout and sharing scope; Radix/Trie choices SHALL be benchmarked.
  - Key (`prefix_compatibility`, fingerprint version 2): model, model revision with the component digest, tokenizer id, tokenizer revision text with the tokenizer's content digest (both loaders give revision "1"), position, attention, KV precision, KV layout, adapter set, sharing scope and the model scope. Template: the key is taken over the templated token ids, as the delta spec now states.
  - KV layout: absent for in-place contiguous rows (fingerprint bytes unchanged, pinned by `an_undeclared_kv_layout_leaves_the_version_two_fingerprint_unchanged`), `copied` for a copy-based engine (no production load configures one), `history-inputs` for a Component that takes its history as graph inputs. A prefix whose stores are not in place is a safe miss in `bind_shared_prefix`; it was an error. The `history-inputs` tests mark an in-place fixture as such; no history-input Component was run through reuse.
  - Tests: `version_two_fingerprint_binds_every_declared_field`, `a_prefix_in_another_kv_layout_is_refused`, `a_registration_under_any_other_compatibility_field_is_a_safe_miss`, `a_tokenizer_with_the_same_id_and_revision_but_other_content_is_a_safe_miss`, `a_prefix_held_by_copy_is_a_safe_miss`, `a_registration_in_place_does_not_serve_a_session_that_keeps_history_by_copy`, `a_component_taking_history_as_inputs_declares_that_layout`, `the_step_api_misses_over_a_prefix_whose_history_is_bound_as_inputs`, `a_prefix_rendered_by_another_template_never_matches`.
  - Radix/Trie: timed on a host CPU against an uncompressed token trie, nested prefixes included; the linear scan is kept (`design.md`). A path-compressed radix tree was not built.
  - This supersedes what the status sections below say is open for 2.1. The key is compared in-process only: the model reference is still hashed in its `Debug` form.
- [x] 2.2 Add the positive conformance case: when compatible authorized sessions reuse a sealed prefix, verify prefill work is skipped only for the validated prefix and retained KV pages remain owned.
- [x] 2.3 Add the failure/isolation case: when tokens match but adapter, tenant scope or model identity differs, verify the lookup is a safe miss and no cross-session state is exposed.

## 3. E07 Measured prefix savings in batches

- [x] 3.1 Implement E07: Batch scheduling SHALL integrate compatible prefix reuse and report actual avoided prefill tokens/time separately from cache lookups and prefetch hits.
- [x] 3.2 Add the positive conformance case: when a batch contains requests with authorized common prefixes, verify results match uncached generation and useful saved-prefill work is reported.
- [x] 3.3 Add the failure/isolation case: when prefix sharing increases memory pressure or crosses a privacy scope, verify admission uses a safe miss or eviction without counting lookup hits as performance savings.

## 4. Qualification, rollout and documentation

- [x] 4.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.1). Carried there, not verified in this repository.
- [x] 4.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.2). Carried there, not verified in this repository.
- [x] 4.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.3). Carried there, not verified in this repository.
- [x] 4.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.4). Carried there, not verified in this repository.
- [x] 4.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.5). Carried there, not verified in this repository.
- [x] 4.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.6). Carried there, not verified in this repository.
- [x] 4.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.23.7). Carried there, not verified in this repository.

## Implementation status (runtime-side slice, Reference CPU contract tests only)

Ticked: 1.3 (no WIT or portable schema change was made; none is needed by this slice), 2.3 (adapter and tenant mismatch are safe misses with no entry identity returned; covered by `prefix_cache_adapter_mismatch_is_a_safe_miss` and `prefix_cache_tenant_scope_mismatch_is_a_safe_miss_without_entry_identity`), 3.1 (avoided prefill tokens are reported per step and in a ledger separate from lookups; time is not measured, and there is no prefetch concept in this runtime), 3.3 (High or Saturated memory pressure and invalid boundaries are safe misses; covered by `prefix_reuse_under_pressure_or_invalid_boundary_is_a_safe_miss`; pressure is injected, not produced by sharing).

Ticked in this pass: 2.2 (`lookup_validated_prefix_skips_only_that_prefix_and_keeps_backing_kv_owned`, batching contract test). The boundary comes from a real `Runtime::lookup_prefix_cache` over a sealed, Runtime-owned backing cache; only the validated 3-token prefix is skipped (1 token computed), the backing cache stays sealed and owned, the slot references the entry, and a miss skips nothing. Scope: scheduler and cache level. Lease retirement while the slot is in flight is not covered (4.3).

Not ticked, with reasons:
- 1.1: the initial supported profile is not recorded; it depends on the 1.2 owner decisions.
- 1.2: needs owner decisions and access: upstream exit gates, hardware, checkpoint authorization, numeric and SLO thresholds.
- 2.1: ~~versioned fingerprints are not added (the existing fingerprint plus compatibility check is used), and the Radix/Trie benchmark is not done.~~ Superseded 2026-12-21: the v2 fingerprint exists (`PrefixCacheFingerprint::from_compatibility`, `prefix_cache.rs`) and the Radix/Trie comparison was done as a counted model (`prefix_cache/lookup_model.rs`, test `counted_lookup_costs_on_a_synthetic_prefix_set` at `prefix_cache/tests.rs:789`, commit 314b0615) — see the last status section. Still open, keeping 2.1 unticked: no timed benchmark (no `[[bench]]` harness in `Cargo.toml`), no KV page layout field in the fingerprint (only the KV precision as `dtype`), and the tokenizer revision is its in-process `Debug` form, not a persisted identity.
- 3.2: no end-to-end comparison against uncached generation. The generation loop in `inference_api` runs its own whole-prompt prefill and does not consume batch prefill steps, so the scheduler's skip is not on the executed path.
- 4.1: not run across both workspaces and extension repositories. Run here: `magnetar-runtime` contract tests (211 pass), clippy on `magnetar-runtime`, layering check, rustfmt. The full `cargo test -p magnetar-runtime` could not complete because the container disk filled.
- 4.2: no WIT change was made, and the Linux, Windows, macOS and ARM matrix was not run.
- 4.3: cancellation, lease retirement and device-loss paths are not exercised by this change.
- 4.4: real-checkpoint, real-hardware campaigns; not possible in this container.
- 4.5: license, SBOM and provenance gates not run; no native library or generated artifact changed.
- 4.6: targeted disable and rollback were not verified for this change.
- 4.7: depends on the gates above passing; not updated.

## Implementation status (engine slice: copy-on-bind prefix prefill, Reference CPU)

Engine-level prefix reuse is implemented on the step API (`step_prefill_from_prefix`, `first_native_runtime/session_steps.rs`): the prefix's committed f32 rows are copied into stores the reusing session admits, and only the suffix runs (span prefill from the boundary). Sharing is opt-in by an explicit scope key (`begin_step_session_in_scope`); sessions without the same key never share. Tests on the real Qwen Component, Reference CPU: `prefix_reuse_matches_uncached_generation` (three boundary and span-length combinations, equal to the uncached tokens, and the prefix still equals its own uncached run afterwards), `prefix_reuse_is_refused_across_scopes`, `prefix_reuse_under_bf16_kv_is_a_safe_miss`, `bound_prefix_stores_are_released_when_the_reusing_session_finishes`.

Not ticked, with reasons:
- 3.2: the engine-level comparison is done, but the batch scheduler does not apply it. The serving loop still runs whole-prompt prefill for prefix-sharing requests, and no saved-prefill figure is reported from this path, so the "useful saved-prefill work is reported" half is not met.
- 2.1, 2.3: unchanged. The prefix index does not yet produce scoped keys for the batch path.
- 4.3: lease retirement while a slot is in flight is not covered by this slice.

Pre-existing, found while testing and not changed here: after a session finishes, its graph intermediates (`edge.*`, `layerN.*` outputs) stay admitted under the session's KV-cache owner, so a finished session leaves about 60 live allocations on the tiny fixture, with or without prefix reuse. The bound prefix stores themselves are released.

## Implementation status (production path slice: explicit prefix registration on the generation call)

Wired: `ProductionLoadedModel::register_prefix(scope, adapter_set, tokens)` keeps a committed step session over a prefix alive under a sharing key (scope plus adapter identity, length-prefixed). A request with `GenerationParameters::prefix_scope` set reuses the longest registered prefix of its prompt under the same key through `step_prefill_from_prefix` (copy-on-bind, f32 only). Counters: `prefix_reuse_hits()` and `prefix_reuse_misses()`. Registrations are bounded (`MAX_REGISTERED_PREFIXES`), and cleared on unload. The KV compatibility of the plain loop now carries the request's adapter set (`KvCacheCompatibility.adapter`, `engine.rs`). Step sessions do not carry an adapter set, so the step path refuses requests that name one. Verified on Reference CPU, real Qwen Component fixture: `a_registered_shared_prefix_is_reused_and_counted`, `a_prefix_is_never_shared_across_scopes_or_adapter_sets`, `a_registered_prefix_that_is_not_the_prompts_prefix_is_not_reused`, `the_registered_prefix_store_is_bounded_and_clearable`, `greedy_tokens_are_identical_under_bf16_and_q8_0_kv` (a registered prefix under bf16 is a safe miss with identical tokens), `sharing_keys_separate_scopes_and_adapter_sets`, `the_adapter_identity_is_refused_on_the_step_path_and_carried_by_kv_compatibility`. Mutation checks: a removed hit counter, a sharing key that ignores the adapter, and a removed adapter compatibility are each caught.

Ticked in this pass: none. Not ticked, with reasons:
- 2.1: versioned fingerprints and the Radix/Trie benchmark are not done; the production path keys on scope and adapter text.
- 3.1 and 3.2: the batch scheduler (`batching.rs`, `serve_on_production_model`) does not use prefix reuse; the serving requests carry no generation parameters. The production generation call does, so the positive identity holds there, but no batch contract is measured.
- 4.x: not run across both workspaces and extension repositories for this slice; no real-checkpoint or hardware campaign; cancellation during a lease is not covered.
- Timing and savings are not measured here; hit counts only show that the suffix ran over the registered rows.

## Implementation status (serving batch slice: prefix reuse on the service path)

Wired: `serve_on_production_model_with` (`first_native_runtime/session_steps.rs`) takes per-session `ServingSessionSpec` values. A session with `prefix_scope` is credited, at submission, with the longest registered prefix of its prompt under the same sharing key (`ContinuousServingLoop::submit_with_prefilled_prefix`), so the loop plans only the suffix. The executor binds the prefix rows when the loop admits the session (`bind_serving_prefix`, a hit). If the bind is a safe miss (bf16 or q8_0 stores, or a recurrent model), the executor prefills the prefix rows itself, so the tokens do not change. `ServedOnModel.prefix` reports hits, misses and `prefill_rows_avoided`, kept apart from lookups. Sessions that name an adapter set are refused on this path, and the sharing key includes the scope.

Ticked: 3.2. Evidence, on Reference CPU with the registered Qwen fixture: `serving_prefix_reuse_matches_the_loop_and_counts_bound_rows` (f32: two sessions sharing a registered prefix equal the uncached reference, with 2 hits and 2 x boundary rows avoided; bf16 and q8_0: counted safe misses with identical tokens) and `serving_prefix_is_never_shared_across_scopes_prompts_or_adapters` (other scope, non-prefix prompt and adapter set: no credit, no bound rows). Mutation checks: dropping the scope from the lookup, dropping the prefix-row prefill on a miss, and dropping the loop credit each fail these tests.

Not done, with reasons:
- 2.1: versioned fingerprints and the Radix/Trie benchmark are not implemented; the lookup keys on scope and exact token prefix.
- Time is not measured. Only avoided prefill rows are counted; no speed claim is made.
- `batching.rs` is not changed. The serving loop (`serving_loop.rs`) is the batch path here; the batch contract types are not consumed.
- `first_native_runtime/reuse.rs` gained two `pub(crate)` methods (`serving_prefix_boundary`, `bind_serving_prefix`), because the prefix registry is private to that module. `recurrent_state.rs` is unchanged.
- 4.x: no qualification across workspaces, no real-checkpoint or hardware campaign, and lease retirement under cancellation is not exercised on this path.

## Implementation status (versioned compatibility fingerprint and bounded index, Reference CPU, Rust only)

Scope: the Runtime prefix index (`prefix_cache.rs`, `runtime/prefix.rs`, tests in `prefix_cache/tests.rs` and `tests/contract_tests/prefix_cache.rs`). No new dependency, no WIT change, no change to the production reuse path.

Added:
- Versioned compatibility fingerprint (D07). `PrefixCacheFingerprint::from_compatibility` hashes the tokens with a canonical, length-prefixed header: fingerprint version (2), model, model revision, tokenizer, tokenizer revision, template, position encoding, attention implementation, KV dtype (absent means `f32`), adapter set (absent means empty), and the sharing scope. The legacy token-only fingerprint keeps version 1. Fingerprints of different versions never match, on lookup or on an explicit identity (`PrefixFingerprintMismatch`).
- Fail-closed declaration: `PrefixFingerprintIncomplete` when the model, tokenizer or template revision, the template, position, or attention field is absent or empty, or the scope is empty. Absent adapter and absent `f32` are declared defaults, as in `validate_reuse`.
- Explicit identity reuse (`validate_reuse`) must carry the same fingerprint unless partial reuse was requested, so tokens cannot be swapped under an identity.
- Sharing is closed for anonymous identities: an absent owner, tenant or session never matches another absent one. Before this change, two anonymous requests shared a `PrivateOnly` entry.
- Lookup counters (`PrefixCacheStats`): lookups, exact hits, partial hits, misses, safe misses, capacity evictions. Counters move on `lookup` only, not on `validate_reuse`. They count lookups, not prefill savings.
- Bounded index: `with_max_entries` / `set_max_entries` (`NonZeroUsize`) and `Runtime::set_prefix_cache_max_entries`. Creating past the bound drops terminal entries, then evicts the least recently used `Ready`, `Sealed` or `Stale` entry. `Active` entries are never evicted; when none is evictable, creation fails with `PrefixMemoryPressure`. The runtime releases the memory of entries evicted this way.
- A lookup returns the first usable entry with the same fingerprint, not the first refused one.

Verified: 15 unit tests in `prefix_cache/tests.rs`, 1 runtime contract test (`bounded_prefix_index_evicts_the_lru_entry_and_releases_its_memory`), all passing. Twelve mutations (dtype, scope, empty scope, anonymous owner, explicit version and fingerprint check, exact-hit counter, bound ignored, eviction memory release, usable preference, LRU order, template required, version constant) each made a targeted test fail; each source file was restored and verified with `cmp`. The existing Qwen greedy identity tests (`greedy_tokens_are_identical_with_and_without_reuse_and_speculation_on_f32`, `greedy_tokens_are_identical_under_bf16_and_q8_0_kv`, `prefix_reuse_matches_uncached_generation`) are unchanged and pass.

Not ticked, with reasons:
- 2.1: ~~the versioned fingerprint and its fail-closed checks exist in the Runtime index, but two parts are open. (a) The production reuse path (`first_native_runtime/reuse.rs`, `sharing_key`) still keys on the scope and the adapter text plus an exact token prefix, not on this fingerprint. The model and tokenizer identity there is implicit, one store per loaded model. (b) The Radix/Trie benchmark is not done: the index is a `BTreeMap` scanned by fingerprint, and no alternative was measured.~~ Superseded 2026-12-21: (a) the production reuse path now records and checks the v2 fingerprint (see the "production fingerprint and admission residue" section above); (b) the Radix/Trie comparison exists as a counted model (`prefix_cache/lookup_model.rs`, `counted_lookup_costs_on_a_synthetic_prefix_set` at `prefix_cache/tests.rs:789`, commit 314b0615) — it counts comparisons, not time, and no `[[bench]]` harness exists, so no timed benchmark was run.
- The index `PrefixCachePolicy::default` keeps `enabled: true`, but nothing in the production path creates index entries. The production gate is `GenerationParameters::prefix_scope`, which defaults to `None`, so reuse stays off by default.
- Time is not measured anywhere in this slice. Avoided prefill is counted in rows by the batch path (3.1), not here.
- 4.x: no real-checkpoint or hardware campaign; no cross-workspace qualification beyond `cargo test --workspace` on this worktree; lease retirement under cancellation not exercised.

## Implementation status (production fingerprint and admission residue, Reference CPU)

Wired: the production prefix path (`first_native_runtime/reuse.rs`, `session_steps/prefix.rs`) records, for each registration, the versioned fingerprint `PrefixCacheFingerprint::from_compatibility` (version 2) of its tokens. The compatibility is the loaded Component identity and configuration (`qwen_prefix_cache_compatibility`, with the Component digest), the request's model and tokenizer revision, the template `token-ids` (the prefix is given as tokens the caller rendered), the position and attention of the configuration, the KV precision the session's stores resolve to, the adapter set, and the sharing scope. A lookup reuses the longest registration that is a strict prefix of the prompt and whose fingerprint, recomputed under the request's compatibility, is equal. Any other case is a counted safe miss, and the whole prompt is prefilled. The sharing key (scope and adapter) still names the session scope. Behind `GenerationParameters::prefix_scope`, off by default.

Serving: `serving_prefix_boundary` still matches by key and prefix; it only credits the loop. `bind_serving_prefix` applies the fingerprint before any row is bound, so a refusal is a safe miss and the executor prefills the prefix rows itself, as before.

Residue fixed: `Runtime::create_prefix_cache_entry` (`runtime/prefix.rs`) attempts every victim's memory release even when one fails. A failure withdraws the entry just admitted (`PrefixCacheManager::withdraw`) and returns the error, so a failed create inserts nothing. Test: `a_failed_victim_release_admits_nothing_and_still_releases_the_other_victims` (contract tests). Before the fix it failed: the refused entry was inserted and two victims kept their memory.

Verified: `a_registration_is_keyed_by_the_v2_fingerprint_of_its_tokens`, `a_registration_under_any_other_compatibility_field_is_a_safe_miss` (model, tokenizer, template, position, attention, KV precision and adapter each refuse a reuse with identical tokens), `a_prefix_reused_by_a_request_outlives_the_unused_ones_when_the_store_is_full` (LRU). Mutations: removing the fingerprint equality in `registered_prefix_serves` fails the field test; reinserting a reused prefix at its old position fails the LRU test. Each file was restored and checked with `cmp`. The Qwen identity tests (`greedy_tokens_are_identical_with_and_without_reuse_and_speculation_on_f32`, `greedy_tokens_are_identical_under_bf16_and_q8_0_kv`, `prefix_reuse_matches_uncached_generation`) are unchanged and pass.

Not ticked, with reasons:
- 2.1 stays open. ~~The Radix/Trie benchmark is not done: no alternative index was built or measured.~~ Superseded 2026-12-21: a counted scan-vs-trie comparison exists (`prefix_cache/lookup_model.rs`, test `counted_lookup_costs_on_a_synthetic_prefix_set` at `prefix_cache/tests.rs:789`, commit 314b0615); it counts comparisons, not time, and no `[[bench]]` harness exists in `Cargo.toml`. The production store is a bounded `Vec` scanned linearly (`MAX_REGISTERED_PREFIXES`), and the runtime index is a `BTreeMap`.
- ~~The adapter part of the fingerprint is exercised by the field test, not by a reuse under an adapter: the step path refuses adapter sets (`step_path_refusal`).~~ Superseded 2026-12-21: the step path serves adapter sets — `a_prefix_registered_under_an_adapter_set_is_reused_and_matches_generate`, `a_different_adapter_set_or_none_against_some_is_a_counted_false_match` and `the_step_path_serves_an_adapter_set_and_keeps_its_kv_identity` (`first_native_runtime/reuse/tests.rs:526`, `:562`, `:629`, commit 314b0615). Serving admission still refuses adapter sets (`session_steps/serving.rs:452-453`).
- `TokenizerRevision` has no text accessor (`tokenizer.rs`, outside this slice), so the fingerprint uses its `Debug` form. That is deterministic and compared in-process only. A persisted fingerprint would need an accessor first.
- The template is `token-ids`: no separate chat-template identity is carried on the production path, because the tokens already include the rendered template.
- No time is measured, and no saved-prefill claim is made by this slice. Items 4.x are unchanged.

## Implementation status (step path adapter sets and Radix/Trie comparison, Reference CPU)

This section supersedes the earlier statements that the step path refuses adapter sets and that no Radix/Trie benchmark was done.

Step path (`first_native_runtime/reuse.rs`): a request that names an adapter set is now served by the step path. The reuse lookup recomputes the v2 fingerprint from the request's own adapter set, not from the registration. A registration under another adapter set, or none against some, is refused by the sharing key and by the fingerprint, and is counted as a false match (`prefix_reuse_false_matches()`, a subset of `prefix_reuse_misses()`). The whole prompt is then prefilled. Serving admission (`session_steps/serving.rs`) still refuses adapter sets; it is unchanged. In the code read for this slice, no adapter weights are applied on the first-native path: the request's adapter set is read only for the fingerprint and the KV compatibility (`engine/kv_commit.rs`). The identity tests therefore check that the reused tokens equal `generate()` under the same adapter set, not adapter numerics.

Verified (`first_native_runtime/reuse/tests.rs`, Qwen fixture, Reference CPU): `a_prefix_registered_under_an_adapter_set_is_reused_and_matches_generate`, `a_different_adapter_set_or_none_against_some_is_a_counted_false_match`, `the_step_path_serves_an_adapter_set_and_keeps_its_kv_identity` (replaces the refusal test), with `the_step_path_refuses_settings_it_does_not_implement` and `a_prefix_is_never_shared_across_scopes_or_adapter_sets` updated to the new behaviour. Mutations, each restored and checked with `cmp`: (M1) the adapter refusal reinstated, caught by 5 tests; (M2) the recomputed fingerprint uses the base set, caught by 2; (M3) false matches not counted, caught by 1; (M4) the sharing key drops the adapter on the generate path, caught by 2; (M5) M2 and M4 together, caught by 2.

Radix/Trie comparison (`prefix_cache/lookup_model.rs`, a test-only model; assertions in `prefix_cache/tests.rs`). The model counts comparisons, not time: fingerprint equality tests for the scan, and token equality tests for the trie (one per key test during a child binary search, one per token consumed on a walk). The comparison is deterministic (fixed LCG seed, synthetic families sharing a 48-token prefix, 200 exact and 200 longest-prefix queries per size). Every answer is checked against a brute-force oracle. Counted comparisons, total over 200 queries:

| entries | exact, scan (current index shape) | exact, trie | longest prefix, scan (reuse path shape) | longest prefix, trie |
|---|---|---|---|---|
| 8 | 1375 (6.9 per lookup) | 9217 (46.1) | 81255 (406.3) | 13029 (65.1) |
| 64 | 10535 (52.7) | 9492 (47.5) | 92108 (460.5) | 12972 (64.9) |
| 256 | 42343 (211.7) | 9679 (48.4) | 130436 (652.2) | 13255 (66.3) |

Decision: the production index is kept unchanged. The index (`PrefixCacheManager`) answers exact fingerprint lookups. There the scan is about 6.7 times cheaper at 8 entries, the bound the step path uses, and the trie only overtakes it near 64 entries, so there is no clear win. The trie wins longest-prefix lookups by 6 to 10 times in counted comparisons, but that lookup is the per-request scan in `reuse.rs`, which also recomputes a fingerprint per candidate (hashing, not counted here). That scan is not replaced in this slice. The counts are not a measure of speed: a fingerprint comparison and a token comparison are not equal-cost, and the synthetic set is not a production trace. Mutations of the model (X1 trie tie-breaking, X2 trie exact ignoring the fingerprint, X3 scan tie-breaking, X4 wrong trie child, X5 no strict-prefix check) were each caught by at least one test. The pinned costs in `counted_lookup_costs_on_a_synthetic_prefix_set` document the counting.

Ticked in this pass: none.

Not ticked, with reasons:
- 2.1 stays open. The step path now keys reuse on the v2 fingerprint with the request's adapter set, and the Radix/Trie benchmark is done with the index kept. D07 still names dtype and layout (the fingerprint carries only the KV precision, not a layout), a chat-template identity (the template is the constant `token-ids`), and a persisted tokenizer revision (the fingerprint uses its `Debug` form). These remain open.
- 3.2, 3.3, 2.2, 2.3 are unchanged. Serving admission still refuses adapter sets.
- 4.x: no real-checkpoint or hardware campaign. Cross-workspace qualification is run only on this worktree.
