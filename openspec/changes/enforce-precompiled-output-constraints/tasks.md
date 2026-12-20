## Status (implementation in `magnetar-runtime`, Reference CPU)

Implemented and verified: a precompiled, budgeted, opt-in output constraint (`GenerationParameters::output_constraint`, default `None`, byte-identical when unset) for a regex subset and a JSON Schema subset, on the generic generation loop of the Reference CPU provider. Verified by unit tests (`magnetar-runtime/src/output_constraints/tests.rs`), by Qwen-fixture tests (`magnetar-runtime/src/first_native_runtime/production/tests.rs`, names starting `qwen_fixture_` and `the_fixture_vocabulary_`) and by 11 single-site mutations, all caught and restored byte-identical (listed in the commit message).

NOT supported (each refused with a structured error, never silently ignored):

- grammar (EBNF/CFG) constraints: `magnetar-runtime/src/output_grammar.rs` compiles a small EBNF (rules, alternation, concatenation, grouping, `? * +`, classes, literals, rule references) into the same byte automaton that `ConstraintRuntime` serves (2026-12-20). Recursion is accepted only where it is regular (tail position); left and non-tail recursion, undefined or unused-cyclic rules, empty languages and budget overflow are refused by name. The grammar is not yet a request kind (`OutputGrammar` has no grammar variant) and is not wired into generation;
- GPU/Device masking: masking is host-side on the Reference CPU only; a constrained step never uses Device-side greedy selection;
- prefix reuse, speculation and step-session selection (`session_steps`, serving): the constraint state cannot be rolled back, so the request is refused at validation (`GenerationParameters::validate`), at step selection (`loop_selected_token`) and at the production step branches;
- WIT, Tachyon, session-bound identities and checkpoint/quality/performance qualification (tasks 1.2, 3.x) are out of this change.

## 1. Scope and compatibility

- [ ] 1.1 Reconcile E10 with the existing contracts linked in proposal.md and record the exact initial supported profile.
  - Recorded profile (Reference CPU, f32, non-step generation loop, Qwen fixture and synthetic vocabularies):
  - Regex subset: literals (non-ASCII literals as UTF-8 bytes), ASCII classes `[...]` with ranges and `\d \w \s` escapes, `|`, `(...)`, `(?:...)`, `? * +`, bounded `{m}`, `{m,}`, `{m,n}`. A leading `^` and a trailing `$` are accepted (constraints match the whole output). Unsupported: `.`, negated classes, lazy quantifiers, inner anchors, backreferences, `\b`, lookaround, other escapes.
  - JSON Schema subset: `type` object (`properties`, `required`, `additionalProperties` absent or `false`), string, integer, number (exponent at most two digits), boolean, null, array (single `items` schema), `enum`/`const` over literal values; annotation keywords ignored. Compact JSON only, members in key order, optional members may be omitted, undeclared members never emitted, `\u` escapes never form surrogates. Unsupported: every other keyword (`pattern`, `$ref`, `anyOf`, `minLength`, ...), type unions, untyped schemas, tuple `items`, `additionalProperties` other than `false`.
  - Budgets (defaults, `ConstraintBudgets`): 4096 source bytes, 16384 NFA states, 2048 DFA states, repeat bound 128, nesting 16, 256 cached per-state masks.
  - Token bytes: each token id decoded alone; special tokens and tokens whose text is not whole UTF-8 get no bytes and are never emitted (fail closed). Real byte-level BPE vocabularies may therefore reject a needed token, which surfaces as the structured no-valid-token error.
  - EOS: allowed only in an accepting state; committing it finishes the output (withheld under `EosOutputPolicy::Exclude`).
  - Not ticked: the contracts `sampling`, `generation` and `inference-api` were only checked at the call sites changed here, not reconciled line by line against their spec text.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. E10 Precompiled constrained generation

- [ ] 2.1 Implement E10: JSON Schema, regex and grammar constraints SHALL compile outside token dispatch into bounded validated state and preserve allowed-token, EOS and failure semantics with qualified GPU masking when useful.
  - Open: GPU masking and the wiring of the grammar kind into generation requests are not implemented (see Status). The regex and JSON Schema subsets are implemented as recorded in 1.1. 2026-12-20: the EBNF grammar compiler and its tests exist (`output_grammar.rs`, `tests/output_grammar_tests.rs`); 2.1 stays unticked until the grammar kind is wired and GPU masking is decided.
- [ ] 1.2 Confirm upstream exit-gate dependencies, hardware access, checkpoint authorization, numeric/quality thresholds and memory/SLO budgets.
- [ ] 1.3 Prefer current WIT; if new portable operators/state/results are needed, design a versioned additive extension, migration and unsupported behavior before implementation.

## 2. E10 Precompiled constrained generation

- [ ] 2.1 Implement E10: JSON Schema, regex and grammar constraints SHALL compile outside token dispatch into bounded validated state and preserve allowed-token, EOS and failure semantics with qualified GPU masking when useful.
- [x] 2.2 Add the positive conformance case: when a supported constraint governs generation, verify every emitted token follows the grammar and output validates against the declared schema subset.
  - Verified: regex `[a-c]{2,4}` on the Qwen fixture finishes on EOS and matches; a boolean schema finishes and validates; an integer-object schema keeps every emitted token on the grammar (prefix); seeded random walks over synthetic and byte vocabularies validate against an independent schema oracle.
- [x] 2.3 Add the failure/isolation case: when a grammar is unsupported, exceeds compile/state budgets or leaves no valid token, verify the request returns a structured error without unconstrained fallback or decode-loop compilation.
  - Verified: unsupported `.` and budget exhaustion (`max_dfa_states`) return `Unsupported` / `GenerationRejected` from the request on the Qwen fixture, before any decode step (compilation runs in `run_generation_loop_inner` before the executor); a byte the fixture cannot emit returns `GenerationFailed` (no valid token), never an unconstrained output; prefix-reuse requests with a constraint are refused on the step branches. Unit tests cover every budget and unsupported item by name.

## 3. Qualification, rollout and documentation

- [x] 3.1 Run affected cargo fmt/check/clippy/tests and conformance in both relevant workspaces and affected extension repositories; keep baseline F32 tests passing. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.1). Carried there, not verified in this repository.
- [x] 3.2 Validate any changed WIT and old/new linking, OpenSpec deltas and native/wasm boundaries; test Linux, Windows/macOS and ARM where applicable, with explicit hardware skips. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.2). Carried there, not verified in this repository.
- [x] 3.3 Exercise cancellation, failure, memory pressure, invalid artifact/state reuse and tenant/session isolation; prove lease retirement waits for completion. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.3). Carried there, not verified in this repository.
- [x] 3.4 Execute versioned before/after real-checkpoint campaigns on appropriate real hardware using shared V0 evidence, recording tail latency, total memory, I/O, numeric and downstream quality. Do not mark skipped hardware passed. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.4). Carried there, not verified in this repository.
- [x] 3.5 Check third-party licenses, SBOM, signatures/provenance and artifact reproducibility where native libraries or generated artifacts change. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.5). Carried there, not verified in this repository.
- [x] 3.6 Verify targeted disable, safe fallback/Unsupported, pinned mode and generation rollback; document support limits, public architecture/API migration and measurements. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.6). Carried there, not verified in this repository.
- [x] 3.7 Update the roadmap coverage/support matrix with evidence and actual maturity only after implementation gates pass; archive only completed scope. — Moved to astorise/Magnetar-server (OpenSpec change `qualify-magnetar-runtime-through-service`, task 5.5.7). Carried there, not verified in this repository.
