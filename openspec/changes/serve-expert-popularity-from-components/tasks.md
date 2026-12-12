## 1. Contract

- [x] 1.1 Define contract 1.20.0 in `magnetar-component-api`: the optional `expert-priors` export and its `expert-popularity` types, the checksum, the provenance row, the cargo feature and the README range. It passes the crate's fmt, clippy, tests (including the additivity check), the `wasm32-wasip2` build and the docs, on branch `claude/expert-popularity`.
- [x] 1.2 Open the API repository's pull request (opened: `magnetar-component-api` pull request 20) and have 1.20.0 merged there. The Runtime's copy (3.1) is checked against the merged file. (Merged as `b35686eb`; the pin `26b5ab3` used by the Qwen branch is an ancestor of the API repository's `main`.)

## 2. The Qwen Component

- [x] 2.1 Compile the Component against 1.20.0 through the API crate (its own copy of the WIT file goes), implement the two history-aware prefill exports (D5) and `expert-priors`, and bundle Strata's three rankings with their license (D6). Branch `claude/expert-priors` of the Qwen repository; its tests parse each file, check it against its own rank table and pin its checksum.
- [ ] 2.2 Verify the history prefill exports against the Runtime (D5): build a history prefill and a segment from the Qwen Component for a Qwen3.5 reference fixture, pass the Runtime's history-prefill checks, and show that a cached continuation gives the same logits as the whole prompt.
- [x] 2.3 Add the module-level spec delta for the rankings to the Qwen repository's `qwen-model-component` capability, then repin the Component in `repositories.lock` once 2.2 and 3.1 hold. Done: the delta is `Magnetar-component-Qwen` pull request 25, and `components/qwen` is pinned to its merge commit `64a63a0`. The pin was moved while 2.2 is still open, on the maintainer's decision: the history-prefill equality is shown on a dense fixture and on a tiny synthetic hybrid one (pull request 348), not on a Qwen3.5 reference fixture. The pin only changes what the nightly downstream workflow builds; the checked-in `qwen-real.component.wasm` fixture (contract 1.14.0) that the tests and the production path load is not rebuilt by it (task 2.4 rebuilds it).
- [x] 2.4 Rebuild the checked-in `qwen-real.component.wasm` fixture from the pinned Component, so that the tests and the production path load a 1.20.0 Component that serves the rankings. Done: the fixture is the build of `components/qwen` at `64a63a0` (493,877 bytes, sha256 `9504b5e4…`), its manifest is version 0.6.0 with the 1.20.0 imports, and `QWEN_REAL_COMPONENT_DIGEST` and the tests that name its digest follow it. The Runtime authorizes the 1.20.0 interfaces for the singleton Qwen Component, and the tests of the other Components (Nemotron, Olala, Laya, ModernBERT, the history probes) derive their manifest from `qwen-1.14.0-template.magnetar-component.yaml`, the former manifest, instead of Qwen's. The 964 Runtime library tests, the 172 engine tests, the `production-loading` tests (96, with 49 ignored for lack of a real checkpoint) and the 20 `inference-components` tests pass. Not run here: the CUDA integration tests (`cuda-first-native`, `multi-device-cpu-cuda`) and the nightly workflow.

## 3. The Runtime

- [x] 3.1 Move the Runtime's copy of the contract to 1.20.0 and check that the Component Engine instantiates a 1.20.0 Component (it names the types-only `expert-popularity` instance) and still every earlier one (D7). The copy is the API repository's `wit/1.20.0` at `b35686eb` (`tools/check_component_contract_copy.py`). Three Runtime changes were needed for a 1.20.0 Component to register and run: the generic registry authorizes `expert-popularity@1.20.0` and the 1.20.0 graph-builder and model-config; `history_prefill_contract` accepts any version from 1.19.0; the wasmtime engine invokes an export that takes nothing and returns a structured value. The 172 engine tests and the 964 Runtime tests pass with the Qwen Component built for 1.20.0, and the Components of 1.14.0, 1.16.0 and 1.19.0 still instantiate.
- [ ] 3.2 Invoke `expert-priors` once per Model Instance after `model-config` is bound, validate the ranking (D2) and keep it with the instance.
- [ ] 3.3 Hand a valid ranking to the Providers that declare they can use one, as a hint beside the host-memory quota (D3), after `operate-budgeted-weight-residency` defines where it lives.
- [ ] 3.4 Tests: no export, an invalid ranking (wrong shape, out-of-range pair, repeated pair, too long), a valid ranking, and a Provider that ignores it; the tokens are the same in every case.

## 4. The CUDA Provider and the measurement

- [ ] 4.1 Seed the arena's first admissions by rank, per class and within its quota, behind its own switch, default off.
- [ ] 4.2 Measure it on the real export (the section Measurement of the design) and record the readout, the run and the limits of a single run in `support-qwen38-flash-next`.
- [ ] 4.3 Apply the decision rule: keep it off by default with the export, or turn it on by default.

## 5. Rankings of our own

- [ ] 5.1 Propose a change that builds a ranking from Magnetar's routing traces (the trace of `MAGNETAR_CUDA_EXPERT_TRACE`, read by `tools/expert_policy_replay.py`), with the prompts it is built from and how a ranking is declared representative.
- [ ] 5.2 Serve its rankings for other mixture-of-experts Components through the same export.
