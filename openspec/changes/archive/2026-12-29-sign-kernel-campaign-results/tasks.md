# Tasks

## 1. The result of a trial

- [x] 1.1 `KernelTrial::campaign_result` gives the result of a finished trial, and refuses an unfinished one and a candidate that is the built-in kernels.
  - Tests: `a_result_over_the_built_in_kernels_names_no_base`, `a_trial_gives_no_result_before_its_end_nor_of_the_built_in_kernels` (`magnetar-runtime/src/first_native_runtime/kernel_trial_tests.rs`).
- [x] 1.2 `KernelCampaignResult::document` writes what `parse` reads back unchanged.
  - Test: `a_document_is_read_back_unchanged` (`magnetar-runtime/src/first_native_runtime/kernel_campaign_tests.rs`).
- [x] 1.3 A result measured on one Runtime is signed and promotes its candidate on another.
  - Test: `a_trial_gives_the_result_that_promotes_its_candidate_on_another_runtime`. Two models on scripted Providers, in one process.

## 2. The signature

- [x] 2.1 A JSON form of the signature, read back strictly.
  - Tests: `a_signature_document_is_read_back_and_verified_as_before`, `a_malformed_signature_document_is_refused`.
- [x] 2.2 `decode_hex` refuses all but hex digits, without a panic.
  - Test: `decode_hex_rejects_wrong_length_and_non_hex` (`magnetar-core/src/artifact_signature/tests.rs`).
- [x] 2.3 The parser of a result or of a signature takes no array for a structure: its fields, the schema included, would go unnamed.
  - Tests: two cases of `a_refused_result_changes_neither_what_serves_nor_the_report`, and `a_malformed_signature_document_is_refused`.
- [x] 2.4 `KernelCampaignResult::verify` makes the checks of a submission that need no Runtime, with the code of the submission.
  - Test: `a_check_refuses_what_every_runtime_with_this_store_would` (`tools/campaign-result/src/tests.rs`).
- [x] 2.5 `tools/campaign-result`: `sign` and `verify`.
  - Tests: `tools/campaign-result/src/tests.rs`, `tools/campaign-result/tests/cli.rs`. Checked by hand with a key made by `openssl genpkey`; `openssl pkeyutl` verifies the signature.
  - No file is read past the size limit of a kernel manifest (`a_file_longer_than_any_document_is_not_read_whole`), and a signature that cannot be written leaves no file (`a_signature_that_cannot_be_written_leaves_no_file`).

## 3. The path on a loaded model

- [x] 3.1 The external kernel test decides its first comparison as a signed document, on a loaded model on the Reference CPU.
  - Test: `a_campaign_ends_on_the_cpu_whatever_its_decisions` (`integration-tests/production-loading/src/tests_external_kernel/trial.rs`). The model is the tiny one these tests make, and its timings mean nothing, so no decision is asserted.
- [x] 3.2 The same on a GPU, with the real checkpoint: `a_loaded_model_measures_real_kernels`, suite `external-kernel`.
  - Run 52476525818 (2026-12-29, commit 286d0dc1, RTX 3060, Qwen2.5-0.5B-Instruct): the result was made, signed, checked and submitted to the model that measured it, which decided `Reject(NotSignificant)`. That is the expected decision: the image computes what the built-in kernel does (gain -6 permille over 10 pairs). No signed result has promoted a kernel on a GPU, and none was carried to a second machine.
  - The test asserts a rejection for one of three reasons: no significant gain, a gain below the offer, or a guard. Timings are noisy and the guards are read first, so to ask for `NotSignificant` alone would fail at random. The log of the run gives the reason.

## 4. Documentation

- [x] 4.1 The guide says how a result is made, signed, checked and submitted (`docs/architecture/kernel-artifact-sources.md`).
