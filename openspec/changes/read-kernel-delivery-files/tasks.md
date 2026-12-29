# Tasks

## 1. The documents

- [x] 1.1 `parse_qualification_evidence` and `qualification_evidence_document`, for each settled status and both dtypes.
  - Test: `an_evidence_document_is_read_back_unchanged` (`magnetar-runtime/src/kernel_delivery/documents/tests.rs`).
- [x] 1.2 The writer refuses evidence that its document cannot say.
  - Test: `evidence_that_its_document_cannot_say_is_not_written`. Six cases, a shape envelope among them.
- [x] 1.3 The reader refuses a malformed document, and names what is wrong.
  - Test: `a_malformed_evidence_document_is_refused`.
- [x] 1.4 The detached signature document, under general names.
  - Tests: `a_malformed_signature_document_is_refused`, and `a_signature_document_is_read_back_and_verified_as_before` (`magnetar-runtime/src/first_native_runtime/kernel_campaign_tests.rs`).

## 2. A delivery from files

- [x] 2.1 A bundle, a trust store, a signature and evidence, all read from files, deliver a kernel; refusing evidence refuses it.
  - Tests: `a_kernel_is_delivered_from_files_alone`, `evidence_read_from_a_file_refuses_as_the_bench_said`. The Provider is the scripted one.
- [x] 2.2 The same on a loaded model, which resolves the bundle.
  - Test: `a_delivered_norm_serves_a_model_without_a_device`, second route (`integration-tests/production-loading/src/tests_external_kernel.rs`). The tiny model on a stand-in for the Reference CPU; its trust store is built in memory.
- [ ] 2.3 The same on a GPU, with the real checkpoint: `external_kernel_serves_a_real_checkpoint`, suite `external-kernel`.
  - **Status:** the test reads the signature and the evidence of `rmsnorm` from files. It has not run on a GPU since.

## 3. Documentation

- [x] 3.1 The guide names the files of a delivery and shows the evidence document (`docs/architecture/kernel-artifact-sources.md`).
  - Links checked.
