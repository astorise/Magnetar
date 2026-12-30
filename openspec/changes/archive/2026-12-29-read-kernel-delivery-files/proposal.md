# Read what a kernel delivery needs from files

## Why

`Runtime::deliver_kernel` asks for the publisher's signature and for the
evidence of a test bench. A host can read the bundle and the trust store from
files, but not these two: the evidence has no form outside the process of the
bench, and the signature reader is named after campaign results. So a server
cannot serve a kernel that its operator put on disk, nor tune one while it is
idle. That is task 2.1 of the archived `run-bounded-external-autotuning`.

## What Changes

- The evidence of a test bench gets a JSON document,
  `magnetar.kernel-qualification-evidence.v1`, written by
  `qualification_evidence_document` and read by `parse_qualification_evidence`.
- The JSON form of a detached signature serves bundles as it serves campaign
  results. Its functions, which no release has, take general names:
  `kernel_signature_document` and `parse_kernel_signature`.
- These documents and the campaign result are read by one strict reader.
- `ProductionLoadedModel::resolve_kernel_bundle` finds a bundle in the
  configured sources, as its Runtime does.

## Capabilities

### Modified Capabilities

- `generated-kernel-qualification`: the document that carries evidence from a
  bench to a host.
- `kernel-execution-trust`: the detached signature document.

## Impact

- `magnetar-runtime` (`kernel_delivery/documents.rs`, new), `tools/campaign-result`
  and the external kernel tests, which use the renamed functions.
- No check of a delivery changes. No configuration field reads a file by itself:
  the host does.
- `magnetar-server` is the first user, in its own repository.
